# SPDX-License-Identifier: Apache-2.0
"""Greedy TP2 draft proposal and intermediate-prefill attention only."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import copy

def pack(weight):
    import torch
    import torch_npu
    if weight.shape not in ((124160,2048),(248320,2048)) or weight.dtype!=torch.float16:
        raise ValueError(('unexpected Qwen4 lm_head',weight.shape,weight.dtype))
    # Chunk the FP32 workspace. Quantize on the host once, as in P17.
    w=weight.detach().cpu()
    scales=w.abs().amax(1).float().clamp_min(1e-8)/127
    packed=torch.empty_like(w,dtype=torch.int8,memory_format=torch.contiguous_format)
    for i in range(0,len(w),2048):
        rows=w[i:i+2048].float()/scales[i:i+2048,None]
        packed[i:i+2048].copy_(rows.round().clamp(-127,127))
    return torch_npu.npu_format_cast(packed.npu(),29).T,scales.npu()


def project(x,packed,scales):
    import torch_npu
    q,s=torch_npu.npu_dynamic_quant(x)
    return torch_npu.npu_quant_matmul(q,packed,scales,pertoken_scale=s,output_dtype=x.dtype)



def shortlist(x, packed, scales, rows):
    import torch
    approx = project(x, packed, scales)
    ids = torch.topk(approx, 32, dim=1, sorted=False).indices
    selected = rows.index_select(0, ids.flatten())
    if x.shape[0] == 1:
        exact = x @ selected.T
    else:
        selected = selected.reshape(x.shape[0], 32, x.shape[1])
        exact = torch.bmm(x.unsqueeze(1), selected.transpose(1, 2)).squeeze(1)
    return torch.full_like(approx, float("-inf")).scatter_(1, ids, exact)


def install(draft,target):
    import torch
    if draft is target:
        raise ValueError('draft must be distinct')
    head=draft.lm_head
    processor=draft.logits_processor
    if head.tp_size not in (1,2) or processor.org_vocab_size!=248320:
        raise ValueError('unexpected vocabulary sharding')
    # Preserve the shared NZ weight. Only the draft proxy sees this ND replica.
    host = head.weight.detach().cpu().contiguous()
    packed, scales = pack(host)
    rows = host.to(head.weight.device)
    del host
    original=draft.compute_logits
    method=head.quant_method

    class DraftMethod:
        def apply(self, layer, x, bias=None):
            if bias is not None:
                raise ValueError("Unexpected draft bias")
            return shortlist(x, packed, scales, rows)

    # A shallow module copy shares the frozen weight. Keep the override on
    # the proxy instance only, outside the module's shared registration maps.
    proxy=copy.copy(head)
    object.__setattr__(proxy,'quant_method',DraftMethod())
    if head.quant_method is not method:
        raise RuntimeError('shared head changed')

    max_rows = int(os.getenv("QWEN4_DRAFT_INT8_MAX_ROWS", "8"))
    if max_rows not in (8, 16, 32, 48, 64):
        raise ValueError("Unsupported QWEN4_DRAFT_INT8_MAX_ROWS")

    def compute_logits(hidden_states,spec_step_idx=0):
        if ((head.tp_size==2 and (spec_step_idx!=0 or hidden_states.shape[0]!=1))
                or hidden_states.ndim!=2 or hidden_states.shape[1]!=2048
                or not 1<=hidden_states.shape[0]<=max_rows or hidden_states.dtype!=torch.float16
                or getattr(processor,'head_dtype',None) not in (None,torch.float16)):
            return original(hidden_states,spec_step_idx)
        return processor(proxy,hidden_states)

    draft.compute_logits=compute_logits


_tail = ContextVar("qwen4_draft_tail", default=None)


def eligible(b):
    if (b is None or getattr(b,'is_dummy',False) or getattr(b,'pcp',None) is not None
        or not b.num_reqs==b.num_reqs_after_padding==1
        or not b.num_tokens==b.num_tokens_after_padding==4096
        or b.num_draft_tokens!=0 or not b.is_prefilling_np[0]
        or int(b.num_scheduled_tokens[0])!=4096
        or list(b.query_start_loc_np[:2])!=[0,4096]):return False
    start=int(b.num_computed_tokens_np[0])
    return (4096<=start<=57344 and start%4096==0
            and start+4096<int(b.prefill_len_np[0])
            and int(b.seq_lens_np[0])==start+4096)


@contextmanager
def tail_scope(spec):
    b = spec.input_batch
    enable = (eligible(b) and spec.num_speculative_steps == 1 and spec.pcp_manager is None
              and not spec._eplb_dummy_run and not spec.use_dcp)
    token = _tail.set([int(b.num_computed_tokens_np[0]), False] if enable else None)
    try:
        yield
    finally:
        _tail.reset(token)


def query_start(starts, logical, planned, first, stop):
    state = _tail.get()
    if (state is None or not planned or starts != [0, 4096] or first or stop != 4096
            or logical[0] != state[0] or logical[-1] != state[0] + 4095):
        return first
    if state[1]:
        raise ValueError("Only one draft attention expected per intermediate chunk")
    state[1] = True
    return stop - 32
