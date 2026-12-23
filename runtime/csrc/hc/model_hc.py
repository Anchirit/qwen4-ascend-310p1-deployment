"""Optional upstream adapters. Handles belong to a single TP worker."""
import os
import torch
import runtime_hc as hc

_seen=set()


def report(name,*tensors):
    if name not in _seen:
        print('P20_DISPATCH',name,[(tuple(t.shape),t.dtype,t.stride()) for t in tensors],flush=True)
        _seen.add(name)


def install(upstream,base,with_norm):
    pairing=bool(os.getenv('P29_PAIRS'))
    batch=None
    if os.getenv('P29_BATCH'):
        import batch_hc as batch

    @torch.library.custom_op("p20::gate",mutates_args=())
    def gate(hidden_states: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
        x,g=hidden_states,gate
        if hc_count==4 and x.shape==g.shape==(2,8192) and x.dtype==g.dtype==torch.float16 and x.device.type=='npu':
            if 'hc_gate' not in hc.handles:
                hc.init()
            report('gate',x,g)
            return hc.gate(x.contiguous(),g.contiguous())
        if batch and hc_count==4 and x.shape==g.shape and batch.eligible(x,g):
            if pairing and os.path.exists('/tmp/p29-base'):
                return base.hc_gate_mix(x,g,hc_count)
            batch.init()
            report('batch_gate',x,g)
            return batch.gate(x,g)
        return base.hc_gate_mix(x,g,hc_count)

    @gate.register_fake
    def fake_gate(hidden_states,gate,hc_count):
        return hidden_states.new_empty((*hidden_states.shape[:-1],hidden_states.shape[-1]//hc_count))

    upstream.hc_gate_mix=gate
    if not with_norm:
        return

    @torch.library.custom_op("p20::split_norm",mutates_args=())
    def split_norm(residual: torch.Tensor, block_output: torch.Tensor, injection_logits: torch.Tensor,
                   norm_weight: torch.Tensor, eps: float, hc_count: int) -> tuple[torch.Tensor,torch.Tensor]:
        x,b,g,w=residual,block_output,injection_logits,norm_weight
        if (hc_count==4 and eps==1e-6 and x.shape==(2,8192) and b.shape==(2,2048)
                and g.shape==(2,4) and w.numel()==8192 and x.device.type=='npu'
                and x.dtype==b.dtype==w.dtype==torch.float16 and x.device==b.device==g.device==w.device
                and all(t.is_contiguous() and t.data_ptr()%32==0 for t in (x,b,w))):
            if 'hc_square' not in hc.handles:
                hc.init_split()
            report('split_norm',x,b,g,w)
            scales=2.0*torch.sigmoid(g.float()/hc_count)
            return hc.split_combine(x,b,scales,w.view(-1))
        if (batch and hc_count==4 and eps==1e-6 and b.shape==(x.shape[0],2048)
                and g.shape==(x.shape[0],4) and w.numel()==8192 and g.device==x.device
                and g.dtype in (torch.float16,torch.float32) and batch.eligible(x,b,w)):
            if pairing and os.path.exists('/tmp/p29-base'):
                return base.hc_combine_norm(x,b,g,w,eps,hc_count)
            batch.init()
            report('batch_norm',x,b,g,w)
            return batch.norm(x,b,g,w)
        if x.shape[0]==2:
            report('split_fallback',x,b,g,w)
        return base.hc_combine_norm(x,b,g,w,eps,hc_count)

    @split_norm.register_fake
    def fake_norm(residual,block_output,injection_logits,norm_weight,eps,hc_count):
        return torch.empty_like(residual),torch.empty_like(residual)

    upstream.hc_combine_norm=split_norm
