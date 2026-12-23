# SPDX-License-Identifier: Apache-2.0
"""TP2 target prefill. Never dispatch from the MTP draft or graph replay."""
import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_target = ContextVar("qwen4_target_prefill", default=None)
_controls = {}


@contextmanager
def target_scope():
    mode = os.environ.get("QWEN4_PREFILL", "p96")
    # A generic TP2 batch can have the same shape as a tuned WY tile,
    # but the generic worker deliberately does not install the HC kernels.
    token = _target.set((mode, {}) if mode in ("p96", "p96-base", "p101") else None)
    try:
        yield
    finally:
        _target.reset(token)


def optimized():
    state = _target.get()
    return state is not None and state[0] in ("p96", "p101")


def moe_enabled():
    state = _target.get()
    return state is not None and state[0] == "p101"


def _kernel(name):
    # The HC wrapper is already on sys.path in the model worker.
    from runtime_hc import handles, load, launch

    if name not in handles:
        load(name + ".o", name)
    return launch


def _control(device, *values):
    key = device, values
    if key not in _controls:
        _controls[key] = torch.tensor((*values, *([0] * (8 - len(values)))), device=device, dtype=torch.int32)
    return _controls[key]


def wy_eligible(a):
    return (_target.get() and a.ndim == 5 and a.shape[:2] == (1, 16)
            and a.shape[2] in (16, 60, 64) and a.shape[3:] == (64, 64)
            and a.dtype == torch.float32 and a.device.type == "npu"
            and a.is_contiguous() and a.data_ptr() % 32 == 0)


def solve_wy(a):
    out = torch.empty_like(a)
    _kernel("wy54")("wy54", a, _control(a.device, a.numel() // 4096), out)
    return out


def tile_mode(start_pos, end_pos, first, stop):
    """Called only for planned contiguous 32-row tiles. end_pos is exclusive."""
    if not _target.get() or start_pos % 32 or first % 32:
        return None
    if first == 0 and stop in (3840, 4096) and start_pos >= 4096 and start_pos % 4096 == 0:
        # Long histories retain P43 TP2 selection but use the original paged attention.
        return "pipe53" if end_pos <= 65536 else "shared"
    return "pv49" if end_pos <= 65536 else None


def rank_ranges(n, rank):
    if rank not in (0, 1) or n <= 0 or n % 128:
        raise ValueError("Expected two ranks with whole 32-row tiles per quarter")
    quarter = n // 4
    return ((0, quarter), (3 * quarter, n)) if rank == 0 else ((quarter, 3 * quarter),)


def select_groups(q, k, seen, cols, logical, n):
    """Reuse causal masks across layers of one target chunk only."""
    import math

    cache = _target.get()[1]

    def select(i, j):
        width = (logical[j - 1] + 1) // 4
        x = q[i:j].flatten(0, 1) * (1 / math.sqrt(q.shape[-1]))
        scores = (x @ k[:width].T).view(j-i, q.shape[1], width).relu_().sum(1, dtype=torch.float32)
        key = i, j, width, q.device
        if key not in cache:
            cache[key] = cols[None, :width] >= seen[i:j, None]
        scores.masked_fill_(cache[key], -math.inf)
        return scores.topk(512, dim=1, sorted=False).indices.int()

    return shared_groups(n, select, width=128)


def shared_groups(n, select, width=32):
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    group = get_tp_group().device_group
    if dist.get_world_size(group) != 2:
        raise ValueError("Shared QSA selection requires TP2")
    ranges = rank_ranges(n, dist.get_rank(group))
    local = torch.cat([select(i, min(i + width, hi)) for lo, hi in ranges for i in range(lo, hi, width)])
    packed = local.new_empty((n, 512))
    dist.all_gather_into_tensor(packed, local, group=group)
    # Rank-major quarters [0,3,1,2]. Reorder views without another full copy.
    a, b, c, d = packed.chunk(4)
    return a, c, d, b


def pack_pages(cache, n):
    if not (cache.device.type == "npu" and cache.dtype == torch.float16 and cache.shape[1:] == (1, 256)
            and cache.is_contiguous() and 0 < n <= min(len(cache), 65536) and n % 32 == 0):
        raise ValueError("Invalid QSA page layout")
    return cache[:n].view(-1, 4, 16, 16).transpose(1, 2).contiguous()


def group_table(chosen, tail):
    if chosen.shape != (32, 512) or tail.shape != (32,) or chosen.dtype != torch.int32 or tail.dtype != torch.int32:
        raise ValueError("Invalid QSA group layout")
    return torch.nn.functional.pad(torch.cat((chosen, tail[:, None]), 1), (0, 7)).contiguous()


def sparse_qk(q, keys, groups):
    if not (q.shape == (256, 256) and q.dtype == torch.float16 and q.is_contiguous()
            and q.data_ptr() % 32 == 0 and q.device == keys.device == groups.device):
        raise ValueError("Invalid QSA query layout")
    scores = q.new_empty(32, 8, 2064)
    _kernel("pipe53")("pipe53", q, keys, groups, _control(q.device, 0, 4), scores)
    return scores


def apply_pv(mode, probs, values, groups, out):
    wide = mode == "pipe53"
    if not (probs.shape == (32, 8, 2064 if wide else 2051) and probs.dtype == out.dtype == torch.float16
            and out.numel() == 32 * 8 * 256 and out.is_contiguous() and out.data_ptr() % 32 == 0
            and probs.device == values.device == groups.device == out.device):
        raise ValueError("Invalid QSA PV layout")
    if wide and (not probs.is_contiguous() or probs.data_ptr() % 32):
        raise ValueError("Invalid aligned PV input")
    padded = probs if wide else torch.nn.functional.pad(probs, (0, 13)).contiguous()
    if mode == "pipe53":
        _kernel(mode)(mode, padded, values, groups, _control(out.device, 1, 4), out)
    else:
        _kernel("pv49")("pv49", padded, values, groups, out)


def conv_eligible(x, w, n, dilation):
    return (optimized() and n in (1024, 3840, 4096) and dilation == 3
            and x.shape == (n + 9, 8192) and w.shape == (8192, 4) and x.device == w.device
            and x.dtype == torch.float16 and x.is_contiguous() and x.device.type == "npu")


def convolve(x, w, n):
    packed = w.T.contiguous().float()
    out = x.new_empty(n, 8192)
    if any(t.data_ptr() % 32 for t in (x, packed, out)):
        raise ValueError("Invalid PLE convolution alignment")
    _kernel("conv66")("conv66", x, packed, _control(x.device, n), out)
    return out


def row_hc(n):
    return n in (1920, 2048) and optimized()


def launch_row(x, b, scales, mode, out, scratch):
    ctrl = _control(x.device, x.shape[0], mode)
    _kernel("row80")("row80", x, b, ctrl if scales is None else scales, ctrl, out, scratch)


def wy_score(k, b, g, tri):
    import torch_npu

    n = k.shape[2]
    if (n not in (3840, 4096) or k.shape != (1, 8, n, 128) or b.shape != (1, 16, n // 64, 64)
            or g.shape != b.shape or b.dtype != k.dtype or k.dtype != torch.float16 or g.dtype != torch.float32
            or any(t.device != k.device or t.device.type != "npu" or not t.is_contiguous()
                   or t.data_ptr() % 32 or torch_npu.get_npu_format(t) not in (0, 2) for t in (k, b, g))):
        raise ValueError("Unexpected fused WY score layout")
    scores = g.new_empty((*g.shape, 64))
    rhs = k.new_empty((*g.shape, 128))
    ctrl = _control(k.device, n // 64, 16 * (n // 64))
    _kernel("score83")("score83", k, b, g, tri, ctrl, scores, rhs)
    return scores, rhs
