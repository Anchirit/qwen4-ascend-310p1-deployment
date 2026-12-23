# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Paged QSA prefill for independent requests with arbitrary physical page order."""

import math
import os
from functools import partial

import torch

from . import flat_kv, qsa_fallback

_SCORE_ROWS = 32
_READ_ROWS = 4
_SHARE = os.environ.get("QWEN4_QSA", "auto") == "auto"
_HEAD_GATHER = os.environ.get("QWEN4_PREFILL_HEAD_GATHER") == "1"
_INDEX_SCORE_MODE = os.environ.get("QWEN4_QSA_PREFILL_INDEX", "reference")
_PREFILL_KV_PACK = os.environ.get("QWEN4_PREFILL_KV_PACK")
# Limit the size of both the score matrix and the group-ID exchange.
_BATCH_ROWS = 128
_MAX_BATCH_COLS = 16384
_MIN_SHARED_ROWS = 256
_MAX_SHARED_ROWS = 4096


def _expand(best, visible, positions, lanes):
    ratio = lanes.numel()
    complete = (best[..., None] * ratio + lanes).flatten(1)
    boundary = visible[:, None] * ratio
    tail = boundary + lanes[:-1]
    valid = torch.cat((complete < boundary, tail <= positions[:, None]), dim=1)
    return torch.cat((complete, tail), dim=1), valid


def _local_scores(q, keys, visible, logical, columns, ratio, mode):
    width = (logical[-1] + 1) // ratio
    scaled = q.flatten(0, 1) * (1 / math.sqrt(q.shape[-1]))
    dots = (scaled @ keys[:width].T).view(len(logical), q.shape[1], width)
    if mode in ("half_relu", "both"):
        scores = dots.relu_().sum(1, dtype=torch.float32)
    else:
        scores = dots.float().relu_().sum(1)
    # Logical positions are contiguous within each prefill request. The
    # first query can already see every group before its own boundary.
    first_group = (logical[0] + 1) // ratio if mode in ("tail_mask", "both") else 0
    if first_group < width:
        scores[:, first_group:].masked_fill_(
            columns[None, first_group:width] >= visible[:, None], -math.inf
        )
    return scores


def _local_groups(q, keys, visible, logical, columns, ratio, budget, *, mode=_INDEX_SCORE_MODE):
    """Batch the score matmul while preserving exact TopK widths."""
    scores = _local_scores(q, keys, visible, logical, columns, ratio, mode)

    # Even masked future columns can change the order of equal scores in topk.
    # Each original tile must see exactly its old number of columns.
    best = []
    step = qsa_fallback._SPARSE_ROWS_PER_TILE
    for i in range(0, len(logical), step):
        end = min(i + step, len(logical))
        n = (logical[end - 1] + 1) // ratio
        tile = scores[i:end, :n].contiguous()
        best.append(tile.topk(budget // ratio, dim=1, sorted=False).indices)
    return torch.cat(best)


def _select(q, keys, positions, logical, columns, lanes, budget):
    ratio = lanes.numel()
    visible = (positions + 1) // ratio
    best = _local_groups(q, keys, visible, logical, columns, ratio, budget)
    return _expand(best, visible, positions, lanes)


def _shared_prefix(rows, world):
    # Keep whole 32-row tiles on the same rank. Any suffix is computed locally.
    unit = world * _SCORE_ROWS
    return rows // unit * unit if world > 1 and rows >= max(_MIN_SHARED_ROWS, unit) else 0


def _share(q, keys, visible, logical, columns, group):
    """The replicated indexer has the same inputs on all ranks. Only exchange IDs."""
    import torch.distributed as dist

    world = dist.get_world_size(group)
    n = _shared_prefix(len(logical), world)
    if not n:
        return None
    rank = dist.get_rank(group)
    rows = n // world
    first = rank * rows
    stop = first + rows
    parts = []
    # Wider histories still share the work but retain the original tile shape
    # and tie handling. Bound score storage independently of context length.
    batched = (logical[n - 1] + 1) // 4 <= _MAX_BATCH_COLS
    step = _BATCH_ROWS if batched else _SCORE_ROWS
    for i in range(first, stop, step):
        j = min(i + step, stop)
        best = _local_groups(q[i:j], keys, visible[i:j], logical[i:j], columns, 4, 2048)
        parts.append(best.int())
    local = torch.cat(parts)
    shared = local.new_empty((n, 512))
    dist.all_gather_into_tensor(shared, local, group=group)
    return shared


def _tp_group(index_query, budget, rows):
    if (_SHARE and index_query.device.type == "npu" and index_query.dtype == torch.float16
            and budget == 2048 and rows >= _MIN_SHARED_ROWS):
        from vllm.distributed import get_tp_group
        return get_tp_group().device_group
    return None


def _tiles(index_query, keys, positions, logical, columns, lanes, budget, first, stop):
    """All ranks use the same request boundaries, including in mixed batches."""
    group = _tp_group(index_query, budget, stop - first)

    for base in range(first, stop, _MAX_SHARED_ROWS):
        limit = min(base + _MAX_SHARED_ROWS, stop)
        start = base
        if group is not None:
            pos = positions[base:limit].long()
            visible = (pos + 1) // 4
            shared = _share(index_query[base:limit], keys, visible, logical[base:limit], columns, group)
            if shared is not None:
                start += shared.shape[0]
                for i in range(0, shared.shape[0], _BATCH_ROWS):
                    j = min(i + _BATCH_ROWS, shared.shape[0])
                    ids, valid = _expand(shared[i:j].long(), visible[i:j], pos[i:j], lanes)
                    yield base + i, base + j, pos[i:j], ids, valid
        for i in range(start, limit, _SCORE_ROWS):
            j = min(i + _SCORE_ROWS, limit)
            pos = positions[i:j].long()
            ids, valid = _select(index_query[i:j], keys, pos, logical[i:j], columns, lanes, budget)
            yield i, j, pos, ids, valid


def _gather_kv(k, v, offsets, head_ids=None):
    rows, width = offsets.shape
    heads, dim = k.shape[1:]
    if head_ids is not None:
        # Gather directly into [row * KV head, selected token, dimension].
        # The physical token offsets already account for page pitch.
        indices = (offsets[:, None, :] * heads + head_ids[None, :, None]).flatten()
        return tuple(x.view(-1, dim).index_select(0, indices).view(rows * heads, width, dim)
                     for x in (k, v))
    indices = offsets.flatten()
    shape = (rows, width, heads, dim)
    return tuple(x.index_select(0, indices).view(shape).transpose(1, 2).reshape(rows * heads, width, dim)
                 for x in (k, v))


def sparse_bmm(query, k, v, offsets, valid, scale, head_ids):
    rows, width = offsets.shape
    heads, dim = k.shape[1:]
    keys, values = _gather_kv(k, v, offsets, head_ids)
    q = query.reshape(rows * heads, -1, dim)
    logits = torch.bmm(q * scale, keys.transpose(1, 2)).float()
    logits = logits.view(rows, heads, -1, width)
    logits.masked_fill_(~valid[:, None, None, :], -math.inf)
    probs = logits.softmax(dim=-1).to(v.dtype).flatten(0, 1)
    return torch.bmm(probs, values).reshape_as(query)


def _prefill(query, output, cache, table, index_query, groups, group_table, positions, logical,
             first, stop, ratio, budget, scale):
    # Keep decode, short tails and unfamiliar layouts on the reference path.
    if stop - first < qsa_fallback._SPARSE_ROWS_PER_TILE or ratio != 4 or budget % ratio:
        return False
    if logical[first:stop] != list(range(logical[first], logical[first] + stop - first)):
        return False
    try:
        k, pitch = flat_kv.flat(cache[0])
        v, v_pitch = flat_kv.flat(cache[1])
    except ValueError:
        return False
    if pitch != v_pitch or cache[0].shape != cache[1].shape:
        return False

    # These tensors belong to just this request, layer and scheduler step.
    # Map logical positions using the true page pitch, including interleaved K/V.
    length = logical[stop - 1] + 1
    page = cache[0].shape[1]
    pages = table[:(length + page - 1) // page].long()
    slots = (pages[:, None] * pitch + torch.arange(page, device=query.device)).flatten()
    count = length // ratio
    page = groups.shape[1]
    group_pages = group_table[:(count + page - 1) // page].long()
    keys = groups.index_select(0, group_pages)[:, :, 0].flatten(0, 1)[:count]
    columns = torch.arange(count, device=query.device)
    lanes = torch.arange(ratio, device=query.device)
    heads = k.shape[1]
    head_ids = torch.arange(heads, device=query.device) if _HEAD_GATHER and heads > 1 else None
    pack_kv = (_PREFILL_KV_PACK and query.device.type == "npu" and query.dtype == torch.float16
               and k.dtype == v.dtype == torch.float16 and query.shape[1:] == (16, 256)
               and k.shape[1:] == (2, 256) and k.is_contiguous() and v.is_contiguous()
               and k.shape[0] < 2**31 // 512 and budget == 2048 and logical[first] >= budget)
    if pack_kv:
        from .qsa_pack import sparse_packed_attention

    for start, end, pos, ids, valid in _tiles(
        index_query, keys, positions, logical, columns, lanes, budget, first, stop
    ):
        offsets = slots.index_select(0, torch.minimum(ids, pos[:, None]).flatten()).view_as(ids)
        # Bound temporary KV memory independently of scoring width and TP degree.
        for i in range(start, end, _READ_ROWS):
            j = min(i + _READ_ROWS, end)
            part = slice(i - start, j - start)
            if pack_kv:
                sparse_packed_attention(query[i:j], k, v, offsets[part], pos[part], output[i:j], scale)
            else:
                output[i:j].copy_(sparse_bmm(query[i:j], k, v, offsets[part], valid[part], scale, head_ids))
    return True


sparse_paged_qsa = partial(qsa_fallback.sparse_paged_qsa, prefill=_prefill)
