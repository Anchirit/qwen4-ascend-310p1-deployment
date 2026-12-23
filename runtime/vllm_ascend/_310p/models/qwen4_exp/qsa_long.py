# Modified for Qwen4 TP2 on Ascend 310P (community fork).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Torch reference for paged Qwen4 QSA on 310P."""

import math
from functools import partial

import torch

from . import draft, prefill, prefill_slots
from .flat_kv import gather, write
from .page_select import select as _selected_tokens
from .verify import verify

CONSUME = 4
_SPARSE_ROWS_PER_TILE = 32


def _page_major_index_cache(cache):
    """Expose the physical manager page as [blocks, states, 1, dim]."""
    if cache.shape[1] == 1:
        cache = cache.transpose(1, 2)
    if cache.shape[2] != 1:
        raise ValueError(f"Expected a single QSA indexer K head, got {cache.shape}.")
    return cache


def _live_slots(slots):
    live = (slots >= 0).nonzero().flatten()
    return live, slots.index_select(0, live)


def _write_slots(cache, mapping, rows):
    live, slots = mapping
    width = cache.shape[1]
    rows = rows.index_select(0, live)
    if cache.shape[0] == 1 or cache.stride(0) == width * cache.stride(1):
        cache.view(-1, *cache.shape[2:]).index_copy_(0, slots, rows)
    else:
        cache[slots // width, slots % width] = rows


def _update_indexer(indexer, hidden, positions, raw, compressed, starts, logical):
    query, token_key = indexer.project_qk(hidden, positions)
    ratio = indexer.compress_ratio
    raw_cache = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache)
    group_cache = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_page_size = group_cache.shape[1]
    if positions.ndim == 1:
        position_rows = positions[:, None].expand(-1, 3)
    else:
        position_rows = positions.transpose(0, 1)
    device = hidden.device
    for req, (first, stop) in enumerate(zip(starts[:-1], starts[1:])):
        if first == stop:
            continue
        start_pos = logical[first]
        first_close = first + (-start_pos - 1) % ratio
        raw_page = raw.block_table[req, 0].long()
        if first_close < stop:
            closes = torch.arange(first_close, stop, ratio, device=device)
            begin = (closes - ratio + 1)[:, None]
            rows = begin + torch.arange(ratio, device=device)
            ring_cols = (rows - first + start_pos) % raw_cache.shape[1]
            live = token_key.index_select(0, rows.clamp_min(first).flatten())
            history = raw_cache.index_select(0, raw_page.reshape(1)).squeeze(0)
            history = history.index_select(0, ring_cols.flatten())
            joined = torch.where((rows >= first).flatten()[:, None, None], live, history)
            pooled = joined.reshape(closes.numel(), ratio, 1, indexer.index_head_dim)
            pooled = pooled.float().mean(dim=1).to(token_key.dtype)
            first_rows = begin.flatten()
            first_axis = position_rows.index_select(0, first_rows.clamp_min(first))
            if first_close - ratio + 1 < first:
                if rope_cache is None:
                    group_start = raw.logical_positions.index_select(0, closes) - (ratio - 1)
                    old_axis = group_start[:, None]
                else:
                    rope_rows = rope_cache.index_select(0, raw_page.reshape(1)).squeeze(0)
                    old_axis = rope_rows.index_select(0, ring_cols[:, 0].contiguous()).squeeze(1)
                first_axis = torch.where((first_rows >= first)[:, None], first_axis, old_axis)
            group_key = indexer.normalize_compressed_keys(pooled, first_axis)
            group_ids = raw.logical_positions.index_select(0, closes) // ratio
            group_pages = compressed.block_table[req, group_ids // group_page_size].long()
            group_slots = group_pages * group_page_size + group_ids % group_page_size
            _write_slots(group_cache, _live_slots(group_slots), group_key)
        retained = max(first, stop - raw_cache.shape[1])
        raw_mapping = _live_slots(raw.slot_mapping[retained:stop].long())
        _write_slots(raw_cache, raw_mapping, token_key[retained:stop])
        if rope_cache is not None:
            _write_slots(rope_cache, raw_mapping, position_rows[retained:stop, None, :].contiguous())
    return query, group_cache


def sparse_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, main, raw, compressed, scale, budget
):
    """Update the raw and compressed caches, then score each causal sparse row."""
    if not (budget == 2048 and indexer.compress_ratio == 4
            and tuple(indexer.compressed_key_cache.kv_cache.shape[1:]) in ((288,1,128),(1,288,128))
            and len(cache)==2 and all(x.dtype==torch.float16 and tuple(x.shape[1:])==(1152,1,256)
                and x.is_contiguous() and x.storage_offset()==0 for x in cache)):
        from .qsa_fallback import sparse_paged_qsa as fallback
        if not globals().get('_fallback_logged',False):
            print("P4_LAYOUT_FALLBACK", flush=True)
            globals()['_fallback_logged']=True
        return fallback(indexer,hidden,positions,query,key,value,cache,output,main,raw,compressed,scale,budget)
    tokens = raw.num_actual_tokens
    logical = raw.logical_positions[:tokens].cpu().tolist()
    starts = raw.query_start_loc.cpu().tolist()
    index_query, group_cache = _update_indexer(
        indexer, hidden[:tokens], positions[..., :tokens], raw, compressed, starts, logical
    )
    cache_k, cache_v = cache

    global _layout_logged
    if not globals().get('_layout_logged',False):
        print("QSA_LAYOUT", [(tuple(x.shape), x.stride(), x.storage_offset(), str(x.dtype)) for x in cache],
              "index", tuple(group_cache.shape), "budget", budget, "ratio", indexer.compress_ratio, flush=True)
        _layout_logged=True
    slots = _live_slots(main.slot_mapping[:tokens].long())
    write(cache_k, slots, key[:tokens])
    write(cache_v, slots, value[:tokens])
    page_size = cache_k.shape[1]
    ratio = indexer.compress_ratio
    output.zero_()
    for req, (first, stop) in enumerate(zip(starts[:-1], starts[1:])):
        last_dense = min(stop, first + max(0, budget - logical[first])) if first < stop else first
        if first < last_dense:
            from .qsa import _dense_request

            _dense_request(
                query, output, cache_k, cache_v, main.block_table[req], page_size, logical, first, last_dense, scale
            )
        physical = None
        page_k = page_v = None
        if stop-last_dense>=32:
            if stop-last_dense>=128 and query.shape[1:]==(8,256) and logical[stop-1]<262144 and cache_k.shape[1:]==cache_v.shape[1:]==(1152,1,256):
                # P39 enforces physical page = logical page + 1.
                page_end = logical[stop-1]//1152+2
                page_k = cache_k[1:page_end].view(-1,1,256)
                page_v = cache_v[1:page_end].view(-1,1,256)
            else:
                physical = prefill_slots.positions(main.block_table[req],logical[stop-1])
        planned = (page_k is not None and stop-last_dense>=128 and budget==2048
                   and ratio==4 and _SPARSE_ROWS_PER_TILE==32 and (stop-last_dense)%32==0
                   and logical[last_dense]>=2048 and logical[last_dense:stop]==list(range(logical[last_dense],logical[stop-1]+1)))
        use_dense = planned and (logical[stop-1] < 16384 or
                                 (logical[stop-1] < 65536 and logical[last_dense] % 32 == 0))
        if planned:
            total_groups = (logical[stop-1]+1)//4
            grouped = group_cache[1:1+(total_groups+287)//288,:,0].flatten(0,1)
            pos_all = raw.logical_positions[last_dense:stop].long()
            seen = (pos_all+1)//4
            columns = torch.arange(total_groups,device=query.device)
            lanes = torch.arange(4,device=query.device)
            tails = seen[:,None]*4+lanes[:-1]
            # Every visible prefix has >=512 complete groups. ReLU scores
            # are non-negative, and all future scores are set to -inf.
            # The only invalid outputs are 0..3 tail positions, period 4.
            reject = torch.cat((torch.zeros((32,2048),dtype=torch.bool,device=query.device),
                                tails[:32]>pos_all[:32,None]),dim=1)
            permitted = ~reject
            periodic_mask = reject[:,None,None,:].expand(-1,1,8,-1).contiguous()
            columns = columns.int()
            offsets40 = columns[:32,None].contiguous()
            seen = seen.int()
            lanes = lanes.int()
            columns40 = columns[:16]
            tails = tails.int()

            def select_tile(offset, limit=None):
                start = last_dense + offset
                end = start + 32
                width_idx = (logical[end-1]+1)//4
                q_index = index_query[start:end]
                scaled = q_index.flatten(0,1)*(1/math.sqrt(q_index.shape[-1]))
                scores = (scaled @ grouped[:width_idx].T).view(32,q_index.shape[1],width_idx).relu_().sum(1,dtype=torch.float32)
                visible = seen[offset:offset+32]
                scores.masked_fill_(columns[None,:width_idx]>=visible[:,None],-math.inf)
                if width_idx>=20480 and width_idx%8==0:
                    return group_top(scores,offsets40,columns40,8)
                else:
                    return scores.topk(512,dim=1,sorted=False).indices.int()

        mode = prefill.tile_mode(logical[last_dense], logical[stop-1]+1, last_dense, stop) if planned else None
        if mode in ("pipe53", "shared"):
            if mode == "pipe53" and prefill.optimized():
                quarters = prefill.select_groups(index_query, grouped, seen, columns, logical, stop)
            else:
                quarters = prefill.shared_groups(stop, select_tile)
        fused_pv = mode in ("pipe53", "pv49")
        if fused_pv:
            n = logical[stop-1] + 1
            packed_v = prefill.pack_pages(page_v, n)
            tail_groups = (pos_all // 4).int()
            if mode == "pipe53":
                periodic_mask = torch.nn.functional.pad(periodic_mask, (0, 13), value=True)
                packed_k = prefill.pack_pages(page_k, n)
        # All KV and index writes are complete before narrowing intermediate draft attention.
        query_start = draft.query_start(starts, logical, planned, last_dense, stop)
        for start in range(query_start, stop, _SPARSE_ROWS_PER_TILE):
            end = min(start + _SPARSE_ROWS_PER_TILE, stop)
            query_positions = raw.logical_positions[start:end].long()
            if planned:
                offset = start-last_dense
                if mode in ("pipe53", "shared"):
                    part, row = divmod(offset, stop // 4)
                    chosen = quarters[part][row:row+32]
                else:
                    chosen = select_tile(offset)
                if mode != "pipe53":
                    complete = (chosen[...,None]*4+lanes).flatten(1)
                    tail = tails[offset:offset+32]
                    indices = torch.cat((complete,tail),dim=1)
                    tile_slots = torch.minimum(indices,query_positions[:,None])
                if fused_pv:
                    groups = prefill.group_table(chosen, tail_groups[offset:offset+32])
                invalid_tile = periodic_mask
                valid = permitted
            else:
                indices, valid = _selected_tokens(
                    index_query[start:end],
                    group_cache,
                    compressed.block_table[req],
                    query_positions,
                    ratio,
                    budget,
                    last_pos=logical[end - 1],
                )
                if page_k is not None:
                    clipped = torch.minimum(indices,query_positions[:,None])
                    tile_slots = clipped
                    invalid_tile = (~valid[:,None,None,:]).expand(-1,1,8,-1).contiguous()
            if use_dense:
                history = logical[end-1]+1
                q_flat = query[start:end].reshape(256,256)*scale
                if mode == "pipe53":
                    selected = prefill.sparse_qk(q_flat, packed_k, groups)
                else:
                    rows32 = torch.arange(32,device=query.device,dtype=torch.int32)
                    stripes = (page_k[:history,0] @ q_flat.T).view(-1,8)
                    address = tile_slots.int()*32+rows32[:,None]
                    selected = stripes.index_select(0,address.flatten()).view(32,2051,8).transpose(1,2).contiguous()
                scores32 = selected.view(32,1,8,-1).float()
                scores32.masked_fill_(invalid_tile,float('-inf'))
                probs32 = scores32.softmax(dim=-1).to(page_v.dtype).flatten(0,1)
                if fused_pv:
                    prefill.apply_pv(mode, probs32, packed_v, groups, output[start:end])
                    continue
            tile_start, tile_end = start, end
            all_ids, all_valid, all_pos = indices, valid, query_positions
            for start in range(tile_start, tile_end, CONSUME):
                end = min(start + CONSUME, tile_end)
                part = slice(start - tile_start, end - tile_start)
                indices, valid, query_positions = all_ids[part], all_valid[part], all_pos[part]
                if use_dense:
                    offsets = tile_slots[part].flatten()
                    values = page_v.index_select(0,offsets).view(4,1,2051,256)
                elif page_k is not None:
                    offsets = tile_slots[part].flatten()
                    shape = (*indices.shape,1,256)
                    keys, values = (x.index_select(0,offsets).view(shape).transpose(1,2)
                                    for x in (page_k, page_v))
                elif physical is not None:
                    keys, values = prefill_slots.gather(cache_k, cache_v, physical, indices, query_positions)
                else:
                    keys, values = gather(cache_k, cache_v, main.block_table[req], indices,
                                          query_positions, budget, ratio)
                if use_dense:
                    rows, kv_heads, width, dim = values.shape
                    probs = probs32[part]
                else:
                    rows, kv_heads, width, dim = keys.shape
                    q = query[start:end].reshape(rows * kv_heads, -1, dim)
                    logits = torch.bmm(q * scale, keys.reshape(-1, width, dim).transpose(1, 2)).float()
                    logits = logits.reshape(rows, kv_heads, -1, width)
                    logits.masked_fill_(invalid_tile[part] if page_k is not None else ~valid[:, None, None, :], float("-inf"))
                    probs = logits.softmax(dim=-1).to(values.dtype).flatten(0, 1)
                result = torch.bmm(probs, values.reshape(-1, width, dim))
                output[start:end].copy_(result.reshape_as(output[start:end]))


def _write_index(indexer, token_key, positions, pos, raw_page, group_rows, group_id):
    ratio = indexer.compress_ratio
    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    ring_width = raw.shape[1]
    raw = raw.flatten(0, 1)
    groups = groups.flatten(0, 1)
    group_start = pos - (ratio - 1)
    history_slots = raw_page * ring_width + (group_start + torch.arange(ratio - 1, device=pos.device)) % ring_width
    history = raw.index_select(0, history_slots)
    pooled = torch.cat((history, token_key), dim=0).float().mean(0, keepdim=True).to(token_key.dtype)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    position_row = positions.reshape(1, 1).expand(1, 3) if positions.ndim == 1 else positions.T
    if rope_cache is None:
        anchor = group_start[:, None].clamp_min(0)
    else:
        rope_cache = _page_major_index_cache(rope_cache).flatten(0, 1)
        anchor = rope_cache.index_select(0, history_slots[:1]).squeeze(1)
    compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
    completed = ((pos + 1) % ratio == 0).view(1, 1, 1)
    group_slot = group_rows.index_select(0, group_id)
    groups.index_copy_(0, group_slot, torch.where(completed, compressed_key, groups.index_select(0, group_slot)))
    raw_slot = raw_page * ring_width + pos % ring_width
    raw.index_copy_(0, raw_slot, token_key)
    if rope_cache is not None:
        rope_cache.index_copy_(0, raw_slot, position_row[:, None, :].to(rope_cache.dtype))

    return groups


graph_sparse_paged_qsa = partial(verify, _write_index)



def group_top(scores, offsets, columns, width=8):
    import torch
    rows,n = scores.shape
    blocks = scores.view(rows,-1,width)
    # Each retained block supplies at least one score >= any omitted score.
    # Restore block order before final selection so stable ties remain stable.
    maximum = blocks.transpose(1,2).contiguous().amax(1)
    best = maximum.topk(512,dim=1,sorted=False).indices
    ordered = (-best.float()).topk(512,dim=1,sorted=True).values.neg().int()
    flat = (ordered+offsets*(n//width)).flatten()
    keep = blocks.view(-1,width).index_select(0,flat).view(rows,-1)
    ids = keep.topk(512,dim=1,sorted=False).indices.int()
    mapping = (ordered[:,:,None]*width+columns[:width]).flatten()
    return mapping.index_select(0,(ids+offsets*(512*width)).flatten()).view_as(ids)
