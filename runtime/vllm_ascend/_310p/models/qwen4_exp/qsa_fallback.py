# Modified to optionally accelerate generic 310P prefill.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Torch reference for paged Qwen4 QSA on 310P."""

import math
import os

import torch

from .pair_scores import physical_scores, scores as paired_scores

_SPARSE_ROWS_PER_TILE = 8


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


def _selected_tokens(q, cache, table, query_pos, ratio, budget):
    visible = (query_pos + 1) // ratio
    group_count = int(visible[-1].item())
    if group_count <= budget // ratio:
        columns = torch.arange(int(query_pos[-1].item()) + 1, device=q.device)
        return columns.expand(q.shape[0], -1), columns[None, :] <= query_pos[:, None]
    groups = torch.arange(group_count, device=q.device)
    page_size = cache.shape[1]
    physical = table[groups // page_size].long()
    keys = cache[physical, groups % page_size, 0]
    scaled_query = q.reshape(-1, q.shape[-1]) * (1 / math.sqrt(q.shape[-1]))
    scores = (scaled_query @ keys.transpose(0, 1)).float()
    scores = scores.reshape(q.shape[0], q.shape[1], group_count).relu_().sum(dim=1)
    scores.masked_fill_(groups[None, :] >= visible[:, None], float("-inf"))
    count = budget // ratio
    _, best = scores.topk(count, dim=1, sorted=False)
    complete = best[..., None] * ratio + torch.arange(ratio, device=q.device)
    complete = complete.flatten(1)
    tail = visible[:, None] * ratio + torch.arange(ratio - 1, device=q.device)
    tokens = torch.cat((complete, tail), dim=1)
    valid_complete = (best < visible[:, None]).repeat_interleave(ratio, dim=1)
    valid_tail = tail <= query_pos[:, None]
    return tokens, torch.cat((valid_complete, valid_tail), dim=1)


def sparse_paged_qsa(
    indexer, hidden, positions, query, key, value, cache, output, main, raw, compressed, scale, budget,
    *, prefill=None,
):
    """Update the raw and compressed caches, then score each causal sparse row."""
    tokens = raw.num_actual_tokens
    logical = raw.logical_positions[:tokens].cpu().tolist()
    starts = raw.query_start_loc.cpu().tolist()
    index_query, group_cache = _update_indexer(
        indexer, hidden[:tokens], positions[..., :tokens], raw, compressed, starts, logical
    )
    cache_k, cache_v = cache
    slots = _live_slots(main.slot_mapping[:tokens].long())
    _write_slots(cache_k, slots, key[:tokens])
    _write_slots(cache_v, slots, value[:tokens])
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
        if prefill is not None and stop - last_dense >= _SPARSE_ROWS_PER_TILE and prefill(
            query, output, cache, main.block_table[req], index_query, group_cache, compressed.block_table[req],
            raw.logical_positions, logical, last_dense, stop, ratio, budget, scale,
        ):
            continue
        for start in range(last_dense, stop, _SPARSE_ROWS_PER_TILE):
            end = min(start + _SPARSE_ROWS_PER_TILE, stop)
            query_positions = raw.logical_positions[start:end].long()
            indices, valid = _selected_tokens(
                index_query[start:end],
                group_cache,
                compressed.block_table[req],
                query_positions,
                ratio,
                budget,
            )
            safe = torch.minimum(indices, query_positions[:, None])
            pages = main.block_table[req, safe // page_size].long()
            offsets = safe % page_size
            q_rows, width = safe.shape
            cache_shape = (q_rows, width, cache_k.shape[2], cache_k.shape[3])
            keys = cache_k[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
            values = cache_v[pages.flatten(), offsets.flatten()].reshape(cache_shape).transpose(1, 2)
            rows, kv_heads, width, dim = keys.shape
            q = query[start:end].reshape(rows * kv_heads, -1, dim)
            logits = torch.bmm(q * scale, keys.reshape(-1, width, dim).transpose(1, 2)).float()
            logits = logits.reshape(rows, kv_heads, -1, width)
            logits.masked_fill_(~valid[:, None, None, :], float("-inf"))
            probs = logits.softmax(dim=-1).to(values.dtype).flatten(0, 1)
            result = torch.bmm(probs, values.reshape(-1, width, dim))
            output[start:end].copy_(result.reshape_as(output[start:end]))


def refresh_rows(dest, columns, table, page_size, last):
    """Translate consecutive logical positions without reading future pages."""
    if columns.numel() <= 2048:
        live = torch.minimum(columns, last)
        pages = table.index_select(0, live // page_size).long()
        dest.copy_(pages * page_size + live % page_size)
        return
    last_page = last // page_size
    page_columns = columns[::page_size] // page_size
    page_bases = table.index_select(0, torch.minimum(page_columns, last_page)).long() * page_size
    offsets = torch.arange(page_size, device=columns.device, dtype=columns.dtype)
    slots = (page_bases[:, None] + offsets).flatten()[:columns.numel()]
    last_slot = table.index_select(0, last_page).long() * page_size + last % page_size
    torch.where(columns <= last, slots, last_slot, out=dest)


def graph_sparse_paged_qsa(indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget,
                           native_scratch=None):
    """Replay uniform decode queries with a separate page table per request."""
    pos, raw_page, main_slot, kv_rows, group_rows = inputs[:5]
    prepared = inputs[5:]
    width = query.shape[0]
    if raw_page.ndim == 1:
        raw_page, kv_rows, group_rows = (t.unsqueeze(0) for t in (raw_page, kv_rows, group_rows))
    requests = raw_page.shape[0]
    if not all(t.is_contiguous() for t in cache):
        raise ValueError("Graph replay requires separate contiguous K and V pages")
    if (requests < 1 or width % requests or not 1 <= width // requests <= 4
            or pos.numel() != width or main_slot.numel() != width
            or kv_rows.shape[0] != requests or group_rows.shape[0] != requests):
        raise ValueError("Expected unpadded uniform decode or verify pairs")
    query_width = width // requests
    if indexer.compress_ratio != 4 or _page_major_index_cache(indexer.raw_key_cache.key_cache).shape[1] < 4:
        raise ValueError("QSA replay requires groups of four and at least four raw slots")
    index_query, token_key = indexer.project_qk(hidden, positions)
    if (native_scratch is not None and prepared and requests > 1
            and os.getenv("QWEN4_NATIVE_SPARSE_BATCH_INDEX") == "1"):
        _graph_native_batch(indexer, index_query, token_key, positions, query, key, value,
                            cache, output, pos, main_slot, kv_rows, group_rows,
                            prepared, scale, budget, query_width, native_scratch)
        return
    selected_slots = []
    selected_lengths = []
    if query_width > 1 and os.getenv("QWEN4_PAIRED_QSA") == "1":
        for req in range(requests):
            first = req * query_width
            end = first + query_width
            # The later close lies outside the earlier row's visible prefix.
            # Update the raw and grouped keys causally, then share one gather.
            for i in range(first, end):
                row = slice(i, i + 1)
                row_indices = tuple(t[row] for t in prepared) if prepared else None
                groups = _graph_update_index(indexer, token_key[row], positions[..., row],
                                             pos[row], raw_page[req], group_rows[req], row_indices)
            rows = group_rows[req]
            score = (physical_scores if requests == 1 and rows.numel() * 2 >= groups.shape[0]
                     and os.getenv("QWEN4_QSA_PHYSICAL_INDEX") == "1" else paired_scores)
            scores = score(index_query[first:end], groups, rows)
            for i in range(first, end):
                row = slice(i, i + 1)
                visible = prepared[3][row] if prepared else None
                best = _graph_best(scores[i - first], pos[row], budget, indexer.compress_ratio, visible)
                if native_scratch is None:
                    _graph_attend(query[row], key[row], value[row], cache, output[row], pos[row],
                                  main_slot[row], kv_rows[req], best, scale, indexer.compress_ratio, visible)
                else:
                    slots, length = _native_sparse_slots(pos[row], kv_rows[req], best,
                                                        indexer.compress_ratio, visible, native_scratch[3])
                    selected_slots.append(slots)
                    selected_lengths.append(length)
        if native_scratch is not None:
            from .qsa import native_sparse_attention

            native_sparse_attention(query, key, value, cache, output, main_slot,
                                    torch.stack(selected_slots), torch.cat(selected_lengths), scale, native_scratch)
        return
    # Write and score in causal order. After rejection the next call rewrites the
    # same position (including a possible group close) before it can be selected.
    for i in range(width):
        row = slice(i, i + 1)
        req = i // query_width
        row_indices = tuple(t[row] for t in prepared) if prepared else None
        result = _graph_row(indexer, index_query[row], token_key[row], positions[..., row],
                            query[row], key[row], value[row], cache, output[row], pos[row],
                            raw_page[req], main_slot[row], kv_rows[req], group_rows[req], scale, budget,
                            row_indices, native_scratch)
        if native_scratch is not None:
            slots, length = result
            selected_slots.append(slots)
            selected_lengths.append(length)
    if native_scratch is not None:
        from .qsa import native_sparse_attention

        native_sparse_attention(query, key, value, cache, output, main_slot,
                                torch.stack(selected_slots), torch.cat(selected_lengths), scale, native_scratch)


def _graph_native_batch(indexer, index_query, token_key, positions, query, key, value,
                        cache, output, pos, main_slot, kv_rows, group_rows,
                        prepared, scale, budget, query_width, native_scratch):
    """Update each independent request together while preserving token order."""
    from .qsa import native_sparse_attention

    history_slots, group_slots, raw_slots, visible, completed = prepared
    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache).flatten(0, 1)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache).flatten(0, 1)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache).flatten(0, 1)
    position_rows = positions[:, None].expand(-1, 3) if positions.ndim == 1 else positions.T
    requests = group_rows.shape[0]
    ratio = indexer.compress_ratio
    for offset in range(query_width):
        rows = slice(offset, None, query_width)
        history = raw.index_select(0, history_slots[rows].reshape(-1))
        history = history.view(requests, ratio - 1, *raw.shape[1:])
        current = token_key[rows]
        pooled = torch.cat((history, current[:, None]), dim=1).float().mean(1).to(current.dtype)
        if rope_cache is None:
            anchor = (pos[rows] - ratio + 1).clamp_min(0)[:, None]
        else:
            anchor = rope_cache.index_select(0, history_slots[rows, 0].contiguous()).squeeze(1)
        compressed = indexer.normalize_compressed_keys(pooled, anchor)
        destination = group_slots[rows].reshape(-1)
        existing = groups.index_select(0, destination)
        groups.index_copy_(0, destination, torch.where(completed[rows].reshape(-1, 1, 1), compressed, existing))
        destination = raw_slots[rows].reshape(-1)
        raw.index_copy_(0, destination, current)
        if rope_cache is not None:
            rope_cache.index_copy_(0, destination, position_rows[rows, None, :].to(rope_cache.dtype))

    dim = index_query.shape[-1]
    group_keys = groups.index_select(0, group_rows.flatten()).view(requests, -1, dim)
    scaled = index_query.reshape(requests, -1, dim) * (1 / math.sqrt(dim))
    scores = torch.bmm(scaled, group_keys.transpose(1, 2)).float()
    scores = scores.view(query.shape[0], index_query.shape[1], -1).relu_().sum(1)
    columns = torch.arange(scores.shape[-1], device=pos.device)
    visible = visible.reshape(-1, 1)
    scores.masked_fill_(columns[None, :] >= visible, -float("inf"))
    topk = budget // ratio
    best = scores.topk(topk, dim=-1, sorted=False).indices
    best = torch.where(visible <= topk, columns[:topk], best)
    offsets = torch.arange(ratio, device=pos.device)
    complete = (best[..., None] * ratio + offsets).flatten(1)
    complete_counts = visible.clamp_max(topk) * ratio
    native_columns = native_scratch[3]
    completed_tokens = complete.index_select(1, native_columns.clamp_max(budget - 1))
    tail = visible * ratio + (native_columns[None, :] - complete_counts).clamp_min(0)
    selected = torch.where(native_columns[None, :] < complete_counts, completed_tokens, tail)
    selected = torch.minimum(selected, pos[:, None]).view(requests, query_width, -1)
    slots = torch.gather(kv_rows[:, None, :].expand(-1, query_width, -1), 2, selected).flatten(0, 1)
    lengths = (complete_counts + (pos[:, None] + 1) % ratio).flatten()
    native_sparse_attention(query, key, value, cache, output, main_slot,
                            slots, lengths, scale, native_scratch)


def _graph_update_index(indexer, token_key, positions, pos, raw_page, group_rows, prepared=None):
    ratio = indexer.compress_ratio
    raw = _page_major_index_cache(indexer.raw_key_cache.key_cache)
    groups = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    ring_width = raw.shape[1]
    raw = raw.flatten(0, 1)
    groups = groups.flatten(0, 1)
    group_start = pos - (ratio - 1)
    prefix = getattr(getattr(indexer.raw_key_cache, 'cache_config', None), 'enable_prefix_caching', False)
    if prefix and prepared is None:
        raise ValueError('Prefix graph decode requires prepared private-slot metadata')
    if prepared is None:
        history_slots = raw_page * ring_width + (group_start + torch.arange(ratio - 1, device=pos.device)) % ring_width
        group_slot = group_rows.index_select(0, pos // ratio)
        raw_slot = raw_page * ring_width + pos % ring_width
        completed = ((pos + 1) % ratio == 0)
    else:
        history_slots, group_slot, raw_slot, _, completed = prepared
        history_slots = history_slots.flatten()
    history = raw.index_select(0, history_slots)
    pooled = torch.cat((history, token_key), dim=0).float().mean(0, keepdim=True).to(token_key.dtype)
    rope_cache = indexer.raw_key_cache.rope_position_cache
    position_row = positions.reshape(1, 1).expand(1, 3) if positions.ndim == 1 else positions.T
    if rope_cache is None:
        anchor = group_start[:, None].clamp_min(0)
    else:
        rope_cache = _page_major_index_cache(rope_cache).flatten(0, 1)
        anchor = rope_cache.index_select(0, history_slots[:1]).squeeze(1)
        if prefix:
            # Fresh rings may hold stale RoPE anchors until the group actually closes.
            anchor = torch.where(completed.view(1, 1), anchor, position_row.to(anchor.dtype))
    compressed_key = indexer.normalize_compressed_keys(pooled, anchor)
    groups.index_copy_(0, group_slot, torch.where(completed.view(1, 1, 1), compressed_key,
                                                 groups.index_select(0, group_slot)))
    raw.index_copy_(0, raw_slot, token_key)
    if rope_cache is not None:
        rope_cache.index_copy_(0, raw_slot, position_row[:, None, :].to(rope_cache.dtype))
    return groups


def _graph_row(indexer, index_query, token_key, positions, query, key, value, cache, output,
               pos, raw_page, main_slot, kv_rows, group_rows, scale, budget, prepared=None, native_scratch=None):
    groups = _graph_update_index(indexer, token_key, positions, pos, raw_page, group_rows, prepared)
    group_keys = groups.index_select(0, group_rows).squeeze(1)
    scaled_index = index_query.flatten(0, 1) * (1 / math.sqrt(index_query.shape[-1]))
    scores = (scaled_index @ group_keys.T).float().relu().sum(dim=0)
    visible = prepared[3] if prepared is not None else None
    best = _graph_best(scores, pos, budget, indexer.compress_ratio, visible)
    if native_scratch is not None:
        return _native_sparse_slots(pos, kv_rows, best, indexer.compress_ratio, visible, native_scratch[3])
    _graph_attend(query, key, value, cache, output, pos, main_slot, kv_rows,
                  best, scale, indexer.compress_ratio, visible)


def _graph_best(scores, pos, budget, ratio, visible=None):
    cols = torch.arange(scores.numel(), device=pos.device)
    if visible is None:
        visible = (pos + 1) // ratio
    scores.masked_fill_(cols >= visible, float("-inf"))
    topk = budget // ratio
    best = scores.topk(topk, sorted=False).indices
    return torch.where(visible <= topk, cols[:topk], best)


def _graph_attend(query, key, value, cache, output, pos, main_slot, kv_rows, best, scale, ratio, visible=None):
    if visible is None:
        visible = (pos + 1) // ratio
    offsets = torch.arange(ratio, device=pos.device)
    complete = (best[:, None] * ratio + offsets).flatten()
    tail = visible * ratio + offsets[: ratio - 1]
    selected = torch.cat((complete, tail))
    valid = torch.cat(((best[:, None] < visible).expand(-1, ratio).flatten(), tail <= pos))
    slots = kv_rows.index_select(0, torch.minimum(selected, pos))
    from .qsa import graph_paged_qsa

    graph_paged_qsa(query, key, value, cache, output, (main_slot, slots[None], valid[None]), scale)


def _native_sparse_slots(pos, kv_rows, best, ratio, visible, columns):
    """Compact the selected complete groups and the last incomplete group."""
    if visible is None:
        visible = (pos + 1) // ratio
    offsets = torch.arange(ratio, device=pos.device)
    complete = (best[:, None] * ratio + offsets).flatten()
    complete_count = visible.clamp_max(best.numel()) * ratio
    completed_tokens = complete.index_select(0, columns.clamp_max(complete.numel() - 1))
    tail = visible * ratio + (columns - complete_count).clamp_min(0)
    selected = torch.where(columns < complete_count, completed_tokens, tail)
    slots = kv_rows.index_select(0, torch.minimum(selected, pos))
    length = complete_count + (pos + 1) % ratio
    return slots, length
