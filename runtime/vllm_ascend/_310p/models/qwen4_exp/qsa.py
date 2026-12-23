# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Eager paged GQA for the QSA range where every visible token is selected."""

import os

import torch


DENSE_BATCH_CHUNK = int(os.getenv("QWEN4_DENSE_BATCH_CHUNK", "1"))
NATIVE_REFERENCE_PREFILL = os.getenv("QWEN4_NATIVE_REFERENCE_PREFILL", "0") == "1"
NATIVE_BATCHED_PREFILL = os.getenv("QWEN4_NATIVE_BATCHED_PREFILL", "0") == "1"
DECODE_HEAD_GATHER = os.getenv("QWEN4_DECODE_HEAD_GATHER") == "1"
if DENSE_BATCH_CHUNK not in (1, 2, 4, 8, 16, 32):
    raise ValueError("QWEN4_DENSE_BATCH_CHUNK must be 1, 2, 4, 8, 16 or 32")


def dense_paged_qsa(
    query,
    key,
    value,
    cache,
    output,
    metadata,
    index_metadata,
    scale,
    token_budget,
    *,
    share_request_kv=False,
):
    num_tokens = metadata.num_actual_tokens
    requests = index_metadata.token_to_req[:num_tokens].cpu().tolist()
    positions = index_metadata.logical_positions[:num_tokens].cpu().tolist()
    if any(pos >= token_budget for pos in positions):
        raise ValueError("310P dense QSA requires the sequence to fit the indexer budget")
    key_cache, value_cache = cache
    page_size = key_cache.shape[1]
    slots = metadata.slot_mapping[:num_tokens].long()
    rows = (slots >= 0).nonzero().flatten()
    live_slots = slots.index_select(0, rows)
    pages, offsets = live_slots // page_size, live_slots % page_size
    key_cache[pages, offsets] = key.index_select(0, rows)
    value_cache[pages, offsets] = value.index_select(0, rows)

    output.zero_()
    if share_request_kv:
        first = 0
        while first < num_tokens:
            request = requests[first]
            last = first + 1
            while last < num_tokens and requests[last] == request:
                last += 1
            if request >= 0:
                _dense_request(
                    query,
                    output,
                    key_cache,
                    value_cache,
                    metadata.block_table[request],
                    page_size,
                    positions,
                    first,
                    last,
                    scale,
                )
            first = last

        return

    repeats = query.shape[1] // key_cache.shape[2]
    for row, (request, position) in enumerate(zip(requests, positions, strict=True)):
        if request < 0 or position < 0:
            continue
        indices = torch.arange(position + 1, device=query.device)
        pages = metadata.block_table[request, indices // page_size].long()
        offsets = indices % page_size
        keys = key_cache[pages, offsets].repeat_interleave(repeats, dim=1).transpose(0, 1)
        values = value_cache[pages, offsets].repeat_interleave(repeats, dim=1).transpose(0, 1)
        q = query[row].unsqueeze(1)
        scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
        probabilities = scores.softmax(dim=-1).to(values.dtype)
        output[row].copy_(torch.bmm(probabilities, values).squeeze(1))


def _dense_request(query, output, key_cache, value_cache, table, page_size, positions, first, last, scale):
    """Share one paged K/V gather across a block of queries from the same request."""
    for start in range(first, last, 64):
        end = min(start + 64, last)
        row_positions = positions[start:end]
        width = max(row_positions) + 1
        if not width:
            continue
        columns = torch.arange(width, device=query.device)
        pages = table[columns // page_size].long()
        offsets = columns % page_size
        keys = key_cache[pages, offsets].transpose(0, 1)
        values = value_cache[pages, offsets].transpose(0, 1)
        row_pos = torch.tensor(row_positions, dtype=torch.int32, device=query.device)
        allowed = columns[None, :] <= row_pos[:, None]
        _shared_key_attention(query[start:end], keys, values, allowed, output[start:end], scale)
        if min(row_positions) < 0:
            output[start:end].masked_fill_(row_pos[:, None, None] < 0, 0)


def _shared_key_attention(query, keys, values, allowed, output, scale):
    rows, _, dim = query.shape
    kv_heads = keys.shape[0]
    queries = query.reshape(rows, kv_heads, -1, dim).transpose(0, 1).flatten(1, 2)
    scores = torch.bmm(queries * scale, keys.transpose(1, 2)).float()
    scores = scores.reshape(kv_heads, rows, -1, keys.shape[1])
    scores.masked_fill_(~allowed[None, :, None, :], torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1).to(values.dtype).flatten(1, 2)
    attended = torch.bmm(weights, values).reshape(kv_heads, rows, -1, dim)
    output.copy_(attended.transpose(0, 1).reshape_as(output))


def graph_paged_qsa(query, key, value, cache, output, inputs, scale):
    """Fixed decode batch with GQA and a causal mask per request."""
    slots, indices, visible = inputs
    key_cache, value_cache = (tensor.flatten(0, 1) for tensor in cache)
    key_cache.index_copy_(0, slots, key)
    value_cache.index_copy_(0, slots, value)
    if DENSE_BATCH_CHUNK > 1:
        heads, dim = key_cache.shape[1:]
        for start in range(0, query.shape[0], DENSE_BATCH_CHUNK):
            end = min(start + DENSE_BATCH_CHUNK, query.shape[0])
            rows, width = indices[start:end].shape
            flat = indices[start:end].reshape(-1)
            shape = (rows, width, heads, dim)
            keys, values = (
                tensor.index_select(0, flat).view(shape).transpose(1, 2).reshape(-1, width, dim)
                for tensor in (key_cache, value_cache)
            )
            q = query[start:end].reshape(rows * heads, -1, dim)
            scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
            scores = scores.reshape(rows, heads, -1, width)
            scores.masked_fill_(~visible[start:end, None, None, :], float("-inf"))
            probabilities = scores.softmax(dim=-1).to(values.dtype).flatten(0, 1)
            result = torch.bmm(probabilities, values)
            output[start:end].copy_(result.reshape_as(output[start:end]))
        return
    # The batch dimension is fixed by the captured descriptor. Keep each
    # gather small so scratch memory scales with one context window at a time.
    for row in range(query.shape[0]):
        keys = key_cache.index_select(0, indices[row]).transpose(0, 1)
        values = value_cache.index_select(0, indices[row]).transpose(0, 1)
        q = query[row].reshape(keys.shape[0], -1, keys.shape[-1])
        scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
        scores = scores.masked_fill(~visible[row], float("-inf"))
        result = torch.bmm(scores.softmax(dim=-1).to(values.dtype), values)
        output[row].copy_(result.reshape_as(output[row]))


def native_block_table(manager_table, width):
    """Map each logical 1152-token page to eighteen 64-token native blocks."""
    from .execution import NATIVE_BLOCK_SIZE, NATIVE_MANAGER_PAGE

    factor = NATIVE_MANAGER_PAGE // NATIVE_BLOCK_SIZE
    offsets = torch.arange(factor, dtype=torch.int32, device=manager_table.device)
    expanded = manager_table.to(torch.int32).clamp_min(0)[:, :, None] * factor + offsets
    return expanded.flatten(1)[:, :width].contiguous()


def _native_attend(query, cache, output, table, lengths, scale, kv_heads):
    import torch_npu

    key_cache, value_cache = cache
    torch_npu._npu_paged_attention(
        query=query.contiguous(), key_cache=key_cache, value_cache=value_cache,
        num_kv_heads=kv_heads, num_heads=query.shape[1],
        scale_value=scale, block_table=table, context_lens=lengths, out=output,
    )


def native_graph_paged_qsa(query, key, value, cache, output, inputs, scale):
    import torch_npu

    slots, table, lengths = inputs
    key_cache, value_cache = cache
    torch_npu._npu_reshape_and_cache(
        key=key.contiguous(), value=value.contiguous(), key_cache=key_cache,
        value_cache=value_cache, slot_indices=slots,
    )
    _native_attend(query, cache, output, table, lengths, scale, key.shape[1])


def native_dense_paged_qsa(query, key, value, cache, output, metadata, index_metadata, scale):
    """Store prefills in the same native cache and read with per-token causal lengths."""
    import torch_npu

    from .execution import NATIVE_BLOCK_SIZE

    count = metadata.num_actual_tokens
    slots = metadata.slot_mapping[:count]
    positions = index_metadata.logical_positions[:count]
    requests = index_metadata.token_to_req[:count]
    rows = ((slots >= 0) & (positions >= 0) & (requests >= 0)).nonzero().flatten()
    output.zero_()
    if not rows.numel():
        return
    key_cache, value_cache = cache
    torch_npu._npu_reshape_and_cache(
        key=key.index_select(0, rows).contiguous(),
        value=value.index_select(0, rows).contiguous(),
        key_cache=key_cache, value_cache=value_cache,
        slot_indices=slots.index_select(0, rows).to(torch.int32),
    )
    valid_positions = positions.index_select(0, rows).to(torch.int32)
    valid_requests = requests.index_select(0, rows).long()
    if NATIVE_REFERENCE_PREFILL:
        # A fresh prompt already contains its complete K/V history. Use the
        # same FP16 BMM as the validated eager implementation for those rows.
        request_ids = valid_requests.cpu().tolist()
        logical_positions = valid_positions.cpu().tolist()
        native_rows = []
        first = 0
        repeats = query.shape[1] // key.shape[1]
        while first < len(request_ids):
            last = first + 1
            while last < len(request_ids) and request_ids[last] == request_ids[first]:
                last += 1
            if logical_positions[first:last] == list(range(last - first)):
                prompt_keys = key.index_select(0, rows[first:last])
                prompt_values = value.index_select(0, rows[first:last])
                prompt_queries = query.index_select(0, rows[first:last])
                attended = torch.empty_like(prompt_queries)
                if NATIVE_BATCHED_PREFILL:
                    for start in range(0, last - first, 64):
                        end = min(start + 64, last - first)
                        columns = torch.arange(end, device=query.device)
                        row_positions = torch.arange(start, end, device=query.device)
                        allowed = columns[None, :] <= row_positions[:, None]
                        _shared_key_attention(
                            prompt_queries[start:end], prompt_keys[:end].transpose(0, 1),
                            prompt_values[:end].transpose(0, 1), allowed,
                            attended[start:end], scale,
                        )
                else:
                    for index in range(last - first):
                        keys = prompt_keys[:index + 1].repeat_interleave(repeats, dim=1).transpose(0, 1)
                        values = prompt_values[:index + 1].repeat_interleave(repeats, dim=1).transpose(0, 1)
                        q = prompt_queries[index].unsqueeze(1)
                        scores = torch.bmm(q * scale, keys.transpose(1, 2)).float()
                        probabilities = scores.softmax(dim=-1).to(values.dtype)
                        attended[index].copy_(torch.bmm(probabilities, values).squeeze(1))
                output.index_copy_(0, rows[first:last], attended)
            else:
                native_rows.extend(range(first, last))
            first = last
        if not native_rows:
            return
        remaining = torch.tensor(native_rows, dtype=torch.long, device=query.device)
        rows = rows.index_select(0, remaining)
        valid_positions = valid_positions.index_select(0, remaining)
        valid_requests = valid_requests.index_select(0, remaining)
    width = (int(valid_positions.max().item()) + NATIVE_BLOCK_SIZE) // NATIVE_BLOCK_SIZE
    for start in range(0, rows.numel(), 64):
        end = min(start + 64, rows.numel())
        active = rows[start:end]
        q = query.index_select(0, active)
        table = native_block_table(metadata.block_table.index_select(0, valid_requests[start:end]), width)
        result = torch.empty_like(q)
        _native_attend(q, cache, result, table, valid_positions[start:end] + 1, scale, key.shape[1])
        output.index_copy_(0, active, result)


def allocate_native_sparse_scratch(device, kv_heads, dim, budget, ratio, *, chunk=None):
    """Allocate reusable native pages for one bounded batch of sparse queries."""
    import torch_npu

    from .execution import NATIVE_BLOCK_SIZE

    if chunk is None:
        chunk = int(os.getenv("QWEN4_NATIVE_SPARSE_CHUNK", "8"))
    if chunk not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Unsupported native sparse attention chunk")
    pages = (budget + ratio - 1 + NATIVE_BLOCK_SIZE - 1) // NATIVE_BLOCK_SIZE
    padded_width = pages * NATIVE_BLOCK_SIZE
    shape = (chunk * pages, kv_heads * dim // 16, NATIVE_BLOCK_SIZE, 16)
    cache = tuple(torch_npu.empty_with_format(
        size=shape, dtype=torch.float16, device=device, acl_format=29,
    ) for _ in range(2))
    slots = torch.arange(chunk * padded_width, dtype=torch.int32, device=device)
    table = torch.arange(chunk * pages, dtype=torch.int32, device=device).view(chunk, pages)
    columns = torch.arange(padded_width, dtype=torch.long, device=device)
    return cache, slots, table, columns


def native_sparse_attention(query, key, value, cache, output, main_slot, selected, lengths, scale, scratch):
    """Pack already-selected tokens, preserving the sparse retrieval decision."""
    native_cache, native_slots, native_table, columns = scratch
    key_cache, value_cache = (tensor.flatten(0, 1) for tensor in cache)
    key_cache.index_copy_(0, main_slot, key)
    value_cache.index_copy_(0, main_slot, value)
    if DECODE_HEAD_GATHER:
        from .qsa_generic import sparse_bmm

        head_ids = torch.arange(key.shape[1], device=query.device)
        valid = columns[None, :] < lengths.reshape(-1, 1)
        for start in range(0, query.shape[0], 8):
            rows = slice(start, start + 8)
            output[rows].copy_(sparse_bmm(query[rows], key_cache, value_cache, selected[rows],
                                         valid[rows], scale, head_ids))
        return
    import torch_npu

    chunk = native_table.shape[0]
    width = columns.numel()
    for start in range(0, query.shape[0], chunk):
        end = min(start + chunk, query.shape[0])
        rows = end - start
        flat = selected[start:end].flatten()
        torch_npu._npu_reshape_and_cache(
            key=key_cache.index_select(0, flat).contiguous(),
            value=value_cache.index_select(0, flat).contiguous(),
            key_cache=native_cache[0], value_cache=native_cache[1],
            slot_indices=native_slots[:rows * width],
        )
        _native_attend(query[start:end], native_cache, output[start:end],
                       native_table[:rows], lengths[start:end].to(torch.int32),
                       scale, key.shape[1])
