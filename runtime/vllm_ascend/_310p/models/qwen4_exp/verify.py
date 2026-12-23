# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Replay long QSA in causal order with the original single-row math."""


def verify(one, indexer, hidden, positions, query, key, value, cache, output, inputs, scale, budget):
    pos, raw_page, slot, kv_rows, group_rows, group_meta, table, mask, last = inputs
    width = query.shape[0]
    if width not in (1, 2) or pos.numel() != width or slot.numel() != width:
        raise ValueError("expected one live request, one or two rows")
    if indexer.compress_ratio != 4:
        raise ValueError("expected groups of four")
    # The second write may be rejected. Replaying that position rewrites KV
    # and the closing group before scoring. The previous three raw keys must
    # survive the speculative write, including across a ring wrap.
    raw = indexer.raw_key_cache.key_cache
    if max(raw.shape[1:3]) < 4:
        raise ValueError("insufficient raw key history")
    paired_q, paired_k = indexer.project_qk(hidden, positions)
    from .pair_scores import scores, choose
    from .qsa import graph_paged_qsa
    from .contiguous_kv import slots as select, direct_scores
    import torch
    lanes = torch.arange(4,device=pos.device)
    # A close in row 1 changes only a column outside row 0's visible
    # prefix. The raw ring is consumed in order. Main K/V writes stay
    # interleaved with attention so row 0 cannot read row 1.
    for i in range(width):
        row=slice(i,i+1)
        groups=one(indexer,paired_k[row],positions[...,row],pos[row],
                   raw_page,group_rows,group_meta[i,:1])
    values=direct_scores(paired_q,groups,group_rows)
    best=choose(values,group_meta[:width,1],budget)
    for i in range(width):
        row=slice(i,i+1)
        slots,valid=select(best[i],group_meta[i,1:2],pos[row],lanes)
        graph_paged_qsa(query[row],key[row],value[row],cache,output[row],
                        (slot[row],slots[None],valid[None]),scale)
