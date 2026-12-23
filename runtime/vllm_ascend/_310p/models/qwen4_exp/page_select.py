# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Qwen4 eager selector, gather compressed keys a page at a time."""
import math
import torch


def select(q, cache, table, query_pos, ratio, budget, *, last_pos, single=False):
    n = (last_pos + 1) // ratio
    if n <= budget // ratio:
        columns = torch.arange(last_pos + 1, device=q.device)
        return columns.expand(q.shape[0], -1), columns[None, :] <= query_pos[:, None]
    size = cache.shape[1]
    pages = table[:(n+size-1)//size].long()
    keys = cache.index_select(0, pages)[:, :, 0].flatten(0, 1)[:n]
    scaled = q.flatten(0, 1) * (1 / math.sqrt(q.shape[-1]))
    scores = (scaled @ keys.T).float().view(q.shape[0], q.shape[1], n).relu_().sum(1)
    # A one-row request scores exactly the n complete, visible groups.
    if single and q.shape[0]==1:
        best = scores.topk(budget // ratio, dim=1, sorted=False).indices
        offsets = torch.arange(ratio, device=q.device)
        complete = (best[..., None] * ratio + offsets).flatten(1)
        tail = (n * ratio + offsets[:-1])[None, :]
        tokens = torch.cat((complete, tail), dim=1)
        return tokens, tokens <= last_pos
    visible = (query_pos + 1) // ratio
    scores.masked_fill_(torch.arange(n, device=q.device)[None, :] >= visible[:, None], -math.inf)
    best = scores.topk(budget // ratio, dim=1, sorted=False).indices
    offsets = torch.arange(ratio, device=q.device)
    complete = (best[..., None] * ratio + offsets).flatten(1)
    tail = visible[:, None] * ratio + offsets[:-1]
    tokens = torch.cat((complete, tail), dim=1)
    valid = complete < visible[:, None] * ratio
    return tokens, torch.cat((valid, tail <= query_pos[:, None]), dim=1)
