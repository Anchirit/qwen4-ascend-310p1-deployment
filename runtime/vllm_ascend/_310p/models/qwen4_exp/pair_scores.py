# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Both K=1 rows share a gather. Hide second-row closes from the first query."""
import math
import torch


def scores(query, cache, rows):
    keys = cache.index_select(0, rows).squeeze(1)
    scaled = query.flatten(0, 1) * (1 / math.sqrt(query.shape[-1]))
    return (scaled @ keys.T).float().view(query.shape[0], query.shape[1], -1).relu().sum(1)


def physical_scores(query, cache, rows):
    """Read the flat cache directly, then gather scores in logical order."""
    scaled = query.flatten(0, 1) * (1 / math.sqrt(query.shape[-1]))
    dots = (scaled @ cache.squeeze(1).T).float()
    values = dots.view(query.shape[0], query.shape[1], -1).relu_().sum(1)
    return values.index_select(1, rows)


def choose(values,visible,budget=2048):
    cols=torch.arange(values.shape[-1],device=values.device)
    masked=values.masked_fill(cols>=visible[:,None],float('-inf'))
    # Keep the original per-row TopK order, including exact ties.
    k=budget//4
    return [torch.where(visible[i:i+1]<=k,cols[:k],masked[i].topk(k,sorted=False).indices)
            for i in range(values.shape[0])]
