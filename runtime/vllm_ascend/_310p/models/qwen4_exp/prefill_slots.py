# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Resolve the 1152-token page table once per live request, per QSA layer."""
import torch


def positions(table,last):
    pages=table[:last//1152+1].long()
    cols=torch.arange(1152,device=pages.device)
    return (pages[:,None]*1152+cols).flatten()


def gather(k,v,physical,indices,query_positions):
    safe=torch.minimum(indices,query_positions[:,None])
    offsets=physical.index_select(0,safe.flatten())
    shape=(*safe.shape,1,256)
    return tuple(x.view(-1,1,256).index_select(0,offsets).view(shape).transpose(1,2) for x in (k,v))
