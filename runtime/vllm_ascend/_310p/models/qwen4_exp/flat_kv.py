# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""View an interleaved pair of pages without copying the entire KV history."""
import torch


def flat(cache):
    blocks, width, heads, dim = cache.shape
    if (cache.stride()[1:] != (heads*dim, dim, 1) or
            cache.stride(0) not in (width*heads*dim, 2*width*heads*dim)):
        raise ValueError('unsupported KV strides')
    pitch = cache.stride(0)//cache.stride(1)
    view = cache.as_strided(((blocks-1)*pitch+width, heads, dim), cache.stride()[1:])
    return view, pitch


def write(cache, mapping, rows):
    live, slots = mapping
    width = cache.shape[1]
    view, pitch = flat(cache)
    dest = (slots//width)*pitch + slots%width
    view.index_copy_(0, dest, rows.index_select(0, live))


def gather(k, v, table, indices, positions, budget, ratio):
    safe = torch.minimum(indices, positions[:, None])
    width = k.shape[1]
    keys, pitch = flat(k)
    values, vpitch = flat(v)
    if pitch != vpitch:
        raise ValueError('KV pitch mismatch')
    physical = table[safe//width].long()
    offsets = (physical*pitch + safe%width).flatten()
    shape = (*safe.shape, *k.shape[2:])
    return tuple(x.index_select(0, offsets).view(shape).transpose(1, 2) for x in (keys, values))


def gather32(k, v, table, indices, positions, budget, ratio):
    # Physical slot count is bounded by the cache allocation. Only the
    # non-negative, in-range logical token indices are narrowed.
    if k.shape[0]*k.shape[1]>=2**31 or k.shape[1]!=1152 or not all(x.is_contiguous() for x in (k,v)):
        return gather(k,v,table,indices,positions,budget,ratio)
    safe=torch.minimum(indices,positions[:,None]).int()
    pages=safe//1152
    physical=table.index_select(0,pages.flatten().long()).int()
    offsets=((physical-pages.flatten())*1152+safe.flatten()).long()
    shape=(*safe.shape,*k.shape[2:])
    return tuple(x.view(-1,*x.shape[2:]).index_select(0,offsets).view(shape).transpose(1,2) for x in (k,v))
