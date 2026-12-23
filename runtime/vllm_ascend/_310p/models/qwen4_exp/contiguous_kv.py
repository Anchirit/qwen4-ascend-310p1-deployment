# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
def slots(best,visible,pos,lanes):
    import torch
    col=(best[:,None]*4+lanes).flatten()
    tail=visible*4+lanes[:3]
    mask=torch.cat((col<visible*4,tail<=pos))
    return torch.minimum(torch.cat((col,tail)),pos)+1152,mask


def direct_scores(q,cache,rows):
    import math
    keys=cache.narrow(0,288,rows.numel()).squeeze(1)
    scaled=q.flatten(0,1)*(1/math.sqrt(q.shape[-1]))
    return (scaled @ keys.T).float().view(q.shape[0],4,-1).relu().sum(1)
