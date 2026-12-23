# SPDX-License-Identifier: Apache-2.0
# Modified for Qwen4 TP2 on Ascend 310P (community fork).
"""Four logical positions per group; the final record supplies the three tail slots."""
import torch


def prepare(kv_rows,positions,visible,logical,offsets):
    # Rebuild for every verification, once across the ten QSA layers. Clamp
    # even masked indices to the current row, not the last speculative row.
    pos=positions.view(-1,1)
    stop=visible.reshape(-1,1)*4
    tail=stop+offsets
    columns=torch.cat((logical.expand(len(positions),-1),tail),dim=1)
    indices=torch.minimum(columns,pos)
    slots=kv_rows.index_select(0,indices.flatten()).view(len(positions),-1,4)
    mask=torch.cat((logical<stop,tail<=pos),dim=1).view(len(positions),-1,4)
    return slots,mask


def select(best,slots,mask,last):
    groups=torch.cat((best,last))
    return (slots.index_select(0,groups).flatten()[:2051],
            mask.index_select(0,groups).flatten()[:2051])
