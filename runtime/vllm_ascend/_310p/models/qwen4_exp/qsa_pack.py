# SPDX-License-Identifier: Apache-2.0
"""Experimental FP16 sparse prefill against freshly packed ATB pages."""

import ctypes as C
from functools import lru_cache
import os
from pathlib import Path

import torch

from .qsa import _native_attend, allocate_native_sparse_scratch


def load_pack_kernel(path):
    from hc_abi import launch_host

    acl = C.CDLL("libascendcl.so")
    binary, function = C.c_void_p(), C.c_void_p()
    if acl.aclrtBinaryLoadFromFile(bytes(path), None, C.byref(binary)):
        raise RuntimeError(f"Could not load {path.name}")
    if acl.aclrtBinaryGetFunction(binary, b"qsa_pack_kv64", C.byref(function)):
        raise RuntimeError("Could not resolve qsa_pack_kv64")

    def pack(*tensors):
        stream = C.c_void_p(torch.npu.current_stream().npu_stream)
        if launch_host(acl, function, stream, [t.data_ptr() for t in tensors]):
            raise RuntimeError("Could not launch qsa_pack_kv64")

    return pack


@lru_cache(maxsize=None)
def _workspace(device, stream):
    path = Path(os.environ["QWEN4_PREFILL_KV_PACK"])
    launch = load_pack_kernel(path)
    cache, _, table, columns = allocate_native_sparse_scratch(device, 2, 256, 2048, 4, chunk=4)
    controls = tuple(torch.tensor([rows * table.shape[1], 0, 0, 0, 0, 0, 0, 0],
                                  dtype=torch.int32, device=device)
                     for rows in range(1, table.shape[0] + 1))
    print(f"QWEN4_PREFILL_KV_PACK_ACTIVE on {device}", flush=True)
    return launch, cache, table, columns.numel(), controls


def sparse_packed_attention(query, keys, values, slots, positions, output, scale):
    stream = torch.npu.current_stream().npu_stream
    launch, cache, table, pitch, controls = _workspace(query.device, stream)
    rows, width = slots.shape
    indices = torch.cat((slots, slots[:, -1:].expand(-1, pitch - width)), dim=1).to(torch.int32)
    launch(keys, values, indices, *cache, controls[rows - 1])
    # 512 complete groups are visible here. Only the final group can be partial.
    lengths = (2048 + (positions + 1) % 4).to(torch.int32)
    _native_attend(query, cache, output, table[:rows], lengths, scale, 2)
