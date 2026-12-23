# SPDX-License-Identifier: Apache-2.0
"""Exercise real CPU/Gloo collectives with synthetic QSA and PLE inputs."""
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["GLOO_SOCKET_IFNAME"] = "lo"

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/models"))
from check_cpu import helpers
from qwen4_exp import qsa_fallback, qsa_generic


def check_groups(group, start, count, values):
    # The last rank sees the highest visible column. Check exact ID order even
    # when every score is tied and when only part of a request can be split.
    positions = torch.arange(start, start + count)
    visible = (positions + 1) // 4
    columns = torch.arange(int(visible[-1]))
    keys = torch.zeros(len(columns), 128, dtype=torch.float16)
    keys[:, 0] = columns
    q = torch.zeros(len(positions), 4, 128, dtype=torch.float16)
    for value in values:
        q[:, :, 0] = value
        ids = qsa_generic._share(q, keys, visible, positions.tolist(), columns, group)
        if dist.get_world_size(group) == 1:
            assert ids is None
            continue
        assert ids.shape == (count // 256 * 256, 512) and ids.dtype == torch.int32
        for i in range(0, len(ids), 8):
            width = int(visible[i + 7])
            scores = columns[:width].float().expand(8, -1) * value
            scores.masked_fill_(columns[None, :width] >= visible[i:i+8, None], -torch.inf)
            expected = scores.topk(512, dim=1, sorted=False).indices
            torch.testing.assert_close(ids[i:i+8].long(), expected, atol=0, rtol=0)


def check_packed(group, rank, world):
    # Replicate the index projections but give each rank different physical
    # page IDs and local query heads. Include partial groups and a decode row.
    dim = 8
    lengths = [265, 1, 519]
    pos = torch.cat([torch.arange(start, start + n) for start, n in zip((2197, 2511, 2903), lengths)])
    starts = torch.tensor([0, *lengths]).cumsum(0)
    owners = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))
    n = len(pos)
    torch.manual_seed(310)
    iq = torch.randint(-2, 3, (n, 4, dim)).half()
    hidden = torch.randint(-2, 3, (n, 1, dim)).half()
    grouped = torch.randint(-2, 3, (9, 288, 1, dim)).half()
    ring = torch.randn(3, 4, 1, dim).half()
    # TP8 replicates each global KV head across four ranks.
    torch.manual_seed(400 + rank // max(1, world // 2))
    initial = torch.randn(9, 2, 1152, 1, dim).half()
    k, v = torch.randn(2, n, 1, dim).half()
    torch.manual_seed(500 + rank)
    q = torch.randn(n, 16 // world, dim).half()
    pages, groups = torch.randperm(9), torch.randperm(9)
    raw = NS(num_actual_tokens=n, logical_positions=pos, query_start_loc=starts,
             block_table=torch.arange(3)[:, None], slot_mapping=owners * 4 + pos % 4)
    main = NS(block_table=pages.view(3, 3),
              slot_mapping=pages[owners * 3 + pos // 1152] * 1152 + pos % 1152)

    def run(module):
        cache, history = torch.empty_like(initial), torch.empty_like(grouped)
        cache[pages], history[groups] = initial, grouped
        indexer = NS(compress_ratio=4, index_head_dim=dim, project_qk=lambda h, p: (iq, h),
                     normalize_compressed_keys=lambda x, p: x,
                     raw_key_cache=NS(key_cache=ring.clone(), rope_position_cache=None),
                     compressed_key_cache=NS(kv_cache=history))
        out = torch.full_like(q, float("nan"))
        module.sparse_paged_qsa(indexer, hidden, pos, q, k, v, cache.unbind(1), out,
                                main, raw, NS(block_table=groups.view(3, 3)), dim**-0.5, 2048)
        return out, cache, history, indexer.raw_key_cache.key_cache

    reference = run(qsa_fallback)
    with patch.object(qsa_generic, "_tp_group", return_value=group), \
            patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather:
        actual = run(qsa_generic)
        assert [call.args[0].size(0) for call in gather.call_args_list] == ([256, 512] if world > 1 else [])
    for result, expected in zip(actual, reference):
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def check_ple(group, rank, world):
    # A checkpoint shard boundary need not coincide with a TP partition.
    scope = helpers("../models/qwen4_exp/ple_embedding.py", "lookup_cpu")
    scope["np"] = np
    rows = torch.arange(127 * 8).view(127, 8).bfloat16()
    ends = [39, 80, len(rows)]
    shards = [(i, "weight", left, right) for i, (left, right) in enumerate(zip([0, *ends], ends))]
    handles = {i: NS(get_tensor=lambda key, part=rows[a:b]: part) for i, _, a, b in shards}
    reader = NS(shards=shards, rows=len(rows), width=8,
                _cpu_shard_files=handles, _cpu_shard_ends=np.array(ends))
    ids = torch.tensor([[0, 15, 16, 31, 32, 38, 39, 48], [63, 64, 79, 80, 96, 112, 126, 127]])
    width = 128 // world
    result = scope["lookup_cpu"](reader, ids, rank * width, (rank + 1) * width, torch.float16)
    dist.all_reduce(result, group=group)
    expected = torch.cat([rows.half(), torch.zeros(1, 8).half()])[ids]
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


def worker(rank, world):
    dist.init_process_group("gloo", init_method="file:///tmp/qwen4-tp", rank=rank, world_size=world,
                            timeout=timedelta(seconds=45))
    try:
        check_groups(dist.group.WORLD, 4000, 1031, (0, 1))
        check_groups(dist.group.WORLD, 65536 - 256, 256, (0,))
        check_packed(dist.group.WORLD, rank, world)
        check_ple(dist.group.WORLD, rank, world)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["1"], ["2"], ["4"], ["8"]):
        sys.exit("Use check_cpu.sh --tp 1, 2, 4 or 8 without -O")
    torch.set_num_interop_threads(1)
    world = int(sys.argv[1])
    mp.start_processes(worker, args=(world,), nprocs=world, start_method="fork")
    print(f"PASS: TP{world} CPU/Gloo, ordered Top512 IDs, packed attention, cache writes and PLE")
