# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual 310P eager code with synthetic projected keys on CPU."""
from __future__ import annotations

import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import sys
import platform
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/models"))
from qwen4_exp import draft, prefill, qsa_long as impl
from unittest.mock import patch

torch.set_num_threads(1)


# CPU reference tests only. Some ARM64 backends miscompute small transposed
# matmuls under emulation. Check the same row alone and in a batch against FP64.
def check_arm_matmul():
    generator = torch.Generator().manual_seed(310)
    q = torch.randn(2, 8, generator=generator)
    k = torch.randn(80, 8, generator=generator)
    reference = (q.double()[:, None] * k.double()).sum(-1)
    for n in (1, 2):
        torch.testing.assert_close((q[-n:] @ k.T).double(), reference[-n:], atol=1e-6, rtol=1e-5)


if platform.machine() in ("aarch64", "arm64"):
    try:
        check_arm_matmul()
    except AssertionError:
        print("ARM CPU matmul disagrees with FP64. Retrying CPU tests without MKLDNN.", flush=True)
        torch.backends.mkldnn.enabled = False
        check_arm_matmul()


def helpers(path, *names):
    # Load only the production functions, without importing the NPU backend.
    import ast
    source = Path(__file__).resolve().parents[2] / "vllm_ascend/_310p" / path
    module = ast.parse(source.read_text())
    functions = [*module.body, *(f for c in module.body if isinstance(c, ast.ClassDef) for f in c.body)]
    module.body = [f for f in functions if isinstance(f, ast.FunctionDef) and f.name in names]
    scope = {"torch": torch}
    exec(compile(module, str(source), "exec"), scope)
    return scope


class PrecisionTest(unittest.TestCase):
    def test_router_rounding(self):
        f = helpers("fused_moe/grouped_topk_router.py", "_p96_rounded", "_qwen4_top8")
        rng = torch.Generator().manual_seed(96)
        for n in (3, 255, 256, 1023, 1024, 3863, 4096):
            x = torch.randn(n, 256, generator=rng).half()
            x[0].zero_()
            weights, ids = x.float().softmax(-1).half().topk(8, dim=-1)
            got = f["_qwen4_top8"](x, k=8) if n <= 1024 else f["_p96_rounded"](x)
            self.assertTrue(torch.equal(got[0], weights))
            self.assertTrue(torch.equal(got[1], ids.int()))

    def test_moe_prefill_guard(self):
        from unittest.mock import Mock

        scope = helpers("quantization/methods/w8a8_dynamic.py", "_project")
        scope["torch_npu"] = native = Mock()
        project = scope["_project"]
        model = "vllm_ascend._310p.models.qwen4_exp"
        args = dict(x=torch.empty(30720, 256, device="meta", dtype=torch.float16),
                    quantized_weight=torch.empty(0), weight_scale=None, group_list=None, quant_mode="pertoken")
        with patch.dict(sys.modules, {model: NS(prefill=prefill)}):
            project(**args)
            with patch.dict(os.environ, QWEN4_PREFILL="p96"), prefill.target_scope():
                project(**args)
            with patch.dict(os.environ, QWEN4_PREFILL="p101"), prefill.target_scope():
                project(**dict(args, x=torch.empty(2, 2048)))
                with self.assertRaises(ValueError):
                    project(**args)
            self.assertEqual(native.npu_quant_grouped_matmul_dequant.call_count, 3)

    @staticmethod
    def gdn_inputs(n, heads):
        keys = torch.zeros(1, n, heads // 2, 128, dtype=torch.float16)
        values = torch.arange(n, dtype=torch.float16).view(1, n, 1, 1).expand(1, n, heads, 128)
        gates = torch.zeros(1, n, heads)
        initial = torch.arange(heads, dtype=torch.float16).view(1, heads, 1, 1).expand(1, heads, 128, 128).clone()
        return dict(q=keys, k=keys, v=values, g=gates, beta=gates.half(), initial_state=initial,
                    cu_seqlens=torch.tensor([0, n], dtype=torch.int32), head_first=False,
                    output_final_state=True, use_qk_l2norm_in_kernel=True)

    def test_gdn_tail(self):
        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]

        def chunk(**part):
            length = part["v"].size(1)
            chunks.append(length)
            self.assertEqual(part["cu_seqlens"].tolist(), [0, length])
            return part["v"], part["initial_state"] + length

        def step(q, k, v, g, beta, state, cu_seqlens, ssm_state_indices, **kwargs):
            self.assertEqual(tuple(state.shape), (3, heads, 128, 128))
            self.assertEqual(ssm_state_indices.item(), 1)
            self.assertEqual(cu_seqlens.tolist(), [0, 1])
            self.assertEqual(v.shape, (1, 1, heads, 128))
            self.assertEqual(k.shape, (1, 1, heads // 2, 128))
            steps.append(int(v[0, 0, 0, 0]))
            state[1].add_(1)
            return v

        for tp in (1, 2, 4, 8, 16):
            heads = 32 // tp
            for n in (1, 63, 64, 65, 127, 128, 129, 255, 256):
                with self.subTest(tp=tp, n=n):
                    chunks, steps = [], []
                    args = self.gdn_inputs(n, heads)
                    before = args["initial_state"].clone()
                    with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True):
                        y, state = run(chunk, step, **args)
                    body = n // 64 * 64
                    self.assertEqual(chunks, [body] if body else [])
                    self.assertEqual(steps, list(range(body, n)))
                    torch.testing.assert_close(y, args["v"], atol=0, rtol=0)
                    torch.testing.assert_close(state, before + n, atol=0, rtol=0)
                    self.assertTrue(torch.equal(args["initial_state"], before))

    def test_generic_state_pages(self):
        """Physical block IDs can exceed the live sequence count by a wide margin."""
        from math import prod

        class State:
            pass

        scope = helpers("worker/v2/model_runner.py", "_allocate_kv_cache_tensors")
        scope.update(COMPACT_STATE=False, OPTIMIZED=False, AttentionSpec=type("Attention", (), {}), MambaSpec=State,
                     get_group_layer_layouts=lambda group: group.layouts,
                     get_kv_cache_tensor_layers=lambda tensor: tensor,
                     get_dtype_size=lambda dtype: dtype.itemsize)
        for tp in (1, 2, 4, 8, 16):
            for speculative in (0, 1):
                with self.subTest(tp=tp, speculative=speculative):
                    state = State()
                    state.shapes = ((3 + speculative, 8192 // tp), (32 // tp, 128, 128))
                    state.dtypes = (torch.float16, torch.float16)
                    state.page_size_bytes = sum(prod(shape) * 2 for shape in state.shapes)
                    group = NS(layer_names=["gdn"], layouts={"gdn": state})
                    config = NS(num_blocks=72, kv_cache_groups=[group], kv_cache_tensors=[["gdn"]])
                    runner = NS(device="cpu", cache_config=NS(), attn_groups=[], max_num_reqs=4,
                                vllm_config=NS(parallel_config=NS(tensor_parallel_size=tp)))
                    conv, ssm = scope["_allocate_kv_cache_tensors"](runner, config, {})["gdn"]
                    for value, tensor in enumerate((conv, ssm), 1):
                        self.assertEqual(tensor.shape, (72, *state.shapes[value - 1]))
                        tensor[71].fill_(value)
                        tensor[32].fill_(-value)
                    for value, tensor in enumerate((conv, ssm), 1):
                        self.assertTrue(torch.all(tensor[71] == value))
                        self.assertTrue(torch.all(tensor[32] == -value))
                        self.assertFalse(tensor[:32].any())
                    if tp == 1 and speculative == 1:
                        for request_slots in (1, 4):
                            runner.max_num_reqs = request_slots
                            with patch.dict(scope, COMPACT_STATE=True):
                                compact = scope["_allocate_kv_cache_tensors"](runner, config, {})["gdn"]
                            for tensor, shape in zip(compact, state.shapes, strict=True):
                                self.assertEqual(tensor.shape, (1 + 2 * request_slots, *shape))

    def test_compact_state_isolates_request_slots(self):
        scope = helpers("worker/v2/model_runner.py", "bind_tables", "translate", "linear_pages")
        counts = torch.zeros((3, 2), dtype=torch.int32)
        saved = {}

        def append(req, block_ids, overwrite):
            if overwrite:
                counts[:, req].zero_()
            counts[:, req] += torch.tensor([len(ids) for ids in block_ids])
            saved[req] = block_ids

        tables = NS(append_block_ids=append, num_blocks_np=counts)
        states = torch.arange(5).view(5, 1)
        scope["bind_tables"](tables, {2}, [states], linearize_attention=False, request_slots=2)
        tables.append_block_ids(1, ([77], [91, 40], [10, 30]), True)
        self.assertEqual(saved[1], ([77], [91, 40], [3, 4]))
        self.assertEqual(states.flatten().tolist(), [0, 1, 2, 0, 0])
        states[3:].fill_(17)
        tables.append_block_ids(0, ([87], [83], [32]), True)
        self.assertEqual(saved[0], ([87], [83], [1]))
        tables.append_block_ids(0, ([], [99], [42]), False)
        self.assertEqual(saved[0], ([], [99], [2]))
        self.assertEqual(states.flatten().tolist(), [0, 0, 0, 17, 17])
        with self.assertRaises(ValueError):
            tables.append_block_ids(0, ([], [], [50]), False)

    def test_gdn_sharded_wy(self):
        """Compare full chunks in the actual pre-kernel layout, including TP8 K2/V4."""
        scope = helpers("ops/fla/chunk_gated_delta_rule.py", "_expand_qk_to_v_heads",
                        "_p29_original", "_compute_kernel_inputs_from_torch_wy")
        gen = torch.Generator().manual_seed(310)
        q, k = (torch.randn(2, 1, 64, 16, 128, generator=gen) * 0.05).half()
        v = torch.randn(1, 64, 32, 128, generator=gen).half()
        g = -torch.rand(1, 64, 32, generator=gen)
        beta = torch.rand(1, 64, 32, generator=gen).half()
        inputs = q, k, v, g, beta
        reference = scope["_p29_original"](*inputs, 64)
        for tp in (1, 4, 8, 16):
            with self.subTest(tp=tp):
                for rank in range(tp):
                    # Repeat a 64-token chunk to hit the 1024-token dispatch boundary.
                    part = [x.chunk(tp, 2)[rank].repeat(1, 16, *([1] * (x.ndim - 2))) for x in inputs]
                    actual = scope["_compute_kernel_inputs_from_torch_wy"](*part, 64)
                    for result, expected in zip(actual, reference, strict=True):
                        want = expected.chunk(tp, 1)[rank]
                        chunks = result.unflatten(2, (16, 64))
                        torch.testing.assert_close(chunks, want.unsqueeze(2).expand_as(chunks), atol=0, rtol=0)

    def test_gdn_sharded_tail(self):
        """Compare concatenated shard states/outputs to one 32-head CPU recurrence."""
        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]
        gen = torch.Generator().manual_seed(310)
        n = 5
        args = self.gdn_inputs(n, 32)
        for name in ("q", "k", "v", "initial_state"):
            args[name] = torch.randn(args[name].shape, generator=gen).half()
        args["beta"] = torch.rand(args["beta"].shape, generator=gen).half()
        args["g"] = -torch.rand(args["g"].shape, generator=gen)

        def advance(q, k, v, g, beta, state):
            q, k = (torch.nn.functional.normalize(x.float(), dim=-1).repeat_interleave(2, dim=2).transpose(1, 2)
                    for x in (q, k))
            decayed = state.float() * g[:, 0, :, None, None].exp()
            delta = (v[:, 0].float() - (decayed * k).sum(-1)) * beta[:, 0, :, None]
            updated = decayed + delta.unsqueeze(-1) * k
            state.copy_(updated)
            return ((updated * q).sum(-1).unsqueeze(1) * (128 ** -0.5)).half()

        def step(q, k, v, g, beta, state, ssm_state_indices, **kwargs):
            slot = ssm_state_indices.item()
            return advance(q, k, v, g, beta, state[slot:slot+1])

        names = ("q", "k", "v", "g", "beta")
        expected = args["initial_state"].clone()
        rows = [advance(*(args[key][:, i:i+1] for key in names), expected) for i in range(n)]
        for tp in (1, 2, 4, 8, 16):
            with self.subTest(tp=tp), patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False),
                                                   create=True):
                shards = []
                for rank in range(tp):
                    part = {k: args[k].chunk(tp, dim=2)[rank] for k in names}
                    part["initial_state"] = args["initial_state"].chunk(tp, dim=1)[rank]
                    shards.append(run(lambda **kw: self.fail("unexpected chunk"), step, **{**args, **part}))
                outputs, states = zip(*shards)
                torch.testing.assert_close(torch.cat(outputs, 2), torch.cat(rows, 1), atol=0, rtol=0)
                torch.testing.assert_close(torch.cat(states, 1), expected, atol=0, rtol=0)

    def test_packed_gdn_tails(self):
        # Total length is aligned, but two independent sequences have tails.
        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]
        inputs = self.gdn_inputs(128, 4)
        initial = torch.arange(4).half()[:, None, None, None].expand(4, 4, 128, 128).clone()
        inputs.update(cu_seqlens=torch.tensor([0, 63, 63, 64, 128]), initial_state=initial.clone())

        def chunk(**part):
            self.assertEqual(part["cu_seqlens"].tolist(), [0, 64])
            return part["v"], part["initial_state"] + 64

        def step(q, k, v, g, beta, state, **kwargs):
            state[1].add_(1)
            return v

        with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True):
            y, states = run(chunk, step, **inputs)
        torch.testing.assert_close(y, inputs["v"])
        torch.testing.assert_close(states, initial + torch.tensor([63, 0, 1, 64]).half()[:, None, None, None])
        torch.testing.assert_close(inputs["initial_state"], initial)

    def test_gdn_tail_fallback(self):
        from unittest.mock import Mock

        run = helpers("attention/gdn_310.py", "_bounded_prefill")["_bounded_prefill"]
        for name, override in (("capture", {}), ("packed", {"cu_seqlens": torch.tensor([0, 32, 65])}),
                               ("heads", {"initial_state": torch.zeros(1, 16, 128, 128, dtype=torch.float16)}),
                               ("dtype", {"initial_state": torch.zeros(1, 8, 128, 128)}),
                               ("gates", {"g": torch.zeros(1, 65, 16)})):
            with self.subTest(name=name):
                args = {**self.gdn_inputs(65, 8), **override}
                chunk, step = Mock(), Mock()
                with patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: name == "capture"),
                                  create=True):
                    self.assertIs(run(chunk, step, **args), chunk.return_value)
                chunk.assert_called_once_with(**args)
                step.assert_not_called()


class QSATest(unittest.TestCase):
    def test_scope_and_dispatch(self):
        mode = prefill.tile_mode
        with patch.dict(os.environ, QWEN4_PREFILL="p96"):
            self.assertIsNone(mode(16384, 20480, 0, 4096))
            with self.assertRaises(RuntimeError), prefill.target_scope():
                self.assertEqual(mode(2048, 4096, 2048, 4096), "pv49")
                self.assertEqual(mode(12288, 16384, 0, 4096), "pipe53")
                self.assertEqual(mode(16384, 20480, 0, 4096), "pipe53")
                self.assertEqual(mode(61440, 65280, 0, 3840), "pipe53")
                self.assertEqual(mode(61440, 65536, 0, 4096), "pipe53")
                self.assertEqual(mode(65536, 69632, 0, 4096), "shared")
                self.assertIsNone(mode(2049, 4097, 0, 2048))
                raise RuntimeError("abort prefill")
            self.assertIsNone(mode(16384, 20480, 0, 4096))

    def test_tp2_groups(self):
        for n in (3840, 4096):
            def select(i, end):
                return torch.arange(i, end, dtype=torch.int32)[:, None].expand(end - i, 512)

            def gather(buf, local, group):
                for rank in range(2):
                    pieces = [select(i, i + 32) for lo, hi in prefill.rank_ranges(n, rank) for i in range(lo, hi, 32)]
                    part = torch.cat(pieces)
                    if rank == 0:
                        torch.testing.assert_close(part, local)
                    buf.chunk(2)[rank].copy_(part)

            group = NS(get_tp_group=lambda: NS(device_group=object()))
            with patch.dict(sys.modules, {"vllm.distributed": group}), \
                    patch.object(torch.distributed, "get_world_size", return_value=2), \
                    patch.object(torch.distributed, "get_rank", return_value=0), \
                    patch.object(torch.distributed, "all_gather_into_tensor", gather):
                result = torch.cat(prefill.shared_groups(n, select))
                wide = torch.cat(prefill.shared_groups(n, select, width=128))
                torch.testing.assert_close(wide, result)
            torch.testing.assert_close(result[:, 0], torch.arange(n, dtype=torch.int32))

    def test_generic_prefill_skips_tp2_kernels(self):
        tile = NS(ndim=5, dtype=torch.float32, device=NS(type="npu"),
                  is_contiguous=lambda: True, data_ptr=lambda: 32)
        for n in (1024, 3840, 4096):
            tile.shape = (1, 16, n // 64, 64, 64)
            for mode in ("p96", "p96-base", "p101", "generic", "eager"):
                with patch.dict(os.environ, QWEN4_PREFILL=mode), prefill.target_scope():
                    tuned = mode in ("p96", "p96-base", "p101")
                    self.assertEqual(bool(prefill.wy_eligible(tile)), tuned)
                    self.assertEqual(prefill.tile_mode(4096, 4096+n, 0, n) is not None, tuned)

    def test_aligned_prefill(self):
        for mode in ("p96-base", "p96", "p101"):
            with patch.dict(os.environ, QWEN4_PREFILL=mode), prefill.target_scope():
                self.assertEqual(prefill.moe_enabled(), mode == "p101")
                self.assertEqual(prefill.row_hc(1920), mode != "p96-base")
                self.assertFalse(prefill.row_hc(1024))
                self.assertEqual(prefill.tile_mode(4096, 8192, 0, 4096), "pipe53")
                self.assertEqual(prefill.tile_mode(65536, 69632, 0, 4096), "shared")
                with patch.object(prefill, "_kernel", return_value=lambda *args: None):
                    q = torch.zeros(256, 256, dtype=torch.float16)
                    scores = prefill.sparse_qk(q, q, q)
                    self.assertEqual(scores.shape, (32, 8, 2064))
                    prefill.apply_pv("pipe53", scores, q, q, q)
            self.assertFalse(prefill.optimized())

    def test_selector_visibility(self):
        # Query row 0 can see only 512 complete groups. Later rows see more.
        q = torch.ones(128, 1, 1)
        k = torch.arange(544, dtype=torch.float32).view(-1, 1)
        logical = list(range(2048, 2176))
        seen = (torch.tensor(logical) + 1) // 4
        def local(n, select, width):
            self.assertEqual(width, 128)
            return select(0, n)
        with patch.dict(os.environ, QWEN4_PREFILL="p96"), prefill.target_scope(), \
                patch.object(prefill, "shared_groups", local):
            for _ in range(2):
                ids = prefill.select_groups(q, k, seen, torch.arange(544), logical, 128)
                expected = seen[:, None] - 512 + torch.arange(512)
                torch.testing.assert_close(ids.long().sort().values, expected)
        self.assertIsNone(prefill._target.get())

    def test_draft_tail_excludes_final_and_padded(self):
        b = NS(num_reqs=1, num_reqs_after_padding=1, num_tokens=4096, num_tokens_after_padding=4096,
               num_draft_tokens=0, is_prefilling_np=[True], num_scheduled_tokens=[4096],
               query_start_loc_np=[0,4096], num_computed_tokens_np=[4096], prefill_len_np=[8193],
               seq_lens_np=[8192])
        spec = NS(input_batch=b, num_speculative_steps=1, pcp_manager=None, _eplb_dummy_run=False, use_dcp=False)
        args = ([0, 4096], list(range(4096, 8192)), True, 0, 4096)
        with draft.tail_scope(spec):
            self.assertEqual(draft.query_start(*args), 4064)
            with self.assertRaises(ValueError):
                draft.query_start(*args)
        self.assertEqual(draft.query_start(*args), 0)
        for changes in (dict(prefill_len_np=[8192]), dict(num_tokens_after_padding=8192),
                        dict(num_draft_tokens=1), dict(is_dummy=True), dict(num_reqs=2)):
            with patch.multiple(b, create=True, **changes), draft.tail_scope(spec):
                self.assertEqual(draft.query_start(*args), 0)

    def test_shortlist_reranks_only_draft_candidates(self):
        scores = torch.arange(64, dtype=torch.float16)[None, :]
        rows = -scores.T.contiguous()
        with patch.object(draft, "project", return_value=scores):
            result = draft.shortlist(torch.ones(1, 1, dtype=torch.float16), None, None, rows)
        self.assertEqual(result.argmax().item(), 32)
        self.assertTrue(result[0, :32].isneginf().all())
        torch.testing.assert_close(result[0, 32:], rows[32:, 0])
        batch_scores = torch.cat((scores, scores.flip(1)), dim=0)
        with patch.object(draft, "project", return_value=batch_scores):
            batch = draft.shortlist(torch.ones(2, 1, dtype=torch.float16), None, None, rows)
        self.assertEqual(batch.argmax(dim=1).tolist(), [32, 0])

    def test_group_table(self):
        ids = torch.arange(512, dtype=torch.int32).expand(32, 512)
        tail = torch.arange(32, dtype=torch.int32) + 512
        groups = prefill.group_table(ids, tail)
        self.assertTrue(groups.is_contiguous())
        self.assertEqual(groups.shape, (32, 520))
        torch.testing.assert_close(groups[:, :512], ids)
        torch.testing.assert_close(groups[:, 512], tail)
        self.assertEqual(groups[:, 513:].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            prefill.group_table(ids.long(), tail)

    def test_pruned_group_top(self):
        # Distinct scores avoid assuming any hardware-specific ordering of ties.
        n = 20480
        scores = torch.randperm(n, generator=torch.Generator().manual_seed(31)).float()
        scores = torch.stack([scores.roll(i * 7) for i in range(32)])
        offsets = torch.arange(32, dtype=torch.int32)[:, None]
        chosen = impl.group_top(scores, offsets, torch.arange(16, dtype=torch.int32))
        expected = scores.topk(512, dim=1).indices
        torch.testing.assert_close(chosen.long().sort().values, expected.sort().values)

    def test_contiguous_page_boundary(self):
        from qwen4_exp.contiguous_kv import slots

        actual, valid = slots(torch.tensor([287]), 288, torch.tensor(1152), torch.arange(4))
        self.assertEqual(actual.tolist(), [2300, 2301, 2302, 2303, 2304, 2304, 2304])
        self.assertEqual(valid.tolist(), [True] * 5 + [False, False])

    def test_replay_reuses_group_metadata(self):
        from qwen4_exp.replay_index import ReplayIndex, replay_groups

        builder = type("QSAIndexerMetadataBuilder", (), {})()
        group = NS(layer_names=["raw", "compressed"], get_metadata_builder=lambda _: builder)
        indexer = NS(raw_key_cache=NS(prefix="raw"), compressed_key_cache=NS(prefix="compressed"))
        state = NS(_graph_qsa_layers=[NS(indexer=indexer)])
        groups = [[group]]
        wrapped = replay_groups(state, groups)
        self.assertIsInstance(wrapped[0][0], ReplayIndex)
        self.assertIs(wrapped, replay_groups(state, groups))

    def test_real_budget(self):
        # Ascending group scores, shuffled physical pages, exclude future groups.
        table = torch.arange(32, -1, -1)
        cache = torch.zeros(33, 16, 1, 128)
        cache[table, :, 0, 0] = torch.arange(528.).reshape(33, 16)
        for start, end in [(2046, 2050), (2048, 2056), (2055, 2063), (2060, 2061)]:
            pos = torch.arange(start, end)
            q = torch.ones(len(pos), 4, 128)
            ids, valid = impl._selected_tokens(q, cache, table, pos, 4, 2048, last_pos=end-1)
            for i, n in enumerate(range(start + 1, end + 1)):
                first = max(0, n // 4 * 4 - 2048)
                self.assertEqual(sorted(ids[i, valid[i]].tolist()), list(range(first, n)))

    def test_128k_last_tile(self):
        # Only the final eight queries, with the full 32768-group index.
        table = torch.arange(255, -1, -1)
        cache = torch.zeros(256, 128, 1, 128)
        cache[table, :, 0, 0] = torch.arange(32768.).reshape(256, 128)
        p = torch.arange(131064, 131072)
        ids, valid = impl._selected_tokens(torch.ones(8, 4, 128), cache, table, p, 4, 2048, last_pos=131071)
        for i, n in enumerate(range(131065, 131073)):
            self.assertEqual(sorted(ids[i, valid[i]].tolist()), list(range(n//4*4 - 2048, n)))

    def test_tied_scores(self):
        p = torch.arange(12, 20)
        ids, valid = impl._selected_tokens(torch.ones(8, 4, 8), torch.zeros(2, 4, 1, 8),
                                           torch.tensor([1, 0]), p, 4, 8, last_pos=19)
        for i, n in enumerate(range(13, 21)):
            selected = ids[i, valid[i]].tolist()
            self.assertEqual(len(set(selected)), 8 + n % 4)
            self.assertTrue(all(0 <= x < n for x in selected))
            self.assertTrue(set(range(n - n % 4, n)).issubset(selected))

    def test_paged_chunk_equivalence(self):
        self._paged_chunk_equivalence(impl, 2)

    def test_multi_chip_reference(self):
        from qwen4_exp import qsa_fallback
        for tp in (1, 2, 4, 8, 16):
            with self.subTest(tp=tp):
                self._paged_chunk_equivalence(qsa_fallback, 16 // tp)

    def test_generic_paged_prefill(self):
        from qwen4_exp import qsa_generic
        for tp in (1, 2, 4, 8, 16):
            with self.subTest(tp=tp):
                self._paged_chunk_equivalence(qsa_generic, 16 // tp)

    def test_generic_prefill_real_pages(self):
        """The optimized loop must run on both KV layouts, including a partial tail."""
        from qwen4_exp import qsa_fallback, qsa_generic
        torch.manual_seed(28)
        dim = 16
        pos = torch.arange(2286, 2321)
        n = len(pos)
        pages = torch.tensor([2, 0, 1])
        group_table = torch.tensor([[1, 2, 0]])
        raw = NS(num_actual_tokens=n, logical_positions=pos, query_start_loc=torch.tensor([0, n]),
                 block_table=torch.tensor([[0]]), slot_mapping=pos % 4)
        main = NS(block_table=pages[None, :], slot_mapping=pages[pos // 1152] * 1152 + pos % 1152)
        ring = torch.randn(1, 4, 1, dim).half()
        groups = torch.randn(3, 288, 1, dim).half()
        hidden = torch.randn(n, 1, dim).half()
        key, value = torch.randn(2, n, 2, dim).half()
        iq = torch.randn(n, 4, dim).half()
        q = torch.randn(n, 8, dim).half()
        for axis in (0, 1):
            initial = torch.randn(2, 3, 1152, 2, dim).half().transpose(0, axis).contiguous()

            def run(module):
                cache = initial.clone()
                idx = NS(compress_ratio=4, index_head_dim=dim,
                         raw_key_cache=NS(key_cache=ring.clone(), rope_position_cache=None),
                         compressed_key_cache=NS(kv_cache=groups.clone()), project_qk=lambda h, p: (iq, h),
                         normalize_compressed_keys=lambda x, p: x)
                out = torch.empty_like(q)
                module.sparse_paged_qsa(idx, hidden, pos, q, key, value, cache.unbind(axis), out,
                                        main, raw, NS(block_table=group_table), dim**-0.5, 2048)
                return out, cache, idx.compressed_key_cache.kv_cache, idx.raw_key_cache.key_cache

            expected = run(qsa_fallback)
            for head_gather in (False, True):
                with self.subTest(interleaved=bool(axis), head_gather=head_gather), patch.object(
                    qsa_generic, "_HEAD_GATHER", head_gather
                ), patch.object(qsa_fallback, "_selected_tokens", side_effect=AssertionError("unexpected fallback")):
                    actual = run(qsa_generic)
                    for got, want in zip(actual, expected):
                        torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_generic_selection_matches_reference(self):
        """Changing the matmul tile must not reorder equal scores at the TopK cutoff."""
        from qwen4_exp import qsa_fallback, qsa_generic
        torch.manual_seed(28)
        for last, rows in ((2079, 32), (4096, 31), (262143, 9), (262144, 1)):
            group_count = (last + 1) // 4
            page = 288
            pages = (group_count + page - 1) // page
            table = torch.randperm(pages)
            groups = torch.randn(pages, page, 1, 8).half()
            keys = groups.index_select(0, table)[:, :, 0].flatten(0, 1)
            pos = torch.arange(last + 1 - rows, last + 1)
            for ties in (False, True):
                q = torch.randn(rows, 4, 8).half()
                if ties:
                    q.zero_()
                with self.subTest(last=last, ties=ties):
                    actual = qsa_generic._select(q, keys, pos, pos.tolist(), torch.arange(group_count),
                                                 torch.arange(4), 2048)
                    ref = [qsa_fallback._selected_tokens(q[i:i+8], groups, table, pos[i:i+8], 4, 2048)
                           for i in range(0, rows, 8)]
                    for got, want in zip(actual, zip(*ref)):
                        self.assertTrue(torch.equal(got, torch.cat(want)))

    def test_sparse_decode_head_gather(self):
        from qwen4_exp import qsa, qsa_generic

        torch.manual_seed(33)
        query = torch.randn(9, 8, 16).half()
        key, value = torch.randn(2, 9, 2, 16).half()
        cache = tuple(torch.randn(3, 8, 2, 16).half() for _ in range(2))
        slots = torch.arange(9)
        selected = torch.randint(24, (9, 7))
        lengths = torch.arange(9).remainder(7) + 1
        columns = torch.arange(7)
        output = torch.empty_like(query)
        with patch.object(qsa, "DECODE_HEAD_GATHER", True):
            qsa.native_sparse_attention(query, key, value, cache, output, slots, selected,
                                        lengths, 0.25, (None, None, None, columns))
        k, v = (tensor.flatten(0, 1) for tensor in cache)
        self.assertTrue(torch.equal(k[slots], key))
        self.assertTrue(torch.equal(v[slots], value))
        expected = qsa_generic.sparse_bmm(query, k, v, selected, columns < lengths[:, None], 0.25, None)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)

    def test_generic_tp_selection(self):
        """Simulate each rank with non-aligned request tails and both scoring tile sizes."""
        from qwen4_exp import qsa_generic as g
        import torch.distributed as dist

        group = object()
        for world in (2, 4, 8, 16):
            self.assertEqual(g._shared_prefix(255, world), 0)
            self.assertEqual(g._shared_prefix(543, world), 512)
            for limit in (768, 16384):
                with self.subTest(world=world, limit=limit):
                    pos = torch.arange(3584, 4127)
                    visible = (pos + 1) // 4
                    cols = torch.arange(1031)
                    keys = cols.float().view(-1, 1)
                    q = torch.ones(len(pos), 4, 1)
                    # Distinct increasing positive scores have known Top512 sets.
                    want = visible[:512, None] - torch.arange(512, 0, -1)
                    exchanged = []

                    def gather(out, local, *, group):
                        self.assertEqual(local.dtype, torch.int32)
                        self.assertEqual(local.shape, (512 // world, 512))
                        exchanged.append(local)
                        out.copy_(want)

                    with patch.object(g, "_MAX_BATCH_COLS", limit), \
                            patch.object(dist, "get_world_size", return_value=world), \
                            patch.object(dist, "all_gather_into_tensor", gather):
                        for rank in range(world):
                            with patch.object(dist, "get_rank", return_value=rank):
                                shared = g._share(q, keys, visible, pos.tolist(), cols, group)
                                self.assertTrue(torch.equal(shared, want))
                    self.assertTrue(torch.equal(torch.cat(exchanged).sort(dim=1).values, want))

    def test_generic_tp_local_fallback(self):
        from qwen4_exp import qsa_generic as g
        pos = torch.arange(2048, 2313)
        cols = torch.arange(578)
        q = torch.ones(len(pos), 4, 1)
        keys = torch.zeros(len(cols), 1)
        lanes = torch.arange(4)
        with patch.object(g, "_SHARE", False), patch.object(g, "_share", side_effect=AssertionError):
            tiles = list(g._tiles(q, keys, pos, pos.tolist(), cols, lanes, 2048, 0, len(pos)))
        self.assertTrue(torch.equal(torch.cat([t[2] for t in tiles]), pos))
        for a, b, rows, ids, valid in tiles:
            expected = g._select(q[a:b], keys, rows, rows.tolist(), cols, lanes, 2048)
            self.assertTrue(torch.equal(ids, expected[0]))
            self.assertTrue(torch.equal(valid, expected[1]))

    def test_generic_fallback(self):
        from qwen4_exp import qsa_generic
        pos = torch.arange(8, 40)
        cache = torch.empty(2, 5, 8, 1, 16)[..., ::2].unbind()
        for end, logical in ((7, pos.tolist()), (32, pos.flip(0).tolist()), (32, pos.tolist())):
            self.assertFalse(qsa_generic._prefill(None, None, cache, None, None, None, None,
                                                 pos, logical, 0, end, 4, 8, 1.0))

    def test_generic_graph_rejection(self):
        from qwen4_exp import qsa_fallback
        for paired, physical in (("0", "0"), ("1", "0"), ("1", "1")):
            options = {"QWEN4_PAIRED_QSA": paired, "QWEN4_QSA_PHYSICAL_INDEX": physical}
            with patch.dict(os.environ, options):
                for tp in (1, 2, 4, 8, 16):
                    with self.subTest(tp=tp, paired=paired, physical=physical):
                        self._paged_chunk_equivalence(qsa_fallback, 16 // tp, replay=True)

    def test_generic_dispatch(self):
        name = "_install_pc_eager_cudagraph_dispatch"
        env = helpers("worker/v2/model_runner.py", name)
        env.update(OPTIMIZED=False, MULTI_GRAPH=False, BatchExecutionDescriptor=NS,
                   CUDAGraphMode=NS(NONE="eager", FULL="graph"))
        manager = NS(dispatch=lambda *a, **kw: NS(cg_mode="graph"))
        runner = NS(cudagraph_manager=manager, _force_eager_pc_batch=False, _force_eager_spec_batch=False)
        env[name](runner)
        # Identical token counts, different request boundaries.
        self.assertEqual(manager.dispatch(1, 2, 2, 0).cg_mode, "graph")
        self.assertEqual(manager.dispatch(2, 2, 1, 0).cg_mode, "eager")
        self.assertEqual(manager.dispatch(4, 8, 2, 0).cg_mode, "eager")
        runner._force_eager_spec_batch = True
        self.assertEqual(manager.dispatch(1, 2, 2, 0).cg_mode, "eager")
        env["MULTI_GRAPH"] = True
        manager = NS(dispatch=lambda reqs, tokens, *a, **kw: NS(
            cg_mode="graph", num_reqs=reqs if reqs != 3 else 4, num_tokens=tokens if reqs != 3 else 8))
        runner = NS(cudagraph_manager=manager, _force_eager_pc_batch=False, _force_eager_spec_batch=False)
        env[name](runner)
        self.assertEqual(manager.dispatch(2, 4, 2, 0).cg_mode, "graph")
        self.assertEqual(manager.dispatch(4, 8, 2, 0).cg_mode, "graph")
        self.assertEqual(manager.dispatch(3, 6, 2, 0).cg_mode, "eager")

    def test_packed_ple_history(self):
        ids = helpers("models/qwen4_exp/ple.py", "ple_ngram_ids")["ple_ngram_ids"]
        history = torch.tensor([[7, 8], [9, 0], [11, 12]])
        tokens = torch.tensor([1, 2, 3, 4, 0, 6])
        starts = torch.tensor([0, 2, 3, 6])
        params = (torch.tensor([1, 3, 5]), torch.tensor([71, 83]), torch.tensor([0, 71]), 0, 1)
        actual = ids(tokens, starts, history, *params)
        expected = [ids(tokens[a:b], torch.tensor([0, b-a]), history[i:i+1], *params)
                    for i, (a, b) in enumerate(zip(starts[:-1], starts[1:]))]
        torch.testing.assert_close(actual, torch.cat(expected))

    def test_packed_qsa_isolation(self):
        """Compare independent requests with a mixed batch whose order changes."""
        from qwen4_exp import qsa_fallback, qsa_generic
        torch.manual_seed(310)
        n, dim = 321, 8
        q = torch.randn(2, n, 2, dim)
        k, v, h = torch.rand(3, 2, n, 1, dim)
        # Pages of the two sequences are interleaved in physical memory.
        pages = torch.arange(82).reshape(41, 2).T
        compressed = torch.arange(42).reshape(21, 2).T.flip(1)

        def execute(qsa, schedule):
            cache = torch.zeros(2, 82, 8, 1, dim).unbind()
            raw = NS(key_cache=torch.zeros(2, 4, 1, dim), rope_position_cache=None)
            groups = NS(kv_cache=torch.zeros(42, 4, 1, dim))
            idx = NS(compress_ratio=4, index_head_dim=dim, raw_key_cache=raw, compressed_key_cache=groups,
                     project_qk=lambda x, p: (x, x), normalize_compressed_keys=lambda x, p: x)
            results = torch.empty_like(q)
            for parts in schedule:
                order = [i for i, _, _ in parts]
                starts = [0]
                for _, a, b in parts:
                    starts.append(starts[-1] + b - a)
                p = torch.cat([torch.arange(a, b) for _, a, b in parts])
                who = torch.cat([torch.full((b-a,), i) for i, a, b in parts])
                main = NS(block_table=pages[order], slot_mapping=pages[who, p//8]*8+p%8)
                side = NS(num_actual_tokens=len(p), logical_positions=p, query_start_loc=torch.tensor(starts),
                          block_table=torch.tensor(order)[:, None], slot_mapping=who*4+p%4)
                y = torch.empty_like(q[who, p])
                qsa.sparse_paged_qsa(idx, h[who,p], p, q[who,p], k[who,p], v[who,p], cache, y,
                                     main, side, NS(block_table=compressed[order]), dim**-0.5, 8)
                results[who,p] = y
            return results, *cache, raw.key_cache, groups.kv_cache

        isolated = execute(qsa_fallback, [[(0, 0, n)], [(1, 0, n)]])
        for qsa in (qsa_fallback, qsa_generic):
            for split in (3, 137):
                with self.subTest(implementation=qsa.__name__, split=split):
                    mixed = execute(qsa, [[(0, 0, 319), (1, 0, split)], [(1, split, n), (0, 319, n)]])
                    for expected, actual in zip(isolated, mixed):
                        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_batched_qsa_page_tables(self):
        from qwen4_exp.qsa_fallback import refresh_request_rows, refresh_rows

        for size, page in ((8192, 288), (262144, 1152)):
            with self.subTest(size=size, page=page):
                columns = torch.arange(size)
                pages = torch.arange((size + page - 1) // page, dtype=torch.int32)
                tables = torch.stack([pages.roll(row) + row * pages.numel() for row in range(5)])
                last = torch.tensor([0, page - 1, page, size - 2, size - 1])
                tables.masked_fill_(pages > last[:, None] // page, -1)
                expected = torch.empty((last.numel(), size), dtype=torch.long)
                actual = torch.empty_like(expected)
                for row in range(last.numel()):
                    refresh_rows(expected[row], columns, tables[row], page, last[row:row+1])
                refresh_request_rows(actual, columns, tables, page, last)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_generic_long_last_group(self):
        """Exercise the 256K boundary and a partial final group on CPU."""
        from qwen4_exp import qsa_fallback as qsa
        for length in (9217, 262144, 262145):
            with self.subTest(length=length):
                count = (length + 3) // 4
                slots = torch.empty(count, dtype=torch.long)
                # Deliberately no extra page for an incomplete group.
                table = torch.arange((length // 4 + 127) // 128)
                qsa.refresh_rows(slots, torch.arange(count), table, 128, torch.tensor([length // 4 - 1]))
                self.assertEqual(slots[-1].item(), length // 4 - 1)
                groups = torch.arange(table.numel()*128).float().view(-1, 128, 1, 1)
                selected, valid = qsa._selected_tokens(torch.ones(1, 1, 1), groups, table,
                                                       torch.tensor([length-1]), 4, 2048)
                self.assertEqual(sorted(selected[valid].tolist()), list(range(length//4*4-2048, length)))
                # Exercise the replay implementation at the true logical length.
                # Use one-dimensional heads and identity positions to limit CPU RAM.
                rows = torch.arange(length)
                groups = NS(kv_cache=groups)
                raw = NS(key_cache=torch.zeros(1, 4, 1, 1), rope_position_cache=None)
                idx = NS(compress_ratio=4, raw_key_cache=raw, compressed_key_cache=groups,
                         project_qk=lambda h, p: (h, h), normalize_compressed_keys=lambda x, p: x)
                pos = rows[-1:]
                inputs = (pos, torch.tensor([0]), pos, rows, slots)
                cache = (torch.zeros(1, length, 1, 1), torch.ones(1, length, 1, 1))
                q = torch.ones(1, 1, 1)
                out = torch.empty_like(q)
                qsa.graph_sparse_paged_qsa(idx, q, pos, q, q, q, cache, out, inputs, 1.0, 2048)
                torch.testing.assert_close(out, q)

    def test_generic_multi_request_graph(self):
        from qwen4_exp import qsa_fallback as qsa

        torch.manual_seed(310)
        positions = torch.tensor([5, 6, 11, 12])
        q = torch.randn(4, 2, 8)
        k, v, hidden = (torch.randn(4, 1, 8) for _ in range(3))
        kv_rows = torch.arange(64).reshape(2, 32)
        group_rows = torch.arange(16).reshape(2, 8)
        pages = torch.tensor([[0], [1]])
        slots = torch.cat([kv_rows[0, positions[:2]], kv_rows[1, positions[2:]]])
        raw_initial = torch.randn(2, 16, 1, 8)
        compressed_initial = torch.randn(2, 8, 1, 8)
        cache_initial = torch.randn(2, 2, 32, 1, 8)

        def run(packed, precomputed=False):
            raw = NS(key_cache=raw_initial.clone(), rope_position_cache=None)
            groups = NS(kv_cache=compressed_initial.clone())
            indexer = NS(compress_ratio=4, raw_key_cache=raw, compressed_key_cache=groups,
                         project_qk=lambda h, p: (h.expand(-1, 4, -1), h),
                         normalize_compressed_keys=lambda x, p: x)
            cache = tuple(t.contiguous() for t in cache_initial.clone().unbind(0))
            out = torch.empty_like(q)
            if packed:
                meta = (positions, pages, slots, kv_rows, group_rows)
                if precomputed:
                    base = pages.flatten().repeat_interleave(2) * raw.key_cache.shape[1]
                    meta += (base[:, None] + (positions[:, None] - 3 + torch.arange(3)) % 16,
                             group_rows.gather(1, (positions // 4).reshape(2, 2)).flatten(),
                             base + positions % 16, (positions + 1) // 4, (positions + 1) % 4 == 0)
                qsa.graph_sparse_paged_qsa(indexer, hidden, positions, q, k, v, cache, out,
                                            meta, 8**-0.5, 8)
            else:
                for req in range(2):
                    s = slice(2 * req, 2 * req + 2)
                    qsa.graph_sparse_paged_qsa(indexer, hidden[s], positions[s], q[s], k[s], v[s], cache, out[s],
                                                (positions[s], pages[req], slots[s], kv_rows[req], group_rows[req]),
                                                8**-0.5, 8)
            return out, *cache, raw.key_cache, groups.kv_cache

        reference = run(False)
        for paired in ("0", "1"):
            with patch.dict(os.environ, {"QWEN4_PAIRED_QSA": paired}):
                for precomputed in (False, True):
                    for actual, expected in zip(run(True, precomputed), reference):
                        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def _paged_chunk_equivalence(self, implementation, heads, replay=False):
        torch.manual_seed(17)
        n, dim, budget = 39, 8, 8
        q = torch.randn(n, heads, dim)
        k, v = torch.randn(2, n, 1, dim)
        # Positive scores with distinct group ranking. Pooling and page writes are real.
        hidden = torch.rand(n, 1, dim)
        iq = torch.rand(n, 4, dim)
        expected = []
        for end in range(1, n + 1):
            full = end // 4 * 4
            pooled = hidden[:full].reshape(full // 4, 4, dim).mean(1)
            scores = (iq[end-1] @ pooled.T).relu().sum(0)
            groups = scores.argsort(descending=True)[:budget // 4].tolist()
            indices = [4*g+j for g in groups for j in range(4)] + list(range(full, end))
            weights = (q[end-1] @ k[indices, 0].T * dim**-0.5).softmax(-1)
            expected.append(weights @ v[indices, 0])
        table = torch.tensor([[3, 1, 4, 0, 2]])
        if replay:
            # Poison the rejected row, then overwrite it. Cross both ring and page boundaries.
            for width, reject in ((1, False), (2, False), (2, True), (3, False),
                                  (3, True), (4, False), (4, True)):
                cache = torch.zeros(2, 5, 8, 1, dim).unbind(0)
                raw = NS(key_cache=torch.zeros(1, 4 if width == 1 else 8, 1, dim), rope_position_cache=None)
                groups = NS(kv_cache=torch.zeros(3, 4, 1, dim))
                idx = NS(compress_ratio=4, raw_key_cache=raw, compressed_key_cache=groups,
                         project_qk=lambda h, p: (iq[p], h), normalize_compressed_keys=lambda x, p: x)
                rows = torch.empty(40, dtype=torch.long)
                compressed = torch.empty(10, dtype=torch.long)
                start = 0
                while start < n:
                    stop = min(start + width, n)
                    positions = torch.arange(start, stop)
                    last = positions[-1:]
                    implementation.refresh_rows(rows, torch.arange(40), table[0], 8, last)
                    implementation.refresh_rows(compressed, torch.arange(10), torch.tensor([2, 0, 1]), 4, last // 4)
                    inputs = (positions, torch.tensor([0]), rows[positions], rows, compressed)
                    h, keys, values = (x[start:stop].clone() for x in (hidden, k, v))
                    accepted = stop - start
                    if reject and accepted > 1:
                        h[1:], keys[1:], values[1:] = 9, 11, 13
                        accepted = 1
                    out = torch.empty_like(q[start:stop])
                    implementation.graph_sparse_paged_qsa(
                        idx, h, positions, q[start:stop], keys, values, cache, out, inputs, dim**-0.5, budget)
                    torch.testing.assert_close(out[:accepted], torch.stack(expected[start:start + accepted]),
                                               atol=1e-6, rtol=1e-5)
                    start += accepted
            return
        for ends in ([n], [3, 7, 9, 14, 23, 32, n], range(1, n+1)):
            with self.subTest(ends=ends):
                cache = torch.zeros(5, 2, 8, 1, dim).unbind(1)
                raw_cache = NS(key_cache=torch.zeros(1, 4, 1, dim), rope_position_cache=None)
                group_cache = NS(kv_cache=torch.zeros(3, 4, 1, dim))
                idx = NS(compress_ratio=4, index_head_dim=dim, raw_key_cache=raw_cache,
                         compressed_key_cache=group_cache, project_qk=lambda h, p: (iq[p], h),
                         normalize_compressed_keys=lambda x, p: x)
                out = torch.empty_like(q)
                start = 0
                for stop in ends:
                    s = slice(start, stop)
                    p = torch.arange(start, stop)
                    raw = NS(logical_positions=p, num_actual_tokens=len(p),
                             query_start_loc=torch.tensor([0, len(p)]),
                             block_table=torch.tensor([[0]]), slot_mapping=p % 4)
                    main = NS(block_table=table, slot_mapping=table[0, p//8]*8+p%8)
                    comp = NS(block_table=torch.tensor([[2, 0, 1]]))
                    implementation.sparse_paged_qsa(
                        idx, hidden[s], p, q[s], k[s], v[s], cache,
                        out[s], main, raw, comp, dim**-0.5, budget,
                    )
                    start = stop
                torch.testing.assert_close(out, torch.stack(expected), atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    print("CPU torch", torch.__version__, flush=True)
    unittest.main(verbosity=2)
