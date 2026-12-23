# Modified for Qwen4 TP2 on Ascend 310P (community fork).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.models.qwen4_exp.execution import (
    MULTI_GRAPH,
    NATIVE_BLOCK_SIZE,
    NATIVE_DENSE,
    OPTIMIZED,
)
from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState


class AscendQwen4Exp310ModelState(AscendQwen4ExpModelState, Ascend310PMambaHybridModelState):
    """Prepare stable Decode inputs before ACLGraph replay."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._decode_graph = not vllm_config.model_config.enforce_eager
        self._prefix_graph_cache = vllm_config.cache_config.enable_prefix_caching
        if not self._decode_graph:
            return
        budget = vllm_config.model_config.hf_text_config.indexer_budget
        max_len = vllm_config.model_config.max_model_len
        dense_budget = min(budget, max_len)
        self._graph_arange = torch.arange(dense_budget, device=device, dtype=torch.int64)
        max_requests = vllm_config.scheduler_config.max_num_seqs
        self._graph_query_len = vllm_config.num_speculative_tokens + 1
        capacity = max_requests * self._graph_query_len
        self._graph_qsa = (
            torch.zeros(capacity, device=device, dtype=torch.int64),
            torch.zeros((capacity, dense_budget), device=device, dtype=torch.int64),
            torch.ones((capacity, dense_budget), device=device, dtype=torch.bool),
        )
        if NATIVE_DENSE:
            if max_len > budget or self._graph_query_len not in (1, 2):
                raise ValueError("Native dense QSA requires a dense context and at most one MTP draft")
            native_pages = (max_len + NATIVE_BLOCK_SIZE - 1) // NATIVE_BLOCK_SIZE
            self._graph_native_qsa = (
                torch.zeros(capacity, dtype=torch.int32, device=device),
                torch.zeros((capacity, native_pages), dtype=torch.int32, device=device),
                torch.ones(capacity, dtype=torch.int32, device=device),
            )
        self._graph_long_qsa = None
        if max_len > budget and not OPTIMIZED:
            if not 1 <= self._graph_query_len <= 4 or budget != 2048:
                raise ValueError("Generic QSA graph expects at most three MTP drafts and a 2048-token indexer budget")
            # Each captured request owns its physical page and index tables.
            # Include the final incomplete group.
            graph_requests = max_requests if MULTI_GRAPH else 1
            width = self._graph_query_len * graph_requests
            self._graph_main_columns = torch.arange(max_len, device=device, dtype=torch.long)
            self._graph_group_columns = torch.arange((max_len + 3) // 4, device=device, dtype=torch.long)
            self._graph_ring_offsets = torch.arange(3, device=device, dtype=torch.long)
            self._graph_long_qsa = (
                torch.zeros(width, device=device, dtype=torch.long),
                torch.zeros((graph_requests, 1), device=device, dtype=torch.long),
                torch.zeros(width, device=device, dtype=torch.long),
                torch.zeros((graph_requests, max_len), device=device, dtype=torch.long),
                torch.zeros((graph_requests, (max_len + 3) // 4), device=device, dtype=torch.long),
                torch.zeros((width, 3), device=device, dtype=torch.long),
                torch.zeros(width, device=device, dtype=torch.long),
                torch.zeros(width, device=device, dtype=torch.long),
                torch.zeros(width, device=device, dtype=torch.long),
                torch.zeros(width, device=device, dtype=torch.bool),
            )
            self._generic_replayed = set()
        elif max_len > budget:
            if max_requests != 1 or capacity not in (1, 2) or max_len != 262145 or budget != 2048:
                raise ValueError("310P long QSA graph requires one request and at most two queries at 262144")
            # Fixed addresses throughout replay. Both rows share the
            # position lookup across all ten sparse layers.
            self._group_lookup = torch.tensor(
                [[i//4,(i+1)//4] for i in range(max_len-1)], dtype=torch.long, device=device)
            self._p23_offsets = torch.arange(4, device=device, dtype=torch.long)
            self._graph_long_qsa = (
                torch.zeros(capacity, device=device, dtype=torch.long),
                torch.zeros(1, device=device, dtype=torch.long),
                torch.zeros(capacity, device=device, dtype=torch.long),
                torch.zeros(max_len, device=device, dtype=torch.long),
                torch.arange(max_len // 4, device=device, dtype=torch.long)+288,
                torch.zeros((capacity, 2), device=device, dtype=torch.long),
                torch.zeros((capacity,65537,4), device=device, dtype=torch.long),
                torch.zeros((capacity,65537,4), device=device, dtype=torch.bool),
                torch.full((1,),65536, device=device, dtype=torch.long),
            )
            self._graph_main_columns = torch.arange(max_len, device=device, dtype=torch.long)
            self._graph_group_columns = torch.arange(max_len // 4, device=device, dtype=torch.long)
        self._graph_ple = (
            torch.zeros(max_requests, device=device, dtype=torch.int64),
            torch.zeros(max_requests, device=device, dtype=torch.bool),
            torch.zeros(max_requests, device=device, dtype=torch.int64),
        )
        self._graph_qsa_layers = tuple(
            layer for layer in self.qsa_prepared_input_adapter._layers if not layer.layer_name.startswith("mtp.")
        )
        self._graph_ple_layers = []
        from vllm_ascend.models.qwen4_exp.ple_embedding import AscendPLEHostEmbedding

        for layer in model.modules():
            embedding = getattr(layer, "ngram_embedding", None)
            if isinstance(embedding, AscendPLEHostEmbedding):
                embedding.init_310p_graph_rows(capacity, layer.ngram_heads, device)
                self._graph_ple_layers.append(layer)
        self._ple_hash_constants_cpu = {}

    def preprocess_state(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
        super().preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens)
        if not self.vllm_config.num_speculative_tokens:
            return

        request_indices = input_batch.idx_mapping_np
        offsets = self._num_accepted_tokens_cpu[request_indices] - 1
        rows = np.flatnonzero((offsets > 0) & (input_batch.num_scheduled_tokens == 1) & ~input_batch.is_prefilling_np)
        if not rows.size:
            return

        assert input_batch.block_tables_np is not None
        layers = self.vllm_config.compilation_config.static_forward_context
        for group, host_table in zip(kv_cache_config.kv_cache_groups, input_batch.block_tables_np, strict=True):
            for name in group.layer_names:
                layer = layers[name]
                if not isinstance(layer, AscendGatedDeltaNetAttention310):
                    continue
                conv_state, ssm_state = layer.kv_cache
                history = layer.conv_kernel_size - 1
                for row in rows:
                    offset = int(offsets[row])
                    column = int(self._mamba_state_idx_cpu[request_indices[row]]) if self.mamba_prefix_caching else 0
                    base_slot = int(host_table[row, column])
                    accepted_slot = int(host_table[row, column + offset])
                    # A width-one step uses the base SSM slot and the first
                    # history window. PLE still needs the original accept count.
                    conv = conv_state[base_slot]
                    conv[:history].copy_(conv[offset : offset + history].clone())
                    ssm_state[base_slot].copy_(ssm_state[accepted_slot])

    def prepare_attn(self, *args, **kwargs):
        batch = args[0] if args else kwargs["input_batch"]
        capture = kwargs.get("for_capture", args[6] if len(args) > 6 else False)
        mode = kwargs.get("cudagraph_mode", args[1] if len(args) > 1 else None)
        active = self._decode_graph and (mode == CUDAGraphMode.FULL or capture)
        if (OPTIMIZED and active and not capture and self._graph_long_qsa is not None
                and batch.pcp is None and not getattr(batch,"is_dummy",False)
                and batch.num_reqs == batch.num_reqs_after_padding == 1
                and batch.num_tokens == batch.num_tokens_after_padding == 2
                and not batch.is_prefilling_np.any()
                and batch.num_draft_tokens_per_req is not None
                and batch.num_draft_tokens_per_req[0] == 1):
            from .replay_index import replay_groups
            if len(args)>4:
                args=(*args[:4],replay_groups(self,args[4]),*args[5:])
            else:
                kwargs["attn_groups"]=replay_groups(self,kwargs["attn_groups"])
        metadata = super().prepare_attn(*args, **kwargs)
        for layer in getattr(self, "_graph_ple_layers", ()):
            layer.ngram_embedding.use_310p_graph_rows = active
        from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

        if OPTIMIZED and self._decode_graph and not capture and batch.num_reqs == 1 and self._graph_long_qsa is not None:
            start = int(batch.num_computed_tokens_np[0])
            if start >= 262140:
                print('P18_TAIL', start, batch.num_tokens, active, flush=True)
            if start + batch.num_tokens > 262144:
                raise ValueError('long verify cannot access the scheduler reserve')
        if not active:
            if not capture and self.vllm_config.num_speculative_tokens:
                accepted = self._num_accepted_tokens_cpu[batch.idx_mapping_np]
                scheduled = batch.num_scheduled_tokens
                # A width-one row is not a verify row on this runner. The
                # upstream PLE builder preserves their relative request order.
                offsets = [int(count) - 1 for count in accepted[scheduled == 1]]
                if any(offsets):
                    for item in metadata.values():
                        if isinstance(item, PleShortConvAttentionMetadata) and item.num_decodes:
                            item.ple_310_decode_offsets = offsets[: item.num_decodes]
            return metadata
        tokens = batch.num_tokens_after_padding
        rows = batch.num_reqs_after_padding
        if rows == 0 or tokens % rows or not 1 <= tokens // rows <= self._graph_query_len:
            raise ValueError("310P Qwen4 Decode ACLGraph requires uniform query widths")
        query_width = tokens // rows
        if tokens > self._graph_qsa[0].numel():
            raise ValueError("310P Qwen4 Decode ACLGraph exceeds its configured capacity")
        qsa_inputs = tuple(t[:tokens] for t in self._graph_qsa)
        slot, indices, visible = qsa_inputs
        live = 0 if capture else batch.num_tokens
        if live < tokens:
            slot[live:].zero_()
            indices[live:].zero_()
            visible[live:].zero_()
            visible[live:, 0] = True
        long_inputs = self._graph_long_qsa
        if NATIVE_DENSE:
            from .qsa import native_block_table

            native_inputs = tuple(t[:tokens] for t in self._graph_native_qsa)
            native_slots, native_tables, native_lengths = native_inputs
            native_slots.copy_(torch.arange(tokens, device=native_slots.device, dtype=torch.int32))
            native_tables.zero_()
            native_lengths.fill_(1)
            if live and self._graph_qsa_layers:
                layer = self._graph_qsa_layers[0]
                main = metadata[layer.layer_name]
                side = metadata[layer.indexer.raw_key_cache.prefix]
                req = side.token_to_req[:live].long()
                native_tables[:live].copy_(native_block_table(
                    main.block_table.index_select(0, req), native_tables.shape[1]))
                native_lengths[:live].copy_(side.logical_positions[:live] + 1)
                native_slots[:live].copy_(main.slot_mapping[:live])
        if long_inputs is not None and not OPTIMIZED:
            pos, raw_page, main_slot, kv_rows, group_rows = long_inputs[:5]
            if rows > raw_page.shape[0]:
                raise ValueError("Generic QSA graph exceeds its request capacity")
            long_inputs = (pos[:tokens], raw_page[:rows], main_slot[:tokens],
                           kv_rows[:rows], group_rows[:rows],
                           *(t[:tokens] for t in long_inputs[5:]))
        if long_inputs is not None and live and self._graph_qsa_layers:
            layer = self._graph_qsa_layers[0]
            main = metadata[layer.layer_name]
            side = metadata[layer.indexer.raw_key_cache.prefix]
            compressed = metadata[layer.indexer.compressed_key_cache.prefix]
            pos, raw_page, main_slot, kv_rows, group_rows = long_inputs[:5]
            if (live != tokens or tokens != pos.numel() or batch.num_reqs != rows
                    or (OPTIMIZED and rows != 1)):
                raise ValueError("long verify requires full, unpadded requests")
            pos.copy_(side.logical_positions[:live])
            if OPTIMIZED:
                long_inputs[5].copy_(self._group_lookup.index_select(0, pos))
            main_slot.copy_(main.slot_mapping[:live])
            page = layer.kv_cache[0].shape[1]
            group_cache = layer.indexer.compressed_key_cache.kv_cache
            group_page = group_cache.shape[2] if group_cache.shape[1] == 1 else group_cache.shape[1]
            if not OPTIMIZED:
                from .qsa_fallback import refresh_rows

                raw_page.copy_(side.block_table[:rows, :1])
                for req in range(rows):
                    end = (req + 1) * query_width
                    last = pos[end - 1:end]
                    refresh_rows(kv_rows[req], self._graph_main_columns, main.block_table[req], page, last)
                    # Only completed groups own a slot, including near a page boundary.
                    last_group = ((last + 1) // 4 - 1).clamp_min(0)
                    refresh_rows(group_rows[req], self._graph_group_columns,
                                 compressed.block_table[req], group_page, last_group)
                # Every sparse layer uses identical logical positions and page ids.
                # Refresh the integer index buffers once before replay instead of
                # issuing floor-division/modulo kernels in each attention layer.
                history_slots, group_slots, raw_slots, visible, completed = long_inputs[5:]
                raw_cache = layer.indexer.raw_key_cache.key_cache
                ring_width = raw_cache.shape[2] if raw_cache.shape[1] == 1 else raw_cache.shape[1]
                raw_base = raw_page.flatten().repeat_interleave(query_width) * ring_width
                history_slots.copy_(raw_base[:, None] +
                                    (pos[:, None] - 3 + self._graph_ring_offsets) % ring_width)
                if self._prefix_graph_cache:
                    # Main and compressed KV share manager page IDs after layout validation.
                    # Even a masked write must stay off the reused, read-only prefix.
                    group_slots.copy_(main_slot // 4)
                else:
                    group_slots.copy_(group_rows.gather(1, (pos // 4).reshape(rows, query_width)).flatten())
                raw_slots.copy_(raw_base + pos % ring_width)
                visible.copy_((pos + 1) // 4)
                completed.copy_((pos + 1) % 4 == 0)
                if rows not in self._generic_replayed:
                    print("QWEN4_GENERIC_REPLAY", tokens, page, group_page, "requests", rows, flush=True)
                    self._generic_replayed.add(rows)
            else:
                raw_page.copy_(side.block_table[0, :1])
                if page!=1152 or group_page!=288:
                    raise ValueError("unexpected linear QSA page sizes")
        elif live and self._graph_qsa_layers and not NATIVE_DENSE:
            layer = self._graph_qsa_layers[0]
            main = metadata[layer.layer_name]
            side = metadata[layer.indexer.raw_key_cache.prefix]
            page = layer.kv_cache[0].shape[1]
            if int(batch.seq_lens_np[: batch.num_reqs].max()) > self._graph_arange.numel():
                raise ValueError("310P Qwen4 Decode ACLGraph exceeds the dense QSA budget")
            pos = side.logical_positions[:live].long().unsqueeze(1)
            req = side.token_to_req[:live].long()
            visible[:live].copy_(self._graph_arange <= pos)
            col = torch.minimum(self._graph_arange, pos)
            pages = main.block_table.index_select(0, req).gather(1, col // page)
            indices[:live].copy_(pages * page + col % page)
            slot[:live].copy_(main.slot_mapping[:live])
        for layer in self._graph_qsa_layers:
            if NATIVE_DENSE:
                metadata[layer.layer_name].qsa_310_native_graph_inputs = native_inputs
            elif long_inputs is None:
                metadata[layer.layer_name].qsa_310_graph_inputs = qsa_inputs
            else:
                metadata[layer.layer_name].qsa_310_long_graph_inputs = long_inputs
        ple_inputs = tuple(t[:rows] for t in self._graph_ple)
        conv_slot, initial, accepted_offset = ple_inputs
        for item in metadata.values():
            if not isinstance(item, PleShortConvAttentionMetadata):
                continue
            conv_slot.zero_()
            initial.zero_()
            accepted_offset.zero_()
            if not capture:
                if item.spec_state_indices_tensor is not None:
                    states = item.spec_state_indices_tensor[:rows].reshape(-1)
                    accepted = item.num_accepted_tokens[:rows]
                    accepted_offset[: accepted.numel()].copy_((accepted - 1).clamp(0, self._graph_query_len - 1))
                    initial[: states.numel()].fill_(True)
                else:
                    states = item.state_indices_tensor[:rows].reshape(-1)
                    flags = item.has_initial_states_d
                    if flags is None:
                        initial[: states.numel()].fill_(True)
                    else:
                        initial[: min(rows, flags.numel())].copy_(flags[:rows])
                conv_slot[: states.numel()].copy_(states.clamp_min(0))
                initial.logical_and_(conv_slot > 0)
            item.ple_310_graph_inputs = ple_inputs
        return metadata

    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is not None:
            return super()._prepare_ngram_context(input_batch, req_states)

        context = self.ngram_context
        num_reqs = input_batch.num_reqs
        self._ple_history_cpu = None
        context[num_reqs:].fill_(self.ngram_eos_token_id)
        if not num_reqs:
            return context

        # The 310P runner advances lengths and accepted token history on the
        # host. Read the same snapshot as input preparation, before replay.
        requests = input_batch.idx_mapping_np[:num_reqs]
        starts = input_batch.num_computed_tokens_np[:num_reqs]
        offsets = np.arange(-self.ngram_context_len, 0)
        indices = starts[:, None] + offsets
        history = req_states.all_token_ids.cpu[requests[:, None], np.maximum(indices, 0)]
        history.masked_fill_(torch.from_numpy(indices < 0), self.ngram_eos_token_id)
        self._ple_history_cpu = history
        context[:num_reqs].copy_(history)
        return context

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        hash_inputs = (
            input_batch.input_ids[: input_batch.num_tokens_after_padding],
            inputs.get("query_start_loc"),
            inputs.get("ngram_context"),
        )
        for layer in getattr(self, "_graph_ple_layers", ()):
            embedding = layer.ngram_embedding
            if embedding.use_310p_graph_rows:
                from .ple import ple_ngram_ids

                if layer not in self._ple_hash_constants_cpu:
                    # These checkpoint buffers are immutable during inference.
                    self._ple_hash_constants_cpu[layer] = tuple(
                        value.to("cpu", copy=True)
                        for value in (layer.layer_multipliers, layer.ngram_heads_vocab_sizes, layer.ngram_heads_offsets)
                    )
                if (
                    input_batch.pcp is None
                    and not getattr(input_batch, "is_dummy", False)
                    and not self.vllm_config.num_speculative_tokens
                    and input_batch.num_reqs == input_batch.num_tokens
                    and not input_batch.is_prefilling_np.any()
                    and self._ple_history_cpu is not None
                ):
                    # The sampler has already committed these IDs to the CPU
                    # request state. Device input preparation uses the same IDs.
                    tokens = torch.zeros(input_batch.num_tokens_after_padding, dtype=torch.int64)
                    tokens[: input_batch.num_reqs] = req_states.last_sampled_tokens_cpu[
                        input_batch.idx_mapping_np[: input_batch.num_reqs], 0
                    ]
                    history = self._ple_history_cpu
                    padding = self.ngram_context.shape[0] - history.shape[0]
                    if padding:
                        history = torch.nn.functional.pad(history, (0, 0, 0, padding), value=layer.eos_token_id)
                    hash_inputs = (tokens, torch.from_numpy(input_batch.query_start_loc_np), history)
                ids = ple_ngram_ids(
                    *hash_inputs,
                    *self._ple_hash_constants_cpu[layer],
                    layer.eos_token_id,
                    layer.heads_per_ngram,
                    return_cpu=True,
                )
                embedding.stage_310p_graph_rows(ids)
        return inputs
