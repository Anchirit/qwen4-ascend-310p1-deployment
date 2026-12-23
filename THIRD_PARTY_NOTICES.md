# Third-party notices and acknowledgements

The single-chip deployment overlay adapts [JiaSalixYe/vllm-ascend-310p](https://github.com/JiaSalixYe/vllm-ascend-310p), which is based on [vLLM Ascend at 7cb14fdba](https://github.com/vllm-project/vllm-ascend/tree/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a). The [Apache License 2.0](LICENSES/Apache-2.0.txt) applies to the project subject to existing file-level notices. The original authors and maintainers do not endorse this distribution.

## Source and changes

- **vLLM Ascend contributors, including Huawei Technologies Co., Ltd.** This overlay modifies the 310P runner, cache handling, speculative decoding, Qwen4 model integration, router and attention paths. The upstream revision is pinned in [versions.toml](runtime/versions.toml). Source headers are retained.
- **[zheng9976](https://github.com/zheng9976) (patch author `_zheng_`)**. The Qwen4 registration, QSA, PLE, graph and GDN integration adapts [vLLM Ascend PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587). The local seven-patch snapshot starts at [9c64d1c5](https://github.com/zheng9976/vllm-ascend/commit/9c64d1c5e679a3209d4c74cf757aac221b42336e) and ends at [8ac01b9c](https://github.com/zheng9976/vllm-ascend/commit/8ac01b9c44c84dd53dac65223ef7297e6d7e7f05). Local changes include single-sequence page planning, sparse group selection, prefill partitioning, FP16 state rounding and MTP handoff. This branch is independent of later PR revisions.
- **vLLM contributors**. [Qwen4Exp AMD model at 62d4bc3c](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen4_exp/amd/model.py), Apache-2.0. Copyright contributors to the vLLM project. The [patch](runtime/patches/qwen4-mtp.patch) changes the MTP hidden-state handoff and TP2 prefill path in a temporary build tree.
- **[OpenSensor and contributors](https://github.com/opensensor/vllm-ascend)**. The 310P GDN causal mask implementation, WY preparation and QSA/NZ layout research informed the fixes and comparison tests. The reference snapshot was collected on 2026-12-12 without a verifiable Git revision. The GDN headers below retain their own license.
- **[Qwen](https://huggingface.co/Qwen) and [neusemi](https://huggingface.co/neusemi/Qwen4-35B-A3B-w8a8)**. Model and W8A8 checkpoint providers. The checkpoint, tokenizer, vendor SDK, drivers, containers and compiled kernels are not distributed here. Obtain them separately under their respective terms.

## BSD 3-Clause License

Applies to the modified arch20 headers under `csrc/moe/chunk_fwd_o_vllm/op_kernel/` in `gemm/kernel/gdn_fwd_o_kernel.hpp` and `epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp`. The changes align the causal mask writes and restrict the active lanes.

Copyright (c) 2026 Tianjin University, Ltd.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Optional P101 grouped matmul

The 310P tiling wrappers and replacement kernel sections in
[csrc/moe/prefill](runtime/csrc/moe/prefill) adapt the grouped matmul operator from
[CANN ops-transformer](https://atomgit.com/cann/ops-transformer/tree/026e530aebf4d77a41bf2eeb8d0dfff32d9ee6ce/gmm/quant_grouped_matmul_dequant).
Copyright (c) 2025 Huawei Technologies Co., Ltd. These files are covered by the
[CANN Open Software License Agreement Version 2.0](runtime/csrc/moe/prefill/LICENSE)
for systems with Huawei AI Processors. The build reads eight headers from a
separate checkout and modifies temporary copies of the epilogue and input
quantization stages. No vendor header checkout or device binary is included.
