# SPDX-License-Identifier: Apache-2.0
"""One immutable routing decision shared by model imports, cache allocation and MTP."""
import os

TP = int(os.getenv("QWEN4_TP", "2"))
PATH = os.getenv("QWEN4_PATH", "tp2" if TP == 2 else "generic")
if TP < 1 or PATH not in ("tp2", "generic") or (PATH == "tp2" and TP != 2):
    raise ValueError("Invalid 310P Qwen4 execution path")
OPTIMIZED = PATH == "tp2"
MULTI_GRAPH = PATH == "generic" and os.getenv("QWEN4_MULTI_GRAPH") == "1"
COMPACT_STATE = PATH == "generic" and TP == 1 and os.getenv("QWEN4_COMPACT_STATE") == "1"
NATIVE_DENSE = PATH == "generic" and TP == 1 and os.getenv("QWEN4_NATIVE_DENSE") == "1"
NATIVE_SPARSE = PATH == "generic" and TP == 1 and os.getenv("QWEN4_NATIVE_SPARSE") == "1"
NATIVE_BLOCK_SIZE = 64
NATIVE_MANAGER_PAGE = 1152
