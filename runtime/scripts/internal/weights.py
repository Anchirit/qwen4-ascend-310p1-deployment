# SPDX-License-Identifier: Apache-2.0
"""Match the known W8A8 snapshot without contacting a model hub."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("--size-only", action="store_true")
parser.add_argument("--tp", type=int, help="check tensor parallel sharding before launch")
parser.add_argument("--max-model-len", type=int)
args = parser.parse_args()
if args.tp is not None:
    tp = args.tp
    if tp < 1:
        parser.error("Tensor parallel degree must be positive")
    config = json.loads((args.model / "config.json").read_text())
    text = config.get("text_config", config)
    if args.max_model_len is not None and not 1 <= args.max_model_len <= text["max_position_embeddings"]:
        parser.error(f"Requested context exceeds model position range (1..{text['max_position_embeddings']})")
    for field in ("num_attention_heads", "linear_num_key_heads", "linear_num_value_heads",
                  "moe_intermediate_size", "shared_expert_intermediate_size"):
        if text[field] % tp:
            parser.error(f"{field}={text[field]} cannot be split across TP{tp}")
    # vLLM shards KV heads when possible and replicates whole heads otherwise.
    kv = text["num_key_value_heads"]
    if max(kv, tp) % min(kv, tp):
        parser.error(f"{kv} KV heads cannot be sharded or replicated across TP{tp}")

manifest = Path(__file__).resolve().parents[2] / "configs/weights.tsv"
rows = manifest.read_text().splitlines()
if len(rows) != 21:
    raise SystemExit("Expected 21 entries in weights.tsv")
for n, row in enumerate(rows, 1):
    name, size, expected = row.split()
    if name != f"quant_model_weights-{n:05d}-of-00021.safetensors":
        raise SystemExit(f"Unexpected shard name at row {n}")
    path = args.model / name
    if not path.is_file() or path.stat().st_size != int(size):
        raise SystemExit(f"Missing or wrong size: {name}")
    if not args.size_only:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
        print(f"Verified shard {n}/21", flush=True)
