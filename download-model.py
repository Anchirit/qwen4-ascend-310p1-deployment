#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download and verify the pinned Qwen4 W8A8 model files."""

import argparse
import hashlib
from pathlib import Path
import subprocess
from urllib.parse import urlencode


CONFIG = Path(__file__).resolve().parent / "runtime" / "configs"
MODEL_API = "https://www.modelscope.cn/api/v1/models/neusemi/Qwen4-35B-A3B-w8a8/repo"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files():
    for line in (CONFIG / "model.sha256").read_text().splitlines():
        expected, name = line.split()
        yield name, None, expected
    for line in (CONFIG / "weights.tsv").read_text().splitlines():
        name, size, expected = line.split()
        yield name, int(size), expected


def verify(path, size, expected):
    return (size is None or path.stat().st_size == size) and sha256(path) == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    for name, size, expected in files():
        target = args.model_dir / name
        if target.exists():
            if not verify(target, size, expected):
                raise SystemExit(f"Existing file does not match the pin: {target}")
            print(f"Verified {name}", flush=True)
            continue
        partial = target.with_name(name + ".partial")
        if not partial.exists() or not verify(partial, size, expected):
            url = MODEL_API + "?" + urlencode({"Revision": "master", "FilePath": name})
            print(f"Downloading {name}", flush=True)
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "15",
                 "--continue-at", "-", "--output", str(partial), url], check=True,
            )
            if not verify(partial, size, expected):
                raise SystemExit(f"Downloaded file does not match the pin: {partial}")
        partial.rename(target)
    print(f"Model files verified in {args.model_dir}")


if __name__ == "__main__":
    main()
