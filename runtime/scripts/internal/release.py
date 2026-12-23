# SPDX-License-Identifier: Apache-2.0
"""Use the pinned Ascend Python frontend with the release image's compiled extensions."""
import hashlib
import platform
import shutil
import sys
from pathlib import Path

# Sorted paths, NUL and SHA-256 per file. Pin the runtime sources, not a branch name.
SOURCE_SHA = "8dbf4a68348bfdf12d151249332e1eacd15440760c1a23a3c157a82d9ed8ca24"
# Pinned source plus empty mount points, excluding the image-specific files below.
FRONTEND_SHA = "cd07dc2355e30ea794b2bca3e3057239af7c00cf571e74dbd27f18c97fad4efd"
AMD64_PACKAGE_SHA = "8aa5ef568e5f8b6376700d68fb4a546de85662978e6526f4fb028c4044603f88"


def files(root, *, image=False):
    for path in sorted(root.rglob("*")):
        # copytree dereferences library links in the pinned image only.
        if path.is_symlink() and not (image and path.is_file()):
            raise ValueError(f"Unexpected symlink: {path}")
        if path.is_file():
            yield path.relative_to(root)


def tree_sha(root, paths):
    digest = hashlib.sha256()
    for rel in paths:
        digest.update(rel.as_posix().encode() + b"\0" + hashlib.sha256((root / rel).read_bytes()).digest())
    return digest.hexdigest()


def verify(root, expected, paths=None, *, stage="package"):
    actual = tree_sha(root, files(root) if paths is None else paths)
    if actual != expected:
        raise ValueError(f"{stage} SHA256 mismatch: expected {expected}, found {actual}")


def from_image(rel):
    return (rel.parts[0] == "_cann_ops_custom" or
            (len(rel.parts) == 1 and (rel.suffix == ".so" or rel.name in ("_build_info.py", "_version.py"))))


def verify_package(root, installed=None):
    # A single package digest would reject the native extensions on other CPUs.
    entry = root / "__init__.py"
    if root.is_symlink() or entry.is_symlink() or not entry.is_file() or not entry.stat().st_size:
        raise ValueError(f"Missing or invalid release package entry ascend/__init__.py at {entry}. "
                         "Rebuild using QWEN4_IMAGE=release")
    paths = list(files(root))
    verify(root, FRONTEND_SHA, (p for p in paths if not from_image(p)), stage="release Python frontend")
    if platform.machine() in ("x86_64", "amd64"):
        verify(root, AMD64_PACKAGE_SHA)
    if installed is not None:
        # Compare the entire image-owned subset against the unmodified pinned image.
        native = [p for p in paths if from_image(p)]
        original = [p for p in files(installed, image=True) if from_image(p)]
        if not any(p.name.startswith("vllm_ascend_C.") and p.suffix == ".so" for p in original):
            raise ValueError("Missing vLLM-Ascend extension in release image")
        verify(root, tree_sha(installed, original), native, stage="release native extensions")


def prepare(source, installed, dest):
    # Build in /out. No in-place edits to either the image or the user's checkout.
    for rel in files(source):
        if rel.suffix in (".py", ".yaml"):
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / rel, dest / rel)
    verify(dest, SOURCE_SHA, stage="VLLM_ASCEND_SRC Python/YAML")
    for name in ("_build_info.py", "_version.py"):
        shutil.copyfile(installed / name, dest / name)
    for lib in installed.glob("*.so"):
        shutil.copyfile(lib, dest / lib.name)
    shutil.copytree(installed / "_cann_ops_custom", dest / "_cann_ops_custom")
    # runc needs mount points inside the read-only parent bind.
    configs = Path(__file__).resolve().parents[2] / "configs"
    for name in (configs / "mounts.txt").read_text().splitlines():
        target = dest / Path(name).relative_to("vllm_ascend")
        if target.suffix == ".py":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=True)
        else:
            target.mkdir(parents=True, exist_ok=True)
    verify_package(dest, installed)


if __name__ == "__main__":
    try:
        verify_package(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else None)
    except (ValueError, OSError) as error:
        sys.exit(f"Release package check: {error}")
