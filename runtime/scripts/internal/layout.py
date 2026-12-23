# SPDX-License-Identifier: Apache-2.0
"""Discover packages without imports. Validate release plugins on the final mounts."""
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlsplit


def package_dir(module):
    spec = importlib.util.find_spec(module)
    if spec is None or not spec.origin:
        reason = "not found" if spec is None else "no __init__.py (namespace package)"
        raise ValueError(f"{module}: {reason}. Check the image, Python installation and PYTHONPATH")
    init = Path(spec.origin).resolve(strict=True)
    if init.name != "__init__.py" or not init.is_file() or init.parent.name != module:
        raise ValueError(f"{module}: unexpected package origin {init}")
    return init.parent


def check_release_package(package, entry_sha=None):
    # Resolve the extension with the container's interpreter, without importing
    # the NPU backend or assuming any particular Python version or CPU name.
    if entry_sha is not None and hashlib.sha256((package / "__init__.py").read_bytes()).hexdigest() != entry_sha:
        raise ValueError("Mounted vllm_ascend/__init__.py differs from the verified release package")
    spec = importlib.machinery.PathFinder.find_spec("vllm_ascend_C", [str(package)])
    if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise ValueError("No vllm_ascend_C extension for the container Python ABI")
    # Even a generic .so filename can hide a library for a different CPU.
    with open(sys.executable, "rb") as stream:
        python = stream.read(20)
    with open(spec.origin, "rb") as stream:
        extension = stream.read(20)
    if (len(extension) != 20 or extension[:4] != b"\x7fELF" or extension[4:6] != python[4:6]
            or extension[18:20] != python[18:20]):
        raise ValueError("vllm_ascend_C ELF architecture does not match the container Python")


def checkout(name, package, expected):
    # Editable installs may live in a src/ tree. For a wheel, look for the
    # corresponding local source checkout, still required for generated kernels.
    candidates = list(package.parents)
    try:
        metadata = importlib.metadata.distribution(name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        metadata = None
    if metadata:
        url = urlsplit(json.loads(metadata)["url"])
        if url.scheme == "file":
            candidates.append(Path(unquote(url.path)))
    candidates.append(Path("/vllm-workspace") / name)  # legacy build tree
    for path in candidates:
        if not (path / ".git").exists():
            continue
        actual = subprocess.check_output(
            ["git", "-C", str(path), "-c", f"safe.directory={path}", "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != expected:
            raise ValueError(f"{name}: expected {expected}, found {actual}")
        print(name, actual, package, file=sys.stderr)
        return path
    raise ValueError(f"{name}: missing Git checkout for {package}. Use the pinned image with build sources")


def kernel_dir(ascend):
    # A package may include multiple OPP vendors. Only use the one supplying
    # both GDN kernels. Never mount a replacement at an unused guessed path.
    kernels = ("chunk_fwd_o_vllm", "recurrent_gated_delta_rule_v310")
    paths = [p for p in (ascend / "_cann_ops_custom").glob("vendors/*/**/kernel/ascend310p")
             if all((p / name).is_dir() for name in kernels)]
    if len(paths) != 1:
        raise ValueError(f"Expected one 310P GDN kernel directory under {ascend}, found {len(paths)}")
    return paths[0]


def gdn_inputs(build, vendor, template, name):
    # The image can contain several variants of the same operator. Compile
    # only the ABI named by this profile's checked-in artifact list.
    entries = [Path(line.split()[1]) for line in template.read_text().splitlines()]
    files = [p for p in entries if p.parent == Path(name)]
    if (len(files) != 2 or {p.suffix for p in files} != {".o", ".json"}
            or files[0].stem != files[1].stem):
        raise ValueError(f"{template.name}: expected a matching GDN object and metadata pair for {name}")
    for rel in files:
        if not (vendor / rel).is_file():
            raise ValueError(f"Missing image GDN mount target: {rel}")
    stem = files[0].stem
    gen = build / "binary/ascend310p/gen"
    scripts = [p for p in gen.glob(f"*-{name}-*.sh") if stem in p.read_text()]
    if len(scripts) != 1:
        raise ValueError(f"Expected one GDN build script for {stem}, found {len(scripts)} in {gen}")
    return stem, scripts[0]


def image_revision(pins, profile, arch, image):
    docker = pins["docker"]
    digest = image.removeprefix(docker["repository"] + "@")
    if profile == "release":
        for snapshot in pins["release"]["snapshots"]:
            if arch in snapshot and digest in (snapshot["index"], snapshot[arch]):
                return snapshot["ascend_commit"]
    elif digest in (docker["image_id"], docker[f"{arch}_manifest"]):
        return pins["vllm-ascend"]["commit"]
    raise ValueError("Docker image ID mismatch")


def discover(pins, profile, arch, image):
    commit = image_revision(pins, profile, arch, image)
    vllm, ascend = package_dir("vllm"), package_dir("vllm_ascend")
    if profile == "release":
        check_release_package(ascend)
    checkout("vllm", vllm, pins["vllm"]["commit"])
    build = checkout("vllm-ascend", ascend, commit) / "csrc/build"
    if not (build / "binary/ascend310p/gen").is_dir():
        raise ValueError(f"Missing 310P compiler inputs under {build}")
    vendor = kernel_dir(ascend)
    for name in ("chunk_fwd_o_vllm", "recurrent_gated_delta_rule_v310"):
        gdn_inputs(build, vendor, Path("/pinned-artifacts.sha256"), name)
    return vllm, ascend, build, vendor


def check_release_plugins():
    # Match vLLM's entry point loader. Calling the returned hooks would start
    # backend initialization, which is outside this device-free check.
    required = {
        "ascend": "register",
        "ascend_kv_connector": "register_connector",
        "ascend_model": "register_model",
        "ascend_model_loader": "register_model_loader",
        "ascend_service_profiling": "register_service_profiling",
    }
    entries = importlib.metadata.distribution("vllm-ascend").entry_points
    plugins = {(ep.group, ep.name): ep for ep in entries}
    for name, attr in required.items():
        group = "vllm.platform_plugins" if name == "ascend" else "vllm.general_plugins"
        ep = plugins.get((group, name))
        if ep is None or (ep.module, ep.attr) != ("vllm_ascend", attr):
            raise ValueError(f"Missing or unexpected {group} entry for {name} in release image")
        try:
            hook = ep.load()
        except Exception as exc:
            raise ValueError(f"Cannot load {name} ({ep.value}): {exc}. "
                             "Check the release source and __init__.py, then rerun prepare.sh") from exc
        if not callable(hook):
            raise ValueError(f"Plugin {name} ({ep.value}) is not callable")
    print("Release plugin entry points OK (5/5)", file=sys.stderr)


def check_mounts(vllm, ascend, profile, entry_sha=None):
    for module, expected in (("vllm", vllm), ("vllm_ascend", ascend)):
        actual = package_dir(module)
        if actual != expected:
            raise ValueError(f"{module}: expected mount at {expected}, Python found {actual}")
    if profile == "release":
        if not entry_sha:
            raise ValueError("Missing verified release entry digest")
        check_release_package(ascend, entry_sha)
    model = vllm / "models/qwen4_exp/amd/model.py"
    if not model.is_file():
        raise ValueError(f"Missing model mount: {model}")
    vendor = kernel_dir(ascend)
    for line in Path("/qwen4-artifacts.sha256").read_text().splitlines():
        expected, rel = line.split()
        if rel.startswith(("chunk_fwd_o_vllm/", "recurrent_gated_delta_rule_v310/")):
            path = vendor / rel
        elif rel == "model.py":
            path = model
        else:
            path = Path("/") / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong mounted artifact: {rel}")
    if profile == "release":
        check_release_plugins()
        for path in ascend.rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")


if __name__ == "__main__":
    import tomllib

    try:
        if sys.argv[1] == "discover":
            with open("/versions.toml", "rb") as f:
                print(*discover(tomllib.load(f), *sys.argv[2:]), sep="\n")
        else:
            check_mounts(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Image layout ({sys.argv[1]}): {error}")
