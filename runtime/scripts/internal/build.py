# SPDX-License-Identifier: Apache-2.0
"""Offline build inside the pinned native image, without an NPU."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

repo = Path('/src')
configs = repo / 'configs'
out = Path('/out')
work = Path('/tmp')


def check(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'{path}: unexpected SHA256 {actual}')
    print('verified', path.name, actual, flush=True)


def prepare_model():
    model = Path('vllm/models/qwen4_exp/amd/model.py')
    source = Path(os.environ['VLLM_PACKAGE']) / model.relative_to('vllm')
    check(source, 'e5e22870aa3efcbcdf2e2c996bc5f217d3e0a75a29986efce50d24e3445ae3b6')
    model.parent.mkdir(parents=True)
    shutil.copyfile(source, model)
    subprocess.run(['git', 'apply', str(repo / 'patches/qwen4-mtp.patch')], check=True)
    check(model, 'ec99403d092a673000e48c0adad2a7c2f37a8fe82ac09c18ca28921a8d375a50')
    shutil.copyfile(model, out / 'model.py')
    for rel in (configs / 'mounts.txt').read_text().splitlines():
        path = repo / rel
        for file in path.rglob('*.py') if path.is_dir() else [path]:
            compile(file.read_bytes(), str(file), 'exec')


def compile_kernel(src, flags, obj):
    root = Path(os.environ['ASCEND_HOME_PATH'])
    tik = root / 'compiler/tikcpp/tikcfw'
    subprocess.run(['ccec', *flags, '-xcce', '-O2', '-std=c++17', '--cce-aicore-only',
                    '--cce-aicore-arch=dav-m200', '-I'+str(tik), '-I'+str(tik/'impl'),
                    '-I'+str(tik/'interface'), '-I'+str(root/'include'), '--cce-mask-opt',
                    '-mllvm', '-cce-aicore-fp-ceiling=2', '-mllvm', '-cce-aicore-record-overflow=false',
                    '-mllvm', '-cce-aicore-mask-opt=false', '-c', src, '-o', 'hc.rel'], check=True)
    subprocess.run(['ld.lld', '-m', 'aicorelinux', '-Ttext=0', 'hc.rel', '-static', '-o', 'hc.o'], check=True)
    shutil.copyfile('hc.o', out / 'hc' / obj)


def build_hc():
    for batch in (False, True):
        for part in ('gate', 'square', 'affine'):
            src = '/hc/hc.cpp' if part == 'gate' else '/hc/split.cpp'
            if part != "gate" and not batch:
                src = "/hc/decode/split.cpp"
            name = ('batch_' if batch else '') + part
            obj = 'hc4.o' if name == 'gate' else name + '.o'
            flags = (['-DHC_AFFINE'] if part == 'affine' else []) + (['-DHC_BATCH'] if batch else [])
            compile_kernel(src, flags, obj)
    # CCEC embeds the source basename in the ELF symbol table.
    for source, name in (("pv", "pv49"), ("pipe", "pipe53"), ("wy", "wy54"),
                         ("conv", "conv66"), ("row", "row80"), ("score", "score83")):
        compile_kernel(str(repo / "csrc/prefill" / (source + ".cpp")), [], name + ".o")


def build_moe():
    src = repo / "csrc/moe/prefill"
    for line in (src / "headers.sha256").read_text().splitlines():
        digest, name = line.split()
        shutil.copyfile(Path("/gmm98") / name, work / name)
        check(work / name, digest)

    def replace_section(header, start, end, fragment):
        path = work / ("quant_grouped_matmul_dequant_phase_" + header + ".h")
        text = path.read_text()
        left = text.index(start)
        right = text.index(end, left)
        path.write_text(text[:left] + (src / fragment).read_text() + text[right:])

    replace_section("mm", "    // NZ->ND scatter", "    // ---- MTE3: UB -> GM", "epilogue.inc")
    shutil.copyfile(src / "down.cpp", work / "down.cpp")
    compile_kernel(str(work / "down.cpp"), [], "down98.o")
    replace_section("x", "    // Per-row single-rounding DynamicQuant", "\n}", "quant.inc")
    shutil.copyfile(src / "up.cpp", work / "up.cpp")
    compile_kernel(str(work / "up.cpp"), [], "up100.o")


def cann_devlib(root):
    # Prefer CANN's native symlink. Some images only provide the machine-specific path.
    machine = platform.machine()
    native = {"arm64": "aarch64", "amd64": "x86_64"}.get(machine, machine)
    for path in (root / "devlib", root / f"{native}-linux" / "devlib", root / f"{machine}-linux" / "devlib"):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"Missing native CANN devlib under {root}")


def build_gdn(name, source, headers):
    from layout import gdn_inputs
    stem, script = gdn_inputs(base, Path(os.environ["GDN_VENDOR"]), configs / manifest, name)
    src = work / 'src' / name
    shutil.copytree(binary / 'src' / name, src)
    for rel in headers:
        shutil.copyfile(repo / 'csrc' / source / name / 'op_kernel' / rel, src / 'op_kernel' / rel)
    dest = work / 'bin' / name
    dest.mkdir(parents=True)
    env = dict(os.environ, HI_PYTHON='python3', TILINGKEY_PAR_COMPILE='1', BIN_FILENAME_HASHED='1',
               ASCEND_CUSTOM_OPP_PATH=str(base/'custom'))
    devlib = cann_devlib(Path(env["ASCEND_HOME_PATH"]))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (env.get("LD_LIBRARY_PATH"), str(devlib))))
    subprocess.run(['bash', script, src/(stem.split('_')[0]+'.py'), dest], env=env, check=True)
    meta = dest / (stem + '.json')
    data = json.loads(meta.read_text())
    obj = dest / (stem + '.o')
    check(obj, data['sha256'])
    data['filePath'] = f'ascend310p/bin/{name}/{meta.name}'
    folder = out / name
    folder.mkdir()
    (folder / meta.name).write_text(json.dumps(data, sort_keys=True))
    shutil.copyfile(obj, folder / obj.name)


if __name__ == '__main__':
    base = Path(os.environ["ASCEND_BUILD"])
    binary = base / "binary/ascend310p"
    manifest = "artifacts-release.sha256" if os.getenv("BUILD_RELEASE") == "1" else "artifacts.sha256"
    os.chdir(work)
    if os.getenv("BUILD_RELEASE") == "1":
        from release import prepare
        prepare(Path("/upstream"), Path(os.environ["ASCEND_PACKAGE"]), out / "ascend")
    prepare_model()
    shutil.copytree('/hc', out / 'hc')
    build_hc()
    if os.getenv("BUILD_MOE") == "1":
        build_moe()
    shutil.copytree(binary/'src/ascendc/common', work/'src/ascendc/common')
    build_gdn('chunk_fwd_o_vllm', 'moe',
              ['arch20/gemm/kernel/gdn_fwd_o_kernel.hpp',
               'arch20/epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp'])
    build_gdn('recurrent_gated_delta_rule_v310', 'attention', ['recurrent_gated_delta_rule_v310.h'])
    manifests = [manifest]
    if os.getenv("BUILD_MOE") == "1":
        manifests.append("moe.sha256")
    for name in manifests:
        if os.environ["BUILD_ARCH"] == "arm64":
            from artifacts import verify_arm
            template = configs / name
            image = os.environ["BUILD_IMAGE"]
            verify_arm(out, template, image, create=True)
            if os.getenv("COMPARE_BUILD") == "1":
                previous = Path("/first")
                verify_arm(previous, template, image)
                inventory = "arm64-" + name
                first = (previous / inventory).read_text().splitlines()
                second = (out / inventory).read_text().splitlines()
                changed = [line.split()[1] for line in second if line not in first]
                if changed:
                    raise ValueError(f"ARM64 independent builds disagree: {', '.join(changed)}")
        else:
            for line in (configs / name).read_text().splitlines():
                digest, path = line.split()
                check(out / path, digest)
