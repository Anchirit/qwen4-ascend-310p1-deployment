# SPDX-License-Identifier: Apache-2.0
"""Prepare only the pinned release Python/YAML sources, never a moving branch."""
import argparse
from contextlib import closing
import http.client
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile

if __package__:
    from . import release
else:
    import release

HOST = "codeload.github.com"
MIB = 1024 * 1024
MAX_ARCHIVE = 128 * MIB


def ip(*args):
    return json.loads(subprocess.check_output(["ip", "-j", "-4", *args], text=True))


def direct_route():
    # Ordinary Linux routing only. Do not guess how to bypass a VPN or a
    # policy router. The caller can always supply verified local sources.
    if any(Path("/sys/class/net").glob("*/tun_flags")) or any(
        rule.get("table") not in ("local", "main", "default") for rule in ip("rule", "show")
    ):
        raise ValueError("Tunnel or policy routing detected")
    routes = ip("route", "show", "default")
    if len(routes) != 1 or not (Path("/sys/class/net") / routes[0]["dev"] / "device").exists():
        raise ValueError("Cannot identify a single physical default interface")
    dev = routes[0]["dev"]
    addresses = [item[4][0] for item in socket.getaddrinfo(HOST, 443, socket.AF_INET, socket.SOCK_STREAM)]
    if not addresses or not all(ipaddress.ip_address(a).is_global for a in addresses):
        raise ValueError("No public IPv4 address for the source archive")
    target = addresses[0]
    route, = ip("route", "get", target, "ipproto", "tcp", "dport", "443")
    if route.get("dev") != dev or not route.get("prefsrc"):
        raise ValueError("Archive route does not match the physical interface")
    return dev, route["prefsrc"], target


def download(commit, output):
    # A single TLS connection, no proxy configuration, redirects or retries.
    dev, source, target = direct_route()
    context = ssl.create_default_context()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(45)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, os.fsencode(dev) + b"\0")
        sock.bind((source, 0))
        sock.connect((target, 443))
        with closing(http.client.HTTPSConnection(HOST, timeout=45, context=context)) as conn:
            conn.sock = context.wrap_socket(sock, server_hostname=HOST)
            if conn.sock.getpeername()[0] != target or conn.sock.getsockname()[0] != source:
                raise ValueError("Archive connection changed route")
            conn.request("GET", f"/vllm-project/vllm-ascend/tar.gz/{commit}")
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"Source archive returned HTTP {response.status}")
                expected = response.length
                if expected is not None and expected > MAX_ARCHIVE:
                    raise ValueError("Source archive exceeds 128 MiB")
                while chunk := response.read(256 * 1024):
                    if output.tell() + len(chunk) > MAX_ARCHIVE:
                        raise ValueError("Source archive exceeds 128 MiB")
                    output.write(chunk)
                # HTTPResponse.read(size) can return EOF before Content-Length.
                if expected is not None and output.tell() != expected:
                    raise ValueError(f"Incomplete source archive: expected {expected} bytes, got {output.tell()}")


def unpack(archive, commit, dest):
    # Discard everything except the files consumed by release.prepare().
    # Never apply tar ownership, permissions or links to the host.
    prefix = (f"vllm-ascend-{commit}", "vllm_ascend")
    total = 0
    with tarfile.open(fileobj=archive, mode="r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe source archive path")
            if path.parts[:2] != prefix or member.isdir():
                continue
            if not member.isreg() or member.issparse():
                raise ValueError("Unexpected link or special file in source package")
            if path.suffix not in (".py", ".yaml"):
                continue
            total += member.size
            if member.size < 0 or total > 64 * MIB:
                raise ValueError("Invalid source size")
            output = dest.joinpath(*path.parts[1:])
            output.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def verify(root):
    package = root / "vllm_ascend"
    entry = package / "__init__.py"
    if not entry.is_file() or not entry.stat().st_size:
        raise ValueError(f"Missing or empty {entry}. Use the pinned upstream tree, not the overlay")
    paths = (p for p in release.files(package) if p.suffix in (".py", ".yaml"))
    release.verify(package, release.SOURCE_SHA, paths, stage="VLLM_ASCEND_SRC Python/YAML")


def prepare(commit, cache, explicit, offline):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Invalid vllm-ascend commit in versions.toml")
    if explicit or cache.exists() or cache.is_symlink():
        root = Path(explicit) if explicit else cache
        verify(root)
        return root
    if offline:
        raise ValueError("Offline mode: no local release source")
    cache.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching vllm-ascend {commit} directly from {HOST}", file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix=".source-") as tmp:
        stage = Path(tmp) / "source"
        with tempfile.TemporaryFile(dir=tmp) as archive:
            download(commit, archive)
            archive.seek(0)
            unpack(archive, commit, stage)
        verify(stage)
        if not cache.exists():
            stage.rename(cache)
        else:
            verify(cache)
    return cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("commit")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    cache = Path("build") / f"vllm-ascend-{args.commit[:9]}"
    try:
        root = prepare(args.commit, cache, os.getenv("VLLM_ASCEND_SRC"), args.offline)
        print(root.resolve(strict=True))
    except (ValueError, OSError, EOFError, tarfile.TarError, http.client.HTTPException,
            subprocess.CalledProcessError) as exc:
        sys.exit(f"Release source: {exc}. Set VLLM_ASCEND_SRC to the clean upstream "
                 f"{args.commit} checkout root. See docs/deployment.md#release-source")
