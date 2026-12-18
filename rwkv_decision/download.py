"""Fetch the pinned G1l backbone and PI-64k adapter, verifying both before use."""

import argparse
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .files import ADAPTER, BACKBONE, INITIALIZER, SHA256, sha256

HUB = "https://huggingface.co/BlinkDL/rwkv7-g1/resolve/c4a3198d18e5238a66e37974ffd828cfa18a9c62"
RELEASE = "https://github.com/howard-hou/RWKV-Decision/releases/download/v1.0.0"


def fetch(url: str, dest: Path, digest: str) -> None:
    if dest.exists():
        if sha256(dest) != digest:
            raise ValueError(f"SHA-256 mismatch; refusing to overwrite {dest}")
        print(f"Verified {dest}")
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    print(f"Downloading {dest}", flush=True)
    tmp = NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".partial")
    path = Path(tmp.name)
    try:
        with tmp:
            with urlopen(url, timeout=90) as response:
                shutil.copyfileobj(response, tmp, length=1024 * 1024)
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {dest.name}")
        path.replace(dest)
    finally:
        path.unlink(missing_ok=True)
    print(f"Verified {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true", help="Also fetch the DS08 initializer")
    parser.add_argument("--out", type=Path, default=BACKBONE.parent)
    args = parser.parse_args()
    files = [ADAPTER, BACKBONE]
    if args.training:
        files.append(INITIALIZER)
    for asset in files:
        base = HUB if asset == BACKBONE else RELEASE
        fetch(f"{base}/{asset.name}", args.out / asset.name, SHA256[asset])


if __name__ == "__main__":
    main()
