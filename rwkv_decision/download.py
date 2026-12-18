"""Download and verify the public RWKV-7 G1l backbone, not the decision adapter."""

import argparse
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .files import BACKBONE, SHA256, sha256

HUB = "https://huggingface.co/BlinkDL/rwkv7-g1/resolve/c4a3198d18e5238a66e37974ffd828cfa18a9c62"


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
    parser.add_argument("--out", type=Path, default=BACKBONE.parent)
    args = parser.parse_args()
    fetch(f"{HUB}/{BACKBONE.name}", args.out / BACKBONE.name, SHA256[BACKBONE])
    print("Backbone ready. Supply a local PI adapter or train one as shown in the README.")


if __name__ == "__main__":
    main()
