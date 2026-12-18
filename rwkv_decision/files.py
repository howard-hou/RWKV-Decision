"""Local files shared by inference, training and scoring."""

import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

BACKBONE = Path("weights/rwkv7-g1l-1.5b-20261031-ctx34304.pth")
ADAPTER = Path("weights/rwkv7-v2-h1-pi-64k.safetensors")
INITIALIZER = Path("weights/ds08-init.safetensors")

SHA256 = {
    BACKBONE: "b0753acefe6c9ea0b4e2e9d60a3c2faa76d712a1d607db187301aae13dadff41",
    ADAPTER: "df717541d48b5cacc2b3ab99ee7996a0ce6bfd876fe161fae21bfd5f5ea67e54",
    INITIALIZER: "63fd65f4d68858b738478ef75e5498638a24d2e1436427a924405bcc0227701d",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row
