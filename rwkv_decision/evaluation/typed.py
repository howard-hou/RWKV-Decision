"""Fetch the public Typed Decisions test split and extract the Choice questions."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from ..download import fetch

URL = (
    "https://huggingface.co/datasets/LocalLLaMA/typed-decisions/resolve/"
    "267985c06b65aaebae17b65a277b276fb58a80ab/all/test-00000-of-00001.parquet"
)
DIGEST = "4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    path = args.out / "typed-decisions.parquet"
    fetch(URL, path, DIGEST)
    cases = []
    for row in pq.read_table(path).to_pylist():
        gold = json.loads(row["gold"])
        questions = {
            k: {**q, "target": gold[k]["label"]}
            for k, q in json.loads(row["questions"]).items()
            if q["type"] == "choice"
        }
        cases.append(
            {"case_id": row["id"], "state": json.loads(row["state"]), "questions": questions}
        )
    if len(cases) != 400 or sum(len(c["questions"]) for c in cases) != 600:
        raise ValueError("Unexpected Typed split")
    dest = args.out / "typed.jsonl"
    with dest.open("w", encoding="utf-8") as output:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False), file=output)
    print(f"400 requests / 600 Choice questions: {dest}")


if __name__ == "__main__":
    main()
