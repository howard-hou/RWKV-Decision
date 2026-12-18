"""Rebuild the retrieval split using row and passage offsets, not redistributed text."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from ..download import fetch
from ..files import records

HUB = "https://huggingface.co/datasets/"
SOURCES = {
    "squad": (
        "squad.json",
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
        "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    ),
    "musique": (
        "musique.jsonl",
        HUB + "bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/"
        "musique_ans_v1.0_train.jsonl",
        "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    ),
    "hotpot": (
        "hotpot.parquet",
        HUB + "hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/"
        "distractor/train-00000-of-00002.parquet",
        "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    ),
    "marco": (
        "marco.parquet",
        HUB + "microsoft/ms_marco/resolve/a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a/"
        "v2.1/train-00000-of-00007.parquet",
        "c92b58a2f53fbbe3cb6a24dadeafaaa7c0cf6f231eb99b95910d6b339812cffc",
    ),
}


def candidates(source: str, path: Path) -> Iterator[tuple[str, list[tuple[str, str, int]]]]:
    """Yield questions and (title, passage, support) tuples in original source order."""
    if source == "squad":
        for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
            title = article["title"].replace("_", " ")
            paragraphs = article["paragraphs"]
            for i, paragraph in enumerate(paragraphs):
                options = [(title, p["context"], int(i == j)) for j, p in enumerate(paragraphs)]
                for qa in paragraph["qas"]:
                    if not qa["is_impossible"]:
                        yield qa["question"], options
        return
    if source == "musique":
        for row in records(path):
            yield (
                row["question"],
                [
                    (p["title"], p["paragraph_text"], int(p["is_supporting"]))
                    for p in row["paragraphs"]
                ],
            )
        return
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            if source == "hotpot":
                gold = set(row["supporting_facts"]["title"])
                ctx = row["context"]
                yield (
                    row["question"],
                    [
                        (t, "".join(s), int(t in gold))
                        for t, s in zip(ctx["title"], ctx["sentences"], strict=True)
                    ],
                )
            else:
                p = row["passages"]
                yield (
                    row["query"],
                    [
                        ("", s, int(y))
                        for s, y in zip(p["passage_text"], p["is_selected"], strict=True)
                    ],
                )


def rebuild(index: list[dict], directory: Path) -> list[dict]:
    found = {}
    for source, (name, url, digest) in SOURCES.items():
        path = directory / name
        fetch(url, path, digest)
        wanted = {r["row"]: r["columns"] for r in index if r["source"] == source}
        for i, (query, options) in enumerate(candidates(source, path)):
            if i not in wanted:
                continue
            selected = [options[j] for j in wanted.pop(i)]
            titles, docs, labels = zip(*selected, strict=True)
            found[source, i] = {
                "src": source,
                "q": query,
                "titles": titles,
                "docs": docs,
                "y": labels,
            }
            if not wanted:
                break
        if wanted:
            raise ValueError(f"Missing source rows: {source}")
    return [found[r["source"], r["row"]] for r in index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--index", type=Path, default=Path("results/records/retrieval_index.jsonl"))
    args = parser.parse_args()
    rows = rebuild(list(records(args.index)), args.out / "sources")
    dest = args.out / "retrieval.jsonl"
    with dest.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    print(f"{len(rows)} retrieval groups: {dest}")


if __name__ == "__main__":
    main()
