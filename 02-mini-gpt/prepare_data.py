#!/usr/bin/env python3
"""
Build the Assignment 2 token sets from the Assignment 1 cleaned corpus.

The A1 corpus (1.03 GB, 300,835 documents, roughly 200M+ GPT-2 tokens) is far more than a
1-2 layer model can be trained on repeatedly on a laptop, so a fixed subset is drawn:

1. Index cleaned_corpus.jsonl: the byte offset and source of every line.
2. For each source (wikipedia / cc_news / fineweb), shuffle its documents with a fixed seed
   and take documents until that source's share of the training tokens, then of the
   validation tokens, is filled. Each source contributes 1/3 of each split, which keeps
   A1's domain balance, and every document lands in exactly one split.
3. Tokenize with the same GPT-2 tokenizer as A1 and append EOS after every document
   (A1's document-boundary convention). The last document of a quota is cut at the quota.
4. Save int32 streams train_tokens.pt / val_tokens.pt and data_summary.json, which lists the
   selected line numbers, token counts and SHA-256 hashes so the subset can be rebuilt/verified.

Usage:
    python prepare_data.py                       # defaults: 1.5M train / 150K val tokens
    python prepare_data.py --corpus /path/to/cleaned_corpus.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCES = ("wikipedia", "cc_news", "fineweb")
# A1 wrote every record with json.dumps, so each line starts with {"source": "<name>", ...
SOURCE_PREFIX = re.compile(rb'^\{"source": "([^"]+)"')


def resolve(path_str: str) -> Path:
    """Relative paths are interpreted relative to this script's folder."""
    path = Path(path_str)
    return path if path.is_absolute() else SCRIPT_DIR / path


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_corpus(path: Path) -> dict[str, list[tuple[int, int]]]:
    """Return {source: [(line_number, byte_offset), ...]} for every line of the JSONL corpus."""
    index: dict[str, list[tuple[int, int]]] = {}
    offset = 0
    with open(path, "rb") as f:
        for line_number, line in enumerate(f, start=1):
            match = SOURCE_PREFIX.match(line)
            source = match.group(1).decode() if match else json.loads(line)["source"]
            index.setdefault(source, []).append((line_number, offset))
            offset += len(line)
    return index


def split_evenly(total: int, parts: int) -> list[int]:
    """Split `total` into near-equal integers; the first parts absorb the remainder."""
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize a subset of the A1 corpus for Assignment 2")
    parser.add_argument("--corpus", default="../01-data-pipeline/assignment1_outputs/cleaned_corpus.jsonl",
                        help="A1 cleaned corpus (relative paths are relative to this script)")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--train-tokens", type=int, default=1_500_000)
    parser.add_argument("--val-tokens", type=int, default=150_000)
    parser.add_argument("--tokenizer", default="openai-community/gpt2", help="same tokenizer as A1")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus = resolve(args.corpus)
    out_dir = resolve(args.out_dir)
    if not corpus.exists():
        raise SystemExit(f"Corpus not found: {corpus}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_id = tokenizer.eos_token_id

    start_time = time.time()
    index = index_corpus(corpus)
    missing = [s for s in SOURCES if s not in index]
    if missing:
        raise SystemExit(f"Sources missing from corpus: {missing}")

    train_quota = dict(zip(SOURCES, split_evenly(args.train_tokens, len(SOURCES))))
    val_quota = dict(zip(SOURCES, split_evenly(args.val_tokens, len(SOURCES))))
    rng = random.Random(args.seed)

    streams: dict[str, list[int]] = {"train": [], "val": []}
    per_source: dict[str, dict] = {"train": {}, "val": {}}
    with open(corpus, "rb") as f:
        for source in SOURCES:
            documents = list(index[source])
            rng.shuffle(documents)
            cursor = 0   # moves forward only, so a document can never be used twice
            for split, quota in (("train", train_quota[source]), ("val", val_quota[source])):
                lines_taken: list[int] = []
                n_tokens, n_bytes = 0, 0
                while n_tokens < quota:
                    if cursor >= len(documents):
                        raise SystemExit(f"Not enough {source} documents for the requested quota")
                    line_number, offset = documents[cursor]
                    cursor += 1
                    f.seek(offset)
                    text = json.loads(f.readline())["text"]
                    # verbose=False: documents longer than GPT-2's 1024-token limit are expected here.
                    full = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"] + [eos_id]
                    ids = full[: quota - n_tokens]
                    streams[split].extend(ids)
                    n_tokens += len(ids)
                    # UTF-8 bytes of the text actually used (only the quota's last document is cut).
                    n_bytes += len((text if len(ids) == len(full) else tokenizer.decode(ids)).encode("utf-8"))
                    lines_taken.append(line_number)
                per_source[split][source] = {
                    "documents": len(lines_taken),
                    "tokens": n_tokens,
                    "text_bytes": n_bytes,
                    "line_numbers": sorted(lines_taken),
                }

    for source in SOURCES:
        overlap = set(per_source["train"][source]["line_numbers"]) & set(per_source["val"][source]["line_numbers"])
        assert not overlap, f"{source}: {len(overlap)} documents in both train and val"

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "val"):
        path = out_dir / f"{split}_tokens.pt"
        torch.save(torch.tensor(streams[split], dtype=torch.int32), path)
        splits[split] = {
            "file": path.name,
            "tokens": len(streams[split]),
            "sha256": sha256_of(path),
            "sources": per_source[split],
        }

    summary = {
        "description": "Token subset of the Assignment 1 cleaned corpus used to train the Assignment 2 mini-GPT",
        "corpus": {
            "path": args.corpus,
            "bytes": corpus.stat().st_size,
            "sha256": sha256_of(corpus),
            "documents": sum(len(v) for v in index.values()),
            "documents_per_source": {s: len(index[s]) for s in SOURCES},
        },
        "tokenizer": {"name": args.tokenizer, "vocab_size": tokenizer.vocab_size, "eos_token_id": eos_id},
        "document_boundary": "EOS token appended after every document",
        "sampling": "per source: shuffle documents (seed), fill 1/3 of the train quota, then 1/3 of the val quota",
        "seed": args.seed,
        "splits": splits,
        "elapsed_seconds": round(time.time() - start_time, 2),
    }
    with open(out_dir / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Corpus: {summary['corpus']['documents']:,} documents, {summary['corpus']['bytes'] / 1e9:.3f} GB")
    for split in ("train", "val"):
        parts = ", ".join(f"{s} {per_source[split][s]['tokens']:,} tok / {per_source[split][s]['documents']} docs"
                          for s in SOURCES)
        print(f"{split:5s}: {splits[split]['tokens']:,} tokens ({parts})")
    print(f"Wrote {out_dir} in {summary['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
