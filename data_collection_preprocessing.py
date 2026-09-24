#!/usr/bin/env python3
"""
Assignment 1: Data Collection and Preprocessing for Foundation Model Pre-Training

This script implements the complete required pipeline:
1. Streams public text datasets from multiple domains.
2. Collects >= 1 GB of raw UTF-8 text by default.
3. Cleans and normalizes text.
4. Removes short/low-quality and duplicate documents.
5. Tokenizes with a transformer-compatible GPT-2 tokenizer.
6. Chunks long sequences to a configurable block size.
7. Exposes a custom PyTorch IterableDataset + DataLoader with buffered shuffling.
8. Saves 5-10 sample tokenized blocks to sample_dataset.pt.
9. Writes reproducibility statistics to run_summary.json.

Designed to be run without source-code modification. Configuration is via CLI arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


# -----------------------------------------------------------------------------
# Constants / dataset definitions
# -----------------------------------------------------------------------------

DECIMAL_GB = 1_000_000_000

# The three sources intentionally cover different domains required by the brief.
DATA_SOURCES = [
    {
        "name": "wikipedia",
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.en",
        "split": "train",
        "text_field": "text",
        "domain": "encyclopedic",
        "target_fraction": 0.34,
    },
    {
        "name": "cc_news",
        "dataset": "vblagoje/cc_news",
        "config": None,
        "split": "train",
        "text_field": "text",
        "domain": "news",
        "target_fraction": 0.33,
    },
    {
        "name": "fineweb",
        "dataset": "HuggingFaceFW/fineweb",
        "config": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "domain": "general_web",
        "target_fraction": 0.33,
    },
]


# -----------------------------------------------------------------------------
# Utility data classes
# -----------------------------------------------------------------------------

@dataclass
class SourceStats:
    name: str
    domain: str
    target_raw_bytes: int = 0
    raw_bytes_seen: int = 0
    raw_documents_seen: int = 0
    kept_documents: int = 0
    kept_clean_bytes: int = 0
    removed_short: int = 0
    removed_duplicate: int = 0
    removed_empty: int = 0


@dataclass
class RunConfig:
    target_gb: float
    min_words: int
    block_size: int
    batch_size: int
    sample_blocks: int
    tokenizer_name: str
    shuffle_buffer: int
    seed: int
    output_dir: str


# -----------------------------------------------------------------------------
# Dependency checks
# -----------------------------------------------------------------------------

def require_dependencies() -> None:
    missing = []
    for module_name, pip_name in [
        ("datasets", "datasets"),
        ("transformers", "transformers"),
        ("torch", "torch"),
        ("tqdm", "tqdm"),
    ]:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(pip_name)

    if missing:
        joined = " ".join(missing)
        raise SystemExit(
            "Missing required packages: " + ", ".join(missing) + "\n"
            "Install them with:\n"
            f"  python -m pip install {joined}\n"
            "or simply:\n"
            "  python -m pip install -r requirements.txt"
        )


# -----------------------------------------------------------------------------
# Cleaning / normalization
# -----------------------------------------------------------------------------

_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
_RE_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^\)]+\)")
_RE_REF_MARKER = re.compile(r"\[(?:citation needed|edit|\d{1,4})\]", re.IGNORECASE)
_RE_CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_SYMBOL_RUN = re.compile(r"([=_*~#|<>])\1{2,}")


def clean_text(text: str) -> str:
    """Normalize a raw document while preserving useful linguistic punctuation."""
    if not isinstance(text, str):
        return ""

    # Decode entities such as &amp; and normalize Unicode representation.
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)

    # Remove common web / markdown artifacts.
    text = _RE_MARKDOWN_IMAGE.sub(" ", text)
    text = _RE_MARKDOWN_LINK.sub(r"\1", text)
    text = _RE_HTML_TAG.sub(" ", text)
    text = _RE_REF_MARKER.sub(" ", text)

    # Remove non-printing controls and long runs of markup-like symbols.
    text = _RE_CONTROL.sub(" ", text)
    text = _RE_SYMBOL_RUN.sub(" ", text)

    # Assignment explicitly asks for lowercase normalization.
    text = text.lower()

    # Collapse all whitespace to one space and strip edges.
    text = _RE_WHITESPACE.sub(" ", text).strip()
    return text


def word_count(text: str) -> int:
    return len(text.split())


def document_fingerprint(text: str) -> bytes:
    """Compact exact-dedup hash; 128-bit BLAKE2 is sufficient for this assignment."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


# -----------------------------------------------------------------------------
# Dataset collection
# -----------------------------------------------------------------------------

def _load_streaming_dataset(source: Dict):
    from datasets import load_dataset

    kwargs = {
        "path": source["dataset"],
        "split": source["split"],
        "streaming": True,
    }
    if source.get("config"):
        kwargs["name"] = source["config"]

    return load_dataset(**kwargs)


def collect_clean_corpus(
    output_jsonl: Path,
    target_bytes: int,
    min_words: int,
    seed: int,
) -> Tuple[Dict[str, SourceStats], Dict[str, int]]:
    """
    Stream raw datasets, count pre-cleaning UTF-8 bytes, clean/filter/deduplicate,
    and write cleaned documents to JSONL. No full corpus is held in memory.
    """
    from tqdm import tqdm

    random.seed(seed)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Allocate per-domain quotas. The total equals target_bytes (mod rounding).
    remaining = target_bytes
    quotas: Dict[str, int] = {}
    for i, src in enumerate(DATA_SOURCES):
        if i == len(DATA_SOURCES) - 1:
            q = remaining
        else:
            q = int(target_bytes * src["target_fraction"])
            remaining -= q
        quotas[src["name"]] = q

    stats: Dict[str, SourceStats] = {
        src["name"]: SourceStats(
            name=src["name"],
            domain=src["domain"],
            target_raw_bytes=quotas[src["name"]],
        )
        for src in DATA_SOURCES
    }

    seen_hashes: set[bytes] = set()
    # Pre-populate every counter so zero-count outcomes are still recorded in
    # run_summary.json and can be printed without missing-key errors.
    global_stats = defaultdict(
        int,
        {
            "raw_documents_seen": 0,
            "raw_bytes_seen": 0,
            "kept_documents": 0,
            "kept_clean_bytes": 0,
            "removed_short": 0,
            "removed_duplicate": 0,
            "removed_empty": 0,
        },
    )

    with output_jsonl.open("w", encoding="utf-8") as out:
        for source in DATA_SOURCES:
            s = stats[source["name"]]
            print(
                f"\n[COLLECT] {source['name']} ({source['domain']}) "
                f"target={s.target_raw_bytes / 1e6:.1f} MB"
            )

            try:
                stream = _load_streaming_dataset(source)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load {source['dataset']} "
                    f"config={source.get('config')!r}. "
                    "Check internet access and installed datasets version."
                ) from exc

            progress = tqdm(
                total=s.target_raw_bytes,
                unit="B",
                unit_scale=True,
                desc=source["name"],
            )

            for row in stream:
                raw = row.get(source["text_field"], "")
                if not isinstance(raw, str):
                    raw = str(raw) if raw is not None else ""

                raw_bytes = len(raw.encode("utf-8", errors="ignore"))
                s.raw_documents_seen += 1
                s.raw_bytes_seen += raw_bytes
                global_stats["raw_documents_seen"] += 1
                global_stats["raw_bytes_seen"] += raw_bytes
                progress.update(raw_bytes)

                cleaned = clean_text(raw)
                if not cleaned:
                    s.removed_empty += 1
                    global_stats["removed_empty"] += 1
                elif word_count(cleaned) < min_words:
                    s.removed_short += 1
                    global_stats["removed_short"] += 1
                else:
                    fp = document_fingerprint(cleaned)
                    if fp in seen_hashes:
                        s.removed_duplicate += 1
                        global_stats["removed_duplicate"] += 1
                    else:
                        seen_hashes.add(fp)
                        clean_bytes = len(cleaned.encode("utf-8"))
                        record = {
                            "source": source["name"],
                            "domain": source["domain"],
                            "text": cleaned,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        s.kept_documents += 1
                        s.kept_clean_bytes += clean_bytes
                        global_stats["kept_documents"] += 1
                        global_stats["kept_clean_bytes"] += clean_bytes

                # Quota is measured on RAW text, per assignment wording.
                if s.raw_bytes_seen >= s.target_raw_bytes:
                    break

            progress.close()

            if s.raw_bytes_seen < s.target_raw_bytes:
                raise RuntimeError(
                    f"Source {source['name']} ended before its target quota. "
                    f"Collected {s.raw_bytes_seen / 1e6:.1f} MB but expected "
                    f"{s.target_raw_bytes / 1e6:.1f} MB."
                )

    if global_stats["raw_bytes_seen"] < target_bytes:
        raise RuntimeError(
            "Total raw text did not reach the requested threshold: "
            f"{global_stats['raw_bytes_seen']} < {target_bytes} bytes"
        )

    return stats, dict(global_stats)


# -----------------------------------------------------------------------------
# Tokenization + custom streaming dataset
# -----------------------------------------------------------------------------

def load_tokenizer(tokenizer_name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    # GPT-2 has no pad token by default. Reusing EOS is a conventional choice
    # for batching; labels on padded positions are masked to -100 below.
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token nor eos_token.")
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


class StreamingTokenDataset:
    """
    Factory/wrapper that returns a torch IterableDataset instance.

    Keeping torch import inside the constructor makes dependency errors easier to
    diagnose and allows this source file to be syntax-checked without torch.
    """

    def __new__(
        cls,
        jsonl_path: Path,
        tokenizer,
        block_size: int,
        shuffle_buffer: int,
        seed: int,
        source_filter: Optional[str] = None,
    ):
        import torch
        from torch.utils.data import IterableDataset, get_worker_info

        class _Dataset(IterableDataset):
            def __init__(self):
                super().__init__()
                self.path = Path(jsonl_path)
                self.tokenizer = tokenizer
                self.block_size = int(block_size)
                self.shuffle_buffer = int(shuffle_buffer)
                self.seed = int(seed)
                # Optional: only stream documents from one source (used to
                # draw a per-domain sample; None streams the full corpus).
                self.source_filter = source_filter

            def _iter_lines_for_worker(self):
                info = get_worker_info()
                worker_id = info.id if info else 0
                num_workers = info.num_workers if info else 1

                with self.path.open("r", encoding="utf-8") as f:
                    for line_index, line in enumerate(f):
                        # Deterministic worker sharding prevents duplicate samples.
                        if line_index % num_workers != worker_id:
                            continue
                        yield line

            def _iter_blocks(self):
                for line in self._iter_lines_for_worker():
                    record = json.loads(line)
                    if self.source_filter and record["source"] != self.source_filter:
                        continue
                    text = record["text"]
                    source = record["source"]
                    domain = record["domain"]

                    token_ids = self.tokenizer(
                        text,
                        add_special_tokens=False,
                        truncation=False,
                        return_attention_mask=False,
                        # Long documents are intentionally tokenized in full
                        # and chunked immediately below; suppress the tokenizer's
                        # misleading model-length warning for this workflow.
                        verbose=False,
                    )["input_ids"]

                    # Add an EOS separator so independent documents are explicit.
                    if self.tokenizer.eos_token_id is not None:
                        token_ids = token_ids + [self.tokenizer.eos_token_id]

                    # Long documents are broken into <= block_size chunks.
                    for start in range(0, len(token_ids), self.block_size):
                        chunk = token_ids[start : start + self.block_size]
                        if not chunk:
                            continue
                        yield {
                            "input_ids": torch.tensor(chunk, dtype=torch.long),
                            "source": source,
                            "domain": domain,
                        }

            def __iter__(self):
                # Buffered shuffle supports shuffling without materializing the
                # entire >1 GB corpus. A buffer size of 0/1 disables shuffling.
                stream = self._iter_blocks()
                if self.shuffle_buffer <= 1:
                    yield from stream
                    return

                info = get_worker_info()
                worker_id = info.id if info else 0
                rng = random.Random(self.seed + worker_id)
                buffer: List[Dict] = []

                for item in stream:
                    if len(buffer) < self.shuffle_buffer:
                        buffer.append(item)
                        continue

                    idx = rng.randrange(len(buffer))
                    yield buffer[idx]
                    buffer[idx] = item

                rng.shuffle(buffer)
                yield from buffer

        return _Dataset()


def make_collate_fn(pad_token_id: int, block_size: int):
    import torch

    def collate(batch: Sequence[Dict]):
        if not batch:
            raise ValueError("Cannot collate an empty batch")

        max_len = min(
            block_size,
            max(int(item["input_ids"].numel()) for item in batch),
        )

        input_ids = torch.full(
            (len(batch), max_len), pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            ids = item["input_ids"][:max_len]
            length = int(ids.numel())
            input_ids[i, :length] = ids
            attention_mask[i, :length] = 1

        # Causal-LM targets: same tokens as inputs, but padding is ignored.
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "source": [item["source"] for item in batch],
            "domain": [item["domain"] for item in batch],
        }

    return collate


def build_dataloader(
    corpus_jsonl: Path,
    tokenizer,
    block_size: int,
    batch_size: int,
    shuffle_buffer: int,
    seed: int,
    num_workers: int,
    source_filter: Optional[str] = None,
):
    from torch.utils.data import DataLoader

    dataset = StreamingTokenDataset(
        jsonl_path=corpus_jsonl,
        tokenizer=tokenizer,
        block_size=block_size,
        shuffle_buffer=shuffle_buffer,
        seed=seed,
        source_filter=source_filter,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # shuffling is implemented in the streaming dataset
        num_workers=num_workers,
        collate_fn=make_collate_fn(tokenizer.pad_token_id, block_size),
        pin_memory=False,
    )


# -----------------------------------------------------------------------------
# Sample export
# -----------------------------------------------------------------------------

def split_sample_quota(sample_blocks: int, source_names: Sequence[str]) -> Dict[str, int]:
    """Split sample_blocks across sources as evenly as possible (10 -> 4/3/3)."""
    base, extra = divmod(sample_blocks, len(source_names))
    return {
        name: base + (1 if i < extra else 0)
        for i, name in enumerate(source_names)
    }


def save_sample_blocks(
    dataloaders: Dict[str, object],
    quotas: Dict[str, int],
    tokenizer,
    output_path: Path,
    sample_blocks: int,
    block_size: int,
) -> Dict[str, object]:
    """
    Save a sample that covers every domain. The cleaned corpus is written
    source-by-source, so the first blocks of a single stream would all be
    Wikipedia; instead each source gets its own filtered DataLoader and quota.
    """
    import torch

    ids_list = []
    mask_list = []
    labels_list = []
    sources: List[str] = []
    domains: List[str] = []

    for source_name, dataloader in dataloaders.items():
        quota = quotas[source_name]
        taken = 0
        for batch in dataloader:
            for row in range(batch["input_ids"].shape[0]):
                ids = batch["input_ids"][row]
                mask = batch["attention_mask"][row]
                labels = batch["labels"][row]

                # Store fixed-width rows in the deliverable for easy inspection.
                if ids.numel() < block_size:
                    pad_n = block_size - ids.numel()
                    ids = torch.cat(
                        [ids, torch.full((pad_n,), tokenizer.pad_token_id, dtype=torch.long)]
                    )
                    mask = torch.cat([mask, torch.zeros(pad_n, dtype=torch.long)])
                    labels = torch.cat([labels, torch.full((pad_n,), -100, dtype=torch.long)])
                else:
                    ids = ids[:block_size]
                    mask = mask[:block_size]
                    labels = labels[:block_size]

                ids_list.append(ids)
                mask_list.append(mask)
                labels_list.append(labels)
                sources.append(batch["source"][row])
                domains.append(batch["domain"][row])
                taken += 1

                if taken >= quota:
                    break
            if taken >= quota:
                break

        if taken < quota:
            raise RuntimeError(
                f"Source {source_name} produced only {taken} token blocks; expected {quota}."
            )

    if len(ids_list) < sample_blocks:
        raise RuntimeError(
            f"Only produced {len(ids_list)} token blocks; expected {sample_blocks}."
        )

    payload = {
        "input_ids": torch.stack(ids_list),
        "attention_mask": torch.stack(mask_list),
        "labels": torch.stack(labels_list),
        "source": sources,
        "domain": domains,
        "metadata": {
            "tokenizer": tokenizer.name_or_path,
            "vocab_size": int(len(tokenizer)),
            "block_size": int(block_size),
            "sample_blocks": int(sample_blocks),
            "pad_token_id": int(tokenizer.pad_token_id),
            "eos_token_id": (
                int(tokenizer.eos_token_id)
                if tokenizer.eos_token_id is not None
                else None
            ),
        },
    }
    torch.save(payload, output_path)

    # Human-readable preview is optional but useful during grading/debugging.
    preview_path = output_path.with_name("sample_decoded.txt")
    with preview_path.open("w", encoding="utf-8") as f:
        # Preview every saved block so all three domains are visible.
        for i, ids in enumerate(ids_list):
            valid_ids = ids[ids != tokenizer.pad_token_id].tolist()
            decoded = tokenizer.decode(valid_ids, skip_special_tokens=True)
            f.write(f"=== BLOCK {i + 1} | {domains[i]} | {sources[i]} ===\n")
            f.write(decoded[:2000] + "\n\n")

    return {
        "sample_shape": list(payload["input_ids"].shape),
        "sample_sources": dict(_count_values(sources)),
        "sample_domains": dict(_count_values(domains)),
        "sample_path": str(output_path),
        "preview_path": str(preview_path),
    }


def _count_values(values: Sequence[str]) -> List[Tuple[str, int]]:
    counts = defaultdict(int)
    for value in values:
        counts[value] += 1
    return sorted(counts.items())


# -----------------------------------------------------------------------------
# Summary / reporting helpers
# -----------------------------------------------------------------------------

def write_summary(
    path: Path,
    config: RunConfig,
    source_stats: Dict[str, SourceStats],
    global_stats: Dict[str, int],
    tokenizer,
    sample_info: Dict[str, object],
    elapsed_seconds: float,
) -> Dict[str, object]:
    source_dict = {name: asdict(stats) for name, stats in source_stats.items()}

    summary = {
        "assignment": "Assignment 1: Data Collection and Preprocessing for Foundation Model Pre-Training",
        "config": asdict(config),
        "datasets": source_dict,
        "global": global_stats,
        "tokenization": {
            "tokenizer": tokenizer.name_or_path,
            "tokenizer_class": tokenizer.__class__.__name__,
            "vocab_size": int(len(tokenizer)),
            "block_size": config.block_size,
            "padding": "dynamic in DataLoader; fixed-width in saved sample",
            "long_sequence_handling": "chunked to block_size",
        },
        "dataloader": {
            "framework": "PyTorch",
            "dataset_type": "torch.utils.data.IterableDataset",
            "batch_size": config.batch_size,
            "shuffle": True,
            "shuffle_method": f"buffered streaming shuffle (buffer={config.shuffle_buffer})",
            "padding": "custom collate_fn",
        },
        "sample": sample_info,
        "elapsed_seconds": round(elapsed_seconds, 2),
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def print_summary(summary: Dict[str, object]) -> None:
    g = summary["global"]
    tok = summary["tokenization"]
    dl = summary["dataloader"]
    sample = summary["sample"]

    print("\n" + "=" * 72)
    print("DATASET PREPROCESSING SUMMARY")
    print("=" * 72)
    print(f"Raw text collected : {g.get('raw_bytes_seen', 0) / 1e9:.3f} GB")
    print(f"Raw documents      : {g.get('raw_documents_seen', 0):,}")
    print(f"Kept documents     : {g.get('kept_documents', 0):,}")
    print(f"Removed short      : {g.get('removed_short', 0):,}")
    print(f"Removed duplicate  : {g.get('removed_duplicate', 0):,}")
    print(f"Removed empty      : {g.get('removed_empty', 0):,}")
    print(f"Tokenizer          : {tok['tokenizer']}")
    print(f"Vocabulary size    : {tok['vocab_size']:,}")
    print(f"Block size         : {tok['block_size']}")
    print(f"Batch size         : {dl['batch_size']}")
    print(f"Shuffle            : {dl['shuffle_method']}")
    print(f"Sample shape       : {sample['sample_shape']}")
    print(f"Sample saved       : {sample['sample_path']}")
    print("=" * 72)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect and preprocess >=1GB of diverse text for foundation-model pretraining."
    )
    parser.add_argument(
        "--target-gb",
        type=float,
        default=1.05,
        help="Raw UTF-8 text target in decimal GB. Default 1.05 gives margin over 1GB.",
    )
    parser.add_argument("--min-words", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--sample-blocks",
        type=int,
        default=10,
        choices=range(5, 11),
        metavar="{5..10}",
    )
    parser.add_argument("--tokenizer", default="openai-community/gpt2")
    parser.add_argument("--shuffle-buffer", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", default="assignment1_outputs")
    parser.add_argument(
        "--reuse-clean-corpus",
        action="store_true",
        help="Skip dataset collection if cleaned_corpus.jsonl already exists.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.target_gb < 1.0:
        print(
            "WARNING: --target-gb is below the assignment requirement of 1 GB. "
            "Use this only for debugging, not final submission.",
            file=sys.stderr,
        )
    if args.block_size <= 0 or args.batch_size <= 0:
        raise SystemExit("block-size and batch-size must be positive")

    require_dependencies()

    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "cleaned_corpus.jsonl"
    sample_path = out_dir / "sample_dataset.pt"
    summary_path = out_dir / "run_summary.json"

    config = RunConfig(
        target_gb=args.target_gb,
        min_words=args.min_words,
        block_size=args.block_size,
        batch_size=args.batch_size,
        sample_blocks=args.sample_blocks,
        tokenizer_name=args.tokenizer,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        output_dir=str(out_dir),
    )

    started = time.time()

    if args.reuse_clean_corpus and corpus_path.exists():
        if not summary_path.exists():
            raise SystemExit(
                "--reuse-clean-corpus requires an existing run_summary.json so "
                "collection statistics are not lost."
            )
        with summary_path.open("r", encoding="utf-8") as f:
            old_summary = json.load(f)
        source_stats = {
            name: SourceStats(**values)
            for name, values in old_summary["datasets"].items()
        }
        global_stats = old_summary["global"]
        print(f"[REUSE] Using existing cleaned corpus: {corpus_path}")
    else:
        target_bytes = int(args.target_gb * DECIMAL_GB)
        source_stats, global_stats = collect_clean_corpus(
            output_jsonl=corpus_path,
            target_bytes=target_bytes,
            min_words=args.min_words,
            seed=args.seed,
        )

    # Older/incomplete summaries may omit counters whose value was zero.
    # Normalize them here so both fresh and --reuse-clean-corpus runs have the
    # same complete schema.
    for counter_name in (
        "raw_documents_seen",
        "raw_bytes_seen",
        "kept_documents",
        "kept_clean_bytes",
        "removed_short",
        "removed_duplicate",
        "removed_empty",
    ):
        global_stats.setdefault(counter_name, 0)

    print("\n[TOKENIZER] Loading", args.tokenizer)
    tokenizer = load_tokenizer(args.tokenizer)

    print("[DATALOADER] Building custom streaming PyTorch DataLoader")
    # One filtered DataLoader per source so the sample covers every domain.
    source_names = [src["name"] for src in DATA_SOURCES]
    quotas = split_sample_quota(args.sample_blocks, source_names)
    sample_loaders = {
        name: build_dataloader(
            corpus_jsonl=corpus_path,
            tokenizer=tokenizer,
            block_size=args.block_size,
            batch_size=args.batch_size,
            shuffle_buffer=args.shuffle_buffer,
            seed=args.seed,
            num_workers=args.num_workers,
            source_filter=name,
        )
        for name in source_names
    }

    print(f"[SAMPLE] Saving {args.sample_blocks} tokenized blocks {quotas}")
    sample_info = save_sample_blocks(
        dataloaders=sample_loaders,
        quotas=quotas,
        tokenizer=tokenizer,
        output_path=sample_path,
        sample_blocks=args.sample_blocks,
        block_size=args.block_size,
    )

    elapsed = time.time() - started
    summary = write_summary(
        path=summary_path,
        config=config,
        source_stats=source_stats,
        global_stats=global_stats,
        tokenizer=tokenizer,
        sample_info=sample_info,
        elapsed_seconds=elapsed,
    )
    print_summary(summary)

    print("\nNext step:")
    print(
        f"  python generate_report.py --summary {summary_path} "
        f"--output {out_dir / 'Assignment1_Report.pdf'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
