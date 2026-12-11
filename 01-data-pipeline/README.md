# Streaming Text Data Pipeline for LLM Pre-Training

A single-file, memory-bounded pipeline that streams **1.05 GB of raw text** from three public datasets, cleans and deduplicates it, tokenizes it, and serves it through a custom PyTorch `IterableDataset`.

Course: CSYE 7374 (LLMOps), Northeastern University · Assignment 1 · Full write-up: [Assignment1_Report.pdf](Assignment1_Report.pdf)

## Results

| | |
|---|---|
| Raw text collected | **1.050 GB** (decimal) |
| Documents scanned | **338,451** |
| Documents kept | **300,835** (88.89% retention) |
| Removed as too short (< 50 words) | 22,122 (6.54%) |
| Removed as exact duplicates | 15,494 (4.58%) |

| Source | Domain | Raw text | Raw docs | Kept docs | Clean text |
|---|---|---|---|---|---|
| Wikipedia (`wikimedia/wikipedia`, 20231101.en) | encyclopedic | 357.0 MB | 72,768 | 68,972 | 353.5 MB |
| CC News (`vblagoje/cc_news`) | news | 346.5 MB | 154,170 | 121,061 | 309.2 MB |
| FineWeb (`HuggingFaceFW/fineweb`, sample-10BT) | general web | 346.5 MB | 111,513 | 110,802 | 345.6 MB |

News had the highest drop rate (21%): short wire items and syndicated articles that repeat across outlets.

## Pipeline

```mermaid
flowchart LR
    A[HF Datasets<br/>streaming mode] --> B[Clean & normalize<br/>HTML, Unicode NFKC,<br/>markup, whitespace]
    B --> C{Quality filter<br/>≥ 50 words}
    C --> D{Exact dedup<br/>128-bit BLAKE2b}
    D --> E[Cleaned JSONL<br/>written incrementally]
    E --> F[GPT-2 BPE tokenizer<br/>EOS between docs]
    F --> G[512-token blocks]
    G --> H[IterableDataset<br/>buffered shuffle,<br/>worker sharding]
    H --> I[DataLoader<br/>dynamic padding,<br/>attention mask, labels]
```

## Design decisions

- **Streaming, not loading.** Each source is opened in streaming mode and cleaned documents are written to JSONL one at a time, so memory stays bounded however large the corpus gets.
- **Per-domain byte quotas.** Each source gets about a third of the raw-byte budget, so one domain cannot dominate the mix.
- **Hash-based dedup.** Only a 16-byte BLAKE2b fingerprint per document is kept in memory, not the text itself (about 5 MB for 300k documents).
- **Dynamic padding.** The collate function pads each batch only to its longest sequence and sets padded label positions to `-100` so the loss ignores them.
- **Multi-worker safe.** Line-number sharding gives each DataLoader worker a disjoint slice, so no sample is seen twice.
- **Reproducible.** Seed, thresholds, per-source counts and tokenizer metadata are written to `run_summary.json`.

## Known trade-offs

- Exact hashing misses near-duplicates (MinHash/LSH would catch them).
- Lowercasing makes text more uniform but loses capitalization.
- A 2,048-item shuffle buffer is less random than a full in-memory shuffle.

## Run it

```bash
python -m pip install datasets transformers torch tqdm
python data_collection_preprocessing.py                 # default 1.05 GB run
python data_collection_preprocessing.py --target-gb 0.01  # quick smoke test
```

Options: `--min-words` (50), `--block-size` (512), `--batch-size` (8), `--shuffle-buffer` (2048), `--seed` (42), `--num-workers` (0), `--tokenizer` (`openai-community/gpt2`), `--output-dir`.

Outputs: cleaned JSONL corpus, `run_summary.json`, and `sample_dataset.pt` (10 × 512 tokenized blocks with `input_ids`, `attention_mask`, `labels` and source metadata).
