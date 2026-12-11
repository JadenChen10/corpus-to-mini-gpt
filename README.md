# From a 1 GB Corpus to a Mini GPT

Build the training data, then train a language model on it from scratch.

[![Slides: From a 1 GB corpus to a mini GPT](assets/slides_cover.png)](https://jadenchen10.github.io/corpus-to-mini-gpt/)

<p align="center"><b><a href="https://jadenchen10.github.io/corpus-to-mini-gpt/">▶ View the 23-slide walkthrough</a></b> · use ← → to navigate</p>

| | |
|---|---|
| **1.05 GB** raw text streamed from 3 domains | **300,835** clean documents (88.9% kept) |
| **14.5M**-parameter decoder-only transformer, written from scratch | **8** controlled experiments, **4/4** correctness checks passed |

---

## Part 1 · Data pipeline → [`01-data-pipeline/`](01-data-pipeline/)

![Documents kept and removed per source](assets/data_pipeline_documents.png)

Streams Wikipedia, CC News and FineWeb through cleaning (HTML, Unicode NFKC, markup), a quality filter and 128-bit BLAKE2b exact dedup, then tokenizes with GPT-2 BPE into 512-token blocks behind a custom PyTorch `IterableDataset`. Memory stays bounded however large the corpus gets.

## Part 2 · Mini GPT → [`02-mini-gpt/`](02-mini-gpt/)

![Validation perplexity across 8 runs](assets/mini_gpt_runs.png)

A GPT-style model (causal self-attention, MLP blocks, weight-tied embeddings) implemented in PyTorch and trained for next-token prediction on Part 1's corpus. Each run changes one setting from the baseline: learning rate, batch size, depth, width or sequence length. Model width had the largest effect.

Before the experiments, four checks passed: the causal mask leaks no future tokens, gradient accumulation equals a full batch, the initial loss ≈ ln(vocab) and CPU and GPU agree. Full curves are in [`02-mini-gpt/figures/`](02-mini-gpt/figures/).

---

**Stack:** Python · PyTorch · Hugging Face `datasets` / `transformers` · NumPy · Matplotlib
**Course:** CSYE 7374 (LLMOps), Northeastern University · Reports: [Part 1](01-data-pipeline/Assignment1_Report.pdf) · [Part 2](02-mini-gpt/Assignment2_Report.pdf)
