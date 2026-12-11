# Assignment 2: Building a Small-Scale Foundation Model from Scratch

A mini-GPT (1-2 transformer layers) implemented from scratch in PyTorch and trained for
next-token prediction on the preprocessed corpus from Assignment 1.

## Files

| File | Purpose |
|---|---|
| `mini_gpt.py` | Model (`GPTConfig`, `CausalSelfAttention`, `MLP`, `Block`, `MiniGPT`), loss, checkpoint save/load |
| `data.py` | Token stream -> (input, target) blocks, shuffled/batched DataLoaders |
| `prepare_data.py` | Draws the train/validation token subset from the A1 corpus -> `data/` |
| `train.py` | Training loop, per-epoch loss/perplexity logging, checkpoint saving |
| `evaluate.py` | Reloads a checkpoint and recomputes validation loss/perplexity |
| `sanity_checks.py` | Causal mask, gradient accumulation, initial loss, CPU/GPU agreement |
| `analyze_results.py` | Results table, loss/perplexity figures, picks the submitted checkpoint |
| `generate_report.py` | Builds `Assignment2_Report.pdf` |
| `run_experiments.sh` | Runs the whole pipeline |

Outputs: `mini_gpt_checkpoint.pt` (submitted model), `figures/loss_curves.png`,
`figures/perplexity_curves.png`, `results/*.json`, `runs/<run>/` (history, log, checkpoint per run),
`Assignment2_Report.pdf`.

## Setup

Python 3.11 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Running

Everything (sanity checks, 8 training runs, analysis, checkpoint reload, report):

```bash
bash run_experiments.sh                      # or: PYTHON=/path/to/python EPOCHS=5 bash run_experiments.sh
```

Finished runs are skipped, so the script can be re-run after an interruption.
On macOS, `caffeinate -i bash run_experiments.sh` keeps the machine awake.

Individual steps:

```bash
python prepare_data.py                        # only needed without data/ (reads ../01-data-pipeline/assignment1_outputs/cleaned_corpus.jsonl)
python sanity_checks.py
python train.py --run-name baseline           # see run_experiments.sh for the other 7 runs
python evaluate.py --checkpoint mini_gpt_checkpoint.pt --device cpu
```

## Notes

- `data/` holds the tokenized subset (int32, about 7 MB) and `data_summary.json` with the sampled
  line numbers and SHA-256 hashes, so training does not need the 1 GB A1 corpus.
- The device is picked automatically (Apple MPS, then CUDA, then CPU); override with `--device`.
- Batches are split into micro-batches of at most 2,048 tokens with gradient accumulation
  (mathematically identical to the full batch), because of the 4 GB GPU used for the reported runs.
- Checkpoints contain model weights, optimizer state, config and training history, and load with
  `torch.load(..., map_location="cpu", weights_only=True)` on any machine.
- Results come from a single seed on MPS, which is not bit-deterministic; the report's written
  observations describe the included results.
