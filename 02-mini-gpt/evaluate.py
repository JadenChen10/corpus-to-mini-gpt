#!/usr/bin/env python3
"""
Load a saved checkpoint and recompute its validation loss and perplexity.

This demonstrates that checkpoints round-trip: the model is rebuilt from the stored config,
the stored weights are loaded (onto the CPU first, so this works on machines without the
GPU used for training), and the recomputed validation loss is compared with the value
logged at the end of training.

Usage:
    python evaluate.py                                        # mini_gpt_checkpoint.pt
    python evaluate.py --checkpoint runs/baseline/checkpoint.pt --device cpu
"""

from __future__ import annotations

import argparse
import json

from data import load_tokens, make_loader
from mini_gpt import load_checkpoint
from train import compute_loss_and_perplexity, pick_device, resolve


def main() -> None:
    parser = argparse.ArgumentParser(description="Reload a mini-GPT checkpoint and evaluate it")
    parser.add_argument("--checkpoint", default="mini_gpt_checkpoint.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--max-micro-tokens", type=int, default=2048,
                        help="tokens per forward pass; same default as train.py")
    parser.add_argument("--out", default=None, help="optional JSON file for the result")
    args = parser.parse_args()

    device = pick_device(args.device)
    model, ckpt = load_checkpoint(resolve(args.checkpoint), device)
    seq_len = model.cfg.block_size
    val_tokens = load_tokens(resolve(args.data_dir), "val")
    loader = make_loader(val_tokens, seq_len, max(1, args.max_micro_tokens // seq_len), train=False)
    val_loss, val_ppl = compute_loss_and_perplexity(model, loader, device)

    history = ckpt.get("history", {})
    logged_loss = history["epochs"][-1]["val_loss"] if history.get("epochs") else None
    result = {
        "checkpoint": args.checkpoint,
        "run_name": history.get("run_name"),
        "model_config": ckpt["model_config"],
        "params_total": model.num_parameters(),
        "params_non_embedding": model.num_parameters(exclude_embeddings=True),
        "has_optimizer_state": "optimizer_state_dict" in ckpt,
        "device": str(device),
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "logged_val_loss": logged_loss,
        "abs_difference": abs(val_loss - logged_loss) if logged_loss is not None else None,
    }

    print(f"Checkpoint {args.checkpoint} (run '{result['run_name']}'), evaluated on {device}")
    print(f"  config: {result['model_config']}")
    print(f"  parameters: {result['params_total']:,} (non-embedding {result['params_non_embedding']:,}); "
          f"optimizer state included: {result['has_optimizer_state']}")
    print(f"  validation loss {val_loss:.4f} | perplexity {val_ppl:.2f}")
    if logged_loss is not None:
        print(f"  logged at end of training: {logged_loss:.4f} | |difference| = {result['abs_difference']:.2e}")
    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
