#!/usr/bin/env python3
"""
Train a MiniGPT from scratch for next-token prediction on the Assignment 1 token subset.

One optimizer step:
    for each micro-batch of the batch: forward -> cross-entropy loss -> backward (accumulate)
    clip the gradient norm -> AdamW step

Why micro-batches: on the 4 GB GPU used for this assignment, a forward pass over more than
~2,048 tokens (e.g. a full 32 x 128 batch) runs out of memory, because the output layer
produces a 50,257-way distribution for every token. Each batch is therefore split into equal
micro-batches whose losses are divided by the number of micro-batches, so the accumulated
gradient is exactly the gradient of the full-batch mean loss.

Logging:
    every --log-every steps: mean training loss over those steps and tokens seen so far
    every epoch: average training loss / perplexity and validation loss / perplexity
    epoch 0 is an evaluation before any update (expected ~ln(50257) = 10.82)
history.json is rewritten after every epoch; the checkpoint (model + optimizer + config +
history) is saved when training finishes.

Examples:
    python train.py --run-name baseline
    python train.py --run-name lr_5e-4 --lr 5e-4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from data import load_tokens, make_loader
from mini_gpt import GPTConfig, MiniGPT, next_token_loss, save_checkpoint

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve(path_str: str) -> Path:
    """Relative paths are interpreted relative to this script's folder."""
    path = Path(path_str)
    return path if path.is_absolute() else SCRIPT_DIR / path


def pick_device(name: str = "auto") -> torch.device:
    """'auto' prefers Apple MPS, then CUDA, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def micro_batch_size(batch_size: int, seq_len: int, max_micro_tokens: int) -> int:
    """Largest divisor of batch_size whose micro-batch fits in max_micro_tokens tokens."""
    micro = max(1, min(batch_size, max_micro_tokens // seq_len))
    while batch_size % micro:      # equal-size micro-batches keep the full-batch mean exact
        micro -= 1
    return micro


@torch.no_grad()
def compute_loss_and_perplexity(model: MiniGPT, loader, device: torch.device) -> tuple[float, float]:
    """Mean cross-entropy over every target token in `loader`, and perplexity = exp(mean)."""
    was_training = model.training
    model.eval()                                   # dropout off
    total_loss, total_tokens = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total_loss += next_token_loss(model(x), y, reduction="sum").item()
        total_tokens += y.numel()
    model.train(was_training)
    mean_loss = total_loss / total_tokens
    return mean_loss, math.exp(mean_loss)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a mini-GPT for next-token prediction")
    parser.add_argument("--run-name", required=True, help="output folder name under --runs-dir")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--runs-dir", default="runs")
    # model
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=128, help="tokens per input block")
    parser.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    parser.add_argument("--batch-size", type=int, default=32, help="sequences per optimizer step")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-micro-tokens", type=int, default=2048,
                        help="max tokens per forward pass (GPU memory limit)")
    parser.add_argument("--log-every", type=int, default=10, help="optimizer steps per step-log entry")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    data_dir = resolve(args.data_dir)
    run_dir = resolve(args.runs_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "data_summary.json", encoding="utf-8") as f:
        vocab_size = json.load(f)["tokenizer"]["vocab_size"]
    train_tokens = load_tokens(data_dir, "train")
    val_tokens = load_tokens(data_dir, "val")

    cfg = GPTConfig(vocab_size=vocab_size, block_size=args.seq_len, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    # Built on the CPU and then moved, so the initial weights do not depend on the device.
    model = MiniGPT(cfg).to(device)
    # torch 2.2 on MPS silently skips in-place updates such as addcmul_/addcdiv_ (used inside
    # AdamW) on non-contiguous tensors. All parameters here are contiguous; fail loudly otherwise.
    assert all(p.is_contiguous() for p in model.parameters()), "non-contiguous parameter"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    micro = micro_batch_size(args.batch_size, args.seq_len, args.max_micro_tokens)
    accum_steps = args.batch_size // micro
    train_loader = make_loader(train_tokens, args.seq_len, args.batch_size, train=True, seed=args.seed)
    val_loader = make_loader(val_tokens, args.seq_len, micro, train=False)
    tokens_per_step = args.batch_size * args.seq_len

    history = {
        "run_name": args.run_name,
        "model_config": asdict(cfg),
        "train_args": vars(args),
        "device": str(device),
        "torch_version": str(torch.__version__),   # plain str: TorchVersion breaks weights_only loading
        "params_total": model.num_parameters(),
        "params_non_embedding": model.num_parameters(exclude_embeddings=True),
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "tokens_per_step": tokens_per_step,
        "micro_batch_size": micro,
        "grad_accum_steps": accum_steps,
        "steps_per_epoch": len(train_loader),
        "epochs": [],
        "step_log": [],
        "completed": False,
    }

    def write_history() -> None:
        with open(run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    print(f"[{args.run_name}] device={device} params={history['params_total']:,} "
          f"(non-embedding {history['params_non_embedding']:,}) | batch {args.batch_size} x {args.seq_len} "
          f"= {tokens_per_step:,} tokens/step as {accum_steps} micro-batch(es) of {micro} | "
          f"{len(train_loader)} steps/epoch", flush=True)

    val_loss, val_ppl = compute_loss_and_perplexity(model, val_loader, device)
    history["epochs"].append({"epoch": 0, "train_loss": None, "train_ppl": None, "val_loss": val_loss,
                              "val_ppl": val_ppl, "optimizer_steps": 0, "tokens_seen": 0,
                              "epoch_time_s": 0.0, "train_tokens_per_s": None})
    write_history()
    print(f"epoch 0 | val loss {val_loss:.4f} | val ppl {val_ppl:,.1f}", flush=True)

    step, tokens_seen = 0, 0
    run_start = time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        epoch_tokens, epoch_loss_sum = 0, 0.0
        window_loss_sum, window_steps = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            micro_loss_sum = torch.zeros((), device=device)
            for xm, ym in zip(x.split(micro), y.split(micro)):
                xm, ym = xm.to(device), ym.to(device)
                loss = next_token_loss(model(xm), ym)      # mean over this micro-batch's tokens
                (loss / accum_steps).backward()            # gradients sum to the full-batch mean
                micro_loss_sum += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            step += 1
            tokens_seen += x.numel()
            epoch_tokens += x.numel()
            step_loss = micro_loss_sum.item() / accum_steps   # mean loss of the full batch
            epoch_loss_sum += step_loss
            window_loss_sum += step_loss
            window_steps += 1
            if step % args.log_every == 0:
                history["step_log"].append({"step": step, "tokens_seen": tokens_seen,
                                            "train_loss": window_loss_sum / window_steps})
                window_loss_sum, window_steps = 0.0, 0
            if step % 100 == 0:
                rate = epoch_tokens / (time.time() - epoch_start)
                print(f"  step {step:5d} | loss {step_loss:.4f} | {rate:,.0f} tokens/s", flush=True)

        train_time = time.time() - epoch_start
        train_loss = epoch_loss_sum / len(train_loader)   # all batches have the same size
        val_loss, val_ppl = compute_loss_and_perplexity(model, val_loader, device)
        history["epochs"].append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_ppl": math.exp(train_loss),
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "optimizer_steps": step,
            "tokens_seen": tokens_seen,
            "epoch_time_s": round(time.time() - epoch_start, 1),
            "train_tokens_per_s": round(epoch_tokens / train_time),
        })
        write_history()
        print(f"epoch {epoch} | train loss {train_loss:.4f} (ppl {math.exp(train_loss):,.1f}) | "
              f"val loss {val_loss:.4f} (ppl {val_ppl:,.1f}) | {time.time() - epoch_start:.0f} s", flush=True)

    history["completed"] = True
    history["total_time_s"] = round(time.time() - run_start, 1)
    save_checkpoint(run_dir / "checkpoint.pt", model, optimizer, history=history)
    write_history()
    print(f"[{args.run_name}] done in {history['total_time_s']:.0f} s -> {run_dir / 'checkpoint.pt'}", flush=True)


if __name__ == "__main__":
    main()
