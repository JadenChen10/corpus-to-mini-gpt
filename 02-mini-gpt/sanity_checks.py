#!/usr/bin/env python3
"""
Sanity checks for the mini-GPT implementation (well under a minute to run):

1. causal_mask        Changing the tokens after position t must not change the logits at
                      positions <= t (and must change the logits after t).
2. grad_accumulation  Two micro-batches of 16, each loss divided by 2 as in train.py, give
                      the same gradients as one batch of 32.
3. initial_loss       An untrained model predicts a near-uniform distribution, so its loss
                      is close to ln(vocab_size) = 10.82.
4. device_match       Five AdamW steps on the GPU (MPS or CUDA) produce the same losses as the
                      same five steps on the CPU. Skipped when no GPU is available.

Prints PASS / FAIL / SKIP per check and exits with status 1 if any check fails.
--out writes the measured numbers to a JSON file (cited in the report).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from mini_gpt import GPTConfig, MiniGPT, next_token_loss
from train import pick_device, resolve

VOCAB_SIZE = GPTConfig().vocab_size


def check_causal_mask() -> tuple[bool, dict]:
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig()).eval()
    T = model.cfg.block_size
    t = T // 2
    x = torch.randint(0, VOCAB_SIZE, (2, T))
    x_future_changed = x.clone()
    x_future_changed[:, t + 1:] = torch.randint(0, VOCAB_SIZE, (2, T - t - 1))
    with torch.no_grad():
        a, b = model(x), model(x_future_changed)
    change_up_to_t = (a[:, : t + 1] - b[:, : t + 1]).abs().max().item()
    change_after_t = (a[:, t + 1:] - b[:, t + 1:]).abs().max().item()
    passed = change_up_to_t < 1e-5 and change_after_t > 1e-3   # second condition: the test can fail
    return passed, {"max_logit_change_up_to_t": change_up_to_t, "max_logit_change_after_t": change_after_t}


def check_grad_accumulation() -> tuple[bool, dict]:
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig(dropout=0.0))                    # no dropout: both passes deterministic
    T = model.cfg.block_size
    x = torch.randint(0, VOCAB_SIZE, (32, T))
    y = torch.randint(0, VOCAB_SIZE, (32, T))

    model.zero_grad()
    next_token_loss(model(x), y).backward()
    full_batch = [p.grad.clone() for p in model.parameters()]

    model.zero_grad()
    for xm, ym in zip(x.split(16), y.split(16)):
        (next_token_loss(model(xm), ym) / 2).backward()
    accumulated = [p.grad for p in model.parameters()]

    max_diff = max((g1 - g2).abs().max().item() for g1, g2 in zip(full_batch, accumulated))
    max_grad = max(g.abs().max().item() for g in full_batch)
    relative = max_diff / max_grad
    return relative < 1e-4, {"max_abs_grad_difference": max_diff, "relative_difference": relative}


def check_initial_loss(data_dir: Path) -> tuple[bool, dict]:
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig()).eval()
    T = model.cfg.block_size
    val_path = data_dir / "val_tokens.pt"
    if val_path.exists():
        stream = torch.load(val_path, weights_only=True)[: 8 * T + 1].long()
        x, y, source = stream[:-1].view(8, T), stream[1:].view(8, T), "validation tokens"
    else:
        x = torch.randint(0, VOCAB_SIZE, (8, T))
        y = torch.randint(0, VOCAB_SIZE, (8, T))
        source = "random tokens"
    with torch.no_grad():
        loss = next_token_loss(model(x), y).item()
    expected = math.log(VOCAB_SIZE)
    return abs(loss - expected) < 0.1, {"initial_loss": loss, "ln_vocab_size": expected, "inputs": source}


def check_device_match() -> tuple[bool | None, dict]:
    device = pick_device("auto")
    if device.type == "cpu":
        return None, {"reason": "no GPU available"}
    torch.manual_seed(0)
    cfg = GPTConfig(dropout=0.0)
    reference = MiniGPT(cfg)
    x = torch.randint(0, VOCAB_SIZE, (16, cfg.block_size))
    y = torch.randint(0, VOCAB_SIZE, (16, cfg.block_size))
    losses = {}
    for dev in (torch.device("cpu"), device):
        model = MiniGPT(cfg)
        model.load_state_dict(reference.state_dict())
        model.to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        run = []
        for _ in range(5):
            loss = next_token_loss(model(x.to(dev)), y.to(dev))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            run.append(loss.item())
        losses[dev.type] = run
    max_diff = max(abs(a - b) for a, b in zip(losses["cpu"], losses[device.type]))
    return max_diff < 1e-3, {"device": device.type, "max_loss_difference_over_5_steps": max_diff,
                             "cpu_losses": losses["cpu"], f"{device.type}_losses": losses[device.type]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity checks for the mini-GPT implementation")
    parser.add_argument("--data-dir", default="data", help="uses data/val_tokens.pt for check 3 if present")
    parser.add_argument("--out", default=None, help="optional JSON file for the results")
    args = parser.parse_args()

    checks = [
        ("causal_mask", check_causal_mask),
        ("grad_accumulation", check_grad_accumulation),
        ("initial_loss", lambda: check_initial_loss(resolve(args.data_dir))),
        ("device_match", check_device_match),
    ]
    results, any_failed = {}, False
    for name, check in checks:
        passed, details = check()
        status = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        any_failed |= passed is False
        results[name] = {"status": status, **details}
        shown = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                          for k, v in details.items() if not isinstance(v, list))
        print(f"[{status}] {name}: {shown}")

    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    sys.exit(1 if any_failed else 0)


if __name__ == "__main__":
    main()
