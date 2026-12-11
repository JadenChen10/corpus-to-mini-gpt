#!/usr/bin/env python3
"""
Generate the 2-4 page Assignment 2 report (Assignment2_Report.pdf) from the experiment outputs.

Inputs (all produced by run_experiments.sh):
    data/data_summary.json           token subset drawn from the Assignment 1 corpus
    results/results_summary.json     final / best metrics of every run   (analyze_results.py)
    results/sanity_checks.json       sanity-check measurements           (sanity_checks.py)
    results/checkpoint_reload.json   checkpoint reload check             (evaluate.py)
    figures/loss_curves.png, figures/perplexity_curves.png              (analyze_results.py)

Styling follows the Assignment 1 report generator (reportlab with its bundled Vera fonts).
All numbers are read from the files above.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SCRIPT_DIR = Path(__file__).resolve().parent

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#2F75B5")
LIGHT_BLUE = colors.HexColor("#D9EAF7")
LIGHT_GRAY = colors.HexColor("#F3F5F7")
MID_GRAY = colors.HexColor("#667085")
GREEN = colors.HexColor("#1E7A46")
MARGIN = 0.62 * inch
CONTENT_WIDTH = letter[0] - 2 * MARGIN
SOURCES = (("wikipedia", "Wikipedia"), ("cc_news", "CC-News"), ("fineweb", "FineWeb"))


def resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else SCRIPT_DIR / path


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# -----------------------------------------------------------------------------
# Styling (same fonts, colours and table look as the Assignment 1 report)
# -----------------------------------------------------------------------------

def register_fonts() -> None:
    """Embed ReportLab's bundled TrueType fonts for portable, stable spacing."""
    font_dir = Path(reportlab.__file__).resolve().parent / "fonts"
    regular, bold = font_dir / "Vera.ttf", font_dir / "VeraBd.ttf"
    if not regular.exists() or not bold.exists():
        raise FileNotFoundError(f"Bundled ReportLab fonts not found in {font_dir}")
    pdfmetrics.registerFont(TTFont("Vera", str(regular)))
    pdfmetrics.registerFont(TTFont("Vera-Bold", str(bold)))
    # Map <b> inside paragraphs to the bold face.
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="Vera-Bold", italic="Vera", boldItalic="Vera-Bold")


def make_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Vera-Bold", fontSize=20,
                                leading=24, textColor=NAVY, alignment=TA_CENTER, spaceAfter=8),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontName="Vera", fontSize=10, leading=14,
                                   textColor=MID_GRAY, alignment=TA_CENTER, spaceAfter=12),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontName="Vera-Bold", fontSize=14, leading=17,
                             textColor=NAVY, spaceBefore=6, spaceAfter=6),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontName="Vera-Bold", fontSize=10.5, leading=13,
                             textColor=BLUE, spaceBefore=5, spaceAfter=3),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontName="Vera", fontSize=8.9, leading=12.2,
                               textColor=colors.HexColor("#20242A"), alignment=TA_LEFT, spaceAfter=5),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontName="Vera", fontSize=7.6, leading=9.6,
                                textColor=colors.HexColor("#344054")),
        "table_header": ParagraphStyle("TableHeader", parent=base["BodyText"], fontName="Vera-Bold", fontSize=7.6,
                                       leading=9.6, textColor=colors.white),
        "caption": ParagraphStyle("Caption", parent=base["BodyText"], fontName="Vera", fontSize=7.8, leading=10,
                                  textColor=MID_GRAY, alignment=TA_CENTER, spaceAfter=6),
        "callout": ParagraphStyle("Callout", parent=base["BodyText"], fontName="Vera-Bold", fontSize=10.5,
                                  leading=14, textColor=GREEN, alignment=TA_CENTER),
    }


def p(text: str, style) -> Paragraph:
    return Paragraph(text, style)


def grid(rows: list[list], widths: list[float], styles) -> Table:
    """Table with a navy header row, zebra rows and a thin grid, as in the Assignment 1 report."""
    data = [[p(escape(str(v)), styles["table_header"]) for v in rows[0]]]
    data += [[p(escape(str(v)), styles["small"]) for v in row] for row in rows[1:]]
    table = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return table


def figure(path: Path, caption: str, styles, aspect: float) -> KeepTogether:
    return KeepTogether([Image(str(path), width=CONTENT_WIDTH, height=CONTENT_WIDTH * aspect),
                         p(caption, styles["caption"])])


def header_footer(canvas, doc) -> None:
    canvas.saveState()
    width, _ = letter
    canvas.setStrokeColor(colors.HexColor("#D0D5DD"))
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, 0.48 * inch, width - doc.rightMargin, 0.48 * inch)
    canvas.setFont("Vera", 8)
    canvas.setFillColor(MID_GRAY)
    canvas.drawString(doc.leftMargin, 0.30 * inch, "CSYE 7374 - Assignment 2")
    canvas.drawRightString(width - doc.rightMargin, 0.30 * inch, f"Page {doc.page}")
    canvas.restoreState()


def fmt_int(value) -> str:
    return f"{int(value):,}"


def fmt_params(value) -> str:
    return f"{value / 1e6:.2f}M" if value >= 1e6 else f"{value / 1e3:.0f}K"


# -----------------------------------------------------------------------------
# Report sections
# -----------------------------------------------------------------------------

def model_section(runs: dict, vocab: int, styles) -> list:
    base = runs["baseline"]
    d, layers, heads, T = base["n_embd"], base["n_layer"], base["n_head"], base["seq_len"]
    emb_share = 1 - base["params_non_embedding"] / base["params_total"]
    story = [p("1. Model Architecture and Parameters", styles["h1"]), p(
        "The model (mini_gpt.py) is a decoder-only transformer written from scratch in PyTorch. Token ids are "
        "mapped to vectors by a token embedding plus a learned positional embedding. Each block applies "
        "pre-LayerNorm causal multi-head self-attention and a GELU feed-forward network, each inside a residual "
        "connection. Attention is implemented explicitly rather than with a library call: one linear layer "
        "produces queries, keys and values for all heads, scores are Q K<super>T</super> scaled by "
        "1/sqrt(d<sub>head</sub>), a lower-triangular mask sets future positions to -inf before the softmax, and "
        "the heads are concatenated and projected. A final LayerNorm feeds a linear layer that outputs one "
        f"{vocab:,}-way distribution (logits) per position; its weight is tied to the token embedding, as in GPT-2.",
        styles["body"])]
    story.append(grid([
        ["Component", "Baseline configuration"],
        ["Token embedding", f"{vocab:,} x {d}, shared with the output layer (weight tying)"],
        ["Positional embedding", f"learned, {T} x {d}"],
        ["Transformer blocks", f"{layers}, pre-LayerNorm, residual connections"],
        ["Causal self-attention", f"{heads} heads x {d // heads} dims, scaled dot product, causal mask, softmax"],
        ["Feed-forward", f"{d} -> {4 * d} -> {d}, GELU activation"],
        ["Regularisation", "dropout 0.1 on embeddings, attention weights and both residual branches"],
        ["Output", f"final LayerNorm -> linear (tied) -> {vocab:,} next-token logits per position"],
        ["Initialisation", "N(0, 0.02) for linear and embedding weights, zero biases (GPT-2 scheme)"],
    ], [1.55, 5.7], styles))
    story.append(Spacer(1, 6))

    variants = [("baseline", "baseline, lr_5e-4, bs_16, bs_64"), ("layers_1", "layers_1"),
                ("emb_64", "emb_64"), ("emb_256", "emb_256"), ("seq_64", "seq_64")]
    rows = [["Runs", "Layers", "d_model", "Heads", "Context", "Parameters", "Non-embedding"]]
    for run, label in variants:
        r = runs[run]
        rows.append([label, r["n_layer"], r["n_embd"], r["n_head"], r["seq_len"],
                     fmt_int(r["params_total"]), fmt_int(r["params_non_embedding"])])
    story.append(grid(rows, [2.35, 0.65, 0.7, 0.6, 0.7, 1.1, 1.15], styles))
    story.append(Spacer(1, 4))
    story.append(p(
        f"Parameters are counted once for the tied embedding/output matrix. The {vocab:,}-token GPT-2 vocabulary "
        f"dominates: the token embedding is {emb_share:.0%} of the baseline's {fmt_params(base['params_total'])} "
        f"parameters, while its {layers} transformer blocks hold {fmt_params(base['params_non_embedding'])}. Width "
        "therefore changes model size and compute much more than depth.", styles["body"]))
    return story


def dataset_section(data: dict, runs: dict, styles) -> list:
    corpus, splits = data["corpus"], data["splits"]
    base = runs["baseline"]
    train_tokens = splits["train"]["tokens"]
    story = [p("2. Dataset Details", styles["h1"]), p(
        f"Training data comes from the Assignment 1 output cleaned_corpus.jsonl: {corpus['bytes'] / 1e9:.2f} GB, "
        f"{fmt_int(corpus['documents'])} documents from Wikipedia (encyclopedic), CC-News (news) and FineWeb "
        "(general web), already HTML-stripped, Unicode-normalised, lowercased, exact-deduplicated and filtered to "
        f">= 50 words. It is tokenised with the same tokenizer as Assignment 1 ({escape(data['tokenizer']['name'])}, "
        f"byte-level BPE, {fmt_int(data['tokenizer']['vocab_size'])} tokens); decoding and re-encoding a block of the "
        "A1 sample_dataset.pt reproduces its token ids exactly.", styles["body"])]

    text_bytes = sum(s.get("text_bytes", 0) for s in splits["train"]["sources"].values())
    if text_bytes:
        bytes_per_token = text_bytes / train_tokens
        corpus_tokens = corpus["bytes"] / bytes_per_token
        epoch_hours = corpus_tokens / base["train_tokens_per_s"] / 3600
        scale = (f"The subset averages {bytes_per_token:.2f} bytes of text per token, so the full corpus is roughly "
                 f"{corpus_tokens / 1e6:.0f}M tokens; at the baseline's average training speed of "
                 f"{fmt_int(base['train_tokens_per_s'])} tokens/s, one epoch over it would take about "
                 f"{epoch_hours:.0f} hours per run.")
    else:
        scale = "The full corpus is far larger than what 8 runs x 5 epochs can process on the available GPU."
    story.append(p(
        f"<b>Subset.</b> {scale} A fixed subset was therefore drawn by prepare_data.py: "
        f"{fmt_int(train_tokens)} training and {fmt_int(splits['val']['tokens'])} validation tokens, one third "
        f"from each source (seed {data['seed']}). Documents are sampled whole and each belongs to exactly one "
        "split (checked with an assertion), so validation text is unseen during training.", styles["body"]))

    rows = [["Split"] + [name for _, name in SOURCES] + ["Total tokens", f"Blocks (T={base['seq_len']})"]]
    for split in ("train", "val"):
        info = splits[split]
        row = ["training" if split == "train" else "validation"]
        row += [f"{info['sources'][key]['documents']} docs / {fmt_int(info['sources'][key]['tokens'])} tok"
                for key, _ in SOURCES]
        row += [fmt_int(info["tokens"]), fmt_int((info["tokens"] - 1) // base["seq_len"])]
        rows.append(row)
    story.append(grid(rows, [0.8, 1.45, 1.45, 1.45, 0.95, 1.15], styles))
    story.append(Spacer(1, 5))
    story.append(p(
        "<b>Blocks, batching and shuffling.</b> As in Assignment 1, an EOS token is appended after every document "
        "and the documents are concatenated into one token stream per split. data.py cuts the stream into "
        "non-overlapping blocks of T tokens (T = 128, or 64 in one experiment): input x = tokens[i : i+T] and target "
        "y = tokens[i+1 : i+T+1], i.e. the same tokens shifted by one. The training DataLoader reshuffles the "
        "blocks every epoch with a seeded generator (the same order for every run with the same T) and drops the "
        "last incomplete batch. The token streams are saved as int32 tensors (data/, about 7 MB) together with "
        "data_summary.json, which lists the sampled line numbers and SHA-256 hashes, so training can be reproduced "
        "without the 1 GB corpus.", styles["body"]))
    return story


def training_section(results: dict, runs: dict, vocab: int, sanity: dict, reload_check: dict,
                     figures_dir: Path, styles) -> list:
    base = runs["baseline"]
    story = [p("3. Training Setup and Hyperparameter Experiments", styles["h1"])]
    story.append(grid([
        ["Setting", "Value"],
        ["Objective", "next-token cross-entropy, averaged over all target tokens"],
        ["Optimiser", "AdamW (betas 0.9 / 0.999, weight decay 0.01), constant learning rate, "
                      "gradient-norm clipping at 1.0"],
        ["Loop (train.py)", "zero grads -> forward -> loss -> backward -> clip -> optimiser step; "
                            f"{base['epochs']} epochs over the training subset"],
        ["Micro-batching", "each batch is split into equal micro-batches of <= 2,048 tokens whose losses are "
                           "divided by their number (gradient accumulation); the summed gradient equals the "
                           "full-batch gradient. Needed because of the 4 GB GPU"],
        ["Metrics", "average training loss per epoch plus a running mean every 10 steps; validation loss = "
                    "summed cross-entropy / number of validation tokens (dropout off); perplexity = exp(loss); "
                    "epoch 0 = before training"],
        ["Checkpoint", "model weights + optimiser state + config + history, saved after training; loaded with "
                       "torch.load(map_location='cpu', weights_only=True) so it opens on any device"],
        ["Hardware", f"device '{results['device']}' (Apple MPS on an AMD Radeon Pro 5500M, 4 GB), "
                     f"PyTorch {results['torch_version']}, seed 42"],
    ], [1.3, 5.95], styles))
    story.append(Spacer(1, 5))
    story.append(p(
        "Eight runs change one hyperparameter at a time from the baseline (learning rate 1e-3, batch 32, "
        "2 layers, 128-dim embeddings, sequence length 128). Learning rate and epoch count are fixed, so the "
        "batch-size runs also differ in the number of optimiser steps (batch 16 takes twice as many as the "
        "baseline, batch 64 half as many). The sequence-length run uses batch 64 so that it still processes "
        "4,096 tokens per step. Validation perplexity is per token on the same validation text for every run.",
        styles["body"]))

    rows = [["Run", "Change vs baseline", "Params", "Steps", "Tokens per step", "Train loss", "Val loss",
             "Val PPL", "Best PPL (epoch)", "Time (min)"]]
    for r in results["runs"]:
        rows.append([r["run"], r["changed"], fmt_params(r["params_total"]), fmt_int(r["optimizer_steps"]),
                     fmt_int(r["tokens_per_step"]), f"{r['final_train_loss']:.3f}", f"{r['final_val_loss']:.3f}",
                     f"{r['final_val_ppl']:.1f}", f"{r['best_val_ppl']:.1f} ({r['best_epoch']})",
                     f"{r['total_time_s'] / 60:.1f}"])
    story.append(grid(rows, [0.68, 1.42, 0.66, 0.56, 0.66, 0.6, 0.56, 0.6, 0.86, 0.65], styles))
    story.append(p(f"Final values after epoch {base['epochs']}; train loss is the epoch average with dropout on.",
                   styles["caption"]))

    story.append(figure(figures_dir / "loss_curves.png",
                        "Figure 1. Training loss (running mean of 10 steps) and validation loss per epoch, one panel "
                        "per hyperparameter; x-axis = training tokens seen.", styles, 6.8 / 12))
    story.append(figure(figures_dir / "perplexity_curves.png",
                        "Figure 2. Validation perplexity (solid) and training perplexity (dotted) per epoch, "
                        "log scale; epoch 0 is the untrained model.", styles, 6.8 / 12))

    checks = {name: c["status"] for name, c in sanity.items()}
    n_pass = sum(status == "PASS" for status in checks.values())
    s = sanity
    story.append(p(
        f"<b>Verification.</b> sanity_checks.py passes {n_pass}/{len(checks)} checks: changing future tokens "
        f"changes earlier logits by {s['causal_mask']['max_logit_change_up_to_t']:.1g} (causal mask); two "
        f"micro-batches of 16 reproduce the 32-sequence gradient to "
        f"{s['grad_accumulation']['relative_difference']:.1e} relative error; the untrained model's loss on "
        f"validation text is {s['initial_loss']['initial_loss']:.2f} vs ln({vocab:,}) = "
        f"{s['initial_loss']['ln_vocab_size']:.2f}; and five AdamW steps on MPS match the CPU to "
        f"{s['device_match'].get('max_loss_difference_over_5_steps', float('nan')):.1e}. evaluate.py reloads "
        f"{escape(reload_check['checkpoint'])} (run {escape(str(reload_check['run_name']))}) and recomputes a "
        f"validation loss of {reload_check['val_loss']:.4f}, "
        + ("identical to" if reload_check["abs_difference"] == 0 else
           f"within {reload_check['abs_difference']:.1e} of")
        + " the value logged at the end of training.", styles["body"]))
    return story


NOISE_NATS = 0.03   # single seed per configuration: smaller final-loss gaps are treated as noise


def observations_section(results: dict, runs: dict, styles) -> list:
    rs = results["runs"]
    base = runs["baseline"]
    best = runs[results["best_run"]]
    init = base["initial_val_loss"]
    lo = min(rs, key=lambda r: r["final_val_loss"])
    hi = max(rs, key=lambda r: r["final_val_loss"])

    def gap(run: str) -> float:          # final validation loss minus the baseline's, in nats
        return runs[run]["final_val_loss"] - base["final_val_loss"]

    def train_val_gap(run: str) -> float:
        return runs[run]["final_val_loss"] - runs[run]["final_train_loss"]

    def epoch1(run: str) -> float:
        return runs[run]["val_loss_by_epoch"][1]

    def versus(run: str) -> str:         # "+0.067 nats worse" / "level (+0.002 nats)"
        d = gap(run)
        if abs(d) < NOISE_NATS:
            return f"level with the baseline ({d:+.3f} nats, within noise)"
        return f"{abs(d):.3f} nats {'worse' if d > 0 else 'better'} than the baseline"

    body = styles["body"]
    story = [p("4. Observations and Challenges", styles["h1"])]

    drops = [a - b for a, b in zip(base["val_loss_by_epoch"][1:], base["val_loss_by_epoch"][2:])]
    still_falling = all(r["best_epoch"] == r["epochs"] for r in rs)
    story.append(p(
        f"<b>Overall.</b> Every run lowered the validation loss from {init:.2f} (perplexity "
        f"{math.exp(init):,.0f}, a uniform guess over the vocabulary) to {lo['final_val_loss']:.2f}-"
        f"{hi['final_val_loss']:.2f} (perplexity {lo['final_val_ppl']:.0f}-{hi['final_val_ppl']:.0f}). "
        + ("Validation loss was still falling at the last epoch in every run, " if still_falling else
           "Validation loss peaked before the last epoch in some runs, ")
        + "but by less each epoch (baseline: " + ", ".join(f"-{d:.2f}" for d in drops) + " nats after epoch 1), "
        f"while the gap to training loss widened to {train_val_gap('baseline'):.2f} nats for the baseline even "
        "though training loss is measured with dropout on. In Figure 1 the training loss also steps down at each "
        "epoch boundary, when blocks are seen again: the models are beginning to memorise the 1.5M-token subset. "
        f"The best final validation perplexity was {best['final_val_ppl']:.1f} ({best['run']}); its checkpoint is "
        "submitted as mini_gpt_checkpoint.pt.", body))

    spike = base["largest_loss_jump"]
    spike_text = ""
    if spike["jump"] > 0.4:
        spike_text = (f" The baseline had the sweep's largest loss spike: the 10-step mean jumped to {spike['loss']:.2f} "
                      f"at step {spike['step']:,} and was back to its previous level by step "
                      f"{spike['recovered_by_step']:,}, and validation loss still improved that epoch; a single spike "
                      "at 1e-3 is not evidence of instability, but it is the kind of event a lower rate or a decay "
                      "schedule would dampen.")
    story.append(p(
        f"<b>Learning rate.</b> At 5e-4 the model learned more slowly at first (epoch-1 validation loss "
        f"{epoch1('lr_5e-4'):.3f} vs {epoch1('baseline'):.3f}) and finished {versus('lr_5e-4')}, so with a constant "
        f"schedule and this budget 1e-3 reaches the same point sooner.{spike_text}", body))

    story.append(p(
        f"<b>Batch size.</b> With learning rate and epochs fixed, batch size mainly changes the number of updates. "
        f"Batch 16 ({fmt_int(runs['bs_16']['optimizer_steps'])} steps) was ahead after epoch 1 "
        f"({epoch1('bs_16'):.3f} vs {epoch1('baseline'):.3f}) but finished {versus('bs_16')}, with a wider "
        f"train-validation gap ({train_val_gap('bs_16'):.2f} vs {train_val_gap('baseline'):.2f} nats). Batch 64 "
        f"({fmt_int(runs['bs_64']['optimizer_steps'])} steps) trailed throughout and finished {versus('bs_64')}: "
        "halving the number of updates cost more than doubling them gained.", body))

    removed = base["params_total"] - runs["layers_1"]["params_total"]
    story.append(p(
        f"<b>Depth and width.</b> Removing the second block left the model {versus('layers_1')} while saving only "
        f"{removed / base['params_total']:.1%} of the parameters, so the extra attention and feed-forward layer is "
        f"cheap capacity. Embedding size had the largest effect: 64 dimensions finished {versus('emb_64')} and "
        f"256 dimensions {versus('emb_256')}. The 256-dim model has "
        f"{runs['emb_256']['params_total'] / base['params_total']:.1f}x the parameters, the widest train-validation "
        f"gap ({train_val_gap('emb_256'):.2f} nats) and trained at {fmt_int(runs['emb_256']['train_tokens_per_s'])} "
        f"tokens/s versus {fmt_int(base['train_tokens_per_s'])} for the baseline (timings are affected by thermal "
        "throttling, see below). Because the embedding matrix is also the output layer, width enlarges both the "
        "input representation and the output classifier.", body))

    seq_gap = gap("seq_64")
    seq_reason = (" A plausible reason, not tested here, is that a 2-layer model trained on 7.5M tokens relies "
                  "mostly on nearby tokens, so the longer context adds little, while 64 shorter sequences per batch "
                  "give less correlated gradient samples than 32 longer ones." if seq_gap < 0 else
                  " This matches the expectation that less context makes next-token prediction harder.")
    story.append(p(
        "<b>Sequence length.</b> Halving the context to 64 tokens (with batch 64, so the same 4,096 tokens and "
        f"{fmt_int(runs['seq_64']['optimizer_steps'])} steps as the baseline) finished {versus('seq_64')}; the gap "
        f"is small, close to the {NOISE_NATS} nats noise level.{seq_reason}", body))

    speed_lo, speed_hi = base["train_tokens_per_s_range"]
    story.append(p(
        "<b>Challenges.</b> (1) GPU memory: with 4 GB, a forward pass over more than 2,048 tokens was about 5x "
        "slower per token and 8,192 tokens ran out of memory, because the output layer materialises a "
        "50,257-way distribution for every token; micro-batches with gradient accumulation (verified equivalent) "
        "solved this. (2) Initialisation: PyTorch's default N(0, 1) embedding gave an initial loss of 88 instead "
        "of 10.8 through the tied output layer; GPT-2's N(0, 0.02) fixed it. (3) A PyTorch 2.2 MPS bug silently "
        "skips in-place updates (addcmul_, used inside AdamW) on non-contiguous tensors; all parameters here are "
        "contiguous, which train.py asserts, and MPS training matches the CPU. (4) Compute: the full corpus was "
        "out of reach, so the models see only 1.5M distinct tokens. Sustained load also triggered thermal "
        f"throttling (the baseline slowed from {fmt_int(speed_hi)} to {fmt_int(speed_lo)} tokens/s), so run times "
        "are not comparable across runs. (5) Reproducibility: MPS kernels are not bit-deterministic (repeating "
        "the baseline's first epoch changed its validation loss by 2e-4), and with one seed per configuration, "
        f"gaps below about {NOISE_NATS} nats are treated as noise. Training perplexity is measured with dropout "
        "on while the model is still improving, so early in training it exceeds validation perplexity.", body))
    return story


def build_report(inputs: dict, figures_dir: Path, output: Path, student_name: str, course: str) -> int:
    register_fonts()
    styles = make_styles()
    results, data = inputs["results"], inputs["data"]
    runs = {r["run"]: r for r in results["runs"]}
    best = runs[results["best_run"]]

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=letter, rightMargin=MARGIN, leftMargin=MARGIN,
                            topMargin=0.58 * inch, bottomMargin=0.62 * inch, title="Assignment 2 Report",
                            author=student_name, subject="Building a Small-Scale Foundation Model from Scratch")
    story = [p("Assignment 2 Report", styles["title"]), p(
        "Building a Small-Scale Foundation Model from Scratch"
        f"<br/><b>{escape(student_name)}</b> | {escape(course)}", styles["subtitle"])]
    callout = Table([[p(f"{best['final_val_ppl']:.1f} best validation perplexity", styles["callout"]),
                      p(f"{results['completed_runs']} runs x {best['epochs']} epochs", styles["callout"]),
                      p(f"{data['splits']['train']['tokens'] / 1e6:.1f}M training tokens", styles["callout"])]],
                    colWidths=[CONTENT_WIDTH / 3] * 3)
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),
        ("BOX", (0, 0), (-1, -1), 0.7, BLUE),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story += [callout, Spacer(1, 8)]
    story += model_section(runs, data["tokenizer"]["vocab_size"], styles)
    story += dataset_section(data, runs, styles)
    story += training_section(results, runs, data["tokenizer"]["vocab_size"], inputs["sanity"], inputs["reload"],
                              figures_dir, styles)
    story += observations_section(results, runs, styles)
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return doc.page


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Assignment2_Report.pdf from the experiment outputs")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--output", default="Assignment2_Report.pdf")
    parser.add_argument("--student-name", default="Tianyue Chen")
    parser.add_argument("--course", default="CSYE 7374")
    args = parser.parse_args()

    results_dir = resolve(args.results_dir)
    inputs = {
        "data": load_json(resolve(args.data_dir) / "data_summary.json"),
        "results": load_json(results_dir / "results_summary.json"),
        "sanity": load_json(results_dir / "sanity_checks.json"),
        "reload": load_json(results_dir / "checkpoint_reload.json"),
    }
    output = resolve(args.output)
    pages = build_report(inputs, resolve(args.figures_dir), output, args.student_name, args.course)
    print(f"Report created: {output} ({pages} pages)")


if __name__ == "__main__":
    main()
