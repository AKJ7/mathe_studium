"""
Train a mini-GPT from scratch.

Examples
--------
    uv run minigpt-train --preset tiny                     # a few minutes, even on CPU
    uv run minigpt-train --preset small                    # Intel XPU / GPU (10.8 M params)
    uv run minigpt-train --preset small --device cpu --dtype fp32
    uv run minigpt-train --data faust --tokenizer bpe --vocab-size 512
    uv run minigpt-train --data my_text.txt --preset tiny
"""

from __future__ import annotations

import argparse
import functools
import contextlib
import csv
import math
import time
from pathlib import Path

import torch

from .data import TokenDataset, load_text

print = functools.partial(print, flush=True)  # live output also when piped to a file
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer, CharTokenizer, save_tokenizer

ROOT = Path(__file__).resolve().parent.parent  # .../code
IMG_DIR = ROOT.parent / "img"  # picked up by the LaTeX slides (\graphicspath{../img/})

PRESETS = {
    # ~0.8 M parameters: trains on a laptop CPU in a few minutes
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0,
                 batch_size=32, max_iters=3000, lr=1e-3, eval_interval=250),
    # ~10.8 M parameters: the model from the slides, Intel XPU / GPU recommended
    # batch 32 x 2 accumulation steps = effective batch 64, fits in ~2 GB shared memory
    "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2,
                  batch_size=32, grad_accum=2, max_iters=2500, lr=1e-3, eval_interval=250),
}


def pick_device() -> str:
    """Prefer an accelerator: Intel XPU, NVIDIA CUDA, Apple MPS, else CPU."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_name(device: str) -> str:
    if device == "xpu":
        return f"xpu ({torch.xpu.get_device_name(0)})"
    if device == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return device


def autocast_ctx(device: str, dtype: str):
    """bfloat16 mixed precision on XPU/CUDA: matmuls in bf16, weights and loss in fp32."""
    if dtype == "bf16" and device in ("xpu", "cuda"):
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def synchronize(device: str) -> None:
    if device == "xpu":
        torch.xpu.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def lr_at(it: int, max_lr: float, warmup: int, max_iters: int) -> float:
    """Linear warm-up followed by cosine decay to max_lr/10 (slide "Optimiser: Adam(W)")."""
    min_lr = max_lr / 10
    if it < warmup:
        return max_lr * (it + 1) / warmup
    progress = (it - warmup) / max(1, max_iters - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model, ds, cfg, batch_size, device, eval_iters=50, dtype="fp32"):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = ds.get_batch(split, batch_size, cfg.block_size, device)
            with autocast_ctx(device, dtype):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def sample_text(model, tok, device, prompt="\n", n=200, temperature=0.8):
    ids = tok.encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    out = model.generate(idx, n, temperature=temperature, top_k=50)
    model.train()
    return tok.decode(out[0].tolist())


def plot_losses(log_rows, path: Path, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> skipping loss plot")
        return
    its = [r["iter"] for r in log_rows]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(its, [r["train_loss"] for r in log_rows], label="Training", color="#004b93")
    ax.plot(its, [r["val_loss"] for r in log_rows], label="Validierung", color="#d9822b")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Kreuzentropie-Verlust (nats)")
    best = min(log_rows, key=lambda r: r["val_loss"])
    ax.axvline(best["iter"], color="gray", ls="--", lw=1)
    ax.annotate(f"bestes Modell\n(Val. {best['val_loss']:.3f})".replace(".", ","),
                (best["iter"], best["val_loss"]), xytext=(-10, 40), textcoords="offset points",
                ha="right", fontsize=8, color="gray", arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved loss curve to {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="shakespeare", help="shakespeare | grimm | faust | path/to/file.txt")
    ap.add_argument("--preset", default="tiny", choices=PRESETS)
    ap.add_argument("--tokenizer", default="char", choices=["char", "bpe"])
    ap.add_argument("--vocab-size", type=int, default=512, help="only for --tokenizer bpe")
    ap.add_argument("--max-iters", type=int, help="override preset")
    ap.add_argument("--batch-size", type=int, help="override preset")
    ap.add_argument("--lr", type=float, help="override preset")
    ap.add_argument("--grad-accum", type=int, help="gradient accumulation steps (override preset)")
    ap.add_argument("--manual-attention", action="store_true",
                    help="use the hand-written attention (slide formula) instead of the fused kernel")
    ap.add_argument("--out", default=None, help="output directory (default: code/out/<data>-<preset>)")
    ap.add_argument("--device", default=None, help="xpu | cuda | mps | cpu (default: auto)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"],
                    help="bf16 = mixed precision on XPU/CUDA (ignored on CPU)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    p = dict(PRESETS[args.preset])
    p.setdefault("grad_accum", 1)
    for k in ("max_iters", "batch_size", "lr", "grad_accum"):
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    device = args.device or pick_device()
    data_name = Path(args.data).stem
    out_dir = Path(args.out) if args.out else ROOT / "out" / f"{data_name}-{args.preset}-{args.tokenizer}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) data + tokenizer -------------------------------------------------------
    text = load_text(args.data)
    print(f"corpus: {len(text):,} characters")
    if args.tokenizer == "char":
        tok = CharTokenizer.train(text)
    else:
        print(f"training BPE tokenizer with vocab size {args.vocab_size} ...")
        tok = BPETokenizer.train(text, args.vocab_size)
    ids = tok.encode(text)
    print(f"tokens: {len(ids):,}  vocab size V = {tok.vocab_size}  "
          f"({len(text) / len(ids):.2f} chars/token)")
    save_tokenizer(tok, out_dir / "tokenizer.json")
    ds = TokenDataset(ids)

    # 2) model --------------------------------------------------------------------
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=p["block_size"], n_layer=p["n_layer"],
                    n_head=p["n_head"], n_embd=p["n_embd"], dropout=p["dropout"])
    model = GPT(cfg).to(device)
    if args.manual_attention:
        for b in model.blocks:
            b.attn.use_fused = False
    print(f"model: {model.num_params() / 1e6:.2f} M parameters "
          f"({model.num_params(non_embedding=True) / 1e6:.2f} M non-embedding, "
          f"12*L*d^2 = {12 * cfg.n_layer * cfg.n_embd ** 2 / 1e6:.2f} M)  on {device_name(device)}, "
          f"{args.dtype if device in ('xpu', 'cuda') else 'fp32'}")
    print(f"loss of random guessing: ln V = {math.log(tok.vocab_size):.3f}")

    # AdamW: weight decay only on matrices (not on biases / LayerNorm gains)
    decay = [p_ for p_ in model.parameters() if p_.dim() >= 2]
    no_decay = [p_ for p_ in model.parameters() if p_.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=p["lr"], betas=(0.9, 0.95))

    # 3) training loop --------------------------------------------------------------
    log_rows, samples = [], []
    best_val = float("inf")
    warmup = max(1, p["max_iters"] // 20)
    t0 = time.time()
    for it in range(p["max_iters"] + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(it, p["lr"], warmup, p["max_iters"])

        if it % p["eval_interval"] == 0 or it == p["max_iters"]:
            losses = estimate_loss(model, ds, cfg, p["batch_size"], device, dtype=args.dtype)
            s = sample_text(model, tok, device, n=150)
            log_rows.append({"iter": it, "train_loss": losses["train"], "val_loss": losses["val"],
                             "val_ppl": math.exp(losses["val"]), "time_s": time.time() - t0})
            samples.append(f"===== iter {it}  val loss {losses['val']:.3f} =====\n{s}\n")
            print(f"iter {it:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                  f"| ppl {math.exp(losses['val']):6.2f} | {time.time() - t0:6.1f}s")
            print("   sample:", s[:120].replace("\n", " / "))
            if losses["val"] < best_val:  # early stopping: keep the best model on validation data
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "iter": it,
                            "val_loss": best_val}, out_dir / "ckpt.pt")
        if it == p["max_iters"]:
            break

        opt.zero_grad(set_to_none=True)
        for _ in range(p["grad_accum"]):  # gradient accumulation: sum grads of several micro-batches
            x, y = ds.get_batch("train", p["batch_size"], cfg.block_size, device)
            with autocast_ctx(device, args.dtype):
                _, loss = model(x, y)  # forward pass + cross-entropy
            (loss / p["grad_accum"]).backward()  # backpropagation
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()  # AdamW update
    synchronize(device)

    # 4) save everything ----------------------------------------------------------------
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "iter": it}, out_dir / "ckpt_last.pt")
    with open(out_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        w.writerows(log_rows)
    (out_dir / "samples.txt").write_text("\n".join(samples), encoding="utf-8")
    print(f"saved best checkpoint (val {best_val:.3f}) as ckpt.pt, final as ckpt_last.pt, "
          f"log and samples to {out_dir}")
    if not args.no_plot:
        plot_losses(log_rows, IMG_DIR / "loss_curve.png",
                    f"{data_name}, {model.num_params() / 1e6:.1f}".replace(".", ",")
                    + f" Mio. Parameter, {'Zeichen' if args.tokenizer == 'char' else 'BPE'}-Tokens, {device}")


if __name__ == "__main__":
    main()
