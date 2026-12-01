"""
Figures for the slides (saved to ../img/):

* attention.png   - attention weights alpha_{st} of every head in one layer
* embeddings.png  - 2-D PCA of the learned token embeddings W_E
* next_token.png  - bar chart of the next-token distribution for a prompt

    uv run minigpt-visualize --ckpt out/shakespeare-tiny-char --prompt "ROMEO: What light"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .generate import load_model
from .train import IMG_DIR, pick_device

BLUE = "#004b93"


def plot_attention(model, tok, prompt, device, layer, path):
    ids = tok.encode(prompt)[-model.cfg.block_size :]
    labels = [repr(tok.token_str(i))[1:-1] or "␣" for i in ids]
    labels = ["␣" if s == " " else s for s in labels]
    model.set_store_attention(True)
    with torch.no_grad():
        model(torch.tensor([ids], device=device))
    att = model.blocks[layer].attn.last_attn[0].cpu()  # (n_head, T, T)
    model.set_store_attention(False)

    n_h = att.shape[0]
    cols = min(n_h, 3)
    rows = (n_h + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for h in range(rows * cols):
        ax = axes[h // cols][h % cols]
        if h >= n_h:
            ax.axis("off")
            continue
        ax.imshow(att[h], cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"Schicht {layer + 1}, Kopf {h + 1}")
        ax.set_xticks(range(len(labels)), labels, fontsize=7, rotation=90)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xlabel("betrachtetes Token t (Key)")
        ax.set_ylabel("Query-Position s")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")


def plot_embeddings(model, tok, path, max_tokens=120):
    W = model.wte.weight.detach().cpu()
    W = W[: min(max_tokens, W.shape[0])]
    W = W - W.mean(0)
    U, S, V = torch.pca_lowrank(W, q=2, center=False)
    P = W @ V[:, :2]
    fig, ax = plt.subplots(figsize=(6, 5))
    for i in range(P.shape[0]):
        s = tok.token_str(i)
        s = {"\n": "\\n", " ": "␣"}.get(s, s)
        c = "#d9822b" if s.strip().isdigit() else (BLUE if s.isalpha() and s.islower() else
                                                    "#2a9d4b" if s.isalpha() else "gray")
        ax.annotate(s, (P[i, 0], P[i, 1]), fontsize=9, color=c, ha="center", va="center")
    ax.set_xlim(P[:, 0].min() * 1.1, P[:, 0].max() * 1.1)
    ax.set_ylim(P[:, 1].min() * 1.1, P[:, 1].max() * 1.1)
    ax.set_title("Token-Embeddings $W_E$ (PCA, erste 2 Komponenten)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")


def plot_next_token(model, tok, prompt, device, path, k=12):
    idx = torch.tensor([tok.encode(prompt)], device=device)
    probs = model.next_token_probs(idx)[0].cpu()
    top = torch.topk(probs, k)
    labels = [{"\n": "\\n", " ": "␣"}.get(tok.token_str(i), tok.token_str(i)) for i in top.indices.tolist()]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(range(k)[::-1], top.values, color=BLUE)
    ax.set_yticks(range(k)[::-1], labels)
    ax.set_xlabel("Wahrscheinlichkeit")
    ax.set_title(f"P(nächstes Token | \"{prompt[-30:]}\")")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="ROMEO: What light through yonder window")
    ap.add_argument("--layer", type=int, default=-1, help="layer index for attention plot (-1 = last)")
    ap.add_argument("--out", default=str(IMG_DIR))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    model, tok = load_model(args.ckpt, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    layer = args.layer % model.cfg.n_layer
    plot_attention(model, tok, args.prompt[-40:], device, layer, out / "attention.png")
    plot_embeddings(model, tok, out / "embeddings.png")
    plot_next_token(model, tok, args.prompt, device, out / "next_token.png")


if __name__ == "__main__":
    main()
