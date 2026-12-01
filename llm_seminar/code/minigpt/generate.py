"""
Generate text with a trained mini-GPT -- for the live demo.

Examples
--------
    uv run minigpt-generate --ckpt out/shakespeare-tiny-char --prompt "ROMEO:"
    uv run minigpt-generate --ckpt out/shakespeare-tiny-char --temperatures 0.2 0.8 1.5
    uv run minigpt-generate --ckpt out/shakespeare-tiny-char --interactive
    uv run minigpt-generate --ckpt out/shakespeare-tiny-char --prompt "To be or not to" --show-probs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import load_tokenizer
from .train import pick_device


def load_model(ckpt_dir: str | Path, device: str):
    ckpt_dir = Path(ckpt_dir)
    ckpt = torch.load(ckpt_dir / "ckpt.pt", map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, load_tokenizer(ckpt_dir / "tokenizer.json")


def show_next_token_probs(model, tok, prompt: str, device: str, k: int = 10, temperature: float = 1.0):
    """Print the top-k next-token distribution: the 'bar chart' of Part 1."""
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    probs = model.next_token_probs(idx, temperature)[0]
    top = torch.topk(probs, k)
    print(f"\nP(next token | {prompt!r}),  temperature = {temperature}")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {tok.token_str(i)!r:>10}  {p:6.3f}  {'#' * int(round(p * 60))}")


def generate(model, tok, prompt, device, n, temperature, top_k, top_p, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    ids = tok.encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, n, temperature=temperature, top_k=top_k, top_p=top_p)
    return tok.decode(out[0].tolist())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="directory containing ckpt.pt and tokenizer.json")
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--n", type=int, default=400, help="number of new tokens")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--temperatures", type=float, nargs="+", help="compare several temperatures")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--show-probs", action="store_true", help="print the next-token distribution")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    model, tok = load_model(args.ckpt, device)
    print(f"loaded model with {model.num_params() / 1e6:.2f} M parameters, vocab {tok.vocab_size}")

    if args.interactive:
        print("type a prompt (empty line to quit); prefix with '?' to see next-token probabilities")
        while True:
            try:
                prompt = input("\n>>> ")
            except EOFError:
                break
            if not prompt:
                break
            if prompt.startswith("?"):
                show_next_token_probs(model, tok, prompt[1:], device, temperature=args.temperature)
                continue
            print(generate(model, tok, prompt, device, args.n, args.temperature, args.top_k, args.top_p))
        return

    if args.show_probs:
        for t in args.temperatures or [args.temperature]:
            show_next_token_probs(model, tok, args.prompt, device, temperature=t)
        return

    for t in args.temperatures or [args.temperature]:
        print(f"\n===== temperature {t} =====")
        print(generate(model, tok, args.prompt, device, args.n, t, args.top_k, args.top_p, args.seed))


if __name__ == "__main__":
    main()
