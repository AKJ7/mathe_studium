# minigpt – a self-built GPT for Part 3 of the seminar

A GPT-2-style decoder-only transformer in plain PyTorch. Every line maps onto a
formula from Part 2 of the slides. Trains on Intel GPUs (PyTorch `xpu`), NVIDIA
GPUs or CPU.

```
pyproject.toml   dependencies (managed with uv), PyTorch variant chosen via extra
minigpt/
  tokenizer.py   character tokenizer + byte-level BPE (trained on your corpus)
  data.py        downloads/loads the corpus, samples (input, target) batches
  model.py       embedding, causal multi-head attention, MLP, blocks, generate()
  train.py       AdamW + warm-up/cosine LR, bf16 autocast, eval, checkpoints, loss curve
  generate.py    sampling (temperature, top-k, top-p), next-token probabilities, interactive demo
  visualize.py   attention heatmaps, embedding PCA, next-token bar chart -> ../img/
```

## Setup with uv

Pick exactly one PyTorch build:

```bash
cd code
uv sync --extra xpu     # Intel GPU (Arc, Lunar Lake, ...) -- used for the seminar
uv sync --extra cpu     # no GPU
uv sync --extra cuda    # NVIDIA GPU (CUDA 12.8)
```

Check that the Intel GPU is visible:

```bash
uv run python -c "import torch; print(torch.xpu.is_available(), torch.xpu.get_device_name(0))"
```

On Linux the XPU build needs the Intel GPU driver (`intel-opencl-icd` /
Level Zero, included in recent distributions); no oneAPI installation is required.

## Train

```bash
uv run minigpt-train --preset tiny                    # 0.8 M params: ~2 min on Intel Arc 140V, ~11 min on CPU
uv run minigpt-train --preset small                   # 10.8 M params, 2 500 steps: ~21 min on Intel Arc 140V
uv run minigpt-train --tokenizer bpe --vocab-size 512
uv run minigpt-train --data grimm                     # or faust, or path/to/any.txt
uv run minigpt-train --device cpu --dtype fp32        # force CPU / full precision
```

The device is picked automatically (xpu > cuda > mps > cpu). On XPU/CUDA the
forward pass runs in bfloat16 mixed precision (`--dtype bf16`, default).

Integrated Intel GPUs share system RAM. The `small` preset therefore uses
micro-batches of 32 with 2 gradient-accumulation steps (effective batch 64) and
the fused `F.scaled_dot_product_attention` kernel; it peaks at ~3.3 GB. If the
process is OOM-killed, close other applications or use `--batch-size 16 --grad-accum 4`.
`--manual-attention` switches to the hand-written attention from the slides.

Outputs go to `out/<data>-<preset>-<tokenizer>/` (`ckpt.pt` = checkpoint with the best
validation loss, `ckpt_last.pt` = final weights, `tokenizer.json`,
`log.csv`, `samples.txt` with one sample per evaluation, so you can show how
gibberish turns into Shakespeare). The loss curve is written to `../img/loss_curve.png`
and is picked up by the slides automatically.

Project Gutenberg sometimes blocks automated downloads (HTTP 503). In that case
download the `.txt` in a browser and pass the path via `--data`.

## Demo

```bash
CK=out/shakespeare-small-char
uv run minigpt-generate --ckpt $CK --prompt "ROMEO:" --temperatures 0 0.8 1.5
uv run minigpt-generate --ckpt $CK --prompt "To be or not to b" --show-probs
uv run minigpt-generate --ckpt $CK --interactive     # '?prompt' shows next-token probabilities
uv run minigpt-visualize --ckpt $CK                  # figures for the slides
```
