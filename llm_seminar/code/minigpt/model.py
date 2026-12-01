"""
A minimal GPT (decoder-only transformer) in PyTorch.

Every class maps 1:1 onto a formula of Part 2 of the presentation:

    H0  = W_E[x] + W_P[pos]                                  (Embedding)
    A   = H + MHA(LN(H)),  MHA = softmax(QK^T/sqrt(d_k) + M) V  (Attention)
    H'  = A + MLP(LN(A)),  MLP = GELU(h W1 + b1) W2 + b2     (Feed-forward)
    Z   = LN(H_L) W_U,     W_U = W_E^T                        (weight tying)
    p   = softmax(Z / tau)                                   (next-token distribution)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65  # V
    block_size: int = 256  # T_max (context length)
    n_layer: int = 6  # L
    n_head: int = 6  # n_h
    n_embd: int = 384  # d
    dropout: float = 0.1
    bias: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Multi-head attention with causal mask.

    The "manual" path is the slide formula line by line and is used whenever the
    attention weights should be stored for visualisation. Otherwise PyTorch's fused
    F.scaled_dot_product_attention computes *the same function* without keeping the
    (T x T) weight matrix in memory -- important on integrated GPUs that share RAM.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.d_k = cfg.n_embd // cfg.n_head
        # W_Q, W_K, W_V for all heads packed into one (d x 3d) matrix
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)  # W_O
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # M: lower-triangular mask, 1 = "may look", 0 = "future"
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)
        self.last_attn: torch.Tensor | None = None  # filled when store_attn=True
        self.store_attn = False
        self.use_fused = True
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        # (B, T, d) -> (B, n_h, T, d_k)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        if self.use_fused and not self.store_attn:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
            y = y.transpose(1, 2).contiguous().view(B, T, d)
            return self.resid_drop(self.proj(y))

        # scores = Q K^T / sqrt(d_k) + M
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        alpha = F.softmax(scores, dim=-1)  # row-wise softmax -> attention weights
        if self.store_attn:
            self.last_attn = alpha.detach()
        alpha = self.attn_drop(alpha)

        y = alpha @ v  # convex combination of value vectors
        y = y.transpose(1, 2).contiguous().view(B, T, d)  # concat heads
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)  # W1, b1
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)  # W2, b2
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-norm transformer block with two residual connections."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # tokens talk
        x = x + self.mlp(self.ln2(x))  # tokens think
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # W_E
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # W_P (learned positions)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # W_U
        self.lm_head.weight = self.wte.weight  # weight tying: W_U = W_E^T

        self.apply(self._init_weights)
        # GPT-2 trick: scale residual projections by 1/sqrt(2L) so that the
        # variance of the residual stream does not grow with depth
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wpe.weight.numel() + self.wte.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) token IDs. Returns logits (B, T, V) and optional CE loss."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))  # H^(0)
        for block in self.blocks:  # H^(l) = Block_l(H^(l-1))
            x = block(x)
        logits = self.lm_head(self.ln_f(x))  # Z = LN(H^(L)) W_U

        loss = None
        if targets is not None:
            # cross-entropy = -mean log p_theta(x_{t+1} | x_{<=t}) over all B*T positions
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def next_token_probs(self, idx: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Probability distribution over the next token for the last position."""
        idx = idx[:, -self.cfg.block_size :]
        logits, _ = self(idx)
        return F.softmax(logits[:, -1, :] / max(temperature, 1e-8), dim=-1)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling: predict -> sample -> append -> repeat."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]  # crop to context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if temperature <= 0:  # greedy decoding (tau -> 0)
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    cum = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    # remove tokens once the cumulative mass *before* them exceeds p
                    remove = cum - F.softmax(sorted_logits, dim=-1) > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    def set_store_attention(self, flag: bool) -> None:
        for block in self.blocks:
            block.attn.store_attn = flag
