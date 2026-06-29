from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .block import TransformerBlock


@dataclass
class MiniGPTConfig:
    vocab_size: int
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    dropout: float = 0.0


class MiniGPT(nn.Module):
    """A minimal decoder-only GPT model."""

    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config.n_embd,
                    config.n_head,
                    config.block_size,
                    config.dropout,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, time = idx.shape
        if time > self.config.block_size:
            raise ValueError("sequence length exceeds block_size")

        positions = torch.arange(time, device=idx.device)
        token_emb = self.token_embedding(idx)          # [B, T, C]
        pos_emb = self.position_embedding(positions)   # [T, C]
        x = token_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)                       # [B, T, vocab_size]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(batch * time, self.config.vocab_size),
                targets.view(batch * time),
            )
        return logits, loss

