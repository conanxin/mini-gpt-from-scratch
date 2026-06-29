import torch
from torch.nn import functional as F

from .model import MiniGPT


def _apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    if top_k is None:
        return logits
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    k = min(top_k, logits.size(-1))
    values, _ = torch.topk(logits, k)
    cutoff = values[:, [-1]]
    return logits.masked_fill(logits < cutoff, float("-inf"))


def _apply_top_p(logits: torch.Tensor, top_p: float | None) -> torch.Tensor:
    if top_p is None:
        return logits
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in the range (0, 1]")
    if top_p == 1:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    sorted_remove = cumulative_probs > top_p
    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
    sorted_remove[..., 0] = False

    filtered_sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
    filtered_logits = torch.full_like(logits, float("-inf"))
    filtered_logits.scatter_(dim=-1, index=sorted_indices, src=filtered_sorted_logits)
    return filtered_logits


@torch.no_grad()
def generate_tokens(
    model: MiniGPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    greedy: bool = False,
) -> torch.Tensor:
    """Generate token ids from a prompt tensor of shape [batch, time]."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")

    model.eval()
    for _ in range(max_new_tokens):
        context = idx[:, -model.config.block_size :]
        logits, _ = model(context)
        next_logits = logits[:, -1, :] / temperature
        next_logits = _apply_top_k(next_logits, top_k)
        next_logits = _apply_top_p(next_logits, top_p)

        if greedy:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        idx = torch.cat([idx, next_id], dim=1)
    return idx
