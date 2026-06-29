import csv
from dataclasses import asdict
from pathlib import Path

import torch

from .data import get_batch
from .model import MiniGPT, MiniGPTConfig
from .tokenizer import CharTokenizer

DEFAULT_TEXT = """
Mini GPT from scratch.
We train a tiny character language model.
The goal is to understand tokens, attention, loss, and generation.
Small code, clear shapes, useful interview stories.
"""

DEFAULT_CHECKPOINT_PATH = Path("checkpoints/mini_gpt.pt")
DEFAULT_HISTORY_PATH = Path("runs/loss_history.csv")


def split_train_val(token_ids: list[int], block_size: int, val_fraction: float = 0.2) -> tuple[list[int], list[int]]:
    if len(token_ids) <= block_size:
        raise ValueError("token_ids must be longer than block_size")
    if len(token_ids) < 2 * (block_size + 1):
        return token_ids, token_ids

    split_idx = int(len(token_ids) * (1 - val_fraction))
    split_idx = max(block_size + 1, min(split_idx, len(token_ids) - block_size - 1))
    return token_ids[:split_idx], token_ids[split_idx:]


@torch.no_grad()
def eval_loss(
    model: MiniGPT,
    token_ids: list[int],
    block_size: int,
    batch_size: int,
    eval_iters: int = 5,
    device: str = "cpu",
) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []

    for _ in range(eval_iters):
        x, y = get_batch(token_ids, block_size, batch_size, device=device)
        _, loss = model(x, y)
        assert loss is not None
        losses.append(loss.item())

    if was_training:
        model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path: str | Path, model: MiniGPT, tokenizer: CharTokenizer) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(model.config),
            "tokenizer_vocab": tokenizer.itos,
        },
        checkpoint_path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[MiniGPT, CharTokenizer]:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    config = MiniGPTConfig(**checkpoint["config"])
    tokenizer = CharTokenizer(checkpoint["tokenizer_vocab"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def write_history_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writeheader()


def append_history(path: Path, step: int, train_loss: float, val_loss: float) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "eval_loss"])
        writer.writerow(
            {
                "step": step,
                "train_loss": f"{train_loss:.6f}",
                "eval_loss": f"{val_loss:.6f}",
            }
        )


def train_tiny(
    steps: int = 50,
    batch_size: int = 8,
    block_size: int = 32,
    learning_rate: float = 3e-3,
    device: str = "cpu",
    eval_interval: int = 10,
    eval_iters: int = 5,
    checkpoint_path: str | Path | None = DEFAULT_CHECKPOINT_PATH,
    history_path: str | Path | None = DEFAULT_HISTORY_PATH,
) -> tuple[MiniGPT, CharTokenizer]:
    torch.manual_seed(1337)
    tokenizer = CharTokenizer.from_text(DEFAULT_TEXT)
    token_ids = tokenizer.encode(DEFAULT_TEXT)
    train_ids, val_ids = split_train_val(token_ids, block_size)

    config = MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
    )
    model = MiniGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    history = Path(history_path) if history_path is not None else None
    if history is not None:
        write_history_header(history)

    model.train()
    for step in range(steps):
        x, y = get_batch(train_ids, block_size, batch_size, device=device)
        _, loss = model(x, y)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        should_eval = step == 0 or (step + 1) % eval_interval == 0 or step + 1 == steps
        if should_eval:
            train_loss = loss.item()
            val_loss = eval_loss(model, val_ids, block_size, batch_size, eval_iters, device)
            print(f"step {step + 1:03d} | train loss {train_loss:.4f} | eval loss {val_loss:.4f}")
            if history is not None:
                append_history(history, step + 1, train_loss, val_loss)

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, model, tokenizer)
        print(f"saved checkpoint to {checkpoint_path}")

    return model, tokenizer


if __name__ == "__main__":
    train_tiny()
