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


def train_tiny(
    steps: int = 50,
    batch_size: int = 8,
    block_size: int = 32,
    learning_rate: float = 3e-3,
    device: str = "cpu",
) -> tuple[MiniGPT, CharTokenizer]:
    torch.manual_seed(1337)
    tokenizer = CharTokenizer.from_text(DEFAULT_TEXT)
    token_ids = tokenizer.encode(DEFAULT_TEXT)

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

    model.train()
    for step in range(steps):
        x, y = get_batch(token_ids, block_size, batch_size, device=device)
        _, loss = model(x, y)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 0 or (step + 1) % 10 == 0:
            print(f"step {step + 1:03d} | loss {loss.item():.4f}")

    return model, tokenizer


if __name__ == "__main__":
    train_tiny()

