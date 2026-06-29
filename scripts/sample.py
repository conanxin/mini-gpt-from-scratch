from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_gpt.generate import generate_tokens
from mini_gpt.train import train_tiny


if __name__ == "__main__":
    model, tokenizer = train_tiny(steps=30)
    prompt = "Mini"
    start = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    generated = generate_tokens(model, start, max_new_tokens=120, temperature=0.8, top_k=8)
    print("\n--- sample ---")
    print(tokenizer.decode(generated[0].tolist()))

