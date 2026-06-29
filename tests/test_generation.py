import torch

from mini_gpt.generate import generate_tokens
from mini_gpt.model import MiniGPT, MiniGPTConfig
from mini_gpt.tokenizer import CharTokenizer


def test_generation_can_extend_prompt_to_requested_length():
    tokenizer = CharTokenizer.from_text("abc ")
    config = MiniGPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_layer=1, n_head=2, n_embd=8)
    model = MiniGPT(config)
    prompt = torch.tensor([tokenizer.encode("a")], dtype=torch.long)

    generated = generate_tokens(model, prompt, max_new_tokens=5, greedy=True)
    text = tokenizer.decode(generated[0].tolist())

    assert generated.shape == (1, 6)
    assert len(text) == 6

