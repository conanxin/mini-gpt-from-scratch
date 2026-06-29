import torch

from mini_gpt.generate import generate_tokens
from mini_gpt.model import MiniGPT, MiniGPTConfig
from mini_gpt.tokenizer import CharTokenizer


def make_model_and_prompt():
    tokenizer = CharTokenizer.from_text("abc ")
    config = MiniGPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_layer=1, n_head=2, n_embd=8)
    model = MiniGPT(config)
    prompt = torch.tensor([tokenizer.encode("a")], dtype=torch.long)
    return model, tokenizer, prompt


def test_greedy_generation_can_extend_prompt_to_requested_length():
    model, tokenizer, prompt = make_model_and_prompt()

    generated = generate_tokens(model, prompt, max_new_tokens=5, greedy=True)
    text = tokenizer.decode(generated[0].tolist())

    assert generated.shape == (1, 6)
    assert len(text) == 6


def test_temperature_generation_can_extend_prompt_to_requested_length():
    model, _, prompt = make_model_and_prompt()

    generated = generate_tokens(model, prompt, max_new_tokens=4, temperature=0.8)

    assert generated.shape == (1, 5)


def test_top_k_generation_can_extend_prompt_to_requested_length():
    model, _, prompt = make_model_and_prompt()

    generated = generate_tokens(model, prompt, max_new_tokens=4, temperature=0.8, top_k=2)

    assert generated.shape == (1, 5)


def test_top_p_generation_can_extend_prompt_to_requested_length():
    model, _, prompt = make_model_and_prompt()

    generated = generate_tokens(model, prompt, max_new_tokens=4, temperature=0.8, top_p=0.9)

    assert generated.shape == (1, 5)


def test_top_k_and_top_p_can_be_combined():
    model, _, prompt = make_model_and_prompt()

    generated = generate_tokens(model, prompt, max_new_tokens=4, temperature=0.8, top_k=3, top_p=0.9)

    assert generated.shape == (1, 5)
