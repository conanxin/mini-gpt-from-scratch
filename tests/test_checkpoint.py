import torch

from mini_gpt.model import MiniGPT, MiniGPTConfig
from mini_gpt.tokenizer import CharTokenizer
from mini_gpt.train import load_checkpoint, save_checkpoint


def test_checkpoint_save_load_smoke(tmp_path):
    tokenizer = CharTokenizer.from_text("abc ")
    config = MiniGPTConfig(vocab_size=tokenizer.vocab_size, block_size=8, n_layer=1, n_head=2, n_embd=8)
    model = MiniGPT(config)
    checkpoint_path = tmp_path / "mini_gpt.pt"

    save_checkpoint(checkpoint_path, model, tokenizer)
    loaded_model, loaded_tokenizer = load_checkpoint(checkpoint_path)

    idx = torch.tensor([tokenizer.encode("ab")], dtype=torch.long)
    logits, loss = loaded_model(idx)

    assert loaded_tokenizer.decode(tokenizer.encode("abc")) == "abc"
    assert loaded_model.config.vocab_size == config.vocab_size
    assert logits.shape == (1, 2, config.vocab_size)
    assert loss is None
