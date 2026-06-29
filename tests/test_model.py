import torch

from mini_gpt.model import MiniGPT, MiniGPTConfig


def test_model_forward_shape_and_loss():
    config = MiniGPTConfig(vocab_size=11, block_size=8, n_layer=2, n_head=4, n_embd=16)
    model = MiniGPT(config)
    idx = torch.randint(0, config.vocab_size, (2, 8))
    targets = torch.randint(0, config.vocab_size, (2, 8))

    logits, loss = model(idx, targets)

    assert logits.shape == (2, 8, config.vocab_size)
    assert loss is not None
    assert loss.ndim == 0

