import torch

from mini_gpt.attention import CausalSelfAttention


def test_attention_output_shape():
    attn = CausalSelfAttention(n_embd=8, n_head=2, block_size=4)
    x = torch.randn(3, 4, 8)

    y = attn(x)

    assert y.shape == (3, 4, 8)


def test_causal_attention_does_not_use_future_tokens():
    torch.manual_seed(0)
    attn = CausalSelfAttention(n_embd=8, n_head=2, block_size=4)
    attn.eval()

    x = torch.randn(1, 4, 8)
    changed_future = x.clone()
    changed_future[:, 1:, :] = torch.randn_like(changed_future[:, 1:, :]) * 100

    y1 = attn(x)
    y2 = attn(changed_future)

    assert torch.allclose(y1[:, 0, :], y2[:, 0, :], atol=1e-5)

