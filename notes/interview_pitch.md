# Interview Pitch

## 30-second version

I built a Mini GPT from scratch to demonstrate that I understand the full language-modeling path, not to train a strong model. The project includes a character tokenizer, batch construction, token and position embeddings, causal self-attention, Transformer blocks, a training loop, generation, sampling, and tests for shape, mask, model forward, and generation behavior.

## 3-minute version

The data path starts with raw text and a character-level tokenizer. The data loader builds `x` and `y`, where `y` is shifted one token to the right. The model maps token ids through token and position embeddings, then applies decoder-only Transformer blocks. Each block uses pre-norm residual attention and an MLP.

The attention module makes the key language-modeling constraint explicit: each position can only attend to the past and itself. I test this by changing future tokens and checking that the first position output does not change.

Training is intentionally tiny. The point is not model quality, but being able to explain logits, cross entropy, backward, optimizer step, and why loss should decrease on a small corpus. Generation supports greedy, temperature, and top-k sampling, with top-p left as a clear next extension.

## Deep-dive questions to prepare

- What are the shapes of `q`, `k`, `v`, and attention scores?
- Why does causal masking prevent leakage?
- Why is `y` shifted one token to the right?
- What does temperature change in the output distribution?
- How would you add KV cache or top-p sampling next?

