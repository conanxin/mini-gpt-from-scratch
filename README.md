# mini-gpt-from-scratch

A minimal Python + PyTorch Mini GPT project for OpenAI / AI Lab / Research Engineer / GenAI Engineer interview preparation.

The goal is not to train a strong model. The goal is to implement the core language-modeling path with small, readable code: tokenizer, data loader, embedding, causal self-attention, Transformer block, training loop, generation, sampling, and tests.

## Why This Helps AI Lab Interview Prep

AI Lab interviews often test whether you can connect concepts to working code. This project gives you a concrete artifact to discuss:

- how text becomes token ids
- how `x` and shifted `y` batches are built
- how decoder-only causal attention works
- how logits and cross entropy connect
- how a training loop performs forward, backward, and optimizer step
- how greedy, temperature, and top-k sampling change generation
- how to test masks, shapes, and generation behavior

It pairs with the learning roadmap page:

https://conanxin.github.io/openai-interview-roadmap/#/projects/mini-gpt

## Module Structure

```text
src/mini_gpt/
  tokenizer.py   # character-level tokenizer
  data.py        # x/y batch construction
  attention.py   # scaled dot-product causal self-attention
  block.py       # Transformer block
  model.py       # MiniGPT model
  train.py       # tiny training loop
  generate.py    # greedy, temperature, top-k generation
tests/
  test_tokenizer.py
  test_attention.py
  test_model.py
  test_generation.py
notes/
  transformer_shapes.md
  sampling.md
  interview_pitch.md
```

## Install

```bash
pip install -e ".[dev]"
```

## Train

```bash
python scripts/train_tiny.py
```

This runs a tiny CPU-friendly training loop on built-in text and prints loss every few steps.

## Generate

```bash
python scripts/sample.py
```

This trains a tiny model briefly and samples text with temperature and top-k sampling.

## Test

```bash
pytest
```

## Learning Route

1. Read `src/mini_gpt/tokenizer.py` and confirm `encode` / `decode`.
2. Read `src/mini_gpt/data.py` and verify that `y` is `x` shifted right.
3. Read `src/mini_gpt/attention.py` and trace `q/k/v` shapes.
4. Read `src/mini_gpt/block.py` and identify residual connections.
5. Read `src/mini_gpt/model.py` and follow token ids to logits and loss.
6. Run `python scripts/train_tiny.py`.
7. Run `python scripts/sample.py`.
8. Read `notes/interview_pitch.md` and practice explaining the project.

## Interview Pitch

Short version:

I implemented a Mini GPT from scratch to prove that I understand the full language-modeling chain. It includes tokenizer, batch construction, embeddings, causal self-attention, Transformer blocks, training, generation, sampling, and tests. The project is intentionally tiny so each tensor shape, mask, loss, and decoding choice is easy to inspect and explain.

For a longer version, see:

```text
notes/interview_pitch.md
```

## Next Steps

- implement top-p sampling
- add BPE tokenizer
- add checkpoint save/load
- add eval loop and loss curves
- add KV cache for generation
- write a richer project README with diagrams and sample outputs

