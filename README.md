# mini-gpt-from-scratch

A minimal Python + PyTorch Mini GPT project for OpenAI / AI Lab / Research Engineer / GenAI Engineer interview preparation.

The goal is not to train a strong model. The goal is to implement the core language-modeling path with small, readable code: tokenizer, data loader, embedding, causal self-attention, Transformer block, training loop, eval loop, generation, sampling, checkpoints, loss history, and tests.

## Current Features

- character-level tokenizer with `encode`, `decode`, and `vocab_size`
- shifted `x` / `y` language-model batches
- scaled dot-product causal self-attention
- decoder-only Transformer block with LayerNorm, MLP, and residual connections
- MiniGPT model with token embeddings, position embeddings, final LayerNorm, and LM head
- tiny CPU-friendly training loop
- eval loss on a small validation split
- checkpoint save/load at `checkpoints/mini_gpt.pt`
- loss history CSV at `runs/loss_history.csv`
- greedy, temperature, top-k, and top-p sampling
- pytest coverage for tokenizer, attention, model forward, generation, and checkpoints

## Why This Helps AI Lab Interview Prep

AI Lab interviews often test whether you can connect concepts to working code. This project gives you a concrete artifact to discuss:

- how text becomes token ids
- how `x` and shifted `y` batches are built
- how decoder-only causal attention works
- how logits and cross entropy connect
- how a training loop performs forward, backward, and optimizer step
- how greedy, temperature, top-k, and top-p sampling change generation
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
  train.py       # tiny training loop, eval loss, checkpoints, loss history
  generate.py    # greedy, temperature, top-k, top-p generation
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

This runs a tiny CPU-friendly training loop on built-in text, prints train/eval loss, writes `runs/loss_history.csv`, and saves `checkpoints/mini_gpt.pt`.

Example output:

```text
step 001 | train loss 3.5807 | eval loss 3.3087
step 010 | train loss 2.5115 | eval loss 2.7249
step 020 | train loss 2.1492 | eval loss 2.4684
...
saved checkpoint to checkpoints/mini_gpt.pt
```

Loss history CSV fields:

- `step`: training step number
- `train_loss`: most recent training batch loss
- `eval_loss`: average validation loss over a few sampled batches

## Generate

```bash
python scripts/sample.py
```

This loads `checkpoints/mini_gpt.pt` if it exists. If not, it trains a tiny model first. Sampling uses temperature, top-k, and top-p.

Example output:

```text
loaded checkpoint from D:\WSL\Codex\mini-gpt-from-scratch\checkpoints\mini_gpt.pt

--- sample ---
Mini train a tiny character language model...
```

## Test

```bash
pytest
```

## Model Structure

```text
raw text
  -> CharTokenizer
  -> token ids
  -> get_batch: x, y shifted by one token
  -> token embedding + position embedding
  -> TransformerBlock x N
      -> LayerNorm
      -> CausalSelfAttention
      -> residual connection
      -> LayerNorm
      -> MLP
      -> residual connection
  -> final LayerNorm
  -> lm_head
  -> logits
  -> cross entropy loss
  -> backward + optimizer step
  -> generation with greedy / temperature / top-k / top-p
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

## Common Interview Questions

- Why is `y` shifted one token to the right?
- What are the shapes of `q`, `k`, `v`, attention scores, and logits?
- Why does the causal mask prevent information leakage?
- Why does `attention_scores` scale by `sqrt(head_dim)`?
- What changes when using greedy vs temperature vs top-k vs top-p?
- How do you know the attention implementation does not look at future tokens?
- What does the checkpoint contain, and why save tokenizer vocabulary with it?
- What would you add to make this closer to a production training stack?

## Project Limits

- character-level tokenizer only
- tiny built-in dataset
- no GPU requirement and no distributed training
- no KV cache yet
- no checkpoint resume for optimizer state yet
- no serious evaluation benchmark
- generated text quality is intentionally limited

## Next Steps

- add BPE tokenizer
- add optimizer state to checkpoint resume
- add KV cache for generation
- add checkpointed sample outputs to README
- add a small held-out text file option
- write a richer project README with diagrams and sample outputs
