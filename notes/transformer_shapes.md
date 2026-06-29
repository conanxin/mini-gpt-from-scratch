# Transformer Shapes

This project keeps shapes explicit so the model can be explained in an interview.

## Token ids

- `idx`: `[batch, time]`
- `targets`: `[batch, time]`

`targets` is `idx` shifted one token to the right.

## Embeddings

- token embedding: `[batch, time, channels]`
- position embedding: `[time, channels]`
- combined input: `[batch, time, channels]`

## Causal self-attention

- `q`, `k`, `v`: `[batch, heads, time, head_dim]`
- attention scores: `[batch, heads, time, time]`
- causal mask: `[1, 1, block_size, block_size]`
- attention output before projection: `[batch, time, channels]`

The causal mask hides future positions so token `t` can only attend to tokens `<= t`.

## Transformer block

- input: `[batch, time, channels]`
- attention residual output: `[batch, time, channels]`
- MLP residual output: `[batch, time, channels]`

## Logits and loss

- logits: `[batch, time, vocab_size]`
- flattened logits for cross entropy: `[batch * time, vocab_size]`
- flattened targets: `[batch * time]`

## Generation

- prompt ids: `[batch, prompt_time]`
- context ids: `[batch, min(current_time, block_size)]`
- model logits: `[batch, context_time, vocab_size]`
- next-token logits: `[batch, vocab_size]`
- sampled next token: `[batch, 1]`
- updated ids after concat: `[batch, current_time + 1]`

During generation, the model only uses the most recent `block_size` tokens as context. This keeps the sequence length inside the learned positional embedding range.
