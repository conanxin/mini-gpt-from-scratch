# Sampling Notes

## Greedy

Greedy decoding always selects the token with the highest probability. It is stable and deterministic, but it can repeat phrases and miss diverse continuations.

## Temperature

Temperature rescales logits before softmax.

- Lower than `1.0`: sharper, more conservative distribution.
- Higher than `1.0`: flatter, more random distribution.

## Top-k

Top-k keeps only the `k` highest-logit tokens before sampling. It removes very low-probability tokens while still allowing some diversity.

## Top-p

Top-p, also called nucleus sampling, keeps the smallest token set whose cumulative probability reaches `p`.

Example: if `top_p=0.9`, the model sorts tokens by probability, keeps the smallest prefix whose cumulative probability is at least 90%, masks the rest, then samples from the remaining distribution.

Top-p is adaptive:

- In a confident context, only a few tokens may be kept.
- In an uncertain context, more tokens may be kept.

## Combining Temperature, Top-k, and Top-p

This project applies sampling controls in this order:

1. divide logits by temperature
2. apply top-k filtering if requested
3. apply top-p filtering if requested
4. sample from the remaining softmax distribution

Combining top-k and top-p is common in small demos. Top-k sets a hard maximum candidate count, while top-p keeps the probability mass adaptive inside that limit.
