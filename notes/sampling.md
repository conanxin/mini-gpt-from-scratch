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

This first phase leaves top-p as a TODO so the project can focus on the core GPT path first.

