import torch


def get_batch(
    token_ids: list[int] | torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample x/y batches where y is x shifted one token to the right."""

    ids = torch.as_tensor(token_ids, dtype=torch.long)
    if ids.ndim != 1:
        raise ValueError("token_ids must be a 1D sequence")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if len(ids) <= block_size:
        raise ValueError("token_ids must be longer than block_size")

    max_start = len(ids) - block_size
    starts = torch.randint(
        low=0,
        high=max_start,
        size=(batch_size,),
        generator=generator,
    )

    x = torch.stack([ids[start : start + block_size] for start in starts])
    y = torch.stack([ids[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)

