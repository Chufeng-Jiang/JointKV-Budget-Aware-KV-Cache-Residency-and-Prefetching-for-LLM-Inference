"""Layer placement and byte accounting for full-attention decoders."""

from dataclasses import dataclass


def layer_bytes(cfg, batch: int, tokens: int) -> int:
    """FP16 K and V tensors for one layer."""
    return (
        2
        * batch
        * tokens
        * cfg.num_key_value_heads
        * (cfg.hidden_size // cfg.num_attention_heads)
        * 2
    )


def planned_bytes(n: int, resident: int, distance: int, layer_bytes: int) -> int:
    return min(n + 2, resident + distance + 3) * layer_bytes


def placements(n: int, r: int, strategy: str) -> list[int]:
    if not 0 <= r <= n:
        raise ValueError("Invalid residency count")
    if strategy == "front":
        return list(range(r))
    if strategy == "back":
        return list(range(n - r, n))
    if strategy == "uniform":
        return [i * n // r for i in range(r)] if r else []
    if strategy == "grouped":
        # Two contiguous groups, at the front and at the midpoint.
        a = (r + 1) // 2
        return list(range(a)) + list(range(n // 2, n // 2 + r - a))
    raise ValueError(strategy)


@dataclass(frozen=True)
class Configuration:
    ratio: float
    distance: int
    placement: str = "uniform"

    def layers(self, n: int) -> list[int]:
        return placements(n, round(n * self.ratio), self.placement)

    def bytes(self, n: int, layer_bytes: int) -> int:
        return planned_bytes(n, len(self.layers(n)), self.distance, layer_bytes)
