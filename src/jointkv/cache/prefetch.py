import math


class EWMAPrefetch:
    def __init__(self, alpha: float = 0.2, maximum: int = 4) -> None:
        self.alpha, self.maximum = alpha, maximum
        self.copy_ms: float | None = None
        self.compute_ms: float | None = None

    def observe(self, copy_ms: float, compute_ms: float) -> None:
        for name, value in [("copy_ms", copy_ms), ("compute_ms", compute_ms)]:
            old = getattr(self, name)
            setattr(
                self, name, value if old is None else self.alpha * value + (1 - self.alpha) * old
            )

    def distance(self, available_bytes: int, layer_bytes: int) -> int:
        if self.copy_ms is None or self.compute_ms is None:
            return 0
        return max(
            0,
            min(
                self.maximum,
                int(available_bytes // layer_bytes),
                math.ceil(self.copy_ms / max(self.compute_ms, 1e-6)),
            ),
        )
