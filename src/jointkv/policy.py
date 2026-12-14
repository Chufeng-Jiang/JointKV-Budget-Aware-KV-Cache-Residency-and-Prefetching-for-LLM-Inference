"""GPU-independent policy selection, using calibration rows only."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict as asdict
from statistics import median
from typing import Any

from .cache.prefetch import EWMAPrefetch as EWMAPrefetch
from .cache.residency import Configuration as Configuration
from .cache.residency import placements as placements

Record = Mapping[str, Any]


def migration_seconds(
    current: Configuration,
    target: Configuration,
    layers: int,
    layer_bytes: int,
    bandwidth_bytes_s: float,
) -> float:
    changed = set(target.layers(layers)) ^ set(current.layers(layers))
    return len(changed) * layer_bytes / bandwidth_bytes_s


class JointKVPolicy:
    """Rank feasible plans by median step latency plus amortized migration time."""

    def __init__(self, records: Iterable[Record]) -> None:
        self.records = records

    def select(
        self,
        model: str,
        context: int,
        batch: int,
        budget_bytes: int,
        n: int,
        layer_bytes: int,
        current: Configuration | None = None,
        horizon: int = 128,
        bandwidth_bytes_s: float | None = None,
    ) -> Configuration:
        grouped: dict[Configuration, list[Record]] = defaultdict(list)
        for row in self.records:
            if row.get("status") != "ok" or row.get("split") != "calibration":
                continue
            if (row["model"], row["context"], row["batch"]) == (model, context, batch):
                grouped[Configuration(**row["configuration"])].append(row)

        legal: list[tuple[float, Configuration]] = []
        for cfg, rows in grouped.items():
            if max(r.get("peak_delta_mib", 0) for r in rows) * 2**20 > budget_bytes:
                continue
            if cfg.bytes(n, layer_bytes) > budget_bytes:
                continue
            migration_s = 0.0
            if current is not None and cfg != current:
                if not bandwidth_bytes_s:
                    continue
                migration_s = migration_seconds(current, cfg, n, layer_bytes, bandwidth_bytes_s)
            cost = median(r["tpot_ms"] for r in rows) + 1000 * migration_s / max(1, horizon)
            legal.append((cost, cfg))
        if not legal:
            raise ValueError("No feasible held-out calibration configuration")
        # Preserve first-seen order on ties, as in the published runs.
        return min(legal, key=lambda item: item[0])[1]
