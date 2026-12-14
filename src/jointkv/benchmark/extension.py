"""Plans for the budget, placement and migration study."""

from dataclasses import dataclass

from jointkv import Configuration as C
from jointkv import JointKVPolicy
from jointkv.cache.residency import layer_bytes


@dataclass(frozen=True)
class ExtensionGrid:
    layers: int
    size: int
    margin: int
    focus: int
    budgets: tuple[int, ...] = (256, 512, 1024, 2048, 4096)

    @classmethod
    def for_request(cls, cfg, ctx: int, batch: int, output: int):
        return cls(
            cfg.num_hidden_layers,
            layer_bytes(cfg, batch, ctx + output),
            4 * cfg.hidden_size * cfg.intermediate_size if batch > 1 else 0,
            1024 if batch > 1 or ctx >= 16384 else 512,
        )

    def count(self, budget: int, distance: int) -> int:
        return max(0, min(self.layers, (budget * 2**20 - self.margin) // self.size - 4 - distance))

    def candidates(self) -> set[C]:
        configs = {C(0, d) for d in (0, 1, 2, 4)}
        for budget in self.budgets:
            for d in (1, 2):
                r = self.count(budget, d)
                if r < self.layers:
                    configs.add(C(r / self.layers, d))
        ratio = self.count(self.focus, 1) / self.layers
        configs.update(C(ratio, 1, p) for p in ("front", "back", "grouped"))
        configs.update(C(self.count(self.focus, d) / self.layers, d) for d in (0, 4))
        if self.size * (self.layers + 2) + self.margin < 2300 * 2**20:
            configs.add(C(1, 0))
        return configs


def ablation_policy(calibration, mode):
    return JointKVPolicy(
        [
            row
            for row in calibration
            if (mode not in ("RD", "R") or row["configuration"]["placement"] == "uniform")
            and (mode != "D" or row["configuration"]["ratio"] == 0)
            and (mode != "R" or row["configuration"]["distance"] == 0)
        ]
    )


def migration_bandwidth(moves) -> float:
    return sum(x["h2d"] + x["d2h"] for x in moves) * 1000 / sum(x["migration_ms"] for x in moves)
