"""Candidate generation and held-out policy lookup. No model execution."""

import json
from pathlib import Path

from jointkv.cache.residency import layer_bytes
from jointkv.policy import Configuration, JointKVPolicy


def calibration_jobs(a, cfg):
    jobs = []
    configs = {
        Configuration(r, d, pl)
        for r in [0, 0.25, 0.5, 0.75, 1]
        for d in [0, 1, 2, 4]
        for pl in (["uniform"] if r in [0, 1] else ["front", "back", "uniform", "grouped"])
    }
    if a.grid == "compact":
        configs = {
            Configuration(r, d, "uniform")
            for r, d in [
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 4),
                (0.25, 1),
                (0.5, 0),
                (0.5, 1),
                (0.5, 2),
                (0.5, 4),
                (0.75, 1),
                (1, 0),
            ]
        }
        configs.update(Configuration(0.5, 1, p) for p in ["front", "back", "grouped"])
        sbytes = layer_bytes(cfg, a.batch, a.context + a.output)
        # Include boundary candidates for small budgets; quarter ratios can all be infeasible.
        for b in [256, 512, 1024, 2048]:
            for d in [0, 1, 2, 4]:
                r = max(0, min(cfg.num_hidden_layers, int(b * 2**20 // sbytes) - d - 4))
                configs.add(Configuration(r / cfg.num_hidden_layers, d, "uniform"))
    if a.grid == "pilot":
        sbytes = layer_bytes(cfg, a.batch, a.context + 128)
        configs = {Configuration(0, d) for d in [0, 1, 2, 4]}
        # Reserve an extra layer margin for workspace and output length.
        for budget in [256, 512, 1024]:
            r = max(0, min(cfg.num_hidden_layers, int(budget * 2**20 // sbytes) - 5))
            configs.add(Configuration(r / cfg.num_hidden_layers, 1))
        if a.context >= 4096:
            import math

            extra = (
                math.ceil(4 * cfg.hidden_size * cfg.intermediate_size / sbytes)
                if a.batch > 1
                else 0
            )
            for d in [0, 2, 4]:
                r = max(
                    0,
                    min(
                        cfg.num_hidden_layers, int(a.focus_budget * 2**20 // sbytes) - d - 4 - extra
                    ),
                )
                configs.add(Configuration(r / cfg.num_hidden_layers, d))
            r = max(
                0, min(cfg.num_hidden_layers, int(a.focus_budget * 2**20 // sbytes) - 5 - extra)
            )
            configs.update(
                Configuration(r / cfg.num_hidden_layers, 1, p)
                for p in ["front", "back", "uniform", "grouped"]
            )
        else:
            configs.add(Configuration(1, 0))
    if a.grid == "resident":
        configs = {Configuration(1, 0)}
    for c in sorted(configs, key=lambda c: (c.ratio, c.distance, c.placement)):
        jobs.append(("custom", c))
    return jobs


def evaluation_jobs(a, cfg, save):
    layer_size = layer_bytes(cfg, a.batch, a.context + a.output)
    import math

    extra = (
        math.ceil(4 * cfg.hidden_size * cfg.intermediate_size / layer_size) if a.batch > 1 else 0
    )
    baseline_count = max(
        0, min(cfg.num_hidden_layers // 2, int(a.budget * 2**20 // layer_size) - 5 - extra)
    )
    baseline_ratio = baseline_count / cfg.num_hidden_layers
    jobs = [
        ("gpu", Configuration(1, 0)),
        ("hf", Configuration(0, 1)),
        ("sync", Configuration(0, 0)),
        ("fixed", Configuration(0, 2)),
        ("residency", Configuration(baseline_ratio, 0)),
        ("combined", Configuration(baseline_ratio, 1)),
    ]
    path = Path(a.calibration)
    requested = [m for m in ("jointkv", "adaptive_d") if not a.methods or m in a.methods]
    if not requested or (not path.exists() and not a.methods):
        return jobs
    rows = (
        [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    )
    for method in requested:
        candidates = rows
        if method == "adaptive_d":
            candidates = [r for r in rows if r.get("configuration", {}).get("ratio") == 0]
        try:
            best = JointKVPolicy(candidates).select(
                a.model, a.context, a.batch, a.budget * 2**20, cfg.num_hidden_layers, layer_size
            )
            jobs.append((method, best))
        except ValueError as e:
            save(
                dict(
                    status="calibration_missing",
                    method=method,
                    error=str(e),
                    model=a.model,
                    context=a.context,
                    batch=a.batch,
                )
            )
    return jobs
