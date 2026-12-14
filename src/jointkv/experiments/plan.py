"""Generate or execute the full real-model experiment matrix.

Use --execute explicitly; the default writes a reviewable command plan.
Every command invokes the common runner. Experiments share the same cache engine.
"""


def main():
    import argparse
    import itertools
    import json
    import subprocess
    import sys
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--experiment", type=int, choices=range(1, 8), required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--max-jobs", type=int, default=0)
    a = p.parse_args()
    from jointkv.config import model_path, settings

    study = settings("experiments.yaml")
    matrix = study["full_matrix"]
    models = [model_path(key) for key in settings("models.yaml")["models"]]
    primary = model_path("qwen14b")
    jobs = []
    if a.experiment in [1, 2, 3]:
        contexts = [8192, 16384] if a.experiment == 3 else [2048, 4096, 8192, 16384]
        for ctx, batch in itertools.product(contexts, matrix["batches"]):
            jobs.append(
                [primary, ctx, batch, 4096, "calibrate", "test", f"exp{a.experiment}-{ctx}-{batch}"]
            )
    elif a.experiment in [4, 5, 6]:
        for model, ctx, batch in itertools.product(
            models, [4096, 8192, 16384, 32768], matrix["batches"]
        ):
            key = f"{Path(model).name}-{ctx}-{batch}"
            jobs.append([model, ctx, batch, 4096, "calibrate", "calibration", f"calibration-{key}"])
            for budget in matrix["kv_budgets_mib"]:
                jobs.append(
                    [model, ctx, batch, budget, "evaluate", "test", f"evaluation-{key}-{budget}"]
                )
    else:
        for model, ctx, batch in itertools.product(models, [128, 4096, 8192], matrix["batches"]):
            jobs.append(
                [
                    model,
                    ctx,
                    batch,
                    4096,
                    "correctness",
                    "test",
                    f"correctness-{Path(model).name}-{ctx}-{batch}",
                ]
            )
    commands = []
    for model, ctx, batch, budget, mode, split, key in jobs:
        cmd = [
            sys.executable,
            "-m",
            "jointkv.experiments.benchmark",
            "--model",
            model,
            "--context",
            str(ctx),
            "--batch",
            str(batch),
            "--budget",
            str(budget),
            "--mode",
            mode,
            "--output",
            str(study["measurement"]["output_tokens"]),
            "--repeats",
            str(study["measurement"]["repetitions"]),
            "--results",
            f"results/exp{a.experiment}/{key}.jsonl",
        ]
        if mode == "calibrate":
            cmd += ["--grid", "full", "--split", split]
        if mode == "evaluate":
            cmd += [
                "--calibration",
                f"results/exp{a.experiment}/calibration-{Path(model).name}-{ctx}-{batch}.jsonl",
            ]
        commands.append(cmd)
    if a.max_jobs:
        commands = commands[: a.max_jobs]
    dest = Path(f"configs/exp{a.experiment}-plan.json")
    dest.write_text(json.dumps(commands, indent=2))
    print(
        f"{len(commands)} commands written to {dest}. Exp5 currently uses LongBench only; PG-19/ShareGPT require further integration."
    )
    if a.execute:
        for cmd in commands:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
