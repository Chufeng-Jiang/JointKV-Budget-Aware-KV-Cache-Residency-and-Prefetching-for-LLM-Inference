"""Bounded real-model study selected from measured hardware speed."""


def main():
    import argparse
    import json
    import time
    from pathlib import Path

    from jointkv.config import model_path

    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=2)
    a = p.parse_args()
    from jointkv.workflows.driver import StudyDriver

    driver = StudyDriver("pilot", a.hours, minimum_seconds=30, log_start=True)
    run, emit = driver.run, driver.event
    deadline = driver.deadline
    models = [
        Path(model_path("qwen14b")).name,
        Path(model_path("qwen7b")).name,
        Path(model_path("llama8b")).name,
    ]
    valid = []
    # Establish correctness for every architecture before spending the timing budget.
    for m in models:
        dest = Path(f"results/correctness-seeded-{m}.jsonl")
        if not dest.exists():
            run(
                "correctness-" + m,
                [
                    "--model",
                    "models/" + m,
                    "--mode",
                    "correctness",
                    "--context",
                    "128",
                    "--output",
                    "8",
                    "--decode-only",
                    "--results",
                    str(dest),
                ],
            )
        if dest.exists() and all(
            r.get("passed", False) for r in map(json.loads, dest.read_text().splitlines())
        ):
            valid.append(m)
        else:
            emit(model=m, status="correctness_gate_failed")
    for m in valid:
        ctx = 8192 if "14B" in m else 2048
        common = ["--model", "models/" + m, "--context", str(ctx), "--decode-only"]
        cal = f"results/pilot-calibration-{m}-{ctx}.jsonl"
        run(
            f"pilot-calibration-{m}-{ctx}",
            common
            + [
                "--mode",
                "calibrate",
                "--grid",
                "pilot",
                "--budget",
                "1024",
                "--output",
                "8",
                "--repeats",
                "2",
                "--results",
                cal,
            ],
        )
        dest = f"results/pilot-evaluation-{m}-{ctx}-512.jsonl"
        methods = (
            ["gpu", "hf", "sync", "fixed", "residency", "combined", "jointkv", "adaptive_d"]
            if "14B" in m
            else ["gpu", "hf", "combined", "jointkv"]
        )
        run(
            f"pilot-evaluation-{m}-{ctx}-512",
            common
            + [
                "--mode",
                "evaluate",
                "--budget",
                "512",
                "--output",
                "32",
                "--repeats",
                "5",
                "--calibration",
                cal,
                "--results",
                dest,
                "--methods",
            ]
            + methods,
        )
    # Budget/placement checks and profiling after all three scales receive coverage.
    if models[0] in valid:
        m = models[0]
        common = ["--model", "models/" + m, "--context", "8192", "--decode-only"]
        cal = f"results/pilot-calibration-{m}-8192.jsonl"
        for b in [256, 1024]:
            run(
                f"pilot-budget-{b}",
                common
                + [
                    "--mode",
                    "evaluate",
                    "--budget",
                    str(b),
                    "--output",
                    "32",
                    "--repeats",
                    "5",
                    "--calibration",
                    cal,
                    "--results",
                    f"results/pilot-budget-{b}.jsonl",
                    "--methods",
                    "hf",
                    "jointkv",
                ],
            )
        for dataset, ctx in [("pg19", 8192), ("sharegpt", 2048)]:
            if time.monotonic() + 180 > deadline:
                break
            # PG19 uses held-out LongBench calibration at the same context.
            if ctx != 8192:
                continue
            run(
                f"pilot-{dataset}",
                [
                    "--model",
                    "models/" + m,
                    "--context",
                    str(ctx),
                    "--dataset",
                    f"datasets/{dataset}.jsonl",
                    "--mode",
                    "evaluate",
                    "--budget",
                    "512",
                    "--output",
                    "32",
                    "--repeats",
                    "5",
                    "--decode-only",
                    "--calibration",
                    cal,
                    "--methods",
                    "hf",
                    "jointkv",
                    "--results",
                    f"results/pilot-{dataset}.jsonl",
                ],
            )
    emit(status="pilot_driver_finished")


if __name__ == "__main__":
    main()
