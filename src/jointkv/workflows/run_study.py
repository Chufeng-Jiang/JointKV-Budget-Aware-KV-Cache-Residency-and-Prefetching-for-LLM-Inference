"""Sequential GPU study with a wall-clock cap and correctness gates."""


def main():
    import argparse
    import json
    from pathlib import Path

    from jointkv.config import model_path

    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=2)
    p.add_argument("--contexts", type=int, nargs="+", default=[2048, 8192])
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            Path(model_path("qwen14b")).name,
            Path(model_path("qwen7b")).name,
            Path(model_path("llama8b")).name,
        ],
    )
    p.add_argument("--output", type=int, default=128)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    from jointkv.workflows.driver import StudyDriver

    driver = StudyDriver("study", a.hours, minimum_seconds=60, log_start=False)
    run, event = driver.run, driver.event
    for name in a.models:
        path = Path("models") / name
        if not (path / "jointkv-source.json").exists():
            event(model=name, status="download_incomplete")
            continue
        correctness = Path("results") / ("correctness-" + name + ".jsonl")
        common = ["--model", str(path)]
        if not run(
            "correctness-" + name,
            common
            + [
                "--mode",
                "correctness",
                "--context",
                "128",
                "--output",
                "8",
                "--budget",
                "2048",
                "--results",
                str(correctness),
            ],
        ):
            continue
        rows = [json.loads(x) for x in correctness.read_text().splitlines()]
        if not rows or any(not r.get("passed", False) for r in rows):
            event(model=name, status="correctness_gate_failed")
            continue
        for ctx in a.contexts:
            cal = Path("results") / f"calibration-{name}-{ctx}.jsonl"
            if not run(
                f"calibration-{name}-{ctx}",
                common
                + [
                    "--mode",
                    "calibrate",
                    "--context",
                    str(ctx),
                    "--budget",
                    "2048",
                    "--output",
                    "16",
                    "--repeats",
                    "2",
                    "--grid",
                    "compact",
                    "--results",
                    str(cal),
                ],
            ):
                continue
            for budget in [512, 2048]:
                dest = Path("results") / f"evaluation-{name}-{ctx}-{budget}.jsonl"
                run(
                    f"evaluation-{name}-{ctx}-{budget}",
                    common
                    + [
                        "--mode",
                        "evaluate",
                        "--context",
                        str(ctx),
                        "--budget",
                        str(budget),
                        "--output",
                        str(a.output),
                        "--repeats",
                        str(a.repeats),
                        "--calibration",
                        str(cal),
                        "--results",
                        str(dest),
                    ],
                )
    event(status="study_driver_finished")


if __name__ == "__main__":
    main()
