"""OOM-isolated validation and optional 16K evaluation in the same recovery allowance."""


def main():
    import datetime
    import json
    import sys
    from pathlib import Path

    from jointkv.config import model_path
    from jointkv.workflows.processes import gpu_monitor, run_logged

    start = json.loads(Path("results/recovery-finish-events.jsonl").read_text().splitlines()[0])[
        "utc"
    ]
    deadline = datetime.datetime.fromisoformat(start) + datetime.timedelta(minutes=40)

    def remaining():
        return (deadline - datetime.datetime.now(datetime.timezone.utc)).total_seconds()

    def emit(job, status, **extra):
        row = dict(
            job=job,
            status=status,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **extra,
        )
        with open("results/final-check-events.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    if remaining() < 100:
        emit("final-checks", "not_run_budget")
        sys.exit()

    def run(name, args, minimum, cap):
        if remaining() < minimum:
            emit(name, "not_run_budget")
            return False
        return run_logged(name, args, lambda: min(cap, remaining()), emit)

    with gpu_monitor(Path("results/gpu-telemetry-final.csv"), limit=int(remaining())):
        py = sys.executable
        run(
            "isolated-16k",
            [py, "-m", "jointkv.experiments.isolated_long_context", "--context", "16384"],
            350,
            700,
        )
        run(
            "isolated-32k",
            [py, "-m", "jointkv.experiments.isolated_long_context", "--context", "32000"],
            600,
            1000,
        )
        common = [
            py,
            "-m",
            "jointkv.experiments.benchmark",
            "--model",
            model_path("qwen14b"),
            "--context",
            "16384",
            "--decode-only",
        ]
        cal = "results/recovery-calibration-14b-16k.jsonl"
        if remaining() > 850 and run(
            "recovery-calibration-16k",
            common
            + [
                "--mode",
                "calibrate",
                "--grid",
                "pilot",
                "--focus-budget",
                "512",
                "--budget",
                "1024",
                "--output",
                "8",
                "--repeats",
                "2",
                "--results",
                cal,
            ],
            850,
            400,
        ):
            run(
                "recovery-evaluation-16k",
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
                    "--methods",
                    "hf",
                    "fixed",
                    "combined",
                    "jointkv",
                    "--calibration",
                    cal,
                    "--results",
                    "results/recovery-evaluation-14b-16k.jsonl",
                ],
                400,
                700,
            )
        emit("final-checks", "finished", remaining_s=remaining())


if __name__ == "__main__":
    main()
