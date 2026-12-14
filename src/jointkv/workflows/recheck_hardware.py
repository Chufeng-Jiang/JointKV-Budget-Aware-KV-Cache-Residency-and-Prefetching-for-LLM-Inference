"""Repeat clock-affected work between owned GPU jobs, within the same deadline."""


def main():
    import datetime
    import json
    import os
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    import psutil

    from jointkv.config import model_path

    parent, child = map(int, sys.argv[1:3])
    assert {
        "jointkv.workflows.run_supplement",
        "src/jointkv/workflows/run_supplement.py",
    }.intersection(psutil.Process(parent).cmdline())
    assert psutil.Process(child).ppid() == parent
    times = [
        datetime.datetime.fromisoformat(json.loads(s)["started_utc"])
        for p in Path("results").glob("correctness-seeded-*.jsonl")
        for s in p.read_text().splitlines()
    ]
    deadline = min(times) + datetime.timedelta(hours=3)

    def emit(job, status, **extra):
        r = dict(
            job=job,
            status=status,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **extra,
        )
        with open("results/recheck-events.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    def run(name, cmd):
        left = (deadline - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        if left < 300:
            emit(name, "not_run_budget")
            return False
        emit(name, "started", command=cmd)
        with open("logs/" + name + ".log", "w") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=left)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
                emit(name, "time_budget_reached")
                return False
        emit(name, "finished" if code == 0 else "failed", returncode=code)
        return code == 0

    os.kill(parent, signal.SIGSTOP)
    try:
        emit("hardware-recheck", "waiting_for_active_job", child=child)
        while psutil.pid_exists(child) and psutil.Process(child).status() != psutil.STATUS_ZOMBIE:
            time.sleep(5)
        target = Path("profiling/clock-transition")
        target.mkdir(exist_ok=True)
        for p in Path("profiling").glob("14b-jointkv*"):
            if p.is_file():
                p.rename(target / p.name)
        for name in ["overlap-summary.json", "timeline.png", "analysis.log"]:
            p = Path("profiling") / name
            if p.exists():
                p.rename(target / p.name)
        run("profile-jointkv-clock-recheck", ["bash", "src/jointkv/profiling/run.sh", "jointkv"])
        common = [
            sys.executable,
            "-m",
            "jointkv.experiments.benchmark",
            "--model",
            model_path("llama8b"),
            "--context",
            "8192",
            "--batch",
            "1",
            "--decode-only",
        ]
        cal = "results/recheck-calibration-llama8b-8k.jsonl"
        if run(
            "recheck-llama8b-calibration",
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
        ):
            run(
                "recheck-llama8b-evaluation",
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
                    "gpu",
                    "hf",
                    "combined",
                    "jointkv",
                    "--calibration",
                    cal,
                    "--results",
                    "results/recheck-evaluation-llama8b-8k.jsonl",
                ],
            )
    finally:
        os.kill(parent, signal.SIGCONT)


if __name__ == "__main__":
    main()
