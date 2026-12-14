"""Finish interrupted essential checks using the unspent active-run allowance."""


def main():
    import atexit
    import datetime
    import json
    import os
    import signal
    import subprocess
    import sys
    import time

    from jointkv.config import model_path

    deadline = time.monotonic() + 40 * 60

    def emit(job, status, **extra):
        row = dict(
            job=job,
            status=status,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **extra,
        )
        with open("results/recovery-finish-events.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    emit(
        "recovery",
        "started",
        budget_minutes=40,
        previous_phase_start_utc="2026-12-12T08:32:38.634236+00:00",
        previous_last_telemetry_local="2026-12-12 05:50:09.923 America/New_York",
        note="Prior processes were absent after environment interruption. Downtime is excluded from the active-run allowance; interrupted batch-2 repetitions remain incomplete.",
    )
    telefile = open("results/gpu-telemetry-recovery.csv", "w")
    tele = subprocess.Popen(
        [
            "timeout",
            "2400",
            "nvidia-smi",
            "--query-gpu=timestamp,name,pstate,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks.mem",
            "--format=csv",
            "-l",
            "1",
        ],
        stdout=telefile,
    )

    def cleanup():
        tele.terminate()
        try:
            tele.wait(timeout=5)
        except subprocess.TimeoutExpired:
            tele.kill()
            tele.wait()
        telefile.close()

    atexit.register(cleanup)

    def run(name, args, minimum, cap=None):
        left = deadline - time.monotonic()
        if left < minimum:
            emit(name, "not_run_budget", remaining_s=left)
            return False
        emit(name, "started", command=args)
        with open("logs/" + name + ".log", "w") as f:
            proc = subprocess.Popen(
                args, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = proc.wait(timeout=min(left, cap or left))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                emit(name, "time_budget_reached")
                return False
        emit(name, "finished" if code == 0 else "failed", returncode=code)
        return code == 0

    py = sys.executable
    run(
        "recovery-16k",
        [py, "-m", "jointkv.experiments.long_context_feasibility", "--context", "16384"],
        600,
        1000,
    )
    run(
        "recovery-32k",
        [py, "-m", "jointkv.experiments.long_context_feasibility", "--context", "32000"],
        900,
        1300,
    )
    common = [
        py,
        "-m",
        "jointkv.experiments.benchmark",
        "--model",
        model_path("qwen7b"),
        "--context",
        "2048",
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
        "jointkv",
        "--calibration",
        "results/pilot-calibration-Qwen2.5-7B-Instruct-bnb-4bit-2048.jsonl",
    ]
    run(
        "recovery-sharegpt",
        common
        + [
            "--decode-only",
            "--dataset",
            "datasets/sharegpt.jsonl",
            "--results",
            "results/supp-sharegpt.jsonl",
        ],
        150,
        400,
    )
    run("recovery-end-to-end", common + ["--results", "results/supp-end-to-end.jsonl"], 200, 500)
    emit("recovery", "finished", remaining_s=deadline - time.monotonic())


if __name__ == "__main__":
    main()
