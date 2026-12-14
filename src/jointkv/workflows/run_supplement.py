"""Remaining checks, bounded by the pilot's original run start plus three hours."""


def main():
    import atexit
    import datetime
    import json
    import os
    import signal
    import subprocess
    import sys
    from pathlib import Path

    from jointkv.config import model_path

    times = []
    for p in Path("results").glob("correctness-seeded-*.jsonl"):
        for s in p.read_text().splitlines():
            r = json.loads(s)
            if r.get("started_utc"):
                times.append(datetime.datetime.fromisoformat(r["started_utc"]))
    deadline = min(times) + datetime.timedelta(hours=3)
    telemetry_file = open("results/gpu-telemetry-supplement.csv", "w")
    telemetry = subprocess.Popen(
        [
            "timeout",
            "10800",
            "nvidia-smi",
            "--query-gpu=timestamp,name,pstate,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks.mem",
            "--format=csv",
            "-l",
            "5",
        ],
        stdout=telemetry_file,
        stderr=subprocess.STDOUT,
    )

    def stop_telemetry():
        telemetry.terminate()
        try:
            telemetry.wait(timeout=5)
        except subprocess.TimeoutExpired:
            telemetry.kill()
            telemetry.wait()
        telemetry_file.close()

    atexit.register(stop_telemetry)

    def emit(**r):
        r["utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with open("results/supplement-events.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    def run(name, cmd, minimum):
        remaining = (deadline - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        if remaining < minimum:
            emit(job=name, status="not_run_budget", remaining_s=remaining)
            return False
        emit(job=name, status="started", command=cmd)
        with open("logs/" + name + ".log", "w") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                emit(job=name, status="time_budget_reached")
                return False
        emit(job=name, status="finished" if code == 0 else "failed", returncode=code)
        return code == 0

    py = sys.executable
    bench = [py, "-m", "jointkv.experiments.benchmark"]

    def workload(name, model, context, batch, budget):
        calfile = f"results/supp-calibration-{name}.jsonl"
        common = [
            "--model",
            model,
            "--context",
            str(context),
            "--batch",
            str(batch),
            "--decode-only",
        ]
        if not run(
            name + "-calibration",
            bench
            + common
            + [
                "--mode",
                "calibrate",
                "--grid",
                "pilot",
                "--focus-budget",
                str(budget),
                "--budget",
                str(max(1024, budget * 2)),
                "--output",
                "8",
                "--repeats",
                "2",
                "--results",
                calfile,
            ],
            800,
        ):
            return
        run(
            name + "-evaluation",
            bench
            + common
            + [
                "--mode",
                "evaluate",
                "--budget",
                str(budget),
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
                calfile,
                "--results",
                f"results/supp-evaluation-{name}.jsonl",
            ],
            500,
        )

    main = model_path("qwen14b")
    cal = "results/pilot-calibration-Qwen2.5-14B-Instruct-bnb-4bit-8192.jsonl"
    run("generate-api", [py, "-m", "jointkv.experiments.generate_smoke"], 60)
    run("strict-serial", [py, "-m", "jointkv.experiments.serial_baseline"], 400)
    run("nsight", ["bash", "src/jointkv/profiling/run.sh"], 500)
    workload("qwen7b-8k", model_path("qwen7b"), 8192, 1, 256)
    workload("llama8b-8k", model_path("llama8b"), 8192, 1, 512)
    full = "results/supp-calibration-fullresident.jsonl"
    if run(
        "fullresident-calibration",
        bench
        + [
            "--model",
            main,
            "--context",
            "8192",
            "--mode",
            "calibrate",
            "--grid",
            "resident",
            "--decode-only",
            "--budget",
            "2048",
            "--output",
            "8",
            "--repeats",
            "2",
            "--results",
            full,
        ],
        650,
    ):
        merged = "results/supp-calibration-merged.jsonl"
        Path(merged).write_text(Path(cal).read_text() + Path(full).read_text())
        run(
            "budget-2048",
            bench
            + [
                "--model",
                main,
                "--context",
                "8192",
                "--mode",
                "evaluate",
                "--decode-only",
                "--budget",
                "2048",
                "--output",
                "32",
                "--repeats",
                "5",
                "--methods",
                "gpu",
                "hf",
                "jointkv",
                "--calibration",
                merged,
                "--results",
                "results/supp-budget-2048.jsonl",
            ],
            480,
        )
    remaining = (deadline - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
    long_repeats = 5 if remaining >= 1500 else 3
    run(
        "output-128",
        bench
        + [
            "--model",
            main,
            "--context",
            "8192",
            "--mode",
            "evaluate",
            "--decode-only",
            "--budget",
            "512",
            "--output",
            "128",
            "--repeats",
            str(long_repeats),
            "--methods",
            "hf",
            "jointkv",
            "--calibration",
            cal,
            "--results",
            "results/supp-output-128.jsonl",
        ],
        1500 if long_repeats == 5 else 950,
    )
    batchcheck = "results/correctness-batch2-14b.jsonl"
    if run(
        "batch2-correctness",
        bench
        + [
            "--model",
            main,
            "--mode",
            "correctness",
            "--context",
            "128",
            "--batch",
            "2",
            "--output",
            "8",
            "--decode-only",
            "--results",
            batchcheck,
        ],
        1000,
    ):
        checks = [json.loads(s) for s in Path(batchcheck).read_text().splitlines()]
        if checks and all(r.get("passed", False) for r in checks):
            workload("qwen14b-batch2", main, 4096, 2, 512)
        else:
            emit(job="batch2", status="correctness_gate_failed")
    small = model_path("qwen7b")
    smallcal = "results/pilot-calibration-Qwen2.5-7B-Instruct-bnb-4bit-2048.jsonl"
    run(
        "sharegpt",
        bench
        + [
            "--model",
            small,
            "--context",
            "2048",
            "--mode",
            "evaluate",
            "--decode-only",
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
            smallcal,
            "--dataset",
            "datasets/sharegpt.jsonl",
            "--results",
            "results/supp-sharegpt.jsonl",
        ],
        220,
    )
    run(
        "end-to-end",
        bench
        + [
            "--model",
            small,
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
            smallcal,
            "--results",
            "results/supp-end-to-end.jsonl",
        ],
        260,
    )
    run(
        "long-context-feasibility-16k",
        [py, "-m", "jointkv.experiments.long_context_feasibility", "--context", "16384"],
        550,
    )
    run(
        "long-context-feasibility-32k",
        [py, "-m", "jointkv.experiments.long_context_feasibility", "--context", "32000"],
        1700,
    )
    emit(status="supplement_driver_finished")


if __name__ == "__main__":
    main()
