"""Run a profiling retry between owned GPU jobs; always resume the driver."""


def main():
    import datetime
    import json
    import os
    import signal
    import subprocess
    import sys
    import time

    import psutil

    parent, child = map(int, sys.argv[1:])
    assert {
        "jointkv.workflows.run_supplement",
        "src/jointkv/workflows/run_supplement.py",
    }.intersection(psutil.Process(parent).cmdline())
    assert psutil.Process(child).ppid() == parent

    def emit(status, **extra):
        r = dict(
            job="nsight-retry",
            status=status,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **extra,
        )
        with open("results/recovery-events.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    os.kill(parent, signal.SIGSTOP)
    try:
        emit("waiting_for_active_job", child=child)
        while psutil.pid_exists(child) and psutil.Process(child).status() != psutil.STATUS_ZOMBIE:
            time.sleep(5)
        emit("started")
        with open("logs/nsight-retry.log", "w") as log:
            process = subprocess.Popen(
                ["bash", "src/jointkv/profiling/run.sh"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
                raise
        emit("finished" if code == 0 else "failed", returncode=code)
    finally:
        os.kill(parent, signal.SIGCONT)


if __name__ == "__main__":
    main()
