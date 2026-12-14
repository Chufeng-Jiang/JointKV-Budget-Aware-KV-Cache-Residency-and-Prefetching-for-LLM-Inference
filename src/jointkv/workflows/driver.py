"""Shared subprocess budget for the pilot and full study."""

import json
import subprocess
import sys
import time
from pathlib import Path


class StudyDriver:
    def __init__(self, name: str, hours: float, *, minimum_seconds: int, log_start: bool):
        self.start = time.monotonic()
        self.deadline = self.start + hours * 3600
        self.minimum_seconds = minimum_seconds
        self.log_start = log_start
        self.events = Path("results") / f"{name}-events.jsonl"
        self.events.parent.mkdir(exist_ok=True)
        Path("logs").mkdir(exist_ok=True)

    def event(self, **record):
        record["elapsed_s"] = time.monotonic() - self.start
        line = json.dumps(record)
        with self.events.open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def run(self, name: str, args: list[str]) -> bool:
        remaining = self.deadline - time.monotonic()
        if remaining < self.minimum_seconds:
            self.event(job=name, status="not_run_budget")
            return False
        cmd = [sys.executable, "-m", "jointkv.experiments.benchmark", *args]
        if self.log_start:
            self.event(job=name, status="started", command=cmd)
        metadata = {} if self.log_start else {"command": cmd}
        with open(f"logs/{name}.log", "w") as f:
            try:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=remaining)
            except subprocess.TimeoutExpired:
                self.event(job=name, status="time_budget_reached", **metadata)
                return False
        self.event(
            job=name,
            status="finished" if proc.returncode == 0 else "failed",
            returncode=proc.returncode,
            **metadata,
        )
        return proc.returncode == 0
