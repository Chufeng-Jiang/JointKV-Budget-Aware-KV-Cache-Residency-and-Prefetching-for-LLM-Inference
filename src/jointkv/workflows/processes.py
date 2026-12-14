"""Process lifecycle for bounded study jobs on Linux and WSL."""

import os
import signal
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

GPU_FIELDS = (
    "timestamp,name,pstate,memory.used,utilization.gpu,temperature.gpu,"
    "power.draw,clocks.gr,clocks.mem"
)


@contextmanager
def gpu_monitor(
    path: Path,
    *,
    interval: int = 1,
    limit: int | None = None,
    append: bool = False,
    merge_errors: bool = False,
) -> Iterator[None]:
    """Keep the original CSV column order for the extension and recovery analyses."""
    cmd = ["nvidia-smi", "--query-gpu=" + GPU_FIELDS, "--format=csv", "-l", str(interval)]
    if limit is not None:
        cmd = ["timeout", str(limit), *cmd]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w") as stream:
        monitor = subprocess.Popen(
            cmd, stdout=stream, stderr=subprocess.STDOUT if merge_errors else None
        )
        try:
            yield
        finally:
            monitor.terminate()
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()


def run_logged(
    name: str, cmd: list[str], timeout: float | Callable[[], float], emit: Callable[..., None]
) -> bool:
    """Log one child and stop its process group on timeout or interruption."""
    folder = Path("logs")
    folder.mkdir(exist_ok=True)
    emit(job=name, status="started", command=cmd)
    with (folder / f"{name}.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout() if callable(timeout) else timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            emit(job=name, status="time_budget_reached")
            return False
    emit(job=name, status="finished" if code == 0 else "failed", returncode=code)
    return code == 0
