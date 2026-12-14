def main():
    import subprocess
    import sys
    from pathlib import Path

    root = Path("results/rd11")
    root.mkdir(exist_ok=True)
    import os
    import tempfile

    os.environ["NSYS_TMPDIR"] = os.environ["TMPDIR"] = tempfile.mkdtemp(
        dir=root.resolve(), prefix="session-"
    )
    nsys = str(next(Path("tools/nsight").glob("**/target-linux-x64/nsys")))
    cases = sys.argv[1:] or ["14-8192-1", "14-4096-1", "14-4096-2", "7-8192-1", "8-8192-1"]
    with open(root / (cases[0] + "-gpu.csv"), "x") as f:
        gpu = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,clocks.gr,clocks.mem,pcie.link.gen.current,pcie.link.width.current,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv",
                "-lms",
                "200",
            ],
            stdout=f,
        )
        try:
            for name in cases:
                for kind in (
                    ["trace"]
                    if "profile" in name
                    else ["time"]
                    if "timing" in name
                    else ["time", "trace"]
                ):
                    assert not (root / f"{name}-{kind}.jsonl").exists()
                    args = [sys.executable, "-u", "-m", "jointkv.profiling.sweep", name, kind]
                    if kind == "trace":
                        args = [
                            nsys,
                            "profile",
                            "--sample=none",
                            "--cpuctxsw=none",
                            "--trace=cuda,nvtx",
                            "--capture-range=cudaProfilerApi",
                            "--capture-range-end=stop",
                            "-o",
                            str(root / name),
                        ] + args
                    with open(root / f"{name}-{kind}.log", "w") as log:
                        rc = subprocess.call(args, stdout=log, stderr=subprocess.STDOUT)
                        if rc == 0 and kind == "trace":
                            rc = subprocess.call(
                                [
                                    nsys,
                                    "export",
                                    "--type",
                                    "sqlite",
                                    "-o",
                                    str(root / (name + ".sqlite")),
                                    str(root / (name + ".nsys-rep")),
                                ],
                                stdout=log,
                                stderr=subprocess.STDOUT,
                            )
                    print(name, kind, rc, flush=True)
                    import os

                    logpath = root / f"{name}-{kind}.jsonl"
                    if logpath.exists():
                        with logpath.open("rb") as record:
                            os.fsync(record.fileno())
        finally:
            gpu.terminate()
            gpu.wait()


if __name__ == "__main__":
    main()
