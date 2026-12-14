def main():
    import subprocess
    import sys
    import time
    from pathlib import Path

    root = Path("results/extension")
    root.mkdir(exist_ok=True)
    deadline = time.monotonic() + float(sys.argv[1]) * 3600
    cases = [
        (4096, 1),
        (2048, 4),
        (4096, 2),
        (8192, 1),
        (2048, 1),
        (8192, 2),
        (16384, 1),
        (4096, 4),
        (2048, 2),
    ]
    work = [(c, b, 8) for c, b in cases] + [(8192, 1, 128), (4096, 1, 128), (4096, 2, 128)]
    with open(root / "gpu.csv", "a") as f:
        gpu = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,name,pstate,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks.mem",
                "--format=csv",
                "-l",
                "1",
            ],
            stdout=f,
        )
        try:
            for c, b, n in work:
                if time.monotonic() >= deadline:
                    break
                d = root / f"{c}-{b}-{n}"
                if (d / "done").exists():
                    continue
                with open(root / f"{d.name}.log", "a") as log:
                    try:
                        proc = subprocess.run(
                            [
                                sys.executable,
                                "-u",
                                "-m",
                                "jointkv.experiments.extend",
                                str(c),
                                str(b),
                                str(n),
                                "5",
                            ],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=deadline - time.monotonic(),
                        )
                        if not proc.returncode:
                            (d / "done").touch()
                        print(d, proc.returncode, flush=True)
                    except subprocess.TimeoutExpired:
                        break
        finally:
            gpu.terminate()
            gpu.wait()


if __name__ == "__main__":
    main()
