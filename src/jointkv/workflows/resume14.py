def main():
    import subprocess
    import sys
    from pathlib import Path

    root = Path("results/extension")
    with (root / "resume.csv").open("w") as f, (root / "4096-2-128-resume.log").open("a") as log:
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
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "jointkv.experiments.extend",
                    "4096",
                    "2",
                    "128",
                    "5",
                    "resume",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=10800,
                check=True,
            )
        finally:
            gpu.terminate()
            gpu.wait()


if __name__ == "__main__":
    main()
