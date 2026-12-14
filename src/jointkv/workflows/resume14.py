from jointkv.workflows.processes import gpu_monitor


def main():
    import subprocess
    import sys
    from pathlib import Path

    root = Path("results/extension")
    with gpu_monitor(root / "resume.csv"), (root / "4096-2-128-resume.log").open("a") as log:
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


if __name__ == "__main__":
    main()
