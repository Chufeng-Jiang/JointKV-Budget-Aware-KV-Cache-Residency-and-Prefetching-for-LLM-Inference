def main():
    import importlib.metadata
    import json
    import platform
    import subprocess
    from pathlib import Path

    import psutil
    import torch

    def command(args):
        r = subprocess.run(args, text=True, capture_output=True)
        return dict(returncode=r.returncode, stdout=r.stdout, stderr=r.stderr)

    data = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        ram_bytes=psutil.virtual_memory().total,
        cpu=command(["lscpu"]),
        gpu=command(["nvidia-smi", "-q"]),
        nsys=command(["nsys", "--version"]),
        packages={
            x: importlib.metadata.version(x)
            for x in ["torch", "transformers", "accelerate", "bitsandbytes", "datasets"]
        },
        cuda=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(),
        gpu_capability=torch.cuda.get_device_capability(),
    )
    Path("results/environment.json").write_text(json.dumps(data, indent=2))
    print(json.dumps({k: v for k, v in data.items() if k not in ["cpu", "gpu"]}, indent=2))


if __name__ == "__main__":
    main()
