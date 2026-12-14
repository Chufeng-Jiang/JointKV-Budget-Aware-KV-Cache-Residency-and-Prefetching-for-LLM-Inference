def main():
    import argparse
    import json
    import os
    from pathlib import Path

    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, snapshot_download

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/Qwen2.5-14B-Instruct-bnb-4bit")
    p.add_argument("--revision")
    a = p.parse_args()
    pins = (
        json.loads(Path("configs/model-revisions.json").read_text())
        if Path("configs/model-revisions.json").exists()
        else {}
    )
    revision = a.revision or pins.get(a.model) or HfApi().model_info(a.model).sha
    target = Path("models") / a.model.split("/")[-1]
    snapshot_download(
        a.model,
        revision=revision,
        local_dir=target,
        max_workers=4,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "README.md"],
    )
    Path("results").mkdir(exist_ok=True)
    manifest = {"model": a.model, "revision": revision, "path": str(target)}
    (target / "jointkv-source.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
