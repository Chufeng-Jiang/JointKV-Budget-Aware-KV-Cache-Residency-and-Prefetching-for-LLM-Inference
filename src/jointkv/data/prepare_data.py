def main():
    import hashlib
    import json
    import os
    import zipfile
    from pathlib import Path

    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, hf_hub_download

    repo = "THUDM/LongBench"
    revision = HfApi().dataset_info(repo).sha
    path = hf_hub_download(repo, "data.zip", repo_type="dataset", revision=revision)
    out = Path("datasets")
    out.mkdir(exist_ok=True)
    records = []
    seen = set()
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.split("/")[-1] not in ["narrativeqa.jsonl", "qasper.jsonl", "multi_news.jsonl"]:
                continue
            for line in z.read(name).decode().splitlines():
                r = json.loads(line)
                context = r["context"]
                h = hashlib.sha256(context.encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                records.append(dict(id=h, text=context, dataset=name, source_id=r.get("_id")))
    # Document-level split, fixed before calibration and evaluation.
    records.sort(key=lambda r: r["id"])
    for i, r in enumerate(records):
        r["split"] = "calibration" if i % 5 == 0 else "test"
    (out / "longbench.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    )
    (out / "source.json").write_text(
        json.dumps(dict(repo=repo, revision=revision, documents=len(records)), indent=2)
    )
    print("Saved", len(records), "real documents", flush=True)


if __name__ == "__main__":
    main()
