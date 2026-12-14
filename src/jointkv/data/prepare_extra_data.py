def main():
    import hashlib
    import json
    import os
    import urllib.request
    from pathlib import Path

    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    out = Path("datasets")
    out.mkdir(exist_ok=True)
    repo = "deepmind/pg19"
    revision = api.dataset_info(repo).sha
    rows = []
    for upstream, split in [("validation", "calibration"), ("test", "test")]:
        listing = (
            Path(
                hf_hub_download(
                    repo, f"data/{upstream}_files.txt", repo_type="dataset", revision=revision
                )
            )
            .read_text()
            .splitlines()
        )
        for name in sorted(listing)[:8]:
            url = "https://storage.googleapis.com/deepmind-gutenberg/" + name
            with urllib.request.urlopen(url, timeout=60) as response:
                text = response.read().decode()
            rows.append(
                dict(
                    id=hashlib.sha256(text.encode()).hexdigest(),
                    text=text,
                    split=split,
                    dataset="pg19",
                    url=url,
                )
            )
    (out / "pg19.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    (out / "pg19-source.json").write_text(
        json.dumps(dict(repo=repo, revision=revision, documents=len(rows)), indent=2)
    )
    print("PG-19", len(rows), flush=True)
    repo = "anon8231489123/ShareGPT_Vicuna_unfiltered"
    revision = api.dataset_info(repo).sha
    file = hf_hub_download(
        repo, "ShareGPT_V3_unfiltered_cleaned_split.json", repo_type="dataset", revision=revision
    )
    rows = []
    seen = set()
    for item in json.loads(Path(file).read_text()):
        turns = item.get("conversations", [])
        text = "\n\n".join(t.get("from", "unknown") + ": " + t.get("value", "") for t in turns)
        if not text:
            continue
        h = hashlib.sha256(text.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        rows.append(
            dict(
                id=h,
                text=text,
                split="calibration" if int(h[:8], 16) % 5 == 0 else "test",
                dataset="sharegpt",
                source_id=item.get("id"),
            )
        )
    # Keep a bounded deterministic document sample, without modifying any text.
    rows = sorted(rows, key=lambda r: r["id"])[:3000]
    (out / "sharegpt.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    (out / "sharegpt-source.json").write_text(
        json.dumps(dict(repo=repo, revision=revision, documents=len(rows)), indent=2)
    )
    print("ShareGPT", len(rows), flush=True)


if __name__ == "__main__":
    main()
