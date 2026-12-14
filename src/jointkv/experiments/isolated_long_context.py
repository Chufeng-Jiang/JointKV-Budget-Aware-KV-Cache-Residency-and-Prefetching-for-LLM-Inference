"""Fresh process per method: prevent a previous OOM from affecting the next method."""


def main():
    import argparse
    import datetime
    import hashlib
    import json
    import subprocess
    import sys
    from pathlib import Path

    from jointkv.config import model_path

    p = argparse.ArgumentParser()
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--method", choices=["gpu", "hf", "gpu_reference", "partial_feasibility"])
    a = p.parse_args()
    if a.method is None:
        ref = Path(f"results/isolated-reference-{a.context}.pt")
        if ref.exists():
            ref.unlink()
        methods = (
            ["gpu", "hf"]
            + (["gpu_reference"] if a.context <= 16384 else [])
            + ["partial_feasibility"]
        )
        for method in methods:
            subprocess.run(
                [sys.executable, __file__, "--context", str(a.context), "--method", method],
                check=True,
            )
        sys.exit(0)
    if (
        a.method == "partial_feasibility"
        and a.context <= 16384
        and not Path(f"results/isolated-reference-{a.context}.pt").exists()
    ):
        subprocess.run(
            [sys.executable, __file__, "--context", str(a.context), "--method", "gpu_reference"],
            check=True,
        )

    import psutil
    import torch
    from transformers import DynamicCache

    from jointkv import JointKVCache
    from jointkv.baselines.huggingface import CountedHFCache
    from jointkv.data.prompts import prompt
    from jointkv.policy import placements
    from jointkv.runtime.measurement import measure
    from jointkv.runtime.model import load_model

    torch.cuda.set_per_process_memory_fraction(14 / 16 if a.method == "gpu_reference" else 0.75)
    path = model_path("qwen14b")
    m, t = load_model(path)
    base = torch.cuda.memory_allocated() / 2**20
    ids, docs = prompt(t, a.context, 1, "test", data_file="datasets/pg19.jsonl")
    refpath = Path(f"results/isolated-reference-{a.context}.pt")
    ref = None
    if a.method == "partial_feasibility" and refpath.exists():
        ref = torch.load(refpath, map_location="cpu", weights_only=True)
        assert ref["document_ids"] == docs and ref["context"] == a.context and ref["model"] == path
    c = None
    row = dict(
        model=path,
        context=a.context,
        batch=1,
        output_length=8,
        method=a.method,
        dataset="datasets/pg19.jsonl",
        document_ids=docs,
        total_allocator_budget_mib=14336 if a.method == "gpu_reference" else 12288,
        process_isolation=True,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        note="Single feasibility/correctness probe; fresh model process per method, not repeated timing or calibrated policy.",
    )

    def hashes(cache):
        return [
            [
                dict(
                    shape=list(t.shape),
                    dtype=str(t.dtype),
                    sha256=hashlib.sha256(
                        t.detach().cpu().contiguous().numpy().tobytes()
                    ).hexdigest(),
                )
                for t in (layer.keys, layer.values)
            ]
            for layer in cache.layers
        ]

    try:
        c = (
            DynamicCache(config=m.config)
            if a.method in ["gpu", "gpu_reference"]
            else CountedHFCache(m.config)
            if a.method == "hf"
            else JointKVCache(
                m.config,
                memory_budget_mb=2048,
                resident_layers=placements(48, 4, "uniform"),
                prefetch_distance=1,
                max_cache_len=a.context + 8,
                batch_size=1,
            )
        )
        result, logits, tokens = measure(
            m, ids, c, output=8, capture=a.method != "gpu", forced=ref["tokens"] if ref else None
        )
        row.update(result, status="ok", peak_delta_mib=result["peak_allocated_mib"] - base)
        if a.method in ["hf", "gpu_reference"]:
            torch.cuda.synchronize()
            torch.save(
                dict(
                    logits=logits,
                    tokens=tokens,
                    document_ids=docs,
                    context=a.context,
                    model=path,
                    reference_method=a.method,
                    reference_allocator_budget_mib=row["total_allocator_budget_mib"],
                    kv_hashes=hashes(c),
                ),
                refpath,
            )
            if a.method == "gpu_reference":
                row["note"] = (
                    "14 GiB allocator reference for numerical correctness only; exclude from the 12 GiB feasibility comparison."
                )
        if a.method == "partial_feasibility":
            if row["peak_delta_mib"] > 2048:
                row["status"] = "active_budget_exceeded"
            if ref:
                differences = [(x - y).abs() for x, y in zip(ref["logits"], logits)]
                error = max(x.max().item() for x in differences)
                agree = all(torch.equal(x, y) for x, y in zip(ref["tokens"], tokens))
                torch.cuda.synchronize()
                kv_match = hashes(c) == ref["kv_hashes"]
                row.update(
                    reference_method=ref["reference_method"],
                    reference_allocator_budget_mib=ref.get("reference_allocator_budget_mib"),
                    kv_sha256_agreement=kv_match,
                    max_abs_logit_error=error,
                    mean_abs_logit_error=sum(x.mean().item() for x in differences)
                    / len(differences),
                    greedy_token_agreement=float(agree),
                    correctness_passed=error <= 1e-3 and agree and kv_match,
                )
                if not row["correctness_passed"]:
                    row["status"] = "correctness_failed"
    except Exception as error:
        oom = (
            isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()
        )
        row.update(
            status="oom" if oom else "error",
            error=str(error),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
    finally:
        # Process exits immediately after recording; do not rely on recovery from an OOM.
        row["host_cache_pinned_layers"] = (
            sum(
                l.is_initialized and l.keys.device.type == "cpu" and l.keys.is_pinned()
                for l in c.layers
            )
            if c is not None
            else None
        )
        row["cpu_rss_mib"] = psutil.Process().memory_info().rss / 2**20
        row["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with open("results/long-context-isolated.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "output_ids"}), flush=True)


if __name__ == "__main__":
    main()
