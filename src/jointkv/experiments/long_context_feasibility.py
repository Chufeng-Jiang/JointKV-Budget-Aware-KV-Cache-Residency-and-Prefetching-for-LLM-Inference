"""Real 32,000-token memory-pressure probe; no synthetic cache/tokens."""


def main():
    import argparse
    import gc
    import json
    import traceback

    import torch
    from transformers import DynamicCache

    from jointkv import JointKVCache
    from jointkv.baselines.huggingface import CountedHFCache
    from jointkv.config import model_path
    from jointkv.data.prompts import prompt
    from jointkv.policy import placements
    from jointkv.runtime.measurement import measure
    from jointkv.runtime.model import load_model

    p = argparse.ArgumentParser()
    p.add_argument("--context", type=int, default=16384)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.75)
    path = model_path("qwen14b")
    m, t = load_model(path)
    base = torch.cuda.memory_allocated() / 2**20
    ids, docs = prompt(t, a.context, 1, "test", data_file="datasets/pg19.jsonl")
    ref_logits = ref_tokens = None
    for method in ["gpu", "hf", "partial_feasibility"]:
        c = None
        row = dict(
            model=path,
            context=a.context,
            batch=1,
            output_length=8,
            method=method,
            dataset="datasets/pg19.jsonl",
            document_ids=docs,
            total_allocator_budget_mib=12288,
            note="Feasibility probe, not a repeated performance comparison or calibrated JointKV policy",
        )
        try:
            c = (
                DynamicCache(config=m.config)
                if method == "gpu"
                else CountedHFCache(m.config)
                if method == "hf"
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
                m,
                ids,
                c,
                output=8,
                capture=method != "gpu",
                forced=ref_tokens if method == "partial_feasibility" else None,
            )
            if method == "hf":
                ref_logits, ref_tokens = logits, tokens
            if method == "partial_feasibility" and ref_logits is not None:
                error = max((x - y).abs().max().item() for x, y in zip(ref_logits, logits))
                agreement = all(torch.equal(x, y) for x, y in zip(ref_tokens, tokens))
                row.update(
                    max_abs_logit_error=error,
                    greedy_token_agreement=float(agreement),
                    correctness_passed=error <= 1e-3 and agreement,
                )
            row.update(result, status="ok", peak_delta_mib=result["peak_allocated_mib"] - base)
            if method == "partial_feasibility" and row["peak_delta_mib"] > 2048:
                row["status"] = "active_budget_exceeded"
            if row.get("correctness_passed") is False:
                row["status"] = "correctness_failed"
        except torch.cuda.OutOfMemoryError as e:
            row.update(
                status="oom",
                error=str(e),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            )
        except Exception as e:
            row.update(status="error", error=str(e), traceback=traceback.format_exc())
        finally:
            if isinstance(c, JointKVCache):
                c.synchronize()
            c = None
            gc.collect()
            torch.cuda.empty_cache()
        with open("results/long-context-feasibility.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "output_ids"}), flush=True)


if __name__ == "__main__":
    main()
