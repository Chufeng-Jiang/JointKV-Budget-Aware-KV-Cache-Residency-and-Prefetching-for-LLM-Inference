def main():
    import json
    from pathlib import Path

    import torch
    from transformers import DynamicCache

    from jointkv import JointKVCache
    from jointkv.config import model_path
    from jointkv.data.prompts import prompt
    from jointkv.runtime.model import load_model

    torch.cuda.set_per_process_memory_fraction(0.75)
    model, tok = load_model(model_path("qwen7b"))
    ids, docs = prompt(tok, 128, 1, "test")
    joint = JointKVCache(
        model.config,
        memory_budget_mb=256,
        resident_layers=list(range(0, 28, 2)),
        prefetch_distance=2,
        max_cache_len=136,
    )
    with torch.inference_mode():
        ref = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            past_key_values=DynamicCache(config=model.config),
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        actual = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            past_key_values=joint,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    joint.synchronize()
    result = dict(
        model=Path(model_path("qwen7b")).name,
        api="model.generate",
        document_ids=docs,
        passed=torch.equal(ref, actual),
        output_ids=actual[:, 128:].cpu().tolist(),
    )
    Path("results/generate-api.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    if not result["passed"]:
        raise RuntimeError("generate API output mismatch")


if __name__ == "__main__":
    main()
