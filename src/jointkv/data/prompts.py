import json
from pathlib import Path

import torch


def prompt(
    tokenizer, context, batch, split, document_index=0, data_file="datasets/longbench.jsonl"
):
    candidates = []
    for line in Path(data_file).read_text().split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["split"] != split:
            continue
        if len(r["text"]) < context:
            continue
        ids = tokenizer(r["text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= context:
            candidates.append((r, ids))
        if len(candidates) >= document_index + batch:
            break
    if len(candidates) < document_index + batch:
        raise ValueError("Insufficient independent real documents")
    chosen = candidates[document_index : document_index + batch]
    return torch.tensor([ids[:context] for r, ids in chosen], device="cuda"), [
        r["id"] for r, ids in chosen
    ]
