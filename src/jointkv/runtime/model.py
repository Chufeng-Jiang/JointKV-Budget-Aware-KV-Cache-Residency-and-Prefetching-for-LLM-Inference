import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from jointkv import JointKVCache


def load_model(path):
    torch.set_num_threads(6)
    cfg = AutoConfig.from_pretrained(path)
    quant = dict(cfg.quantization_config)
    quant["bnb_4bit_compute_dtype"] = "float16"
    cfg.quantization_config = quant
    model = AutoModelForCausalLM.from_pretrained(
        path, config=cfg, device_map={"": "cuda:0"}, dtype=torch.float16, attn_implementation="sdpa"
    )
    model.eval()
    assert all(p.device.type == "cuda" for p in model.parameters())
    assert all(
        m.compute_dtype == torch.float16 for m in model.modules() if hasattr(m, "compute_dtype")
    )
    return model, AutoTokenizer.from_pretrained(path)


def forward(model, ids, cache):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    if isinstance(cache, JointKVCache):
        cache.finish_step()
    return out.logits[:, -1, :]
