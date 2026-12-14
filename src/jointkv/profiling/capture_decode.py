def main():
    import argparse

    import torch

    from jointkv import JointKVCache
    from jointkv.config import model_path
    from jointkv.data.prompts import prompt
    from jointkv.runtime.cache import make_cache
    from jointkv.runtime.model import forward, load_model

    p = argparse.ArgumentParser()
    p.add_argument("--model", default=model_path("qwen14b"))
    p.add_argument("--method", choices=["hf", "custom"], default="custom")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--ratio", type=float, default=0.1875)
    p.add_argument("--distance", type=int, default=2)
    p.add_argument("--fixed", action="store_true")
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.75)
    m, t = load_model(a.model)
    ids, docs = prompt(t, a.context, 1, "test")
    cache = make_cache(
        m,
        a.method,
        dict(ratio=a.ratio, distance=a.distance, placement="uniform"),
        a.context,
        32,
        1,
        512,
    )
    with torch.inference_mode():
        for off in range(0, ids.shape[1], 512):
            logits = forward(m, ids[:, off : off + 512], cache)
        token = logits.argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        nvtx_hooks = []
        for i, layer in enumerate(m.model.layers):

            def before(module, args, index=i):
                torch.cuda.nvtx.range_push(f"layer_{index:02d}")

            def after(module, args, out):
                torch.cuda.nvtx.range_pop()

            nvtx_hooks.extend(
                [layer.register_forward_pre_hook(before), layer.register_forward_hook(after)]
            )
        controller = None
        if a.method == "custom" and not a.fixed:
            from jointkv.runtime.adaptive import AdaptiveController

            controller = AdaptiveController(m, cache)
        torch.cuda.cudart().cudaProfilerStart()
        for i in range(32):
            with torch.cuda.nvtx.range(f"decode_step_{i}"):
                token = forward(m, token, cache).argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            if controller:
                controller.step()
        torch.cuda.cudart().cudaProfilerStop()
        if controller:
            controller.close()
        for hook in nvtx_hooks:
            hook.remove()
    if isinstance(cache, JointKVCache):
        cache.synchronize()


if __name__ == "__main__":
    main()
