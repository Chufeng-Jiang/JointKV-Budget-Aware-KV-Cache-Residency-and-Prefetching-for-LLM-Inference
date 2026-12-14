import torch

from jointkv import JointKVCache


class SynchronousKVCache(JointKVCache):
    """Strict serial baseline: all KV copies run on the compute stream."""

    def __init__(self, config, **kwargs):
        kwargs["resident_layers"] = ()
        kwargs["prefetch_distance"] = 0
        super().__init__(config, **kwargs)
        self.h2d = torch.cuda.current_stream()
        self.d2h = self.h2d
