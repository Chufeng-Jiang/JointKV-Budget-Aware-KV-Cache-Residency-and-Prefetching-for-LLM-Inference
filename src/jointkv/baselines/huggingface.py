from transformers import DynamicCache


class CountedHFCache(DynamicCache):
    """Only counts bytes around unchanged upstream copy methods."""

    def __init__(self, config):
        super().__init__(config=config, offloading=True)
        self.h2d_bytes = self.d2h_bytes = 0

    def prefetch(self, layer_idx, only_non_sliding=True):
        i = layer_idx if layer_idx < len(self.layers) else 0
        layer = self.layers[i]
        if layer.is_initialized and layer.keys.device.type == "cpu":
            self.h2d_bytes += sum(t.numel() * t.element_size() for t in (layer.keys, layer.values))
        return super().prefetch(layer_idx, only_non_sliding)

    def offload(self, layer_idx, only_non_sliding=True):
        layer = self.layers[layer_idx]
        if layer.is_initialized and layer.keys.device.type == "cuda":
            self.d2h_bytes += sum(t.numel() * t.element_size() for t in (layer.keys, layer.values))
        return super().offload(layer_idx, only_non_sliding)
