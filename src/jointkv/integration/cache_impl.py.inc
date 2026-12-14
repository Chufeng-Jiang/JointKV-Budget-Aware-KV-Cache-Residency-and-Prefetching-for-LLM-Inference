
# This file is appended verbatim to the pinned Transformers cache_utils.py.
# Dependencies torch and DynamicCache are provided by that module.
class JointKVCache(DynamicCache):
    """Lossless dynamic KV residency and bounded asynchronous prefetch.

    Scope: one GPU, full-attention decoder layers, greedy decoding, fixed batch.
    distance counts upcoming physical decoder layers, not nonresident layers.
    max_cache_len must include the entire generation; this bounds pinned memory.
    All custom baselines share this implementation. HF baseline remains unmodified.
    """
    def __init__(self, config, memory_budget_mb=2048, resident_layers=(),
                 prefetch_distance=1, max_cache_len=4096, batch_size=1,
                 dtype=torch.float16, max_host_memory_mb=8192):
        super().__init__(config=config, offloading=False)
        if any(self.is_sliding):
            raise ValueError("JointKV currently supports full attention only")
        self.resident = frozenset(resident_layers)
        self.distance = int(prefetch_distance)
        self.capacity = int(max_cache_len)
        self.batch_size = batch_size
        self.budget = int(memory_budget_mb * 1024**2)
        self.n = len(self.layers)
        if self.distance < 0 or not self.resident.issubset(range(self.n)):
            raise ValueError("Invalid resident layers or prefetch distance")
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.layer_bytes = 2 * batch_size * config.num_key_value_heads * head_dim * self.capacity * torch.empty((),dtype=dtype).element_size()
        # Dynamic cat can retain old+new current KV, plus one D2H retirement.
        self.estimated_peak_bytes = min(self.n + 2, len(self.resident) + self.distance + 3) * self.layer_bytes
        if self.estimated_peak_bytes > self.budget:
            raise ValueError(f"KV budget infeasible: conservative {self.estimated_peak_bytes/2**20:.1f} MiB > {memory_budget_mb}")
        if (self.n-len(self.resident))*self.layer_bytes > max_host_memory_mb*2**20:
            raise ValueError("Pinned host cache exceeds configured host budget")
        self.h2d = torch.cuda.Stream()
        self.d2h = torch.cuda.Stream()
        self.max_host_bytes = max_host_memory_mb * 2**20
        self.cpu = {}
        self.ready = {}
        self.written = {}
        self.retiring = []
        self.previous = None
        self.h2d_bytes = self.d2h_bytes = 0
        self.transfer_events = []
        self.profile_transfers = False

    def _retire(self):
        # At most one old D2H source remains alive at a time.
        for event, keys, values in self.retiring:
            event.synchronize()
        self.retiring.clear()

    def _offload(self, i):
        if i is None or i in self.resident:
            return
        layer = self.layers[i]
        if not layer.is_initialized or layer.keys.device.type == "cpu":
            return
        self._retire()
        k, v = layer.keys, layer.values
        length = k.shape[-2]
        if i not in self.cpu:
            shape = list(k.shape)
            shape[-2] = self.capacity
            self.cpu[i] = tuple(torch.empty(shape, dtype=t.dtype, device="cpu", pin_memory=True).view(-1) for t in (k,v))
        ck, cv = (base[:src.numel()].view(src.shape) for base, src in zip(self.cpu[i], (k, v)))
        self.d2h.wait_stream(torch.cuda.current_stream(k.device))
        with torch.cuda.stream(self.d2h):
            start = torch.cuda.Event(enable_timing=True) if self.profile_transfers else None
            if start: start.record()
            ck.copy_(k, non_blocking=True)
            cv.copy_(v, non_blocking=True)
            done = torch.cuda.Event(enable_timing=self.profile_transfers)
            done.record()
            k.record_stream(self.d2h)
            v.record_stream(self.d2h)
        self.written[i] = done
        self.retiring.append((done,k,v))
        layer.keys, layer.values = ck, cv
        self.d2h_bytes += k.numel()*k.element_size()+v.numel()*v.element_size()
        if start: self.transfer_events.append(("d2h",start,done))

    def _prefetch(self, i):
        layer = self.layers[i]
        if not layer.is_initialized or layer.keys.device.type != "cpu":
            return
        if i in self.written:
            self.h2d.wait_event(self.written[i])
        with torch.cuda.stream(self.h2d):
            start = torch.cuda.Event(enable_timing=True) if self.profile_transfers else None
            if start: start.record()
            k = layer.keys.to(layer.device, non_blocking=True)
            v = layer.values.to(layer.device, non_blocking=True)
            done = torch.cuda.Event(enable_timing=self.profile_transfers)
            done.record()
        self.h2d_bytes += k.numel()*k.element_size()+v.numel()*v.element_size()
        layer.keys, layer.values = k,v
        self.ready[i] = done
        if start: self.transfer_events.append(("h2d",start,done))

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if key_states.dtype != torch.float16:
            raise ValueError("This experiment requires FP16 KV")
        if key_states.shape[0] != self.batch_size:
            raise ValueError("Changing batch size/beam search is not supported")
        layer = self.layers[layer_idx]
        length = layer.get_seq_length() + key_states.shape[-2]
        if length > self.capacity:
            raise ValueError("max_cache_len exceeded; create a new budgeted cache")
        self._offload(self.previous)
        self.previous = None
        self._prefetch(layer_idx)
        stream = torch.cuda.current_stream(key_states.device)
        if layer_idx in self.ready:
            wait_start = torch.cuda.Event(enable_timing=True) if hasattr(self, 'wait_events') else None
            if wait_start: wait_start.record()
            stream.wait_event(self.ready.pop(layer_idx))
            if wait_start:
                wait_end = torch.cuda.Event(enable_timing=True); wait_end.record()
                self.wait_events.append((wait_start, wait_end))
            layer.keys.record_stream(stream)
            layer.values.record_stream(stream)
        keys, values = layer.update(key_states, value_states, cache_kwargs)
        # No wrap-around: a next-token layer is never prefetched before its write.
        for j in range(layer_idx+1, min(self.n, layer_idx+self.distance+1)):
            if j not in self.resident:
                self._prefetch(j)
        self.previous = layer_idx
        return keys, values

    def finish_step(self):
        """Call after forward to include final-layer writeback in measurements."""
        self._offload(self.previous)
        self.previous = None

    @torch.inference_mode()
    def synchronize(self):
        self.finish_step()
        self.h2d.synchronize()
        self.d2h.synchronize()
        self._retire()

    def transfer_ms(self):
        self.synchronize()
        result = {"h2d_ms":0.0, "d2h_ms":0.0}
        for direction, start, end in self.transfer_events:
            result[direction+"_ms"] += start.elapsed_time(end)
        return result

    def reorder_cache(self, *args, **kwargs):
        raise NotImplementedError("Greedy fixed-batch evaluation only")

    def crop(self, *args, **kwargs):
        raise NotImplementedError("Speculative decoding is outside experiment scope")

    def reset(self):
        raise NotImplementedError("Create a fresh cache for independent repetitions")

    @torch.inference_mode()
    def reconfigure(self, resident_layers, distance, budget_mb):
        """Apply a new allocation between complete decoder forwards."""
        import time
        start = time.perf_counter()
        target = frozenset(resident_layers)
        if distance < 0 or not isinstance(distance, int) or not target.issubset(range(self.n)):
            raise ValueError("Invalid configuration")
        bound = min(self.n+2, len(target)+distance+3)*self.layer_bytes
        if bound > budget_mb*2**20 or (self.n-len(target))*self.layer_bytes > self.max_host_bytes:
            raise ValueError("Migration exceeds memory budget")
        if self.previous is not None or self.ready or not all(l.is_initialized for l in self.layers):
            raise RuntimeError("Call finish_step after a complete forward before migration")
        self.synchronize()
        old = self.resident
        if (self.n-len(old & target))*self.layer_bytes > self.max_host_bytes:
            raise ValueError("Insufficient transient pinned memory")
        h,d = self.h2d_bytes,self.d2h_bytes
        self.resident = target
        for i in sorted(old-target):
            self._offload(i)
        self.synchronize()
        for i in sorted(target-old):
            self._prefetch(i)
        self.h2d.synchronize()
        for i in target-old:
            self.ready.pop(i)
            self.cpu.pop(i,None)
            self.written.pop(i,None)
            for tensor in (self.layers[i].keys,self.layers[i].values):
                tensor.record_stream(torch.cuda.current_stream())
        self.budget = int(budget_mb*2**20)
        self.distance = distance
        self.estimated_peak_bytes = bound
        if hasattr(self,'controller'):
            self.controller.calibrated_floor = distance
            self.transfer_events.clear()
        return dict(old=sorted(old),new=sorted(target),h2d=self.h2d_bytes-h,d2h=self.d2h_bytes-d,
                    migration_ms=1000*(time.perf_counter()-start))
