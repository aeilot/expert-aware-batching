"""SGLang Paged Experts residency, as an ExpertCacheBenchmark cache policy.

One layer's state is the device residency of
``sglang/srt/layers/moe/paged_experts/residency.py`` (``DeviceResidency``): per slot its expert
and last-use step, plus a step counter. A step is served by one of two paths, as
``PagedExpertsMoEMethod.apply`` chooses (``method.py``):

- **device** (decode CUDA graphs on, routed entries ``T = tokens * top_k <= K``): the
  ``paged_experts_decide`` kernel (``kernels/jit/csrc/moe/paged_experts.cuh``). It advances the
  step counter, stamps every resident expert the step uses with it, then walks the missing
  experts in routed-entry order and gives each the slot with the oldest last-use stamp that the
  step does not use, lowest slot on ties.
- **host** (``T > K``, or graphs off): ``EagerExecutor`` loads the state into ``LRUPolicy``
  (slots ordered by ``(last use, slot)``), splits the step's distinct experts (ascending id,
  resident first) into waves of at most K, places each wave (resident experts become most
  recently used, missing ones take the least recently used slot), and stores the order back as
  strict last-use ranks (``store_from``).

There is no bypass: every missing expert is paged into a slot, so a step with more than K
distinct experts evicts experts of its own earlier waves. Each page-in is one host-to-device
expert copy. Slots start holding experts 0..K-1, as in SGLang.
"""

from collections import OrderedDict

import numpy as np
from expertcache.api import Action, CachePlan, CachePolicy


class LayerResidency:
    """One layer's K slots, with SGLang's device and host decision paths."""

    def __init__(self, num_experts: int, num_slots: int):
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.step_counter = 0
        self.slot_expert = list(range(num_slots))
        self.slot_lastuse = [0] * num_slots
        self.expert_slot = {e: e for e in range(num_slots)}

    # --- device path: paged_experts_decide_kernel ---------------------------------------
    def device_step(self, entries):
        """``entries``: the step's routed expert ids in entry order (token-major top-k)."""
        self.step_counter += 1
        now = self.step_counter
        for e in entries:
            s = self.expert_slot.get(e)
            if s is not None:
                self.slot_lastuse[s] = now
        swaps = []
        for e in entries:
            if e in self.expert_slot:  # resident, or paged in for an earlier entry
                continue
            victim, oldest = None, None
            for s, lastuse in enumerate(self.slot_lastuse):
                if lastuse != now and (oldest is None or lastuse < oldest):
                    victim, oldest = s, lastuse
            if victim is None:  # every slot is used this step; only possible when T > K
                continue
            old = self.slot_expert[victim]
            del self.expert_slot[old]
            self.slot_expert[victim] = e
            self.expert_slot[e] = victim
            self.slot_lastuse[victim] = now
            swaps.append((old, e))
        return 1, swaps

    # --- host path: DeviceResidency.load_into, plan_waves, LRUPolicy.place, store_from -----
    def host_step(self, distinct):
        """``distinct``: the step's distinct expert ids, ascending."""
        k = self.num_slots
        order = sorted(range(k), key=lambda s: (self.slot_lastuse[s], s))
        resident = OrderedDict((self.slot_expert[s], s) for s in order)
        ordered = [e for e in distinct if e in resident] + [e for e in distinct if e not in resident]
        waves = [ordered[i : i + k] for i in range(0, len(ordered), k)] or [[]]
        swaps = []
        for wave in waves:
            for e in wave:
                if e in resident:
                    resident.move_to_end(e)
            for e in wave:
                if e not in resident:
                    victim, slot = resident.popitem(last=False)
                    resident[e] = slot
                    swaps.append((victim, e))
        base = self.step_counter
        self.expert_slot = {}
        for rank, (e, s) in enumerate(resident.items(), start=1):
            self.slot_expert[s] = e
            self.slot_lastuse[s] = base + rank
            self.expert_slot[e] = s
        self.step_counter = base + k
        return len(waves), swaps

    def resident(self):
        return set(self.expert_slot)


class PagedLRU(CachePolicy):
    """Per-layer K-slot residency with SGLang Paged Experts' decision paths.

    ``graphs=True`` (SGLang's default) serves steps with ``T <= K`` routed entries on the
    device path and larger ones on the host path; ``graphs=False`` serves every step on the
    host path. Use with ``allocation: fixed_per_layer`` and every layer quota equal to
    ``num_slots``.
    """

    def __init__(self, num_slots: int, graphs: bool = True):
        if num_slots < 1:
            raise ValueError("num_slots must be positive")
        self.num_slots = num_slots
        self.graphs = graphs
        self.layers = {}
        self.layer_steps = 0
        self.device_layer_steps = 0
        self.multi_wave_layer_steps = 0
        self.waves = 0
        self.max_distinct = 0
        self.distinct_total = 0

    def on_initialize(self, ctx, profile):
        if profile is not None:
            raise ValueError("PagedLRU starts like Paged Experts; profiles are not used")
        if ctx.cache.resident:
            raise ValueError("PagedLRU needs an empty cache at initialization")
        if ctx.cache.allocation != "fixed_per_layer":
            raise ValueError("PagedLRU needs allocation: fixed_per_layer")
        if any(ctx.cache.layer_capacity[l] != self.num_slots for l in ctx.valid_layers):
            raise ValueError("every layer quota must equal num_slots")
        num_experts = 1 + max(e for _, e in ctx.catalog)
        self.layer_index = {l: i for i, l in enumerate(ctx.valid_layers)}
        self.mask = np.zeros((len(ctx.valid_layers), (num_experts + 63) // 64), dtype=np.uint64)
        actions = []
        for layer in ctx.valid_layers:
            self.layers[layer] = LayerResidency(num_experts, self.num_slots)
            for e in range(self.num_slots):
                self._set(layer, e, True)
            actions.extend(
                Action("load", (layer, e), reason="initialization") for e in range(self.num_slots)
            )
        return CachePlan(tuple(actions))

    def on_routes_ready(self, ctx, routes, probe):
        layer = self.layers[routes.layer_id]
        entries = [e for row in routes.expert_ids for e in row]
        distinct = sorted(set(entries))
        if self.graphs and len(entries) <= self.num_slots:
            num_waves, swaps = layer.device_step(entries)
            self.device_layer_steps += 1
        else:
            num_waves, swaps = layer.host_step(distinct)
        self.layer_steps += 1
        self.waves += num_waves
        self.multi_wave_layer_steps += num_waves > 1
        self.distinct_total += len(distinct)
        self.max_distinct = max(self.max_distinct, len(distinct))
        actions = []
        for victim, expert in swaps:
            self._set(routes.layer_id, victim, False)
            self._set(routes.layer_id, expert, True)
            actions.append(Action("evict", (routes.layer_id, victim), reason="lru"))
            actions.append(Action("load", (routes.layer_id, expert), reason="demand"))
        return CachePlan(tuple(actions))

    def _set(self, layer, expert, on):
        word, bit = divmod(expert, 64)
        b = np.uint64(1) << np.uint64(bit)
        i = self.layer_index[layer]
        self.mask[i, word] = (self.mask[i, word] | b) if on else (self.mask[i, word] & ~b)

    def resident_mask(self):
        """Resident experts as bitmasks, ``[valid layer, 64-expert word]`` (live view)."""
        return self.mask

    def state_dict(self):
        return {
            str(l): {"step": r.step_counter, "slot_expert": r.slot_expert, "slot_lastuse": r.slot_lastuse}
            for l, r in self.layers.items()
        }

    def load_state_dict(self, state):
        self.layers = {}
        for l, s in state.items():
            r = LayerResidency(0, len(s["slot_expert"]))
            r.step_counter = s["step"]
            r.slot_expert = list(s["slot_expert"])
            r.slot_lastuse = list(s["slot_lastuse"])
            r.expert_slot = {e: i for i, e in enumerate(r.slot_expert)}
            self.layers[int(l)] = r

    def metadata(self):
        n = self.layer_steps
        return {
            "variant": "sglang_paged_experts_device_and_host_paths",
            "num_slots": self.num_slots,
            "graphs": self.graphs,
            "layer_steps": n,
            "device_layer_steps": self.device_layer_steps,
            "multi_wave_layer_steps": self.multi_wave_layer_steps,
            "waves": self.waves,
            "mean_distinct_per_layer_step": self.distinct_total / n if n else 0.0,
            "max_distinct_per_layer_step": self.max_distinct,
        }
