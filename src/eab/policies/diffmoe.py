"""Diff-MoE-style expert caching (Li et al., SC '25) inside Paged Experts' K slots per layer.

Diff-MoE splits GPU expert memory into
- a per-layer high-priority cache (HPC): globally hot experts from an offline profile, pinned;
- a per-layer medium-priority cache (MPC): locally hot experts, by a priority score;
- a shared low-priority cache (LPC): every other expert is fetched for the step and dropped
  right after (a bypass: it is copied but never takes a slot).

Priority (their Eq. 1, per layer, per step): activated experts gain ``inc``; resident experts
not activated lose ``dec_in``; others lose ``dec_out``; clipped to ``[0, max_p]``. An expert is
locally hot at ``score >= threshold``. After a step, MPC residents below the threshold are
replaced, lowest first, by this step's fetched experts, highest first; nothing is replaced while
every resident is at or above the threshold. Defaults are the paper's: inc 1, dec_in 0.4,
dec_out 0.2, threshold 1, max_p 2, MPC twice the HPC.

Here HPC + MPC = K, so it uses exactly Paged Experts' slots; LPC fetches are counted as
transfers (ECB workspace loads). Variants:

- ``PagedDiffMoE(num_slots, hot=..., hpc=K // 3)``: full Diff-MoE.
- ``PagedDiffMoE(num_slots, hpc=0)``: priority + bypass, no pinning.
- ``PinnedLRU(num_slots, hot=..., hpc=K // 3)``: pinned hot experts, LRU waves on the rest,
  no bypass (the smallest change to Paged Experts).

``hot`` maps a layer id (as a string, JSON-friendly) to its experts by descending profile count.
"""

from collections import OrderedDict

import numpy as np
from expertcache.api import Action, CachePlan, CachePolicy


def _initial(hot, layer, hpc, k):
    pinned = list(hot.get(str(layer), []))[:hpc] if hpc else []
    rest = [e for e in range(k + len(pinned)) if e not in pinned][: k - len(pinned)]
    return pinned, rest


class PagedDiffMoE(CachePolicy):
    def __init__(self, num_slots, hot=None, hpc=None, inc=1.0, dec_in=0.4, dec_out=0.2,
                 threshold=1.0, max_p=2.0):
        self.k = num_slots
        self.hot = hot or {}
        self.hpc = num_slots // 3 if hpc is None else hpc
        if not 0 <= self.hpc < num_slots:
            raise ValueError("need 0 <= hpc < num_slots")
        self.inc, self.dec_in, self.dec_out = inc, dec_in, dec_out
        self.threshold, self.max_p = threshold, max_p
        self.layers = {}
        self.promoted = self.bypassed = 0

    def on_initialize(self, ctx, profile):
        if any(ctx.cache.layer_capacity.get(l) != self.k for l in ctx.valid_layers):
            raise ValueError("every layer quota must equal num_slots")
        num_experts = 1 + max(e for _, e in ctx.catalog)
        actions = []
        for l in ctx.valid_layers:
            pinned, mpc = _initial(self.hot, l, self.hpc, self.k)
            self.layers[l] = {"pinned": set(pinned), "mpc": set(mpc),
                              "score": np.zeros(num_experts, dtype=np.float32)}
            actions += [Action("load", (l, e), reason="initialization") for e in pinned + mpc]
        return CachePlan(tuple(actions))

    def on_routes_ready(self, ctx, routes, probe):
        st = self.layers[routes.layer_id]
        score, pinned, mpc = st["score"], st["pinned"], st["mpc"]
        active = sorted({e for row in routes.expert_ids for e in row})
        act = np.zeros(score.shape, dtype=bool)
        act[active] = True
        res = np.zeros(score.shape, dtype=bool)
        res[list(pinned | mpc)] = True
        score += np.where(act, self.inc, np.where(res, -self.dec_in, -self.dec_out))
        np.clip(score, 0.0, self.max_p, out=score)

        fetched = [e for e in active if e not in pinned and e not in mpc]  # through the LPC
        cands = sorted(fetched, key=lambda e: (-score[e], e))
        low = sorted((e for e in mpc if score[e] < self.threshold), key=lambda e: (score[e], e))
        actions = []
        for victim, e in zip(low, cands):
            if score[e] < self.threshold:
                break
            mpc.remove(victim)
            mpc.add(e)
            actions += [Action("evict", (routes.layer_id, victim), reason="priority"),
                        Action("load", (routes.layer_id, e), reason="demand")]
            self.promoted += 1
        self.bypassed += len(fetched) - len(actions) // 2  # the engine streams the rest
        return CachePlan(tuple(actions))

    def metadata(self):
        return {"variant": "diffmoe_hpc_mpc_lpc", "num_slots": self.k, "hpc": self.hpc,
                "promoted": self.promoted, "bypassed": self.bypassed}


class PinnedLRU(CachePolicy):
    """Pinned hot experts plus SGLang's host-path LRU waves on the remaining K - hpc slots."""

    def __init__(self, num_slots, hot=None, hpc=None):
        self.k = num_slots
        self.hot = hot or {}
        self.hpc = num_slots // 3 if hpc is None else hpc
        self.layers = {}

    def on_initialize(self, ctx, profile):
        if any(ctx.cache.layer_capacity.get(l) != self.k for l in ctx.valid_layers):
            raise ValueError("every layer quota must equal num_slots")
        actions = []
        for l in ctx.valid_layers:
            pinned, rest = _initial(self.hot, l, self.hpc, self.k)
            self.layers[l] = (set(pinned), OrderedDict((e, None) for e in rest))
            actions += [Action("load", (l, e), reason="initialization") for e in pinned + rest]
        return CachePlan(tuple(actions))

    def on_routes_ready(self, ctx, routes, probe):
        pinned, lru = self.layers[routes.layer_id]
        k = self.k - len(pinned)
        distinct = sorted({e for row in routes.expert_ids for e in row} - pinned)
        ordered = [e for e in distinct if e in lru] + [e for e in distinct if e not in lru]
        actions = []
        for i in range(0, len(ordered), k):
            wave = ordered[i : i + k]
            for e in wave:
                if e in lru:
                    lru.move_to_end(e)
            for e in wave:
                if e not in lru:
                    victim, _ = lru.popitem(last=False)
                    lru[e] = None
                    actions += [Action("evict", (routes.layer_id, victim), reason="lru"),
                                Action("load", (routes.layer_id, e), reason="demand")]
        return CachePlan(tuple(actions))

    def metadata(self):
        return {"variant": "pinned_hot_plus_lru_waves", "num_slots": self.k, "hpc": self.hpc}
