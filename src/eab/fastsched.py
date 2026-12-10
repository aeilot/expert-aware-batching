"""Admission scheduling with arrivals on the fast replay, step by step.

The Oracle reads the cache's residency at each admission, so unlike ``fastsim.run`` (one layer
at a time over a fixed schedule) this advances every layer one step at a time. It reproduces
``oracle.AdmissionScheduler`` with ``PagedLRU`` in ECB exactly (tests/test_fastsched.py):

- requests are admitted in arrival order (FIFO), or by the clairvoyant Oracle among the
  ``window`` oldest arrived requests (None: all), scored by the experts of their first
  ``horizon`` tokens that are neither resident nor used by the running requests over their next
  ``horizon`` tokens;
- every running request decodes every step; time is in decode steps, idle gaps are skipped;
- residency is SGLang's LRU (device path for steps with at most K routed entries, host waves
  otherwise), per layer.
"""

import bisect

import numpy as np

from eab.oracle import misses
from eab.policies.paged_lru import LayerResidency


def route_masks(routes, words):
    """``routes`` [token, layer, top_k] -> [token, layer, word] uint64 bitmasks."""
    a = routes.astype(np.uint64)
    word, bit = a >> np.uint64(6), np.uint64(1) << (a & np.uint64(63))
    m = np.zeros(a.shape[:2] + (words,), dtype=np.uint64)
    for w in range(words):
        m[..., w] = np.bitwise_or.reduce(np.where(word == w, bit, np.uint64(0)), axis=-1)
    return m


def run_admission(routes, arrivals, *, batch, k, mode="fifo", window=None, horizon=128, num_experts=256,
                  max_tokens=None):
    """``routes`` [request, token, layer, top_k]; ``arrivals[i]`` is request i's arrival step.

    Returns page-ins, tokens and queueing statistics. Requests are indexed in the given order,
    which is also the FIFO tie-break for equal arrival times.
    """
    if mode not in ("fifo", "oracle"):
        raise ValueError(mode)
    n, t_len, n_layers, _ = routes.shape
    limit = min(t_len, max_tokens or t_len)
    words = (num_experts + 63) // 64
    layers = [LayerResidency(num_experts, k) for _ in range(n_layers)]
    resident = np.zeros((n_layers, words), dtype=np.uint64)
    for e in range(k):
        resident[:, e // 64] |= np.uint64(1) << np.uint64(e % 64)
    masks = {}

    def mask(i):
        if i not in masks:
            masks[i] = route_masks(routes[i, :limit], words)
        return masks[i]

    def future(i, t):
        return np.bitwise_or.reduce(mask(i)[t : t + horizon], axis=0)

    pending = sorted(range(n), key=lambda i: (arrivals[i], i))
    arrived_at = [arrivals[i] for i in pending]
    queue, active, cursor = [], [], 0  # active: [request, token]
    clock = 0.0
    page_ins = tokens = steps = waiting_steps = out_of_order = 0
    waits, overtaken, batch_sizes = [], [], []
    rank = {i: r for r, i in enumerate(pending)}
    admitted = 0
    while cursor < n or queue or active:
        if not active and not queue and arrived_at[cursor] > clock:
            clock = arrived_at[cursor]
        while cursor < n and arrived_at[cursor] <= clock:
            queue.append(pending[cursor])
            cursor += 1
        if len(active) < batch and queue:
            if mode == "oracle":
                covered = resident.copy()
                for i, t in active:
                    covered |= future(i, t)
            while len(active) < batch and queue:
                if mode == "fifo":
                    j = 0
                else:
                    win = queue if window is None else queue[:window]
                    cand = np.stack([future(i, 0) for i in win])
                    j = int(np.argmin(misses(cand, covered)))
                    covered |= cand[j]
                out_of_order += j > 0
                i = queue.pop(j)
                active.append([i, 0])
                waits.append(clock - arrivals[i])
                overtaken.append(admitted - rank[i])
                admitted += 1
        waiting_steps += bool(queue)
        batch_sizes.append(len(active))
        ridx = np.array([a[0] for a in active])
        tidx = np.array([a[1] for a in active])
        block = routes[ridx, tidx]  # [active, layer, top_k]
        for li, layer in enumerate(layers):
            ent = block[:, li, :].ravel().tolist()
            if len(ent) <= k:
                _, swaps = layer.device_step(ent)
            else:
                _, swaps = layer.host_step(sorted(set(ent)))
            for old, new in swaps:
                resident[li, old // 64] &= ~(np.uint64(1) << np.uint64(old % 64))
                resident[li, new // 64] |= np.uint64(1) << np.uint64(new % 64)
            page_ins += len(swaps)
        tokens += len(active)
        steps += 1
        active = [[i, t + 1] for i, t in active if t + 1 < limit]
        clock += 1
    w = sorted(waits)
    pct = lambda q: w[min(len(w) - 1, int(q * len(w)))] if w else 0.0
    return {
        "page_ins": page_ins, "tokens": tokens, "page_ins_per_token": page_ins / tokens,
        "steps": steps, "mean_batch": tokens / steps, "steps_with_waiting": waiting_steps / steps,
        "queue_wait_mean": sum(w) / len(w), "queue_wait_p50": pct(0.5), "queue_wait_p95": pct(0.95),
        "queue_wait_max": w[-1] if w else 0.0, "admitted_out_of_order": out_of_order,
        "overtaken_max": max(overtaken, default=0),
    }
