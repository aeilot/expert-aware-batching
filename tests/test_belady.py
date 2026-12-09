import itertools
import json
import random
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from eab.policies import LayerBelady, LayerResidency

DATASET = Path(__file__).resolve().parents[1] / "dataset/router_results_sample100/benchmark.json"


def future_of(steps):
    f = defaultdict(list)
    for s, distinct in enumerate(steps):
        for e in distinct:
            f[e].append(s)
    return dict(f)


def optimal_paging(seq, k):
    """Fewest page-ins for single-access steps, slots starting with 0..k-1 (exhaustive DP)."""
    states = {frozenset(range(k)): 0}
    for e in seq:
        nxt = {}
        for res, cost in states.items():
            if e in res:
                options = [(res, cost)]
            else:
                options = [(res - {v} | {e}, cost + 1) for v in res]
            for r, c in options:
                nxt[r] = min(c, nxt.get(r, c))
        states = nxt
    return min(states.values())


class LayerBeladyTests(unittest.TestCase):
    def test_matches_optimal_paging_on_single_access_steps(self):
        rng = random.Random(0)
        for _ in range(300):
            k = rng.choice([1, 2, 3])
            seq = [rng.randrange(6) for _ in range(rng.randint(1, 12))]
            b = LayerBelady(k, future_of([[e] for e in seq]))
            loads = sum(len(b.step(s, [e])[1]) for s, e in enumerate(seq))
            self.assertEqual(loads, optimal_paging(seq, k), (k, seq))

    def test_never_worse_than_lru_on_random_batches(self):
        rng = random.Random(1)
        for k in (6, 26, 64):
            steps = [sorted(rng.sample(range(256), rng.randint(1, 2 * k))) for _ in range(400)]
            b, lru = LayerBelady(k, future_of(steps)), LayerResidency(256, k)
            nb = sum(len(b.step(s, d)[1]) for s, d in enumerate(steps))
            nl = sum(len(lru.host_step(d)[1]) for d in steps)
            self.assertLessEqual(nb, nl)
            self.assertEqual(len(b.resident), k)


@unittest.skipUnless(DATASET.exists(), "sample100 dataset not downloaded")
class EndToEnd(unittest.TestCase):
    def test_runs_in_ecb_and_beats_lru(self):
        from expertcache.runner import Benchmark
        from eab.config import paged_config
        from eab.policies import PagedLRU

        loads = {}
        for name, vis in (("eab.policies:BeladyPaged", "oracle"), ("eab.policies:PagedLRU", "causal")):
            config = paged_config(str(DATASET), 26, batch_size=4, max_requests=8, max_tokens=64, seed=0,
                                  policy=name, visibility=vis)
            with tempfile.TemporaryDirectory() as tmp:
                Benchmark(config).run(Path(tmp) / "run")
                s = json.loads((Path(tmp) / "run/summary.json").read_text())
            self.assertEqual(s["hit_rate"]["count"], 8 * 64 * 40)
            loads[name] = s["transfer"]["phases"]["evaluation"]["load_count"]
        self.assertLess(loads["eab.policies:BeladyPaged"], loads["eab.policies:PagedLRU"])


if __name__ == "__main__":
    unittest.main()
