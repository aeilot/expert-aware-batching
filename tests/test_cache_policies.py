import json
import random
import tempfile
import unittest
from pathlib import Path

from eab.policies import LayerBelady
from test_belady import future_of

DATASET = Path(__file__).resolve().parents[1] / "dataset/router_results_sample100/benchmark.json"


class BeladyBypass(unittest.TestCase):
    def test_bypass_never_copies_more_than_no_bypass(self):
        rng = random.Random(3)
        for k in (6, 26, 64):
            steps = [sorted(rng.sample(range(256), rng.randint(1, k))) for _ in range(400)]
            a, b = LayerBelady(k, future_of(steps)), LayerBelady(k, future_of(steps))
            na = sum(len(a.step(s, d)[1]) for s, d in enumerate(steps))
            nb = 0
            for s, d in enumerate(steps):
                swaps, bypassed = b.step_bypass(s, d)
                nb += len(swaps) + len(bypassed)
                self.assertTrue(set(d) - set(bypassed) <= b.resident)
                self.assertEqual(len(b.resident), k)
            self.assertLessEqual(nb, na)

    def test_bypasses_a_one_off_expert(self):
        # Slots {0, 1}; expert 9 is used once, 0 and 1 again right after: 9 must not take a slot.
        steps = [[9], [0], [1], [0], [1]]
        b = LayerBelady(2, future_of(steps))
        swaps, bypassed = b.step_bypass(0, [9])
        self.assertEqual((swaps, bypassed), ([], [9]))


@unittest.skipUnless(DATASET.exists(), "sample100 dataset not downloaded")
class InECB(unittest.TestCase):
    def run_policy(self, name, params, vis="causal"):
        from expertcache.runner import Benchmark
        from eab.config import paged_config

        config = paged_config(str(DATASET), 26, batch_size=4, max_requests=8, max_tokens=64, seed=0,
                              policy=name, visibility=vis)
        config = config.model_copy(update={"policy": config.policy.model_copy(update={"params": params})})
        with tempfile.TemporaryDirectory() as tmp:
            Benchmark(config).run(Path(tmp) / "run")
            s = json.loads((Path(tmp) / "run/summary.json").read_text())
            m = json.loads((Path(tmp) / "run/manifest.json").read_text())
            f = json.loads((Path(tmp) / "run/final_state.json").read_text())
        return s, m, f

    def test_pinned_lru_without_pins_is_host_lru(self):
        a, _, _ = self.run_policy("eab.policies:PinnedLRU", {"num_slots": 26, "hpc": 0})
        b, _, _ = self.run_policy("eab.policies:PagedLRU", {"num_slots": 26, "graphs": False})
        self.assertEqual(a["transfer"]["phases"]["evaluation"]["load_count"],
                         b["transfer"]["phases"]["evaluation"]["load_count"])

    def test_diffmoe_accounting_and_pins(self):
        hot = {str(l): [200, 201, 202] for l in range(43)}
        s, m, f = self.run_policy("eab.policies:PagedDiffMoE", {"num_slots": 26, "hot": hot, "hpc": 3})
        meta = m["policy_metadata"]
        self.assertEqual(s["transfer"]["phases"]["evaluation"]["load_count"], meta["promoted"] + meta["bypassed"])
        resident = {tuple(x) for x in f["cache"]["resident"]}
        self.assertTrue({(3, 200), (3, 201), (3, 202)} <= resident)
        self.assertGreater(meta["bypassed"], 0)

    def test_belady_bypass_beats_belady(self):
        a, _, _ = self.run_policy("eab.policies:BeladyPaged", {"num_slots": 26, "bypass": True}, "oracle")
        b, _, _ = self.run_policy("eab.policies:BeladyPaged", {"num_slots": 26}, "oracle")
        self.assertLessEqual(a["transfer"]["phases"]["evaluation"]["load_count"],
                             b["transfer"]["phases"]["evaluation"]["load_count"])


if __name__ == "__main__":
    unittest.main()
