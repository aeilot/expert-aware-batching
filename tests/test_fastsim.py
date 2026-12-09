import json
import math
import tempfile
import unittest
from pathlib import Path

from eab.fastsim import ScoredLayer, load_workload, run

DATASET = Path(__file__).resolve().parents[1] / "dataset/router_results_sample100/benchmark.json"


class Scored(unittest.TestCase):
    def test_lru_kind_evicts_least_recent_unused(self):
        s = ScoredLayer(16, 3)  # slots hold 0, 1, 2
        s.step(1, [0, 1])
        self.assertEqual(s.step(2, [9]), (1, 1))  # 2 is least recent
        self.assertEqual(s.expert_slot[2], -1)

    def test_second_hit_bypasses_first_miss(self):
        s = ScoredLayer(16, 2, admit="second", window=math.inf)
        self.assertEqual(s.step(1, [9]), (1, 1))
        self.assertEqual(s.expert_slot[9], -1)  # bypassed
        s.step(2, [9])
        self.assertGreaterEqual(s.expert_slot[9], 0)  # admitted on the second miss
        self.assertEqual(s.bypassed, 1)

    def test_cold_insert_is_next_victim(self):
        s = ScoredLayer(16, 2, admit="cold")  # slots 0, 1
        s.step(1, [0])
        s.step(2, [9])  # evicts 1, 9 enters cold
        s.step(3, [0])
        s.step(4, [10])  # 9 (cold, unused) goes before 0
        self.assertEqual(s.expert_slot[9], -1)
        self.assertGreaterEqual(s.expert_slot[0], 0)

    def test_decayed_lfu_prefers_frequent(self):
        s = ScoredLayer(16, 2, kind="lfu", half_life=100)
        for t in range(1, 5):
            s.step(t, [0])
        s.step(5, [1])
        s.step(6, [9])  # 1 used once, 0 four times: 1 goes
        self.assertEqual(s.expert_slot[1], -1)


@unittest.skipUnless(DATASET.exists(), "sample100 dataset not downloaded")
class MatchesECB(unittest.TestCase):
    def test_lru_and_belady_match_ecb(self):
        from expertcache.runner import Benchmark

        from eab.arrivals import ArrivalFIFOScheduler, all_at_once
        from eab.config import paged_config

        for policy, params, vis, name in (("eab.policies:PagedLRU", {"num_slots": 12}, "causal", "lru"),
                                          ("eab.policies:BeladyPaged", {"num_slots": 12, "bypass": True},
                                           "oracle", "belady_bypass")):
            config = paged_config(str(DATASET), 12, batch_size=4, max_tokens=32, policy=policy, visibility=vis)
            config = config.model_copy(update={
                "policy": config.policy.model_copy(update={"params": params}),
                "scheduler": config.scheduler.model_copy(update={"request_offset": 20, "max_requests": 6})})
            with tempfile.TemporaryDirectory() as tmp:
                Benchmark(config, scheduler=ArrivalFIFOScheduler(all_at_once(6))).run(Path(tmp) / "r")
                ecb = json.loads((Path(tmp) / "r/summary.json").read_text())["transfer"]["phases"]["evaluation"]
            w = load_workload(str(DATASET), 4, max_requests=6, max_tokens=32)
            self.assertEqual(run(name, {}, w, 12)["page_ins"], ecb["load_count"], name)


if __name__ == "__main__":
    unittest.main()
