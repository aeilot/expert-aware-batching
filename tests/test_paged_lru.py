import json
import random
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

from eab.config import paged_config
from eab.policies import LayerResidency

DATASET = Path(__file__).resolve().parents[1] / "dataset/router_results_sample100/benchmark.json"


# Reference for the host path: SGLang's LRUPolicy.place and plan_waves
# (python/sglang/srt/layers/moe/paged_experts/residency.py, Apache-2.0), without the
# disk-tier host-row ordering (every expert is in host memory).
class RefLRU:
    def __init__(self, num_slots):
        self.num_slots = num_slots
        self.resident = OrderedDict((e, e) for e in range(num_slots))

    def place(self, experts):
        for e in experts:
            if e in self.resident:
                self.resident.move_to_end(e)
        loads = []
        for e in experts:
            if e not in self.resident:
                _, slot = self.resident.popitem(last=False)
                self.resident[e] = slot
                loads.append((e, slot))
        return loads


def ref_plan_waves(policy, distinct):
    k = policy.num_slots
    ordered = [e for e in distinct if e in policy.resident] + [
        e for e in distinct if e not in policy.resident
    ]
    groups = [ordered[i : i + k] for i in range(0, len(ordered), k)] or [[]]
    return [policy.place(g) for g in groups]


class HostPath(unittest.TestCase):
    def test_matches_sglang_lru_policy(self):
        rng = random.Random(0)
        for k in (1, 6, 26, 64):
            ours, ref = LayerResidency(256, k), RefLRU(k)
            for _ in range(2000):
                distinct = sorted(rng.sample(range(256), rng.randint(0, min(256, 3 * k + 6))))
                n, swaps = ours.host_step(distinct)
                waves = ref_plan_waves(ref, distinct)
                self.assertEqual(n, len(waves))
                self.assertEqual([e for _, e in swaps], [e for w in waves for e, _ in w])
                order = sorted(range(k), key=lambda s: (ours.slot_lastuse[s], s))
                self.assertEqual([(ours.slot_expert[s], s) for s in order], list(ref.resident.items()))


class DevicePath(unittest.TestCase):
    def test_lowest_slot_on_ties(self):
        r = LayerResidency(16, 4)  # slots hold 0..3, all last used at step 0
        self.assertEqual(r.device_step([9]), (1, [(0, 9)]))

    def test_missing_experts_in_entry_order(self):
        r = LayerResidency(16, 4)
        _, swaps = r.device_step([7, 5])
        self.assertEqual(swaps, [(0, 7), (1, 5)])
        self.assertEqual(r.slot_expert, [7, 5, 2, 3])

    def test_keeps_experts_used_this_step(self):
        r = LayerResidency(16, 4)
        self.assertEqual(r.device_step([0, 1, 2, 8]), (1, [(3, 8)]))

    def test_tie_break_differs_from_host_order(self):
        # Experts last used in the same step tie on the device (lowest slot wins), while the
        # host order breaks the tie by the order the step marked them (ascending expert id).
        dev, host = LayerResidency(16, 2), RefLRU(2)
        dev.device_step([5])  # slot 0: 0 -> 5
        ref_plan_waves(host, [5])
        dev.device_step([5, 1])
        ref_plan_waves(host, [1, 5])
        self.assertEqual(dev.device_step([7])[1], [(5, 7)])
        self.assertEqual(ref_plan_waves(host, [7]), [[(7, 1)]])  # host evicts expert 1

    def test_random_invariants(self):
        rng = random.Random(1)
        for k in (6, 26, 64):
            r = LayerResidency(256, k)
            for _ in range(2000):
                entries = [rng.randrange(256) for _ in range(rng.randint(0, k))]
                before = r.resident()
                _, swaps = r.device_step(entries)
                self.assertTrue(set(entries) <= r.resident())
                self.assertEqual(len(swaps), len(set(entries) - before))
                self.assertFalse({v for v, _ in swaps} & set(entries))
                self.assertEqual(len(r.resident()), k)

    def test_mixed_paths_keep_state_consistent(self):
        rng = random.Random(2)
        r = LayerResidency(256, 26)
        for _ in range(2000):
            entries = [rng.randrange(256) for _ in range(rng.choice([6, 12, 24, 48, 96]))]
            if len(entries) <= 26:
                r.device_step(entries)
            else:
                r.host_step(sorted(set(entries)))
            self.assertEqual(sorted(r.expert_slot.values()), list(range(26)))
            self.assertEqual({r.slot_expert[s]: s for s in range(26)}, r.expert_slot)


@unittest.skipUnless(DATASET.exists(), "sample100 dataset not downloaded")
class EndToEnd(unittest.TestCase):
    def test_ecb_accounting_matches_independent_replay(self):
        """ECB's transfer accounting equals a replay of the same schedule outside ECB."""
        from expertcache.data import Dataset
        from expertcache.runner import Benchmark
        from expertcache.scheduler import DecodeScheduler, select_requests

        # K=12, batch 4 then 2: the 4-request steps (24 entries) take the host path with
        # several waves, the 2-request steps (12 entries) the device path.
        k = 12
        config = paged_config(str(DATASET), k, batch_size=4, max_requests=6, max_tokens=32, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            Benchmark(config).run(Path(tmp) / "run")
            summary = json.loads((Path(tmp) / "run/summary.json").read_text())
            manifest = json.loads((Path(tmp) / "run/manifest.json").read_text())
            final = json.loads((Path(tmp) / "run/final_state.json").read_text())

        dataset = Dataset(config.dataset)
        requests = select_requests(dataset, config.scheduler)
        layers = {l: LayerResidency(256, k) for l in dataset.spec.valid_layers}
        loads = multi = device = 0
        for scheduled in DecodeScheduler().steps(requests, config.scheduler):
            for l in dataset.spec.valid_layers:
                entries = [int(e) for row in scheduled.step.rows
                           for e in dataset.routes(row.request_id, row.token_index, l)]
                if len(entries) <= k:
                    n, swaps = layers[l].device_step(entries)
                    device += 1
                else:
                    n, swaps = layers[l].host_step(sorted(set(entries)))
                loads += len(swaps)
                multi += n > 1

        meta = manifest["policy_metadata"]
        ev = summary["transfer"]["phases"]["evaluation"]
        self.assertEqual(ev["load_count"], loads)
        self.assertEqual(ev["demand_units"], loads)  # no bypass, no prefetch
        self.assertEqual(summary["transfer"]["phases"]["initialization"]["load_count"],
                         k * len(dataset.spec.valid_layers))
        self.assertEqual(meta["multi_wave_layer_steps"], multi)
        self.assertEqual(meta["device_layer_steps"], device)
        self.assertGreater(multi, 0)
        self.assertGreater(device, 0)
        resident = {tuple(x) for x in final["cache"]["resident"]}
        self.assertEqual(resident, {(l, e) for l, r in layers.items() for e in r.resident()})


if __name__ == "__main__":
    unittest.main()
