"""Build ExpertCacheBenchmark run configs for Paged Experts replays."""

import json
from pathlib import Path

from expertcache.contracts import RunConfig


def paged_config(
    dataset: str,
    num_slots: int,
    *,
    batch_size: int,
    max_requests: int | None = None,
    max_tokens: int | None = None,
    order: str = "shuffled",
    seed: int = 0,
    policy: str = "eab.policies:PagedLRU",
    visibility: str = "causal",
) -> RunConfig:
    """K slots per valid layer, fixed per-layer quotas, PagedLRU policy."""
    dataset = str(Path(dataset).resolve())
    valid_layers = json.loads(Path(dataset).read_text())["valid_layers"]
    return RunConfig.model_validate(
        {
            "dataset": dataset,
            "cache": {
                "capacity_units": num_slots * len(valid_layers),
                "workspace_units": 1,
                "allocation": "fixed_per_layer",
                "layer_capacity_units": {l: num_slots for l in valid_layers},
            },
            "policy": {"name": policy, "params": {"num_slots": num_slots}},
            "visibility": visibility,
            "scheduler": {
                "batch_size": batch_size,
                "order": order,
                "seed": seed,
                "max_requests": max_requests,
                "max_tokens": max_tokens,
            },
        }
    )
