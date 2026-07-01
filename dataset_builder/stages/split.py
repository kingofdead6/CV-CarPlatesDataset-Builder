"""Stage 5 - train/val/test split.

Two properties that matter for a credible CV dataset:
  * leakage-safe : images sharing a scene_id never span two splits
  * stratified   : wilaya distribution is preserved across splits when possible
Falls back to a grouped random split when a stratum is too small to stratify.
"""
from __future__ import annotations
import random
from collections import defaultdict
from ..config import Config
from ..schema import Sample


def split(samples: list[Sample], cfg: Config, rng: random.Random):
    # group by scene so an entire scene lands in exactly one split
    scenes: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        scenes[s.scene_id].append(s)
    scene_ids = list(scenes.keys())

    # bucket scenes by the wilaya of their first sample (stratification key)
    by_strat: dict[str, list[str]] = defaultdict(list)
    for sid in scene_ids:
        by_strat[scenes[sid][0].primary_wilaya()].append(sid)

    train, val, test = [], [], []
    for _, sids in by_strat.items():
        rng.shuffle(sids)
        n = len(sids)
        n_test = max(1, round(n * cfg.test_frac)) if n >= 3 else 0
        n_val = max(1, round(n * cfg.val_frac)) if n >= 3 else 0
        n_val = min(n_val, n - n_test)
        test += sids[:n_test]
        val += sids[n_test:n_test + n_val]
        train += sids[n_test + n_val:]

    for split_name, sids in (("train", train), ("val", val), ("test", test)):
        for sid in sids:
            for s in scenes[sid]:
                s.split = split_name

    # safety: any unassigned (tiny strata edge cases) -> train
    for s in samples:
        if s.split is None:
            s.split = "train"

    return {k: sum(s.split == k for s in samples) for k in ("train", "val", "test")}
