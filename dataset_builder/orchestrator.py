"""The agent loop.

Given a target count, it repeatedly acquires -> dedupes -> labels -> validates,
accumulating accepted samples and adapting the next batch size from the observed
yield, until the target is met (or max_iterations). Then it splits, exports
(COCO + YOLO), writes a manifest, and renders the stats report.

The control decisions here (how many to fetch next, when to stop) are exactly
the points an LLM planner can take over -- see dataset_builder/llm_agent.py.
"""
from __future__ import annotations
import os, math, shutil, random, json, time
import imagehash
from .config import Config
from .schema import (Sample, export_coco, export_yolo, write_data_yaml,
                     write_manifest, write_plates_jsonl)
from .stages import acquire as acq
from .stages import dedupe as dd
from .stages import label as lbl
from .stages import validate as val
from .stages import split as spl
from .stages import stats as stt


def _log(msg): print(f"[agent] {msg}", flush=True)


def build_dataset(target: int, cfg: Config, background_dir: str | None = None) -> dict:
    rng = random.Random(cfg.seed)
    raw_dir = os.path.join(cfg.out_dir, "raw")
    os.makedirs(cfg.out_dir, exist_ok=True)

    accepted: list[Sample] = []
    running_hashes = []
    totals = {"acquired": 0, "deduped": 0, "rejected": 0}
    t0 = time.time()

    for it in range(1, cfg.max_iterations + 1):
        remaining = target - len(accepted)
        if remaining <= 0:
            break
        # adaptive batch size: divide remaining by the yield seen so far
        yield_rate = (len(accepted) / totals["acquired"]) if totals["acquired"] else 1.0
        yield_rate = max(yield_rate, 0.1)
        batch_n = min(int(math.ceil(remaining / yield_rate)), cfg.batch_size * 5)
        batch_n = max(batch_n, 1)

        if cfg.source == "synthetic":
            batch = acq.acquire_synthetic(batch_n, raw_dir, cfg, rng, background_dir)
        else:
            batch = acq.acquire(batch_n, raw_dir, cfg, rng)
        totals["acquired"] += len(batch)

        batch, removed = dd.dedupe(batch, cfg, running_hashes)
        running_hashes += [imagehash.hex_to_hash(s.phash) for s in batch]
        totals["deduped"] += removed

        lbl.ensure_labels(batch, cfg)
        vstats = val.validate(batch, cfg)
        ok = val.accepted(batch, cfg)
        totals["rejected"] += len(batch) - len(ok)
        accepted += ok

        _log(f"iter {it}: fetched {len(batch)+removed} | dup -{removed} | "
             f"rejected -{len(batch)-len(ok)} | accepted {len(accepted)}/{target} "
             f"| status {vstats['status_counts']}")

    accepted = accepted[:target]
    _log(f"collection done: {len(accepted)} samples in {time.time()-t0:.1f}s "
         f"(acquired {totals['acquired']}, dup {totals['deduped']}, rej {totals['rejected']})")

    split_counts = spl.split(accepted, cfg, rng)
    _log(f"split: {split_counts}")

    summary = _assemble(accepted, cfg)
    summary["totals"] = totals
    summary["split_counts"] = split_counts
    return summary


def _assemble(samples: list[Sample], cfg: Config) -> dict:
    """Lay out the final dataset directory and write all artefacts."""
    root = os.path.join(cfg.out_dir, "dataset")
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(root, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", sp), exist_ok=True)
    os.makedirs(os.path.join(root, "annotations"), exist_ok=True)
    review_dir = os.path.join(cfg.out_dir, "review_queue")
    os.makedirs(review_dir, exist_ok=True)

    by_split: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for s in samples:
        dst = os.path.join(root, "images", s.split, os.path.basename(s.path))
        shutil.copy(s.path, dst)
        s.path = dst
        export_yolo(s, os.path.join(root, "labels", s.split,
                                    os.path.splitext(os.path.basename(dst))[0] + ".txt"))
        by_split[s.split].append(s)
        if s.status == "needs_review":
            shutil.copy(dst, os.path.join(review_dir, os.path.basename(dst)))

    for sp, items in by_split.items():
        export_coco(items, os.path.join(root, "images", sp),
                    os.path.join(root, "annotations", f"instances_{sp}.json"))

    write_data_yaml(root)
    write_plates_jsonl(samples, os.path.join(root, "plates.jsonl"))
    write_manifest(samples, os.path.join(root, "manifest.json"))

    stats = stt.compute_stats(samples)
    stt.write_stats(stats, os.path.join(root, "stats.json"))
    stt.render_report(samples, stats, os.path.join(root, "report.png"))

    n_review = sum(s.status == "needs_review" for s in samples)
    return {"dataset_dir": root, "stats": stats, "needs_review": n_review,
            "review_dir": review_dir}
