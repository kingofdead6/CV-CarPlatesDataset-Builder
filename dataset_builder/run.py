"""CLI entry point.

    python -m dataset_builder.run "need 20k license plate images"
    python -m dataset_builder.run "500 plates" --out output --batch 200
    python -m dataset_builder.run "2000 images" --backgrounds ./my_car_photos

Parses the target count from free text ("20k", "20,000", "2 000", "500").
"""
from __future__ import annotations
import argparse, re, sys, json
from .config import Config
from .orchestrator import build_dataset

_NUM = re.compile(r"(\d[\d,\.\s]*)\s*([kK])?")


def parse_target(text: str, default: int = 1000) -> int:
    m = _NUM.search(text)
    if not m:
        return default
    raw = m.group(1).replace(",", "").replace(" ", "").rstrip(".")
    try:
        val = float(raw)
    except ValueError:
        return default
    if m.group(2):                      # trailing k/K -> thousands
        val *= 1000
    return max(1, int(round(val)))


def main(argv=None):
    p = argparse.ArgumentParser(description="Autonomous CV dataset builder")
    p.add_argument("request", help='e.g. "need 20k license plate images"')
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--source", default=None, choices=["synthetic", "roboflow", "scrape"])
    p.add_argument("--batch", type=int, default=None, help="base batch size")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--noise", type=float, default=None,
                   help="simulate detector noise on synthetic labels, 0..1 "
                        "(shows the validation/triage gate rejecting bad labels)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--backgrounds", default=None, help="folder of real background images")
    args = p.parse_args(argv)

    cfg = Config.load(args.config, out_dir=args.out, source=args.source,
                      batch_size=args.batch, seed=args.seed,
                      simulate_detector_noise=args.noise)
    target = parse_target(args.request)
    print(f"[agent] request: {args.request!r} -> target = {target} images "
          f"(source={cfg.source})\n")

    summary = build_dataset(target, cfg, background_dir=args.backgrounds)

    s = summary["stats"]
    print("\n" + "=" * 56)
    print(f"  dataset:        {summary['dataset_dir']}")
    print(f"  images:         {s['total_images']}  |  labels: {s['total_labels']}")
    print(f"  splits:         {s['splits']}")
    print(f"  statuses:       {s['statuses']}")
    print(f"  needs review:   {summary['needs_review']}  -> {summary['review_dir']}")
    print(f"  wilaya codes:   {len(s['wilaya_distribution'])}")
    print("=" * 56)
    print("artefacts: report.png, stats.json, data.yaml, annotations/, "
          "labels/, plates.jsonl, manifest.json")


if __name__ == "__main__":
    main()
