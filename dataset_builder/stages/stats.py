"""Stage 6 - dataset statistics + a visual report (report.png, stats.json)."""
from __future__ import annotations
import os, json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from ..schema import Sample


def compute_stats(samples: list[Sample]) -> dict:
    splits = Counter(s.split for s in samples)
    wilayas = Counter(l.text.split("-")[-1] for s in samples for l in s.labels)
    sources = Counter(l.source for s in samples for l in s.labels)
    statuses = Counter(s.status for s in samples)
    areas, aspects, brights, per_img = [], [], [], []
    for s in samples:
        per_img.append(len(s.labels))
        for l in s.labels:
            x, y, w, h = l.bbox
            areas.append(w * h); aspects.append(w / h if h else 0)
        try:
            with Image.open(s.path) as im:
                brights.append(float(np.asarray(im.convert("L")).mean()))
        except Exception:
            pass
    return {
        "total_images": len(samples),
        "total_labels": sum(per_img),
        "splits": dict(splits),
        "label_sources": dict(sources),
        "statuses": dict(statuses),
        "wilaya_distribution": dict(sorted(wilayas.items())),
        "bbox_area": _summ(areas),
        "bbox_aspect": _summ(aspects),
        "brightness": _summ(brights),
        "labels_per_image": _summ(per_img),
    }


def _summ(xs):
    if not xs:
        return {}
    a = np.asarray(xs, dtype=float)
    return {"min": float(a.min()), "max": float(a.max()),
            "mean": float(a.mean()), "std": float(a.std())}


def render_report(samples: list[Sample], stats: dict, out_png: str):
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("License-plate dataset report", fontsize=15, weight="bold")

    sp = stats["splits"]
    ax[0, 0].bar(sp.keys(), sp.values(), color="#1D9E75")
    ax[0, 0].set_title("Images per split")

    st = stats["statuses"]
    ax[0, 1].bar(st.keys(), st.values(), color="#BA7517")
    ax[0, 1].set_title("Validation status"); ax[0, 1].tick_params(axis="x", rotation=20)

    wd = stats["wilaya_distribution"]
    ax[0, 2].bar(range(len(wd)), list(wd.values()), color="#534AB7")
    ax[0, 2].set_title(f"Wilaya distribution ({len(wd)} codes)")
    ax[0, 2].set_xlabel("wilaya")

    areas = [l.bbox[2] * l.bbox[3] for s in samples for l in s.labels]
    ax[1, 0].hist(areas, bins=25, color="#D85A30"); ax[1, 0].set_title("Plate bbox area (px²)")

    aspects = [l.bbox[2] / l.bbox[3] for s in samples for l in s.labels if l.bbox[3]]
    ax[1, 1].hist(aspects, bins=25, color="#378ADD"); ax[1, 1].set_title("Plate aspect ratio (w/h)")

    brights = []
    for s in samples[: min(len(samples), 400)]:
        try:
            with Image.open(s.path) as im:
                brights.append(float(np.asarray(im.convert("L")).mean()))
        except Exception:
            pass
    ax[1, 2].hist(brights, bins=25, color="#5F5E5A"); ax[1, 2].set_title("Image brightness")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=110); plt.close(fig)


def write_stats(stats: dict, path: str):
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
