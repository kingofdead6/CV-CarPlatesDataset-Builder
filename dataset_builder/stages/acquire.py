"""Stage 1 - acquire images.

The synthetic backend is fully functional and returns pre-labelled samples.
The roboflow / scrape backends are optional real-source hooks; fill in your
keys and uncomment the deps in requirements-optional.txt to use them.
"""
from __future__ import annotations
import os, random, uuid
from ..config import Config
from ..schema import Sample, Label
from ..plates.synth import synth_sample


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def acquire_synthetic(n: int, raw_dir: str, cfg: Config, rng: random.Random,
                      background_dir: str | None = None) -> list[Sample]:
    os.makedirs(raw_dir, exist_ok=True)
    out: list[Sample] = []
    for _ in range(n):
        img, lab = synth_sample(rng, cfg.img_w, cfg.img_h, background_dir)
        sid = _new_id()
        path = os.path.join(raw_dir, f"{sid}.jpg")
        img.save(path, quality=92)
        label = Label(bbox=lab["bbox"], text=lab["text"],
                      confidence=1.0, source="synthetic")
        if cfg.simulate_detector_noise > 0:
            _inject_noise(label, cfg.simulate_detector_noise, rng)
        out.append(Sample(
            id=sid, path=path, width=img.width, height=img.height,
            labels=[label], provenance="synthetic", license="generated",
            scene_id=sid))
    return out


def _inject_noise(label: Label, p: float, rng: random.Random):
    """Corrupt a perfect label with probability p to mimic a real detector,
    so the validation stage produces genuine rejects / review cases."""
    if rng.random() >= p:
        label.confidence = rng.uniform(0.85, 0.99)   # normal high-conf detection
        return
    mode = rng.choice(["low_conf", "bad_geom", "bad_text"])
    if mode == "low_conf":
        label.confidence = rng.uniform(0.30, 0.79)
    elif mode == "bad_geom":
        x, y, w, h = label.bbox
        label.bbox = [x, y, w, h * rng.uniform(3, 6)]  # break aspect ratio
        label.confidence = rng.uniform(0.6, 0.9)
    else:  # bad_text: drop a separator so the format regex fails
        label.text = label.text.replace("-", "", 1)
        label.confidence = rng.uniform(0.6, 0.9)


# --- optional real-source backends -----------------------------------------

def acquire_roboflow(n, raw_dir, cfg, rng) -> list[Sample]:
    """Download an ALPR dataset version from Roboflow Universe.
    Requires: pip install roboflow ; export ROBOFLOW_API_KEY=...
    Images arrive UNLABELLED for our purposes -> they go through the
    foundation-model labeller in stage 3.
    """
    raise NotImplementedError(
        "Roboflow backend: install `roboflow`, set ROBOFLOW_API_KEY, then use\n"
        "    from roboflow import Roboflow\n"
        "    rf = Roboflow(api_key=os.environ['ROBOFLOW_API_KEY'])\n"
        "    ds = rf.workspace('ws').project('alpr').version(1).download('coco', location=raw_dir)\n"
        "and wrap each image as a Sample(provenance='roboflow:<id>', license=<license>)."
    )


def acquire_scrape(n, raw_dir, cfg, rng) -> list[Sample]:
    """Scrape via a search/scrape API (SerpAPI / Brave / Firecrawl) + icrawler.
    License-filter results and anonymise anything ambiguous (plates are PII).
    """
    raise NotImplementedError(
        "Scrape backend: use icrawler or a SERP API, then filter by license and\n"
        "blur faces/uncertain plates before adding samples."
    )


def acquire(n: int, raw_dir: str, cfg: Config, rng: random.Random) -> list[Sample]:
    backend = {
        "synthetic": acquire_synthetic,
        "roboflow": acquire_roboflow,
        "scrape": acquire_scrape,
    }[cfg.source]
    return backend(n, raw_dir, cfg, rng)
