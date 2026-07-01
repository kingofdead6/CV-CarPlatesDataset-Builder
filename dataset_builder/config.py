"""Central configuration. Override any field via config.yaml or CLI flags."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import yaml, os


@dataclass
class Config:
    out_dir: str = "output"

    # image / synthetic generation
    img_w: int = 640
    img_h: int = 480

    # acquisition backend: "synthetic" | "roboflow" | "scrape"
    source: str = "synthetic"

    # simulate an imperfect detector on synthetic data (0 = perfect labels).
    # injects low confidence / broken geometry / bad text so the validation
    # stage has something real to catch -- useful for demoing the triage gate.
    simulate_detector_noise: float = 0.0

    # agent loop
    batch_size: int = 200
    max_iterations: int = 25
    seed: int = 42

    # dedupe (perceptual hash)
    phash_threshold: int = 4          # max Hamming distance counted as a duplicate

    # validation + triage
    min_confidence: float = 0.55      # below this -> rejected
    review_confidence: float = 0.80   # in [min, review) -> needs_review
    min_plate_area: int = 300         # px^2
    aspect_min: float = 1.6           # bbox w/h plausible range for a plate
    aspect_max: float = 8.0
    accept_needs_review: bool = True  # count needs_review toward the target (spot-check later)

    # split (leakage-safe, stratified by wilaya)
    val_frac: float = 0.15
    test_frac: float = 0.15

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "Config":
        data = {}
        if path and os.path.exists(path):
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self):
        return asdict(self)
