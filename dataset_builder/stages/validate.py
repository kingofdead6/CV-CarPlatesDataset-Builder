"""Stage 4 - validate labels and triage.

Each label is checked against three independent signals:
  * format    -> OCR text matches the Algerian plate grammar
  * geometry  -> bbox area & aspect ratio are plausible for a plate
  * confidence-> detector score

A sample is rejected on any hard failure, queued for human review when the
confidence is borderline, and auto-accepted otherwise. This triage is the
core "agentic" quality gate -- humans only ever see the uncertain cases.
"""
from __future__ import annotations
from collections import Counter
from ..config import Config
from ..schema import Sample
from ..plates.algeria import is_valid_format


def _geometry_ok(bbox, cfg: Config) -> bool:
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return False
    if w * h < cfg.min_plate_area:
        return False
    aspect = w / h
    return cfg.aspect_min <= aspect <= cfg.aspect_max


def validate(samples: list[Sample], cfg: Config):
    """Sets sample.status in place. Returns a stats dict."""
    reasons = Counter()
    for s in samples:
        if not s.labels:
            s.status = "rejected"; reasons["no_labels"] += 1; continue

        worst = "auto_accepted"
        for lab in s.labels:
            fmt = is_valid_format(lab.text)
            geo = _geometry_ok(lab.bbox, cfg)
            conf = lab.confidence
            if not fmt or not geo or conf < cfg.min_confidence:
                worst = "rejected"
                if not fmt: reasons["bad_format"] += 1
                if not geo: reasons["bad_geometry"] += 1
                if conf < cfg.min_confidence: reasons["low_confidence"] += 1
                break
            if conf < cfg.review_confidence and worst != "rejected":
                worst = "needs_review"
        s.status = worst

    counts = Counter(s.status for s in samples)
    return {"status_counts": dict(counts), "reject_reasons": dict(reasons)}


def accepted(samples: list[Sample], cfg: Config) -> list[Sample]:
    ok = {"auto_accepted"}
    if cfg.accept_needs_review:
        ok.add("needs_review")
    return [s for s in samples if s.status in ok]


# --- optional: catch label errors statistically -----------------------------
#   import cleanlab  # confident learning over predicted vs given labels
#   to surface mislabels the rule-based checks above can't see.
