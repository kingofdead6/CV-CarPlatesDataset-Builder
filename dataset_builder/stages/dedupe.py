"""Stage 2 - remove near-duplicate images.

Default: perceptual hash (pHash) + Hamming distance. O(n^2) is fine up to a
few thousand images; for 100k+ switch to CLIP embeddings + FAISS (see note).
"""
from __future__ import annotations
from PIL import Image
import imagehash
from ..config import Config
from ..schema import Sample


def _phash(path: str) -> imagehash.ImageHash:
    with Image.open(path) as im:
        return imagehash.phash(im)


def dedupe(samples: list[Sample], cfg: Config,
           existing_hashes: list[imagehash.ImageHash] | None = None):
    """Return (kept_samples, n_removed). Sets sample.phash on survivors.
    existing_hashes lets the agent dedupe new batches against the running set.
    """
    kept: list[Sample] = []
    seen = list(existing_hashes or [])
    removed = 0
    for s in samples:
        h = _phash(s.path)
        if any((h - prev) <= cfg.phash_threshold for prev in seen):
            removed += 1
            continue
        s.phash = str(h)
        seen.append(h)
        kept.append(s)
    return kept, removed

