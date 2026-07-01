"""Data model + dataset exporters (COCO JSON, YOLO txt)."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import json, os, shutil


@dataclass
class Label:
    bbox: list          # [x, y, w, h] absolute pixels (COCO convention)
    text: str           # OCR ground-truth (plate string)
    confidence: float
    source: str         # "synthetic" | "grounding_dino" | "human"


@dataclass
class Sample:
    id: str
    path: str           # absolute path on disk
    width: int
    height: int
    labels: list        # list[Label]
    provenance: str     # dataset name / url / "synthetic"
    license: str
    scene_id: str       # images sharing a scene must not span splits (leakage guard)
    phash: Optional[str] = None
    split: Optional[str] = None      # "train" | "val" | "test"
    status: str = "pending"          # auto_accepted | needs_review | rejected

    def primary_wilaya(self) -> str:
        """Coarse stratification key: wilaya code of the first label (or 'NA')."""
        if self.labels and "-" in self.labels[0].text:
            return self.labels[0].text.split("-")[-1]
        return "NA"


CATEGORY = {"id": 1, "name": "license_plate", "supercategory": "vehicle"}


def export_coco(samples: list[Sample], img_dir: str, out_json: str):
    """Write a COCO detection file. Plate text is stored per-annotation as `text`."""
    images, annotations = [], []
    ann_id = 1
    for i, s in enumerate(samples, start=1):
        images.append({
            "id": i, "file_name": os.path.basename(s.path),
            "width": s.width, "height": s.height,
            "provenance": s.provenance, "license": s.license,
        })
        for lab in s.labels:
            x, y, w, h = lab.bbox
            annotations.append({
                "id": ann_id, "image_id": i, "category_id": 1,
                "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                "area": round(w * h, 1), "iscrowd": 0,
                "text": lab.text, "confidence": round(lab.confidence, 3),
                "label_source": lab.source,
            })
            ann_id += 1
    coco = {"images": images, "annotations": annotations, "categories": [CATEGORY]}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(coco, f, indent=2)


def export_yolo(sample: Sample, label_path: str):
    """One YOLO txt per image: `class cx cy w h` (normalized). Single class -> 0."""
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    lines = []
    for lab in sample.labels:
        x, y, w, h = lab.bbox
        cx, cy = (x + w / 2) / sample.width, (y + h / 2) / sample.height
        nw, nh = w / sample.width, h / sample.height
        lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    with open(label_path, "w") as f:
        f.write("\n".join(lines))


def write_data_yaml(root: str):
    with open(os.path.join(root, "data.yaml"), "w") as f:
        f.write(
            "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "nc: 1\nnames: [license_plate]\n"
        )


def write_manifest(samples: list[Sample], path: str):
    rows = [{
        "id": s.id, "file_name": os.path.basename(s.path), "split": s.split,
        "status": s.status, "provenance": s.provenance, "license": s.license,
        "phash": s.phash, "labels": [asdict(l) for l in s.labels],
    } for s in samples]
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)


def write_plates_jsonl(samples: list[Sample], path: str):
    """id -> plate text(s): the OCR ground-truth sidecar."""
    with open(path, "w") as f:
        for s in samples:
            f.write(json.dumps({
                "id": s.id, "file_name": os.path.basename(s.path),
                "plates": [l.text for l in s.labels], "split": s.split,
            }) + "\n")
