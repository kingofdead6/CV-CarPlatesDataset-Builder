"""Stage 3 - ensure every sample has labels.

Synthetic samples already carry exact labels (free, by construction), so they
pass straight through. Real downloaded images have no labels -> they are sent
to the foundation-model backend (Grounding DINO for the box + OCR for text).
"""
from __future__ import annotations
from ..config import Config
from ..schema import Sample, Label


def ensure_labels(samples: list[Sample], cfg: Config) -> list[Sample]:
    need = [s for s in samples if not s.labels]
    if need:
        if cfg.source == "synthetic":
            raise RuntimeError("Synthetic samples should already be labelled.")
        _label_with_foundation_models(need, cfg)
    return samples


def _label_with_foundation_models(samples: list[Sample], cfg: Config):
    """OPTIONAL. Requires a GPU + requirements-optional.txt (autodistill,
    autodistill-grounding-dino, easyocr/paddleocr).

        from autodistill_grounding_dino import GroundingDINO
        from autodistill.detection import CaptionOntology
        import easyocr

        det = GroundingDINO(CaptionOntology({"license plate": "license_plate"}))
        ocr = easyocr.Reader(['en'])
        for s in samples:
            result = det.predict(s.path)            # boxes + confidences
            for box, conf in zip(result.xyxy, result.confidence):
                x1, y1, x2, y2 = box
                crop = Image.open(s.path).crop((x1, y1, x2, y2))
                text = "".join(ocr.readtext(np.array(crop), detail=0)) or ""
                s.labels.append(Label(
                    bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    text=text, confidence=float(conf), source="grounding_dino"))
    """
    raise NotImplementedError(
        "Foundation-model labelling needs a GPU. Install requirements-optional.txt "
        "and implement _label_with_foundation_models (template is in the docstring)."
    )
