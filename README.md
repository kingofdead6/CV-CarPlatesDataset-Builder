# Autonomous CV Dataset Builder

An agent that turns a natural-language request — *"need 20k license plate images"* —
into a clean, labelled, split, and documented object-detection dataset.

```
acquire  →  dedupe  →  auto-label  →  validate/triage  →  split  →  stats
                                          │
                                   human review (low-confidence only)
```

The agent loops `acquire → dedupe → label → validate`, accumulating accepted
samples and **adapting each batch size from the observed yield**, until the
target count is met. It exports COCO + YOLO, writes a provenance manifest, and
renders a statistics report.

> **Honest framing (this is the point):** labelling is *auto-label + machine-validate
> + human spot-check*, not magic. The agent auto-accepts high-confidence labels
> and routes only the uncertain ones to a review queue. The triage gate, the
> leakage-safe split, and the data-provenance tracking are the parts that read as
> real ML engineering.

## Why the synthetic path needs no GPU

For license plates you can **generate** data instead of scraping it. The
generator composites a rendered Algerian-format plate onto a scene and records
the exact box + text — so synthetic samples are **pre-labelled for free**. That
lets the entire pipeline run end-to-end on CPU with no API keys and no scraping
(plates are PII — see *Real sources* below). For real downloaded images, plug in
the foundation-model labeller (Grounding DINO + OCR).

## Quickstart

```bash
pip install -r requirements.txt

# build 500 synthetic plates (a couple of minutes on CPU)
python -m dataset_builder.run "need 500 license plate images" --out output

# show the validation/triage gate working: simulate a 20%-noisy detector
python -m dataset_builder.run "500 plates" --noise 0.2

# eyeball the labels
python -m tools.preview output/dataset --n 12 --out preview.jpg
```

Docker:

```bash
docker build -t cv-dataset-builder .
docker run --rm -v "$PWD/output:/app/output" cv-dataset-builder "need 1000 plates"
```

## Output

```
output/
├── dataset/
│   ├── images/{train,val,test}/*.jpg
│   ├── labels/{train,val,test}/*.txt        # YOLO  (class cx cy w h, normalized)
│   ├── annotations/instances_{split}.json   # COCO  (bbox + plate text + confidence)
│   ├── data.yaml                            # YOLO training config
│   ├── plates.jsonl                         # OCR ground-truth sidecar
│   ├── manifest.json                        # provenance + license + status per image
│   ├── stats.json
│   └── report.png                           # split / status / wilaya / size / brightness
├── review_queue/                            # needs_review images for a human pass
└── raw/                                     # everything fetched, pre-curation
```

## How it works (stages)

| Stage | File | What it does |
|---|---|---|
| Acquire | `stages/acquire.py` | Synthetic generator (real) + roboflow/scrape hooks |
| Dedupe | `stages/dedupe.py` | pHash + Hamming distance (CLIP+FAISS for scale) |
| Label | `stages/label.py` | Synthetic = pre-labelled; else Grounding DINO + OCR |
| Validate | `stages/validate.py` | Format regex + geometry + confidence → accept/review/reject |
| Split | `stages/split.py` | Stratified by wilaya, **leakage-safe** by scene |
| Stats | `stages/stats.py` | `stats.json` + `report.png` |

The orchestrator (`orchestrator.py`) runs the loop; `run.py` is the CLI.

## Extending it

- **Real foundation-model labelling** — uncomment the GPU deps in
  `requirements-optional.txt` and implement `_label_with_foundation_models` in
  `stages/label.py` (Autodistill + Grounding DINO for boxes, EasyOCR/PaddleOCR
  for text). A full template is in the docstring.
- **Real sources** — fill in `acquire_roboflow` / `acquire_scrape`. Start from
  research datasets (CCPD, UFPR-ALPR, OpenALPR, Roboflow Universe). If scraping,
  filter by license and anonymise faces/uncertain plates — **plates are personal
  data** under GDPR and Algeria's Law 18-07.
- **Let Claude drive the loop** — `dataset_builder/llm_agent.py` shows the LLM
  planner that decides batch size / when to stop. `pip install anthropic`,
  set `ANTHROPIC_API_KEY`, call `plan_next_action(state)` in the loop.
- **Dashboard** — `pip install fastapi uvicorn && uvicorn api.server:app --reload`.
- **Scale dedupe** — swap pHash for CLIP embeddings + FAISS (note in `dedupe.py`).
- **Statistical label QA** — add `cleanlab` over predicted-vs-given labels, and
  use FiftyOne to explore the dataset and the review queue.

## Notes

- The Algerian plate format here (`SSSSS-CYY-WW`) is a simplified model for
  generation, not an authoritative spec.
- Tune thresholds in `config.yaml`. CLI flags override the file.
- Pass `--backgrounds ./car_photos` to composite plates onto real images.
