"""Quick visual QA: draw boxes + plate text on N images from a built dataset.

    python -m tools.preview output/dataset --n 12 --out preview.jpg
"""
from __future__ import annotations
import argparse, os, glob, json, random
from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir", help="path to .../dataset")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--split", default="train")
    p.add_argument("--out", default="preview.jpg")
    a = p.parse_args()

    coco = json.load(open(os.path.join(a.dataset_dir, "annotations",
                                       f"instances_{a.split}.json")))
    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
    img_dir = os.path.join(a.dataset_dir, "images", a.split)

    sel = random.sample(coco["images"], min(a.n, len(coco["images"])))
    thumbs = []
    for im_info in sel:
        im = Image.open(os.path.join(img_dir, im_info["file_name"])).convert("RGB")
        d = ImageDraw.Draw(im)
        for ann in anns_by_img.get(im_info["id"], []):
            x, y, w, h = ann["bbox"]
            d.rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=3)
            d.text((x, max(0, y - 14)), ann["text"], fill=(255, 40, 40))
        thumbs.append(im.resize((320, 240)))

    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    grid = Image.new("RGB", (cols * 320, rows * 240), (20, 20, 20))
    for i, t in enumerate(thumbs):
        grid.paste(t, ((i % cols) * 320, (i // cols) * 240))
    grid.save(a.out)
    print(f"wrote {a.out} ({len(thumbs)} images from {a.split})")


if __name__ == "__main__":
    main()
