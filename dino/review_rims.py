"""Read-only V11_FM candidate review using pretrained DINOv2 features."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel

MODEL = "facebook/dinov2-small"
ROOT = Path(__file__).resolve().parent


def load_scan(folder):
    report = json.loads((folder / "result.json").read_text(encoding="utf-8-sig"))
    frame = cv2.imread(str(folder / "panorama.jpg"))
    if frame is None or not report.get("rim_paths"):
        raise ValueError(f"{folder.name}: requires panorama.jpg and fitted rim paths")
    patches = []
    for path in report["rim_paths"]:
        points = np.asarray(path)
        xs = np.linspace(points[:, 0].min(), points[:, 0].max(), 256)
        ys = np.interp(xs, points[:, 0], points[:, 1])
        grid_x = np.broadcast_to(xs, (80, 256)).astype(np.float32)
        grid_y = (ys + np.arange(-40, 40)[:, None]).astype(np.float32)
        crop = cv2.remap(frame, grid_x, grid_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        patches.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    return patches


def extract(images, processor, model, device):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images), 8):
            batch = [im.resize((224, 224)) for im in images[start:start+8]]
            inputs = processor(images=batch, return_tensors="pt").to(device)
            features = model(**inputs).last_hidden_state[:, 0]
            outputs.append(torch.nn.functional.normalize(features).cpu().numpy())
    return np.concatenate(outputs)


def scores(reference, truth, candidates):
    genuine = reference[truth == "rim"]
    extra = reference[truth == "surface"]
    if not len(genuine) or not len(extra):
        raise ValueError("Reference data must include both genuine rims and surface lines")
    # Difference between the nearest labeled examples in each class.
    return (candidates @ extra.T).max(axis=1) - (candidates @ genuine.T).max(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", nargs="*", type=Path, help="V11_FM saved job folders")
    parser.add_argument("--data", type=Path, default=Path.home()/"V11_FM"/"data")
    parser.add_argument("--labels", type=Path, default=ROOT/"labels.json")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    if any(label not in {"rim", "surface"} for scan in labels.values() for label in scan.values()):
        parser.error("Labels must be rim or surface")
    queries = args.scan or [args.data / scan for scan in labels]
    folders = {p.name:p for p in [*(args.data / scan for scan in labels), *queries]}
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL, local_files_only=args.offline)
    model = AutoModel.from_pretrained(MODEL, local_files_only=args.offline,
                                      use_safetensors=True).to(device).eval()
    images = {key:load_scan(path) for key,path in folders.items()}
    features = {key:extract(crops, processor, model, device) for key,crops in images.items()}
    for query in queries:
        key = query.name
        references = [(features[scan][int(line)-1], label)
                      for scan, lines in labels.items() if scan != key
                      for line, label in lines.items()]
        if not references:
            raise ValueError("Label additional scans so the reviewed scan is held out")
        vector, truth = zip(*references)
        values = scores(np.stack(vector), np.array(truth), features[key])
        out = ROOT/"review"/key
        out.mkdir(parents=True, exist_ok=True)
        with (out/"rim_scores.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Line", "Surface similarity margin", "Review", "Reference label"])
            for i, (value, crop) in enumerate(zip(values, images[key]), 1):
                writer.writerow([i, round(float(value), 5),
                                 "Inspect surface" if value > 0 else "Rim candidate",
                                 labels.get(key, {}).get(str(i), "")])
                crop.save(out/f"line-{i:03}.jpg")
        print(f"{key}: {len(values)} candidates, {int((values>0).sum())} suggested for review. {out}")

if __name__ == "__main__":
    main()
