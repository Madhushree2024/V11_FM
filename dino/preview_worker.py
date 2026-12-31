"""Persistent offline DINOv2 process. Stdout carries one JSON reply per job."""
import base64
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel
from review_rims import MODEL, extract, load_scan, scores

torch.set_num_threads(1)
cv2.setNumThreads(1)
labels = json.loads(Path(__file__).with_name("labels.json").read_text(encoding="utf-8-sig"))
processor = AutoImageProcessor.from_pretrained(MODEL, local_files_only=True)
model = AutoModel.from_pretrained(MODEL, local_files_only=True, use_safetensors=True).eval()
reference, truth, owners = [], [], []
for job, lines in labels.items():
    crops = load_scan(Path(sys.argv[1]) / job)
    reference.extend(crops[int(line)-1] for line in lines)
    truth.extend(lines.values())
    owners.extend([job] * len(lines))
reference = extract(reference, processor, model, "cpu")
for message in sys.stdin:
    try:
        jpeg, items, exclude = json.loads(message)
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg), dtype=np.uint8), cv2.IMREAD_COLOR)
        patches = []
        for _, path in items:
            points = np.asarray(path)
            xs = np.linspace(points[:,0].min(), points[:,0].max(), 256)
            ys = np.interp(xs, points[:,0], points[:,1])
            x = np.broadcast_to(xs, (80,256)).astype(np.float32)
            y = (ys + np.arange(-40,40)[:,None]).astype(np.float32)
            crop = cv2.remap(frame,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            patches.append(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)))
        keep = np.array([owner != exclude for owner in owners])
        values = scores(reference[keep], np.array(truth)[keep],
                        extract(patches, processor, model, "cpu"))
        print(json.dumps(values.tolist()), flush=True)
    except Exception:
        print("null", flush=True)
