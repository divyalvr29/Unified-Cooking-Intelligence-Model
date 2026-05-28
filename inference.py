import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import config as C
from model import CookingMultiTaskNet
from data.datasets import _norm
from utils import denorm, panel


def topk_per_class(det, k=1, min_score=0.3):
    boxes, scores, labels = det["boxes"], det["scores"], det["labels"]
    keep = []
    for c in labels.unique():
        idx = (labels == c).nonzero(as_tuple=True)[0]
        idx = idx[scores[idx] >= min_score]
        if idx.numel():
            order = scores[idx].argsort(descending=True)[:k]
            keep.append(idx[order])
    if not keep:
        return {"boxes": boxes[:0], "scores": scores[:0], "labels": labels[:0]}
    keep = torch.cat(keep)
    return {"boxes": boxes[keep], "scores": scores[keep],
            "labels": labels[keep]}

def load_model():
    model = CookingMultiTaskNet(
        C.SEG_NUM_CLASSES, C.DET_NUM_CLASSES, C.CLS_NUM_CLASSES,
        C.FPN_OUT_CHANNELS, pretrained=False,
    )
    ckpt = torch.load(C.CKPT, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model

def _read(path):
    img = Image.open(path).convert("RGB").resize(
        (C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
    arr = np.array(img)
    return _norm(arr).unsqueeze(0)

def _sample_frames(n=5):
    frames = []
    seg = sorted((C.SEG_DIR / "images").glob("*.jpg"))[::40][:2]
    det = sorted((C.DET_DIR / "images").glob("*.jpg"))[::15][:2]
    cls = []
    for name in C.CLS_CLASSES[:1]:
        cls += sorted((C.CLS_DIR / "images" / name).glob("*"))[:1]
    return (seg + det + cls)[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=None)
    ap.add_argument("--out", default=str(C.OUT_DIR / "samples"))
    ap.add_argument("--per-class", type=int, default=1,
                    help="max boxes per class to draw (display only)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model()
    paths = [Path(p) for p in args.images] if args.images else _sample_frames()

    for i, p in enumerate(paths):
        x = _read(p)
        with torch.no_grad():

            pred = model.predict(x, 0.05, C.DET_NMS_THRESH, C.DET_MAX_DET)
        img = denorm(x[0])
        mask = pred["seg"][0].cpu().numpy()
        det = {k: v.cpu() for k, v in pred["det"][0].items()}

        det = topk_per_class(det, k=args.per_class, min_score=0.05)
        probs = pred["cls"][0].cpu().numpy()
        grid = panel(img, mask, det, probs)
        dst = out_dir / f"sample_{i:02d}_{p.stem[:24]}.jpg"
        cv2.imwrite(str(dst), grid)
        k = int(np.argmax(probs))
        print(f"{dst.name}: {len(det['boxes'])} boxes, "
              f"state={C.CLS_CLASSES[k]} ({probs[k]:.2f})", flush=True)

    print(f"\nSaved {len(paths)} panels to {out_dir}")

if __name__ == "__main__":
    main()
