import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import config as C


def _affine_jitter(img, boxes, scale=(0.75, 1.25), trans=0.12):
    h, w = img.shape[:2]
    s = random.uniform(*scale)
    tx = random.uniform(-trans, trans) * w
    ty = random.uniform(-trans, trans) * h
    cx, cy = w / 2, h / 2
    M = np.array([[s, 0, cx - s * cx + tx],
                  [0, s, cy - s * cy + ty]], dtype=np.float32)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    b = boxes.copy()
    b[:, [0, 2]] = b[:, [0, 2]] * s + M[0, 2]
    b[:, [1, 3]] = b[:, [1, 3]] * s + M[1, 2]
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    keep = (b[:, 2] - b[:, 0] > 4) & (b[:, 3] - b[:, 1] > 4)
    return img, b, keep

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def _norm(img_np):
    t = torch.from_numpy(img_np).float().div(255).permute(2, 0, 1)
    for c in range(3):
        t[c] = (t[c] - _MEAN[c]) / _STD[c]
    return t

def _split(items, seed=C.SEED, val_frac=C.VAL_FRACTION):
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    n_val = max(1, int(len(idx) * val_frac))
    val = {idx[i] for i in range(n_val)}
    train = [items[i] for i in idx if i not in val]
    valid = [items[i] for i in idx if i in val]
    return train, valid

class SegDataset(Dataset):
    def __init__(self, train: bool):
        imgs = sorted((C.SEG_DIR / "images").glob("*.jpg"))
        pairs = [(p, C.SEG_DIR / "masks" / f"{p.stem}.png")
                 for p in imgs if (C.SEG_DIR / "masks" / f"{p.stem}.png").exists()]
        tr, va = _split(pairs)
        self.items = tr if train else va
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        img = Image.open(ip).convert("RGB").resize(
            (C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
        msk = Image.open(mp).resize(
            (C.IMG_SIZE, C.IMG_SIZE), Image.NEAREST)
        img = np.array(img)
        msk = (np.array(msk) > 127).astype(np.int64)
        if self.train and random.random() < 0.5:
            img = img[:, ::-1].copy()
            msk = msk[:, ::-1].copy()
        return _norm(img), torch.from_numpy(msk)

class DetDataset(Dataset):
    def __init__(self, train: bool):
        coco = json.load(open(C.DET_DIR / "_annotations.coco.json"))
        by_img = {im["id"]: {"file": im["file_name"],
                             "w": im["width"], "h": im["height"],
                             "boxes": [], "labels": []}
                  for im in coco["images"]}
        for a in coco["annotations"]:
            if a["category_id"] not in C.DET_CATID_TO_IDX:
                continue
            x, y, w, h = a["bbox"]
            by_img[a["image_id"]]["boxes"].append([x, y, x + w, y + h])
            by_img[a["image_id"]]["labels"].append(
                C.DET_CATID_TO_IDX[a["category_id"]])
        items = [v for v in by_img.values() if v["boxes"]]
        tr, va = _split(items)
        self.items = tr if train else va
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = Image.open(C.DET_DIR / "images" / r["file"]).convert("RGB")
        sx, sy = C.IMG_SIZE / r["w"], C.IMG_SIZE / r["h"]
        img = img.resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
        img = np.array(img)
        boxes = np.array(r["boxes"], dtype=np.float32)
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy
        labels = np.array(r["labels"], dtype=np.int64)
        if self.train and random.random() < 0.5:
            img = img[:, ::-1].copy()
            x1 = boxes[:, 0].copy()
            boxes[:, 0] = C.IMG_SIZE - boxes[:, 2]
            boxes[:, 2] = C.IMG_SIZE - x1
        if self.train and random.random() < 0.8:
            img2, b2, keep = _affine_jitter(img, boxes)
            if keep.any():
                img, boxes, labels = img2, b2[keep], labels[keep]
        return _norm(img), {"boxes": torch.from_numpy(boxes),
                            "labels": torch.from_numpy(labels)}

def det_collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return imgs, targets

class ClsDataset(Dataset):
    def __init__(self, train: bool):
        items = []
        for name in C.CLS_CLASSES:
            for p in sorted((C.CLS_DIR / "images" / name).glob("*")):
                items.append((p, C.CLS_CLASSES.index(name)))
        tr, va = _split(items)
        self.items = tr if train else va
        self.train = train

    def sample_weights(self):
        counts = {}
        for _, lab in self.items:
            counts[lab] = counts.get(lab, 0) + 1
        return [1.0 / counts[lab] for _, lab in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, label = self.items[i]
        img = Image.open(p).convert("RGB").resize(
            (C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
        img = np.array(img)
        if self.train and random.random() < 0.5:
            img = img[:, ::-1].copy()
        return _norm(img), torch.tensor(label, dtype=torch.long)
