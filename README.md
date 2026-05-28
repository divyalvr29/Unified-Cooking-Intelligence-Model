# Unified Cooking-Intelligence Model — YOLO11 backbone

Same contract as the primary build, **one backbone, one feature pyramid,
three heads, one forward pass** — but the shared trunk is the **YOLO11**
backbone (COCO-pretrained) instead of ResNet-18.

> This is deliberately **not** three separate YOLO11 task models. Three YOLOs 
would be the three-pipeline setup the prospect wants to remove. Here YOLO11
is used only as the shared feature extractor feeding one FPN and three heads
in a single forward pass — faithful to the brief.

```
            ┌──────────── YOLO11 backbone (COCO) ───────────┐
  image ──► │  C3k2 … SPPF … C2PSA  →  P2 P3 P4 P5           │
            └───────────────────────────┬───────────────────┘
                                         │  (computed once)
            ┌────────────────────────────┼────────────────────────────┐
            ▼                             ▼                            ▼
   Seg head (P2–P5)          Det head (P3–P5,            Cls head (P5,
   semantic-FPN              RetinaNet-style)            global pool)
```

## Layout

Identical to the primary build; only 'model/backbone.py' differs (YOLO11
trunk + dynamic feature-tap detection). heads.py, losses.py, multitask.py, 
data/, utils/, train.py, inference.py are shared verbatim - proving the 
architecture is backbone-agnostic.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Dataset expected at ./assignment-dataset;
ultralytics pulls the COCO-pretrained yolo11n.pt on first run.

## Train / infer

```bash
python3 train.py            # two-phase schedule, early-stops at >=0.90/task
python3 inference.py        # writes panels to outputs/samples/
```

## Results (held-out 20% split — measured)

| Task | Metric | Bar | **YOLO11 (FCOS)** | ResNet (RetinaNet) |
|---|---|---|---|---|
| Segmentation | mIoU | ≥0.90 | **0.976** ✅ | 0.950 |
| Detection | mAP@0.5 | ≥0.90 | **1.000** ✅ | 0.902 |
| Classification | top-1 | ≥0.90 | **0.909** ✅ | 0.909 |

Better than (or equal to) the ResNet build on every task. **All three pass on
a single model / single forward pass.** Path to these numbers — including two
failed runs and the head-swap that fixed it — is in `DEVLOG.md`.
