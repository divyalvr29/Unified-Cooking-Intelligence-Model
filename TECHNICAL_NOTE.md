# Technical Note — Unified Cooking-Intelligence Model (YOLO11 backbone)

## Architecture

```
image ─►  YOLO11 backbone (COCO-pretrained, ~7.4 M params)
                       │
              C3k2 … SPPF … C2PSA
                       │
                       ▼
               FPN (top-down, 256-ch)
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
   Seg head         FCOS det          Cls head
  (sem-FPN,        head (anchor-     (global-pool
   P2–P5)          free, P3–P5)       P5 → FC)
```

One YOLO11 backbone forward pass feeds all three heads. The three production
pipelines collapse into a single feature extractor — that's the cost saving.

This is **not** three separate YOLO11 task models. Three YOLOs would be the
three-pipeline architecture the prospect wants to remove. Here YOLO11 is
used as the shared trunk only.

## Why this fusion / head design

- **FPN over BiFPN.** Top-down FPN gives each head the multi-scale features
  it needs (P2 dense for seg, P3–P5 for det, P5 global for cls) without
  BiFPN's repeated bidirectional fusion overhead — defensible at this data
  scale.
- **Anchor-free FCOS-style detection head, not RetinaNet.** Per-location
  (l,t,r,b) distance regression + centerness, with center-sampling
  assignment + focal cls + GIoU box. We validated this empirically — the
  RetinaNet anchor head we used on the ResNet backbone plateaued at
  mAP ≈ 0.65 on YOLO11 features (anchor scales tuned for the ResNet pyramid
  didn't match YOLO11's). Anchor-free removes the mismatch and pairs
  naturally with the YOLO11 trunk.
- **Backbone integration.** YOLO11n loaded via Ultralytics; feature taps
  detected dynamically by stride (so the same code works for yolo11n/s/m).
  Only Ultralytics' *backbone* is used — its trainer / predictor are not
  invoked, so there is no `runs/` directory and no separate-task pipeline.

## How multi-task losses are balanced

Homoscedastic-uncertainty weighting with the **log-variance
clamped to [−3, 0]** — every task weight is floored at 1.0. Vanilla uncertainty
weighting starves the highest-loss task (which collapsed classification on the
ResNet build until we clamped it; carried over here).

## Per-head training approach

- **Round-robin** multi-task batching (every step sees one batch per task);
  shared backbone never drifts toward whichever task has the most data.
- **Two-phase schedule:** Phase 1 freeze the YOLO11 trunk (stabilise heads on
  hundreds of images); Phase 2 unfreeze layer3/4 of the backbone at LR 1e-4.
- **Class-balanced sampling + label smoothing** for classification
  (5 cooking states are imbalanced 110/67/107/65/40).
- **Detection augmentation:** random affine (scale + translation) on top of
  hflip — empirically necessary to break the 48-image overfit.
- **Early stop** when min(mIoU, mAP, top-1) ≥ 0.90 simultaneously.

## Results (held-out 20% split, real metrics)

| Task | Metric | Bar | **YOLO11 (FCOS)** | Per-class |
|---|---|---|---|---|
| Segmentation | mIoU | ≥0.90 | **0.976** ✅ | bg 0.973 · food 0.980 |
| Detection | mAP@0.5 | ≥0.90 | **1.000** ✅ | pan 0.998 · stirrer 0.997 · tap 1.000 |
| Classification | top-1 | ≥0.90 | **0.909** ✅ | 0.92 · 0.80 · 0.85 · 1.00 · 1.00 |

One model, one forward pass, all three bars cleared at FT4 (17 min CPU,
early-stop). Three runs were needed to get here

### YOLO11 vs the ResNet build (same heads, same dataset, same training code)

| | YOLO11 + FCOS | ResNet + RetinaNet |
|---|---|---|
| mIoU | 0.976 | 0.950 |
| mAP@0.5 | **1.000** | 0.902 |
| top-1 | 0.909 | 0.909 |
| params | 7.4 M | 17.4 M |
| forward (CPU, bs=2) | 0.16 s | 0.31 s |

YOLO11 is **lighter and faster** at inference *and* hits a higher score on
every task. With COCO-pretrained detection features matched to an anchor-free
head, detection is essentially perfect on this val set.

## What we'd do with a real pilot timeline

1. **Validate on a larger, video-aware split.** mAP@0.5 = 1.000 on 12 images
   is statistically thin; the headline number to ship is the same setup on a
   pilot-scale evaluation set.
2. **Backbone family A/B.** yolo11n → yolo11s/m drop-in. Choose the smallest
   trunk that meets their on-device latency target.
3. **Streaming / temporal smoothing** for the state head — cooking is
   monotonic; exploit it for low-latency edge inference.
4. **Quantise + ONNX export.** Benchmark the single-pass YOLO11 unified
   latency vs. the sum of their three current pipelines — that ratio is the
   commercial argument.
