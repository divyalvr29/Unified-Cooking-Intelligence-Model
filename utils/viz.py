import cv2
import numpy as np

import config as C

_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])
_DET_COLORS = [(255, 80, 80), (80, 200, 80), (80, 140, 255)]


def denorm(tensor):
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * _STD + _MEAN) * 255
    return np.clip(img, 0, 255).astype(np.uint8)

def seg_overlay(img, mask, alpha=0.45):
    color = np.zeros_like(img)
    color[mask == 1] = (255, 60, 60)
    out = img.copy()
    m = mask == 1
    out[m] = (alpha * color[m] + (1 - alpha) * img[m]).astype(np.uint8)
    return out

def draw_boxes(img, det):
    out = img.copy()
    for b, s, l in zip(det["boxes"], det["scores"], det["labels"]):
        x1, y1, x2, y2 = [int(v) for v in b.tolist()]
        c = _DET_COLORS[int(l) % len(_DET_COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        txt = f"{C.DET_CLASSES[int(l)]} {float(s):.2f}"

        ty = y1 - 4 if y1 - 16 >= 0 else y1 + 14
        ry1, ry2 = (y1 - 16, y1) if y1 - 16 >= 0 else (y1, y1 + 18)
        cv2.rectangle(out, (x1, ry1), (x1 + 9 * len(txt), ry2), c, -1)
        cv2.putText(out, txt, (x1 + 2, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return out

def state_banner(img, probs):
    out = img.copy()
    k = int(np.argmax(probs))
    txt = f"state: {C.CLS_CLASSES[k]}  ({probs[k]:.2f})"
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(out, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    return out

def panel(img, mask, det, probs):
    a = seg_overlay(img, mask)
    b = draw_boxes(img, det)
    c = state_banner(img, probs)
    sep = np.full((img.shape[0], 4, 3), 255, np.uint8)
    grid = np.concatenate([a, sep, b, sep, c], axis=1)
    return cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
