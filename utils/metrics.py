import numpy as np
import torch
from torchvision.ops import box_iou


class SegMeter:

    def __init__(self, n):
        self.n = n
        self.cm = np.zeros((n, n), dtype=np.int64)

    def update(self, pred, target):
        p = pred.flatten().cpu().numpy()
        t = target.flatten().cpu().numpy()
        k = (t >= 0) & (t < self.n)
        self.cm += np.bincount(
            self.n * t[k] + p[k], minlength=self.n ** 2
        ).reshape(self.n, self.n)

    def miou(self):
        inter = np.diag(self.cm)
        union = self.cm.sum(1) + self.cm.sum(0) - inter
        iou = inter / np.maximum(union, 1)
        return float(iou.mean()), iou.tolist()

def _voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

def detection_map(all_preds, all_gts, num_classes, iou_thr=0.5):
    aps = []
    for c in range(num_classes):
        scores, matches, n_gt = [], [], 0
        for preds, gts in zip(all_preds, all_gts):
            gb = gts["boxes"][gts["labels"] == c]
            n_gt += len(gb)
            pm = preds["labels"] == c
            pb, ps = preds["boxes"][pm], preds["scores"][pm]
            order = torch.argsort(ps, descending=True)
            used = torch.zeros(len(gb), dtype=torch.bool)
            for j in order:
                scores.append(float(ps[j]))
                if len(gb) == 0:
                    matches.append(0)
                    continue
                ious = box_iou(pb[j:j + 1], gb)[0]
                k = int(torch.argmax(ious))
                if ious[k] >= iou_thr and not used[k]:
                    used[k] = True
                    matches.append(1)
                else:
                    matches.append(0)
        if n_gt == 0:
            continue
        if not scores:
            aps.append(0.0)
            continue
        o = np.argsort(-np.array(scores))
        m = np.array(matches)[o]
        tp = np.cumsum(m == 1)
        fp = np.cumsum(m == 0)
        rec = tp / n_gt
        prec = tp / np.maximum(tp + fp, 1)
        aps.append(_voc_ap(rec, prec))
    return (float(np.mean(aps)) if aps else 0.0), aps

def top1(logits, labels):
    return float((logits.argmax(1) == labels).float().mean())
