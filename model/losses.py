import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss, box_iou
from torchvision.models.detection._utils import BoxCoder, Matcher
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList


def seg_loss(logits, target):
    ce = F.cross_entropy(logits, target)
    probs = logits.softmax(1)
    oh = F.one_hot(target, probs.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * oh).sum(dims)
    union = probs.sum(dims) + oh.sum(dims)
    dice = 1 - ((2 * inter + 1) / (union + 1)).mean()
    return ce + dice

class DetCriterion(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

        sizes = ((32, 64), (96, 160), (224, 320))
        ratios = ((0.5, 1.0, 2.0),) * 3
        self.anchor_gen = AnchorGenerator(sizes, ratios)
        self.box_coder = BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))
        self.matcher = Matcher(0.5, 0.4, allow_low_quality_matches=True)

    def anchors_for(self, feats, img_size):
        fmaps = [feats[l] for l in ("p3", "p4", "p5")]
        n = fmaps[0].shape[0]
        dev = fmaps[0].device
        images = ImageList(
            torch.zeros(n, 3, img_size, img_size, device=dev),
            [(img_size, img_size)] * n,
        )
        return self.anchor_gen(images, fmaps)

    def forward(self, cls_logits, box_reg, feats, targets, img_size):
        anchors = self.anchors_for(feats, img_size)
        cls_losses, box_losses = [], []
        for i, (anc, tgt) in enumerate(zip(anchors, targets)):
            gt_boxes = tgt["boxes"].to(anc.device)
            gt_labels = tgt["labels"].to(anc.device)

            cls_t = torch.zeros(
                (anc.shape[0], self.num_classes), device=anc.device
            )
            if gt_boxes.numel() == 0:
                cls_losses.append(
                    sigmoid_focal_loss(cls_logits[i], cls_t, reduction="sum")
                )
                continue

            qual = box_iou(gt_boxes, anc)
            matched = self.matcher(qual)
            fg = matched >= 0
            valid = matched != Matcher.BETWEEN_THRESHOLDS
            n_fg = max(int(fg.sum()), 1)

            gi = matched[fg].clamp(min=0)
            cls_t[fg, gt_labels[gi]] = 1.0
            cls_losses.append(
                sigmoid_focal_loss(
                    cls_logits[i][valid], cls_t[valid], reduction="sum"
                ) / n_fg
            )

            reg_t = self.box_coder.encode_single(gt_boxes[gi], anc[fg])
            box_losses.append(
                F.smooth_l1_loss(box_reg[i][fg], reg_t, beta=1 / 9,
                                 reduction="sum") / n_fg
            )

        cls_l = torch.stack(cls_losses).mean()
        box_l = (torch.stack(box_losses).mean()
                 if box_losses else cls_l.new_zeros(()))
        return cls_l + box_l

    @torch.no_grad()
    def decode(self, cls_logits, box_reg, feats, img_size,
               score_thresh, nms_thresh, max_det):
        from torchvision.ops import batched_nms, clip_boxes_to_image
        anchors = self.anchors_for(feats, img_size)
        outs = []
        for i, anc in enumerate(anchors):
            scores = cls_logits[i].sigmoid()
            boxes = self.box_coder.decode_single(box_reg[i], anc)
            boxes = clip_boxes_to_image(boxes, (img_size, img_size))
            s, lbl = scores.max(1)
            keep = s >= score_thresh
            b, s, lbl = boxes[keep], s[keep], lbl[keep]
            if b.numel():
                k = batched_nms(b, s, lbl, nms_thresh)[:max_det]
                b, s, lbl = b[k], s[k], lbl[k]
            outs.append({"boxes": b, "scores": s, "labels": lbl})
        return outs

class UncertaintyWeighter(nn.Module):

    LV_MIN, LV_MAX = -3.0, 0.0

    def __init__(self, tasks=("seg", "det", "cls")):
        super().__init__()
        self.tasks = tasks
        self.log_var = nn.Parameter(torch.zeros(len(tasks)))

    def _clamped(self):
        return self.log_var.clamp(self.LV_MIN, self.LV_MAX)

    def forward(self, losses: dict):
        total = 0.0
        for k, lv in zip(self.tasks, self._clamped()):
            total = total + torch.exp(-lv) * losses[k] + 0.5 * lv
        return total

    def weights(self):
        return {k: float(torch.exp(-lv))
                for k, lv in zip(self.tasks, self._clamped())}

from torchvision.ops import generalized_box_iou_loss, batched_nms, clip_boxes_to_image


class FCOSCriterion(nn.Module):

    def __init__(self, num_classes: int, center_radius: float = 1.5):
        super().__init__()
        self.num_classes = num_classes
        self.center_radius = center_radius

    @staticmethod
    def _decode(locations, ltrb):
        x1 = locations[..., 0] - ltrb[..., 0]
        y1 = locations[..., 1] - ltrb[..., 1]
        x2 = locations[..., 0] + ltrb[..., 2]
        y2 = locations[..., 1] + ltrb[..., 3]
        return torch.stack([x1, y1, x2, y2], dim=-1)

    def _assign(self, locations, gt_boxes, gt_labels, strides_per_loc):
        N = locations.shape[0]
        if gt_boxes.numel() == 0:
            return (torch.full((N,), -1, dtype=torch.long, device=locations.device),
                    torch.zeros((N, 4), device=locations.device))

        lx = locations[:, None, 0] - gt_boxes[None, :, 0]
        ty = locations[:, None, 1] - gt_boxes[None, :, 1]
        rx = gt_boxes[None, :, 2] - locations[:, None, 0]
        by = gt_boxes[None, :, 3] - locations[:, None, 1]
        inside_box = (torch.stack([lx, ty, rx, by], -1).min(-1).values > 0)

        cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
        cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2
        r = self.center_radius * strides_per_loc[:, None]
        inside_ctr = ((locations[:, None, 0] - cx[None]).abs() < r) & \
                     ((locations[:, None, 1] - cy[None]).abs() < r)
        valid = inside_box & inside_ctr
        areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        score = torch.where(valid, -areas[None].expand_as(valid),
                            torch.full_like(valid, -1, dtype=areas.dtype) * 1e9 - 1)
        best_score, best_gt = score.max(dim=1)
        matched = torch.where(best_score > -1e8, best_gt,
                              torch.full_like(best_gt, -1))

        reg_t = torch.zeros((N, 4), device=locations.device)
        pos = matched >= 0
        if pos.any():
            mg = matched[pos]
            reg_t[pos, 0] = locations[pos, 0] - gt_boxes[mg, 0]
            reg_t[pos, 1] = locations[pos, 1] - gt_boxes[mg, 1]
            reg_t[pos, 2] = gt_boxes[mg, 2] - locations[pos, 0]
            reg_t[pos, 3] = gt_boxes[mg, 3] - locations[pos, 1]
        return matched, reg_t

    @staticmethod
    def _centerness_target(ltrb):
        lr_min = ltrb[..., [0, 2]].min(-1).values
        lr_max = ltrb[..., [0, 2]].max(-1).values
        tb_min = ltrb[..., [1, 3]].min(-1).values
        tb_max = ltrb[..., [1, 3]].max(-1).values
        return torch.sqrt((lr_min / lr_max.clamp(min=1e-6)) *
                          (tb_min / tb_max.clamp(min=1e-6)))

    def forward(self, head_out, targets, img_size):
        cls, reg_px, ctr, locations, strides_per_loc = head_out
        B, N, C = cls.shape
        total_cls, total_reg, total_ctr, total_pos = 0.0, 0.0, 0.0, 0
        for i, tg in enumerate(targets):
            gtb = tg["boxes"].to(cls.device)
            gtl = tg["labels"].to(cls.device)
            matched, reg_t = self._assign(locations, gtb, gtl, strides_per_loc)
            pos = matched >= 0
            n_pos = max(int(pos.sum()), 1)
            total_pos += n_pos

            cls_t = torch.zeros_like(cls[i])
            if pos.any():
                cls_t[pos, gtl[matched[pos]]] = 1.0
            total_cls = total_cls + sigmoid_focal_loss(
                cls[i], cls_t, reduction="sum") / n_pos

            if pos.any():
                pred_box = self._decode(locations[pos], reg_px[i][pos])
                gt_box = self._decode(locations[pos], reg_t[pos])
                total_reg = total_reg + generalized_box_iou_loss(
                    pred_box, gt_box, reduction="sum") / n_pos
                ctr_t = self._centerness_target(reg_t[pos]).clamp(0, 1)
                total_ctr = total_ctr + F.binary_cross_entropy_with_logits(
                    ctr[i][pos, 0], ctr_t, reduction="sum") / n_pos
        return (total_cls + total_reg + total_ctr) / max(B, 1)

    @torch.no_grad()
    def decode(self, head_out, img_size, score_thresh, nms_thresh, max_det):
        cls, reg_px, ctr, locations, _strides = head_out
        outs = []
        for i in range(cls.shape[0]):
            scores = (cls[i].sigmoid() * ctr[i].sigmoid().sqrt())
            boxes = self._decode(locations, reg_px[i])
            boxes = clip_boxes_to_image(boxes, (img_size, img_size))
            s, lbl = scores.max(1)
            keep = s >= score_thresh
            b, s, lbl = boxes[keep], s[keep], lbl[keep]
            if b.numel():
                k = batched_nms(b, s, lbl, nms_thresh)[:max_det]
                b, s, lbl = b[k], s[k], lbl[k]
            outs.append({"boxes": b, "scores": s, "labels": lbl})
        return outs
