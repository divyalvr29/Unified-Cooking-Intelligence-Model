import torch
import torch.nn as nn

from .backbone import BackboneFPN
from .heads import SegHead, FCOSDetHead, ClsHead
from .losses import FCOSCriterion, seg_loss, UncertaintyWeighter


class CookingMultiTaskNet(nn.Module):
    def __init__(self, seg_classes, det_classes, cls_classes,
                 fpn_channels=256, pretrained=True):
        super().__init__()
        self.backbone = BackboneFPN(fpn_channels, pretrained)
        self.seg_head = SegHead(fpn_channels, seg_classes)

        self.det_head = FCOSDetHead(fpn_channels, det_classes)
        self.cls_head = ClsHead(fpn_channels, cls_classes)

        self.det_criterion = FCOSCriterion(det_classes)
        self.weighter = UncertaintyWeighter()

    def forward(self, x):
        feats = self.backbone(x)
        size = x.shape[-2:]
        seg = self.seg_head(feats, size)
        det = self.det_head(feats)
        cls = self.cls_head(feats)
        return {"feats": feats, "seg": seg, "det": det, "cls": cls}

    def seg_step(self, images, masks):
        out = self.forward(images)
        return seg_loss(out["seg"], masks)

    def det_step(self, images, targets):
        out = self.forward(images)
        return self.det_criterion(out["det"], targets, images.shape[-1])

    def cls_step(self, images, labels, label_smoothing=0.0):
        out = self.forward(images)
        return nn.functional.cross_entropy(
            out["cls"], labels, label_smoothing=label_smoothing)

    @torch.no_grad()
    def predict(self, x, score_thresh=0.3, nms_thresh=0.5, max_det=50):
        out = self.forward(x)
        seg = out["seg"].argmax(1)
        det = self.det_criterion.decode(
            out["det"], x.shape[-1], score_thresh, nms_thresh, max_det)
        cls = out["cls"].softmax(1)
        return {"seg": seg, "det": det, "cls": cls}
