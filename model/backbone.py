import torch
import torch.nn as nn
from torchvision.ops import FeaturePyramidNetwork
from ultralytics import YOLO


class YOLO11BackboneFPN(nn.Module):
    STRIDES = {"p2": 4, "p3": 8, "p4": 16, "p5": 32}
    _BACKBONE_END = {"SPPF", "C2PSA"}

    def __init__(self, out_channels: int = 256, pretrained: bool = True,
                 variant: str = "yolo11n.pt"):
        super().__init__()
        yolo = YOLO(variant if pretrained
                    else variant.replace(".pt", ".yaml"))
        seq = yolo.model.model

        end = max(i for i, m in enumerate(seq)
                  if type(m).__name__ in self._BACKBONE_END)
        self.backbone = nn.Sequential(*[seq[i] for i in range(end + 1)])

        taps, chans = self._detect_taps()
        self.tap_idx = taps
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[chans[s] for s in (4, 8, 16, 32)],
            out_channels=out_channels,
        )
        self.out_channels = out_channels

    @torch.no_grad()
    def _detect_taps(self):
        x = torch.zeros(1, 3, 256, 256)
        taps, chans = {}, {}
        h = x
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            stride = 256 // h.shape[-1]
            if stride in (4, 8, 16, 32):
                taps[stride] = i
                chans[stride] = h.shape[1]
        return taps, chans

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def unfreeze_deep(self):
        start = self.tap_idx[16]
        for i, layer in enumerate(self.backbone):
            if i >= start:
                for p in layer.parameters():
                    p.requires_grad_(True)

    def forward(self, x):
        feats = {}
        want = {v: k for k, v in self.tap_idx.items()}
        name = {4: "p2", 8: "p3", 16: "p4", 32: "p5"}
        h = x
        for i, layer in enumerate(self.backbone):
            h = layer(h)
            if i in want:
                feats[name[want[i]]] = h
        return self.fpn({k: feats[k] for k in ("p2", "p3", "p4", "p5")})

BackboneFPN = YOLO11BackboneFPN
