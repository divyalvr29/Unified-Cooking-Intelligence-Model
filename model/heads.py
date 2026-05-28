import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn_relu(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )

class SegHead(nn.Module):

    def __init__(self, in_ch: int, num_classes: int, mid_ch: int = 128):
        super().__init__()
        self.levels = ["p2", "p3", "p4", "p5"]
        self.blocks = nn.ModuleDict(
            {lv: _conv_bn_relu(in_ch, mid_ch) for lv in self.levels}
        )
        self.classifier = nn.Conv2d(mid_ch, num_classes, 1)

    def forward(self, feats, out_size):
        ref = feats["p2"].shape[-2:]
        fused = None
        for lv in self.levels:
            y = self.blocks[lv](feats[lv])
            if y.shape[-2:] != ref:
                y = F.interpolate(y, size=ref, mode="bilinear", align_corners=False)
            fused = y if fused is None else fused + y
        logits = self.classifier(fused)
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)

class DetHead(nn.Module):

    LEVELS = ["p3", "p4", "p5"]

    def __init__(self, in_ch: int, num_classes: int, num_anchors: int):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        def subnet():
            return nn.Sequential(_conv_bn_relu(in_ch, in_ch),
                                 _conv_bn_relu(in_ch, in_ch))

        self.cls_subnet = subnet()
        self.box_subnet = subnet()
        self.cls_logits = nn.Conv2d(in_ch, num_anchors * num_classes, 3, padding=1)
        self.box_pred = nn.Conv2d(in_ch, num_anchors * 4, 3, padding=1)

        nn.init.constant_(self.cls_logits.bias, -4.6)

    def forward(self, feats):
        cls_out, box_out = [], []
        for lv in self.LEVELS:
            x = feats[lv]
            n = x.shape[0]
            c = self.cls_logits(self.cls_subnet(x))
            b = self.box_pred(self.box_subnet(x))

            c = c.permute(0, 2, 3, 1).reshape(n, -1, self.num_classes)
            b = b.permute(0, 2, 3, 1).reshape(n, -1, 4)
            cls_out.append(c)
            box_out.append(b)
        return torch.cat(cls_out, 1), torch.cat(box_out, 1)

class ClsHead(nn.Module):

    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(in_ch, num_classes),
        )

    def forward(self, feats):
        return self.net(feats["p5"])

class _Scale(nn.Module):

    def __init__(self, init=1.0):
        super().__init__()
        self.s = nn.Parameter(torch.tensor(float(init)))

    def forward(self, x):
        return x * self.s

class FCOSDetHead(nn.Module):

    LEVELS = [("p3", 8), ("p4", 16), ("p5", 32)]

    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

        def subnet():
            layers = []
            for _ in range(2):
                layers += [nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False),
                           nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True)]
            return nn.Sequential(*layers)

        self.cls_subnet = subnet()
        self.reg_subnet = subnet()
        self.cls_logits = nn.Conv2d(in_ch, num_classes, 3, padding=1)
        self.reg_pred = nn.Conv2d(in_ch, 4, 3, padding=1)
        self.ctr_pred = nn.Conv2d(in_ch, 1, 3, padding=1)
        self.scales = nn.ModuleList([_Scale() for _ in self.LEVELS])

        nn.init.constant_(self.cls_logits.bias, -4.6)

    def forward(self, feats):
        cls_all, reg_all, ctr_all, loc_all, str_all = [], [], [], [], []
        for (lv, stride), scale in zip(self.LEVELS, self.scales):
            x = feats[lv]
            n, _, h, w = x.shape
            cf = self.cls_subnet(x)
            rf = self.reg_subnet(x)
            c = self.cls_logits(cf).permute(0, 2, 3, 1).reshape(n, -1, self.num_classes)

            r = F.softplus(scale(self.reg_pred(rf))) * stride
            r = r.permute(0, 2, 3, 1).reshape(n, -1, 4)
            ct = self.ctr_pred(rf).permute(0, 2, 3, 1).reshape(n, -1, 1)

            ys, xs = torch.meshgrid(
                torch.arange(h, device=x.device),
                torch.arange(w, device=x.device), indexing="ij")
            loc = torch.stack([(xs + 0.5) * stride, (ys + 0.5) * stride], -1)
            loc = loc.reshape(-1, 2).float()
            strides = torch.full((h * w,), float(stride), device=x.device)

            cls_all.append(c)
            reg_all.append(r)
            ctr_all.append(ct)
            loc_all.append(loc)
            str_all.append(strides)
        return (torch.cat(cls_all, 1), torch.cat(reg_all, 1),
                torch.cat(ctr_all, 1), torch.cat(loc_all, 0),
                torch.cat(str_all, 0))
