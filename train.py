import argparse
import time

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

import config as C
from model import CookingMultiTaskNet
from data import SegDataset, DetDataset, ClsDataset, det_collate
from utils import SegMeter, detection_map, top1


def _loaders():
    mk = lambda ds, **kw: DataLoader(ds, batch_size=C.BATCH_SIZE,
                                     num_workers=4, **kw)
    cls_tr = ClsDataset(True)
    cls_sampler = WeightedRandomSampler(
        cls_tr.sample_weights(), num_samples=len(cls_tr), replacement=True)
    tr = {
        "seg": mk(SegDataset(True), shuffle=True, drop_last=True),
        "det": mk(DetDataset(True), shuffle=True, drop_last=True,
                  collate_fn=det_collate),

        "cls": mk(cls_tr, sampler=cls_sampler, drop_last=True),
    }
    va = {
        "seg": DataLoader(SegDataset(False), batch_size=C.BATCH_SIZE,
                          num_workers=4),
        "det": DataLoader(DetDataset(False), batch_size=C.BATCH_SIZE,
                          num_workers=4, collate_fn=det_collate),
        "cls": DataLoader(ClsDataset(False), batch_size=C.BATCH_SIZE,
                          num_workers=4),
    }
    return tr, va

def _cycle(loader):
    while True:
        for b in loader:
            yield b

@torch.no_grad()
def validate(model, va):
    model.eval()

    sm = SegMeter(C.SEG_NUM_CLASSES)
    for img, msk in va["seg"]:
        sm.update(model(img)["seg"].argmax(1), msk)
    miou, iou_pc = sm.miou()

    preds, gts = [], []
    for img, tg in va["det"]:
        out = model.predict(img, C.DET_SCORE_THRESH,
                            C.DET_NMS_THRESH, C.DET_MAX_DET)
        preds += out["det"]
        gts += tg
    mapv, ap_pc = detection_map(preds, gts, C.DET_NUM_CLASSES)

    correct = total = 0
    for img, lbl in va["cls"]:
        correct += int((model(img)["cls"].argmax(1) == lbl).sum())
        total += len(lbl)
    acc = correct / max(total, 1)
    return {"seg": miou, "det": mapv, "cls": acc,
            "iou_pc": iou_pc, "ap_pc": ap_pc}

def build_optimizer(model, finetune):
    bb, cls_h, rest = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("backbone.") and "fpn" not in n:
            bb.append(p)
        elif n.startswith("cls_head."):
            cls_h.append(p)
        else:
            rest.append(p)
    groups = [{"params": rest, "lr": C.LR_HEADS},
              {"params": cls_h, "lr": C.LR_CLS_HEAD}]
    if finetune and bb:
        groups.append({"params": bb, "lr": C.LR_BACKBONE})
    return torch.optim.AdamW(groups, weight_decay=C.WEIGHT_DECAY)

def run_phase(model, tr, va, epochs, finetune, best):
    opt = build_optimizer(model, finetune)
    n_steps = max(len(tr["seg"]), len(tr["det"]), len(tr["cls"]))

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * n_steps, eta_min=1e-5)
    iters = {k: _cycle(v) for k, v in tr.items()}

    for ep in range(epochs):
        model.train()
        t0 = time.time()
        running = {"seg": 0.0, "det": 0.0, "cls": 0.0}
        for _ in range(n_steps):
            si, sm = next(iters["seg"])
            di, dt = next(iters["det"])
            ci, cl = next(iters["cls"])
            losses = {
                "seg": model.seg_step(si, sm),
                "det": model.det_step(di, dt),
                "cls": model.cls_step(ci, cl, C.LABEL_SMOOTH),
            }
            total = model.weighter(losses)
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            for k in running:
                running[k] += float(losses[k])

        m = validate(model, va)
        w = model.weighter.weights()
        dt = time.time() - t0
        tag = "FT" if finetune else "FZ"
        print(f"[{tag} ep{ep+1}/{epochs} {dt:.0f}s] "
              f"loss seg={running['seg']/n_steps:.3f} "
              f"det={running['det']/n_steps:.3f} "
              f"cls={running['cls']/n_steps:.3f} | "
              f"VAL mIoU={m['seg']:.3f} mAP={m['det']:.3f} "
              f"top1={m['cls']:.3f} | w={ {k:round(v,2) for k,v in w.items()} }",
              flush=True)

        score = min(m["seg"], m["det"], m["cls"])
        if score > best["score"]:
            best.update(score=score, **{k: m[k] for k in ("seg", "det", "cls")})
            torch.save({"model": model.state_dict()}, C.CKPT)
            print(f"  saved checkpoint (min-task={score:.3f})", flush=True)
        if score >= C.TARGET:
            print(f"  EARLY STOP: all three tasks >= {C.TARGET}", flush=True)
            return best, True
    return best, False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="short run for a pipeline smoke test")
    args = ap.parse_args()

    torch.manual_seed(C.SEED)
    torch.set_num_threads(torch.get_num_threads())
    C.OUT_DIR.mkdir(exist_ok=True)

    model = CookingMultiTaskNet(
        C.SEG_NUM_CLASSES, C.DET_NUM_CLASSES, C.CLS_NUM_CLASSES,
        C.FPN_OUT_CHANNELS, pretrained=True,
    )
    tr, va = _loaders()
    print(f"train sizes: seg={len(tr['seg'].dataset)} "
          f"det={len(tr['det'].dataset)} cls={len(tr['cls'].dataset)} | "
          f"val: seg={len(va['seg'].dataset)} det={len(va['det'].dataset)} "
          f"cls={len(va['cls'].dataset)}", flush=True)

    best = {"score": -1, "seg": 0, "det": 0, "cls": 0}
    e_fz = 1 if args.quick else C.EPOCHS_FROZEN
    e_ft = 1 if args.quick else C.EPOCHS_FINETUNE

    model.backbone.freeze_backbone()
    best, stop = run_phase(model, tr, va, e_fz, finetune=False, best=best)

    if not stop:
        model.backbone.unfreeze_deep()
        best, stop = run_phase(model, tr, va, e_ft, finetune=True, best=best)

    print(f"\nBEST  mIoU={best['seg']:.3f}  mAP@0.5={best['det']:.3f}  "
          f"top1={best['cls']:.3f}  (min={best['score']:.3f})")
    print("All three >= 0.90 :",
          best["seg"] >= .9 and best["det"] >= .9 and best["cls"] >= .9)

if __name__ == "__main__":
    main()
