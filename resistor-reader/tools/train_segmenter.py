"""Treina o segmentador de faixas (UNet++ / EfficientNet) com protocolo ``std`` ou ``group``.

    python tools/train_segmenter.py --manifest work/data/seg/manifest.json --protocol group \
        --out work/runs/seg_group --epochs 80
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from resistor_reader.seg_data import NUM_CLASSES, SegDataset


def miou(conf: np.ndarray):
    inter = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - inter
    present = conf.sum(1) > 0
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    iou[~present] = np.nan
    return np.nanmean(iou[1:]), iou


def evaluate(model, loader, dev):
    model.eval()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    loss_sum, n = 0.0, 0
    ce = torch.nn.CrossEntropyLoss()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            lg = model(x)
            loss_sum += ce(lg.float(), y).item() * len(x)
            n += len(x)
            p = lg.argmax(1)
            idx = y.flatten() * NUM_CLASSES + p.flatten()
            conf += torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()
    m, iou = miou(conf)
    return loss_sum / max(n, 1), m, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--protocol", choices=["std", "group", "all"], default="std")
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="efficientnet-b2")
    ap.add_argument("--arch", default="UnetPlusPlus")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--init", default=None, help="state_dict inicial (ex.: pesos HiRes)")
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default=None, help="manifest extra (ex.: pseudo-rotulos de adaptacao de dominio)")
    ap.add_argument("--extra-repeat", type=int, default=4)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    man = json.load(open(a.manifest))["items"]
    key = {"std": "std_split", "group": "group_split", "all": "std_split"}[a.protocol]
    tr = [i for i in man if i[key] == "train"]
    va = [i for i in man if i[key] in ("val", "valid")]
    if a.protocol == "all":                                  # treino final: usa train+val (val so p/ monitorar)
        tr, va = tr + va, va
    if a.extra:
        ex = json.load(open(a.extra))["items"]
        tr = tr + ex * a.extra_repeat
    print(f"protocol={a.protocol} train={len(tr)} val={len(va)}", flush=True)

    dtr = SegDataset(tr, a.size, train=True)
    dva = SegDataset(va, a.size, train=False)
    w = dtr.sample_weights()
    sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
    ltr = DataLoader(dtr, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                     drop_last=True, pin_memory=True, persistent_workers=a.workers > 0)
    lva = DataLoader(dva, batch_size=a.batch, shuffle=False, num_workers=2)

    Arch = getattr(smp, a.arch)
    model = Arch(encoder_name=a.encoder, encoder_weights=None if a.init else "imagenet",
                 in_channels=3, classes=NUM_CLASSES).to(dev)
    if a.init:
        print("init:", model.load_state_dict(torch.load(a.init, map_location="cpu"), strict=False))
    dice = smp.losses.DiceLoss("multiclass", from_logits=True)
    ce = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.3] + [1.0] * 12, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(ltr), pct_start=0.1)

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "w")
    best, bad = -1.0, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tl = time.time(), 0.0
        for x, y in ltr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)
            loss = ce(lg.float(), y) + 0.5 * dice(lg.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tl += loss.item()
        vl, vm, iou = evaluate(model, lva, dev)
        rec = dict(epoch=ep, train_loss=tl / len(ltr), val_loss=vl, val_miou=float(vm),
                   iou=[None if np.isnan(v) else round(float(v), 4) for v in iou], sec=round(time.time() - t0, 1))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"ep{ep:03d} loss={rec['train_loss']:.4f} val_loss={vl:.4f} mIoU={vm:.4f} ({rec['sec']}s)", flush=True)
        if vm > best:
            best, bad = vm, 0
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop")
                break
    torch.save(model.state_dict(), os.path.join(a.out, "last.pt"))
    json.dump(dict(args=vars(a), best_val_miou=best), open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
