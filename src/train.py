import argparse
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import DeepfakeDataset
from src.engine import evaluate
from src.metrics import compute_metrics, threshold_at_fpr
from src.model import DualStream


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_loaders(cfg):
    size = cfg["data"]["image_size"]
    workers = cfg["data"]["num_workers"]
    bs = cfg["train"]["batch_size"]

    train_ds = DeepfakeDataset("data/splits/train.csv", size=size, train=True)
    val_ds = DeepfakeDataset("data/splits/val.csv", size=size, train=False)
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["eval"]["batch_size"], shuffle=False,
        num_workers=workers, pin_memory=True,
    )
    return train_loader, val_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--name", default="run")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--rgb-only", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--consistency", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.consistency is not None:
        cfg["train"]["consistency"] = args.consistency
    if args.rgb_only:
        cfg["model"]["use_freq"] = False
        cfg["model"]["use_gate"] = False
    if args.no_gate:
        cfg["model"]["use_gate"] = False

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    out_dir = Path(cfg["train"]["out_dir"]) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    train_loader, val_loader = build_loaders(cfg)
    print(f"train batches={len(train_loader)}  val batches={len(val_loader)}")

    model = DualStream(
        pretrained=cfg["model"]["pretrained"],
        use_freq=cfg["model"]["use_freq"],
        use_gate=cfg["model"]["use_gate"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])

    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    consistency = float(cfg["train"]["consistency"])
    patience = int(cfg["train"]["patience"])

    best_f1, best_epoch, bad = -1.0, -1, 0
    history = []

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        t0 = time.time()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            ctx = torch.autocast("cuda") if use_amp else nullcontext()
            with ctx:
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                if consistency > 0:
                    x2 = x + 0.05 * torch.randn_like(x)
                    logits2 = model(x2)
                    loss = loss + consistency * F.kl_div(
                        F.log_softmax(logits2, dim=1),
                        F.softmax(logits.detach(), dim=1),
                        reduction="batchmean",
                    )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            total += loss.item() * x.size(0)
            n += x.size(0)
            pbar.set_postfix(loss=f"{total / max(n, 1):.4f}")

        sched.step()

        labels, probs = evaluate(model, val_loader, device)
        thr = threshold_at_fpr(labels, probs, 0.01)
        m = compute_metrics(labels, probs, thr)
        m["epoch"] = epoch
        m["train_loss"] = total / max(n, 1)
        m["seconds"] = round(time.time() - t0, 1)
        history.append(m)

        print(
            f"[val] epoch {epoch} f1={m['f1']:.4f} acc={m['acc']:.4f} "
            f"auc={m.get('auc', 0):.4f} fpr={m['fpr']:.4f} thr={thr:.4f}"
        )

        if m["f1"] > best_f1:
            best_f1, best_epoch, bad = m["f1"], epoch, 0
            torch.save(
                {"model": model.state_dict(), "cfg": cfg, "epoch": epoch,
                 "val_f1": best_f1, "threshold": thr},
                out_dir / "best.pt",
            )
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop at epoch {epoch}")
                break

    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    labels, probs = evaluate(model, val_loader, device)
    thr = threshold_at_fpr(labels, probs, 0.01)
    ckpt["threshold"] = thr
    torch.save(ckpt, out_dir / "best.pt")

    result = compute_metrics(labels, probs, thr)
    result["best_epoch"] = best_epoch
    with open(out_dir / "val_metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"\n输出目录: {out_dir}")


if __name__ == "__main__":
    main()
