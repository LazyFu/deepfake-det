import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import DeepfakeDataset
from src.engine import evaluate
from src.metrics import compute_metrics
from src.model import DualStream


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="data/splits/test.csv")
    ap.add_argument("--degrade", default="none", help="jpeg:30 / noise:5 / blur:5 / downscale:0.5 / crop:0.1")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--by-method", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]

    model = DualStream(
        pretrained=False,
        use_freq=cfg["model"]["use_freq"],
        use_gate=cfg["model"]["use_gate"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model"])

    ds = DeepfakeDataset(
        args.manifest, size=cfg["data"]["image_size"], train=False, degrade=args.degrade
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    labels, probs = evaluate(model, loader, device)
    thr = args.threshold if args.threshold is not None else float(ckpt.get("threshold", 0.5))
    result = compute_metrics(labels, probs, thr)
    result["degrade"] = args.degrade
    result["manifest"] = args.manifest
    result["ckpt"] = str(args.ckpt)

    print(json.dumps(result, indent=2))

    if args.by_method:
        rows = read_rows(args.manifest)
        buckets = defaultdict(lambda: ([], []))
        for row, y, p in zip(rows, labels, probs):
            lbl, prb = buckets[row["method"]]
            lbl.append(int(y))
            prb.append(float(p))
        result["by_method"] = {}
        print("\n按方法：")
        for method, (ys, ps) in sorted(buckets.items()):
            mm = compute_metrics(ys, ps, thr)
            result["by_method"][method] = mm
            print(
                f"  {method:<20s} n={mm['n']:>5d} f1={mm['f1']:.4f} "
                f"acc={mm['acc']:.4f} auc={mm.get('auc', 0):.4f} fpr={mm['fpr']:.4f}"
            )

    tag = args.degrade.replace(":", "_") if args.degrade != "none" else "clean"
    out = args.out or str(Path(args.ckpt).parent / f"eval_{tag}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n保存: {out}")


if __name__ == "__main__":
    main()
