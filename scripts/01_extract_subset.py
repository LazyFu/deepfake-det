#!/usr/bin/env python3
"""从 FF++ C23 zip 中按类别抽取视频子集，抽完可删除 zip。

只依赖标准库，先在 --list-only 下确认结构，再正式抽。
"""
import argparse
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ALIASES = {
    "real": "Real",
    "original": "Real",
    "deepfakedetection": "DeepFakeDetection",
    "deepfakes": "Deepfakes",
    "faceshifter": "FaceShifter",
    "faceswap": "FaceSwap",
    "face2face": "Face2Face",
    "neuraltextures": "NeuralTextures",
}

DEFAULT_COUNTS = {
    "Real": 600,
    "DeepFakeDetection": 100,
    "Deepfakes": 100,
    "FaceShifter": 100,
    "FaceSwap": 100,
    "Face2Face": 100,
    "NeuralTextures": 100,
}

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def classify(name: str):
    """从 zip 内的路径里认出类别，返回 (类别, 相对路径)。"""
    parts = [p for p in name.split("/") if p]
    for i, part in enumerate(parts[:-1]):
        key = part.lower().replace("-", "").replace("_", "").replace(" ", "")
        if key in ALIASES:
            return ALIASES[key], "/".join(parts[i + 1:])
    return None, None


def parse_counts(text: str):
    counts = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition("=")
        counts[k.strip()] = int(v)
    return counts


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="data/raw/ffpp")
    ap.add_argument("--counts", default=",".join(f"{k}={v}" for k, v in DEFAULT_COUNTS.items()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--list-only", action="store_true", help="只打印 zip 内各类别数量")
    ap.add_argument("--delete-zip", action="store_true", help="抽取成功后删除 zip")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    if not zip_path.exists():
        sys.exit(f"找不到 zip: {zip_path}")

    counts = parse_counts(args.counts)

    with zipfile.ZipFile(zip_path) as zf:
        buckets = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            if not info.filename.lower().endswith(VIDEO_EXT):
                continue
            cls, rel = classify(info.filename)
            if cls is None:
                continue
            buckets.setdefault(cls, []).append((info, rel))

        if not buckets:
            sys.exit("zip 里没找到任何已知类别，先用 `unzip -l` 看一下目录结构。")

        print("zip 内视频数量：")
        for cls in sorted(buckets):
            print(f"  {cls:<20s} {len(buckets[cls]):>5d}")

        if args.list_only:
            return

        out_root = Path(args.out)
        out_root.mkdir(parents=True, exist_ok=True)
        total = 0
        for cls, n in counts.items():
            items = buckets.get(cls)
            if not items:
                print(f"[warn] 没有类别 {cls}，跳过", file=sys.stderr)
                continue
            random.Random(args.seed).shuffle(items)
            picked = items[:n]
            print(f"\n抽取 {cls}: {len(picked)} 条")
            for info, rel in picked:
                dest = out_root / cls / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    continue
                with zf.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                total += 1

    size = sum(p.stat().st_size for p in out_root.rglob("*") if p.is_file())
    print(f"\n完成：{total} 个文件，{human(size)}，输出目录 {out_root}")

    if args.delete_zip:
        zip_path.unlink()
        print(f"已删除 {zip_path}")


if __name__ == "__main__":
    main()
