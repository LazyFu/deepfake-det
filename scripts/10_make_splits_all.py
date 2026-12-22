#!/usr/bin/env python3
"""把全方法 manifest 按已有身份划分写入 train/val/test。"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path('data/splits')
manifest = Path('data/manifest_all.csv')

split_of = {}
for name in ('train_1000', 'val_1000', 'test_1000'):
    for row in csv.DictReader(open(BASE / f'{name}.csv')):
        split_of[Path(row['video']).stem.split('_')[0]] = name.split('_')[0]

rows = list(csv.DictReader(open(manifest)))
out = defaultdict(list)
for row in rows:
    vid = Path(row['video']).stem.split('_')[0]
    split = split_of.get(vid)
    if split is None:
        raise SystemExit(f'找不到身份划分: {vid}')
    out[split].append(row)

for split in ('train', 'val', 'test'):
    path = BASE / f'{split}_all.csv'
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(out[split])
    ids = {Path(r['video']).stem.split('_')[0] for r in out[split]}
    methods = Counter(r['method'] for r in out[split])
    labels = Counter(r['label'] for r in out[split])
    print(f'{path.name}: {len(out[split])} 帧, {len(ids)} 身份, 方法={dict(methods)}, 标签={dict(labels)}')

tr = {Path(r['video']).stem.split('_')[0] for r in out['train']}
te = {Path(r['video']).stem.split('_')[0] for r in out['test']}
print('train/test 身份重叠:', len(tr & te))
