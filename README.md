# 深度伪造检测课程设计

空域-频域双流 + 质量感知门控 + 可解释分析系统。

数据：FF++ C23（HuggingFace 镜像 `bitmind/FaceForensicsC23`，17.9 GB）。
包含 1,000 Real + 6,000 Fake，6 种伪造方法：
DeepFakeDetection / Deepfakes / FaceShifter / FaceSwap / Face2Face / NeuralTextures。

## 目录

```
data/
  raw/ffpp/          原始视频（按方法分目录）
  frames/            裁好的人脸帧
  manifest.csv       全量帧清单
  splits/            train.csv / val.csv / test.csv
configs/base.yaml
scripts/
  00_download.sh         下载 zip
  01_extract_subset.py   从 zip 抽视频子集（可删 zip）
  02_extract_faces.py    抽帧 + YuNet 人脸裁剪
  03_make_splits.py      按身份划分 train/val/test
src/
  dataset.py  degradations.py  model.py  metrics.py  train.py  eval.py
runs/                训练输出（权重、日志）
```

## 0. 环境

当前系统 Python 是 3.14，PyTorch 轮子不一定齐，建议用 3.12：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
# 4060 laptop：cu124 轮子
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

如果 `torch.cuda.is_available()` 是 False，先修驱动，别急着训练。

## 1. 下载数据（17.9 GB，支持断点续传）

```bash
bash scripts/00_download.sh data/raw
```

## 2. 抽子集

默认抽 1,200 条视频：Real 600 + 6 种伪造各 100，真假基本平衡。
抽完直接删 zip（磁盘省 17.9 GB）。

```bash
python scripts/01_extract_subset.py \
  --zip data/raw/FaceForensics++_C23.zip \
  --out data/raw/ffpp \
  --delete-zip
```

只看 zip 里有什么、不落盘：

```bash
python scripts/01_extract_subset.py --zip data/raw/FaceForensics++_C23.zip --list-only
```

## 3. 抽帧 + 人脸裁剪

```bash
python scripts/02_extract_faces.py \
  --src data/raw/ffpp \
  --out data/frames \
  --manifest data/manifest.csv \
  --fps 1 --max-frames 20
```

产物：`data/frames/<方法>/<视频名>/00030.jpg`，256×256 人脸。

## 4. 划分

按源视频 id 分组，保证同一身份的真/假视频落在同一个 split（FF++ 标准做法）。

```bash
python scripts/03_make_splits.py --manifest data/manifest.csv
# 跨方法实验（留出一种伪造方法做 test）：
python scripts/03_make_splits.py --manifest data/manifest.csv \
  --leave-out-method FaceShifter --suffix _unseen_faceshifter
```

## 5. 训练

```bash
# RGB 基线
python -m src.train --config configs/base.yaml --name baseline_rgb --rgb-only --epochs 8

# 双流 + 门控（主模型）
python -m src.train --config configs/base.yaml --name dualstream --epochs 15

# 双流不加门控（消融）
python -m src.train --config configs/base.yaml --name dualstream_nogate --no-gate --epochs 15
```

4060 8G 建议 `batch_size=32`，OOM 就降到 16。

## 6. 评测

```bash
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv --degrade jpeg:30
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv --by-method
```

阈值在训练时按验证集 `FPR=1%` 选好并写进 checkpoint，跨库评测不要重调。

## 备注 / 坑

- 这个 HF 仓库是第三方镜像，不是官方分发；FF++ 原协议仅限学术使用，报告里引用原论文，别再分发数据。
- 镜像只有 C23，没有 raw/c40。压缩鲁棒性测试由我们自己重编码生成，反而更可控。
- 磁盘：17.9 GB zip + 子集约 3 GB + 帧约 1–2 GB。30 GB 空闲够用，但必须先删 zip。
