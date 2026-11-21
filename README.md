# 深度伪造检测课程设计

基于空域特征的深度伪造图像检测 + 可解释分析系统。
主模型是 ResNet18（ImageNet 预训练）的 RGB 基线，训练身份 580 个（`runs/rgb_700`）；
频域双流与质量门控作为完整消融与负结果记录。

主结果（同一测试集，3,600 帧 / 180 条视频）：

| 指标 | 数值 |
|---|---|
| 帧级 AUC | 0.9328 |
| 帧级 TPR@FPR=1% | 0.596 |
| 视频级 AUC | 0.9499 |
| 视频级 TPR@FPR=1% | 0.700 |
| 跨库 Celeb-DF AUC | 0.7163 |
| 未见方法 FaceShifter AUC | 见实验日志 E6/E10 |

## 目录

```
data/
  raw/ffpp/          FF++ C23 子集：400 身份 × 3 视频 = 1,200 条
  raw/celebdf/       Celeb-DF Test 图片 10,103 张（跨库评测）
  frames/            裁好的人脸帧（约 2.4 万张，256×256）
  manifest.csv       帧清单
  splits/            train / val / test（按身份划分）
  celebdf_test_2k.csv  跨库平衡采样（1,000 真 + 1,000 假）
configs/base.yaml
scripts/
  00_download.py/.sh     下载 FF++（hf-mirror，多线程断点续传）
  01_extract_subset.py   按身份抽视频子集
  02_extract_faces.py    抽帧 + YuNet 裁脸
  03_make_splits.py      按身份划分（支持留出一种伪造方法）
  04_make_celeb_manifest.py  Celeb-DF 清单（标签翻转）
  05_collect_results.py  汇总 runs/ 下的评测 json → reports/results.md
  06_robustness_matrix.py  8 种退化一次性评测
  07_batch_detect.py     批量目录检测
  08_faithfulness.py     Grad-CAM 的 deletion/insertion 验证
src/
  dataset.py  degradations.py  model.py  metrics.py  engine.py  train.py  eval.py
app/
  detector.py  main.py  report.py  audit.py  templates/  static/
reports/
  experiment_log.md   实验日志（动机→改动→结果→分析）
  results.md          自动汇总表
  robustness_*.md     鲁棒性矩阵
  figs/               频谱、热图等图
runs/                 训练输出（权重、history.csv、评测 json）
```

## 环境

Python 3.14 + PyTorch 2.15（cu134），见 `.venv`。

```bash
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 训练与评测

```bash
# 主模型：RGB 基线（580 训练身份）
python -m src.train --config configs/base.yaml --name rgb_700 --rgb-only --epochs 15 \
    --train-csv data/splits/train_700.csv --val-csv data/splits/val_700.csv

# 双流 / 无门控消融
python -m src.train --config configs/base.yaml --name dualstream --epochs 15
python -m src.train --config configs/base.yaml --name dualstream_nogate --no-gate --epochs 15

# 同库评测
python -m src.eval --ckpt runs/rgb_700/best.pt \
    --manifest data/splits/test.csv --by-method
# 视频级聚合
python -m src.eval --ckpt runs/rgb_700/best.pt \
    --manifest data/splits/test.csv --video-level
# 跨库
python -m src.eval --ckpt runs/rgb_700/best.pt \
    --manifest data/celebdf_test_2k.csv
# 鲁棒性
python scripts/06_robustness_matrix.py --ckpt runs/rgb_700/best.pt
# 汇总
python scripts/05_collect_results.py
```

**口径约定**：阈值只在验证集上选、在测试集冻结。
每个结果同时报“部署口径”（冻结阈值下的 F1/召回/FPR）与“排序口径”（TPR@FPR=1%）。

## 演示系统

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000 ，拖入图片
```

- `POST /v1/detect/image`：分数、判定、热图、频谱、审计哈希
- `GET /v1/report/{id}.pdf`：单页 PDF 报告
- `GET /v1/audit/verify`：审计日志哈希链校验
- `GET /healthz`

批量检测：

```bash
python scripts/07_batch_detect.py --input data/frames/Real --limit 50
```

## 结果与日志

- 实验过程、分析、负结果：[reports/experiment_log.md](reports/experiment_log.md)
- 自动汇总表：`python scripts/05_collect_results.py` → [reports/results.md](reports/results.md)

## 备注

- FF++ 为第三方镜像，仅学术使用，不再分发。
- `DeepFakeDetection` 的视频 id 与真人视频对不上，未纳入子集，因此是 5 种伪造方法。
- 跨库阈值不重调；跨库 F1 低主要来自分数分布偏移，报告里单独分析。
