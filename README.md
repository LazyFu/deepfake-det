# 深度伪造检测课程设计

基于空域-频域联合分析的深度伪造图像检测与可解释系统。
主模型为 EfficientNet-B0 空域-频域双流（FFT 幅度谱 + SRM），训练使用 FF++ 的 880 个底片身份（`runs/full_freq_grl_effb0`）；门控作为消融保留。

主结果（**帧级 AUC**；视频级不再作为主口径）：

| 目标 | 主模型（双流） | 最优/集成（零样本） |
|---|---|---|
| FF++ 同库（3,600 帧） | ACC 93.50% / F1 95.14% / **AUC 0.9772** | — |
| Celeb-DF 10,103 帧（本地帧级样本） | ACC 69.42% / **AUC 0.8052** | 0.8179（TTA + 集成） |
| UADFV（98 视频） | `rgb_700` **AUC 0.9360** | **0.9401**（主模型+`rgb_700` 集成） |
| DeepfakeTIMIT LQ | ACC 83.62% / **AUC 0.9766** | **0.9845**（+`rgb_700` 集成） |
| DeepfakeTIMIT 全部（LQ+HQ） | ACC 79.36% / **AUC 0.9025** | **0.9285**（门控开启） |

说明：UADFV（2019 ICASSP）/ DeepfakeTIMIT（2018）分别有 98 条、960 条视频；Celeb-DF 使用本地 10,103 帧抽帧样本。

## 目录

```
app/                  FastAPI 服务（detector / main / report / audit / templates）
src/                  模型、数据、训练、评测
scripts/              数据处理、评测、批量、鲁棒性、可解释性脚本
configs/base.yaml     训练配置
deploy/               Dockerfile、systemd、nginx 示例
report/               LaTeX 报告与使用手册（main.pdf / manual.pdf）及图片
docs/
  guide.md            新手导览（术语、流程、代码对照）
  experiments/        实验日志、结果汇总、鲁棒性矩阵、图
data/                 数据集与运行时数据（不入库）
runs/                 模型权重与评测 json（不入库）
models/               YuNet 人脸检测模型
```

## 环境

Python 3.12+（实测 3.14），PyTorch 2.15。

```bash
python3 -m venv .venv
source .venv/bin/activate
# GPU（按 CUDA 版本调整 cu134/cu124）；纯 CPU 用 https://download.pytorch.org/whl/cpu
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
uv pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 训练与评测

```bash
# 主模型：双流（FF++ C23，880 训练身份）
python -m src.train --config configs/full_freq_grl.yaml --name full_freq_grl_effb0 \
    --train-csv data/splits/train_1000.csv --val-csv data/splits/val_1000.csv

# 同库（帧级；本文主口径）
python -m src.eval --ckpt runs/full_freq_grl_effb0/best.pt --manifest data/splits/test_1000.csv --by-method

# 跨库：Celeb-DF 10,103 帧（本地帧级样本，非官方 518 视频 Test）
python -m src.eval --ckpt runs/full_freq_grl_effb0/best.pt --manifest data/celebdf_test_full.csv

# 易目标：UADFV / DeepfakeTIMIT（帧级，零样本；需先准备数据）
python docs/experiments/auc90/scripts/eval_uadfv.py --per-class 1000   # 见脚本内路径
python docs/experiments/auc90/scripts/eval_dftimit.py                 # 见脚本内路径

# 鲁棒性矩阵 / 汇总
python scripts/06_robustness_matrix.py --ckpt runs/rgb_700/best.pt --out docs/experiments/robustness_rgb_700.md
python scripts/05_collect_results.py
```

**口径约定**：阈值只在验证集上选、在测试集冻结；本文主表统一**帧级 AUC**，不使用视频级聚合作为主口径。
三个跨库目标为 Celeb-DF 10,103 帧（难）、UADFV（易）、DeepfakeTIMIT（易）；详细结果与协议说明见 `report/main.pdf` 与 `docs/experiments/auc90/`。

## 演示系统

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000
```

- `POST /v1/detect/image`：分数、判定、热图、频谱、审计哈希
- `POST /v1/detect/batch`：一次上传多张图片（字段名 `files`），返回每张的分数、判定、热图和 PDF 链接
- `GET /v1/report/{id}.pdf`：单页 PDF 报告
- `GET /v1/audit/verify`：审计日志哈希链校验
- `GET /healthz`

网页端支持两种批量入口：一次选择多张图片，或选择整个文件夹（支持 jpg/png/webp/bmp/tif；非图片文件会被过滤）。批量结果默认折叠，每行显示缩略图、文件名、真假判断和伪造概率，点击展开完整报告，再点收起；页面上还有“全部展开/全部收起”。单次最多 200 张，可用环境变量 `APP_MAX_BATCH` 调整。

热图是双流 Grad-CAM：对伪造类 logit 在 RGB 分支和频域分支上分别求梯度并融合，使用固定基线和尺度而不是逐图 min-max；真图通常呈蓝色，伪造图的高响应多出现在鼻子、嘴、眼睛或融合边界附近。实现细节见 `app/detector.py` 的 `_gradcam`。

部署方式见 [deploy/README.md](deploy/README.md)。

## 文档

- 使用手册：[report/manual.pdf](report/manual.pdf)
- 课程报告：[report/main.pdf](report/main.pdf)
- 实验日志与负结果：[docs/experiments/experiment_log.md](docs/experiments/experiment_log.md)
- 结果汇总：`python scripts/05_collect_results.py` → [docs/experiments/results.md](docs/experiments/results.md)
- 新手导览：[docs/guide.md](docs/guide.md)

## 备注

- FF++ 为第三方镜像，仅学术使用，不再分发。
- `DeepFakeDetection` 的视频 id 与真人视频对不上，未纳入子集，因此是 5 种伪造方法。
- 跨库阈值不重调；跨库指标下降主要来自分数分布偏移。
