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
data/                 数据清单和划分，原始数据和抽帧图片需另备
runs/                 包含演示所需的双流和 RGB 模型权重
models/               YuNet 人脸检测模型
```

## 克隆后启动

仓库包含双流主模型、RGB 模型和 YuNet 人脸检测权重。演示无需训练或下载数据集。以下命令适用于 Linux CPU 环境，建议使用 Python 3.12 及以上版本。PDF 报告依赖 Pango 和中文字体，Debian/Ubuntu 可先运行 `sudo apt install libpango-1.0-0 libpangoft2-1.0-0 fonts-noto-cjk`。

```bash
git clone https://github.com/LazyFu/deepfake-det.git
cd deepfake-det
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000 进行检测，访问 http://127.0.0.1:8000/healthz 查看实际模型和设备。GPU 用户可将上面的 CPU 安装命令替换为适合本机 CUDA 版本的 PyTorch 安装命令。

本地 Web 默认加载 `runs/full_freq_grl_effb0/best.pt`，Docker、systemd 示例和批量脚本默认加载 `runs/rgb_700/best.pt`。服务可通过 `APP_CKPT` 切换模型。

## 训练与评测

请先准备 CSV 清单对应的图片。重新训练时建议使用新的实验名，避免覆盖随仓库提供的权重。

```bash
# 主模型：双流（FF++ C23，880 训练身份）
python -m src.train --config configs/full_freq_grl.yaml --name full_freq_grl_effb0_retrain \
    --train-csv data/splits/train_1000.csv --val-csv data/splits/val_1000.csv

# 同库（帧级；本文主口径）
python -m src.eval --ckpt runs/full_freq_grl_effb0/best.pt --manifest data/splits/test_1000.csv --by-method

# 跨库：Celeb-DF 10,103 帧（本地帧级样本，非官方 518 视频 Test）
python -m src.eval --ckpt runs/full_freq_grl_effb0/best.pt --manifest data/celebdf_test_full.csv

# 鲁棒性矩阵 / 汇总
python scripts/06_robustness_matrix.py --ckpt runs/rgb_700/best.pt --out docs/experiments/robustness_rgb_700.md
python scripts/05_collect_results.py
```

**口径约定**：阈值只在验证集上选、在测试集冻结；本文主表统一**帧级 AUC**，不使用视频级聚合作为主口径。

## 演示系统

- `POST /v1/detect/image`：分数、判定、热图、频谱、审计哈希
- `POST /v1/detect/batch`：一次上传多张图片（字段名 `files`），返回每张的分数、判定、热图和 PDF 链接
- `GET /v1/report/{id}.pdf`：单页 PDF 报告
- `GET /v1/audit/verify`：审计日志哈希链校验
- `GET /healthz`

网页端支持两种批量入口：一次选择多张图片，或选择整个文件夹（支持 jpg/png/webp/bmp/tif；非图片文件会被过滤）。批量结果默认折叠，每行显示缩略图、文件名、真假判断和伪造概率，点击展开完整报告，再点收起；页面上还有“全部展开/全部收起”。单次最多 200 张，可用环境变量 `APP_MAX_BATCH` 调整。

热图是双流 Grad-CAM：对伪造类 logit 在 RGB 分支和频域分支上分别求梯度并融合，使用固定基线和尺度而不是逐图 min-max；真图通常呈蓝色，伪造图的高响应多出现在鼻子、嘴、眼睛或融合边界附近。实现细节见 `app/detector.py` 的 `_gradcam`。

部署方式见 [deploy/README.md](deploy/README.md)。

## 备注

- FF++ 为第三方镜像，仅学术使用，不再分发。
- `DeepFakeDetection` 的视频 id 与真人视频对不上，未纳入子集，因此是 5 种伪造方法。
- 跨库阈值不重调；跨库指标下降主要来自分数分布偏移。
