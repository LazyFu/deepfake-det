# 深度伪造检测 · 实验日志

> 课程设计过程记录。每次实验一节，固定写：**动机 → 改了什么 → 命令 → 结果 → 说明了什么 → 下一步**。
> 最后用 pandoc 转 LaTeX/Word，正文按学校模板排版。

---

## 0. 指标口径（先统一，避免后面各说各话）

| 指标 | 含义 | 在本项目里的用法 |
|---|---|---|
| AUC | 随机取一真一假，假图分数更高的概率；与阈值无关 | **选模型的主指标**，衡量排序能力 |
| F1 | 精确率与召回率的调和平均；依赖阈值 | 报告时**必须注明阈值** |
| TPR@FPR=1% | 误报控制在 1% 时能抓到多少假图 | 业务最关心的指标，单独列 |
| FPR | 真图被误判为假的比例 | 与 TPR 成对出现 |
| EER | 误报率 = 漏报率时的错误率 | 跨库对比常用 |

**阈值策略**：阈值只在验证集上定，写进 checkpoint；测试集、跨库都沿用，绝不重调。
`splits/val.csv` 用来定阈值和选模型，`test.csv` 只在最后用。

---

## 1. 数据

| 项 | 内容 |
|---|---|
| 主库 | FF++ C23（第三方镜像，1,000 真 + 6,000 假，6 种方法） |
| 抽样 | 400 个身份，每个 1 条真 + 2 条假（不同方法）→ 1,200 条视频 |
| 伪造方法 | Deepfakes / Face2Face / FaceSwap / NeuralTextures / FaceShifter 各 160 条；真 400 条 |
| 抽帧 | 2 fps，每条视频最多 20 帧，YuNet 裁最大人脸，256×256 |
| 帧数 | 训练 16,800 / 验证 3,569 / 测试 3,600（共约 2.4 万） |
| 划分 | 按身份 280 / 60 / 60，训练与测试身份零重叠 |
| 跨库 | Celeb-DF Test 图片 10,103 张，评测取平衡 1,000 真 + 1,000 假 |

**为什么按身份抽样/划分**：FF++ 的真视频 `000.mp4` 和假视频 `000_003.mp4` 是同一个人。
按帧随机划分会让同一个人的脸同时出现在训练和测试里（身份泄漏），指标虚高、跨库崩盘。

**已知缺口**：`DeepFakeDetection` 的视频 id 与真人视频对不上，未进入子集，因此是 5 种方法而非 6 种。

---

## 2. 实验记录

### E0 · 数据管线（2026-11-20）

- **目的**：得到可训练、可评测、无身份泄漏的数据。
- **做法**：按身份抽 400 个 → 抽帧 + YuNet 裁脸 → 按源视频 id 划分。
- **结果**：1,200 条视频（2.1 GB）→ 约 2.4 万张人脸图；划分 280/60/60 个身份。
- **结论**：管线可用；验证了训练/测试身份重叠为 0。
- **遗留**：DFD 未纳入；人脸检测失败约 1% 的帧（正常）。

### E1 · RGB 基线（8 epoch，训练时 100% 加退化）

**动机**：先要一个能跑通的基线，确认数据、训练、评测三条链路没问题。

**配置**

| 项 | 值 |
|---|---|
| 模型 | ResNet18（ImageNet 预训练）+ Linear(512→256) + Linear(256→2) |
| 输入 | 224×224，ImageNet 归一化 |
| 训练 | AdamW，lr=1e-4，wd=1e-4，cosine，batch=32，AMP |
| 增强 | 随机翻转；**每张图都**随机施加 1–2 种退化（JPEG 30–96 / 噪声 / 模糊 / 下采样 / 裁剪） |
| 选模型 | 按验证集 F1（在 FPR=1% 阈值下） |
| 耗时 | 约 30 秒/epoch，8 epoch 共 4 分钟 |

**命令**

```bash
python -m src.train --config configs/base.yaml --name baseline_rgb --rgb-only --epochs 8
```

**结果（best epoch = 5）**

| 数据 | AUC | F1 | 召回 | FPR | 阈值 | EER | TPR@FPR1% |
|---|---|---|---|---|---|---|---|
| FF++ 验证集 | 0.8628 | 0.4288 | 0.274 | 0.92% | 0.99935 | 0.219 | 0.274 |
| FF++ 测试集 | 0.8763 | 0.4167 | 0.265 | 1.67% | 0.99935 | 0.203 | 0.231 |
| FF++ 测试集（阈值 0.5） | 0.8763 | **0.8501** | 0.828 | **24.0%** | 0.5 | 0.203 | — |
| Celeb-DF 跨库（2,000 张） | 0.6642 | 0.0427 | 0.022 | 0.80% | 0.99935 | 0.385 | 0.033 |

**按方法（测试集，阈值 0.99935）**

| 方法 | n | 召回/FPR |
|---|---|---|
| Deepfakes | 480 | 召回 40.4% |
| Face2Face | 460 | 召回 49.4% |
| FaceSwap | 480 | 召回 21.9% |
| NeuralTextures | 600 | 召回 14.7% |
| FaceShifter | 380 | 召回 6.1% |
| Real | 1,200 | FPR 1.67% |

**说明了什么**

1. **F1=0.42 是阈值造成的假象，不是模型完全没学到。** 同库 AUC 0.876，阈值取 0.5 时 F1 能到 0.85。用 `FPR≤1%` 选阈值，会推到 0.99935——代价是召回只剩 26%。
2. **但 0.5 也不能用：FPR 24%。** 每 4 张真图就有 1 张被误判。说明模型在低误报区间的区分度不够，**只调阈值解决不了**，必须提升模型。
3. **跨库的主要损失是分数分布偏移，不只是排序能力。** AUC 0.664 说明排序能力下降，但 F1 掉到 0.04 主要是 Celeb-DF 的分数整体偏移、旧阈值完全不适配。报告里应把“排序能力”和“阈值迁移”分开讨论。
4. **方法难度有清晰梯度**：Face2Face / Deepfakes 较易，FaceSwap 中等，NeuralTextures / FaceShifter 很难（后两者重演类伪造，几乎没有换脸的拼接边界，伪影更弱）。这与文献一致，可作为分析点。
5. **验证集 1% 的误报率，到测试集变成 1.67%**，说明 3,569 帧的验证集对“1% 这种尾部指标”估计不稳，阈值有方差。

**发现的问题**

- 训练时 100% 加退化、测试是干净图，训练/测试分布不一致；模型容量被“抗退化”占用，干净图反而欠拟合。
- 按 F1@FPR1% 选模型噪声大，选出的 epoch 5 并不是 AUC 最好的 epoch（epoch 8 的 val AUC 是 0.8746）。
- 真假 1:2 不平衡，模型偏向判假，推高了 FPR。
- `eval.py` 默认输出文件名不含 manifest，同库和跨库评测会互相覆盖（已修）。

**决定**：进入 E2，改三件事——退化增强降到 50% 概率、按 AUC 选模型、加类别权重。

---

### E2 · 基线修正（50% 退化 + 类别加权 + AUC 选模型）

**动机**：修掉 E1 的三个训练侧问题，看同库 AUC 和低误报召回能不能起来。

**改动**

| 项 | E1 | E2 |
|---|---|---|
| 退化增强 | 100% 概率 | **50% 概率**（一半干净图、一半退化图） |
| 模型选择 | 验证集 F1@FPR1% | **验证集 AUC** |
| 类别权重 | 无 | **按频率倒数加权**（real≈1.5，fake≈0.75） |
| 阈值 | 只存 FPR1 | 同时存 FPR1 与 F1 最优 |

**命令**

```bash
python -m src.train --config configs/base.yaml --name baseline_rgb_v2 --rgb-only --epochs 15

python -m src.eval --ckpt runs/baseline_rgb_v2/best.pt --manifest data/splits/test.csv --by-method
python -m src.eval --ckpt runs/baseline_rgb_v2/best.pt --manifest data/splits/test.csv --video-level
python -m src.eval --ckpt runs/baseline_rgb_v2/best.pt --manifest data/celebdf_test_2k.csv
```

**结果（验证集，best epoch = 13）**

| 数据 | AUC | F1@FPR1% | TPR@FPR1% | FPR | 阈值（FPR1%） |
|---|---|---|---|---|---|
| FF++ 验证集 | **0.9194** | 0.6442 | **0.4777** | 0.92% | 0.99964 |

**阶段性结论**

- 相比 E1（val AUC 0.8628、TPR@FPR1 0.274、F1 0.4288），AUC +0.057，低误报召回 +20pt，F1 +0.22。
  说明三项改动（混合退化、AUC 选模型、类别加权）都起了作用，其中“训练/测试分布对齐”贡献最大。
- 仍低于目标（AUC ≥ 0.93、TPR@FPR1 ≥ 0.60），下一步上双流补频域线索。

**一个需要注意的现象**：`threshold_f1 = 0.0913`，即验证集上 F1 最优的阈值只有 0.09。
这是类别加权把假图分数整体压低造成的“分数压缩”，不是 bug；但它意味着**0.5 这个阈值在本模型上已经没有意义**。
报告里应说明：阈值一律以验证集选出的为准，并解释分数压缩的来源。

**测试集 / 跨库**：待填。

**预期**：同库 AUC ≥ 0.93，TPR@FPR1% ≥ 0.60，验证集最优阈值下 F1 ≥ 0.92。

**判据**：如果 15 epoch 后 AUC 仍 < 0.90，先停下来查数据（随机抽 20 张图看裁剪质量、标签是否正确），不要盲目上双流。

---

### E3 · 双流模型（RGB + FFT + SRM + 质量门控）

**动机**：RGB 只学纹理，频域伪影（上采样、棋盘格）和噪声残差是另一条独立线索。

**改动**：去掉 `--rgb-only`，`use_freq=True`、`use_gate=True`。

**命令**

```bash
python -m src.train --config configs/base.yaml --name dualstream --epochs 15
```

**结果**：待填。

**预期**：同库 AUC +0.02~0.05；强压缩下掉点更小。

---

### E4 · 鲁棒性矩阵（待做）

两种训练条件（干净 / 加退化）× 6 种测试退化（JPEG 70/50/30、噪声、模糊、下采样、裁剪），输出 F1 热力图。

```bash
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv --degrade jpeg:30
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv --degrade noise:5
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv --degrade blur:5
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv --degrade downscale:0.5
python -m src.eval --ckpt runs/dualstream/best.pt --manifest data/splits/test.csv --degrade crop:0.1
```

---

### E5 · 消融实验（待做）

A0 RGB → A1 +FFT → A2 +SRM → A3 +门控 → A4 +一致性 → A5 +退化增广。

### E6 · 可解释性（待做）

Grad-CAM、deletion/insertion AUC、频谱异常图。

### E7 · 系统（待做）

FastAPI + 单页 + PDF 报告 + 审计日志。

---

## 3. 结论沉淀（随实验更新）

- 阈值必须在验证集定、在测试集冻结；否则跨库数字没有意义。
- 低误报区间（FPR≤1%）比 AUC 更能暴露模型弱点，应作为主战场。
- 同库与跨库要分开报：同库看方法有效性，跨库看泛化。
- 单帧检测的方差大，视频级聚合应作为标准报告口径之一。

---

## 4. 报告图表清单（对应关系）

| 图表 | 来自 | 说明 |
|---|---|---|
| 表：数据集统计 | 第 1 节 | 来源、规模、划分 |
| 图：双流结构图 | E3 | 手绘/PPT 即可 |
| 表：同库/跨库主结果 | E1/E2/E3 | AUC、F1、FPR、TPR@FPR1 |
| 表：按方法结果 | E1 | 方法难度梯度 |
| 图：压缩鲁棒性曲线 | E4 | F1 vs JPEG 质量 |
| 表：消融 | E5 | 每个模块的增量 |
| 图：Grad-CAM + 频谱图 | E6 | 定性 |
| 表：deletion/insertion AUC | E6 | 定量 |
| 表：时延/吞吐 | E7 | p50/p95 |
