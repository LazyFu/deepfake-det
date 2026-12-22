# 系统架构图（Mermaid）

```mermaid
flowchart TB
  subgraph OFFLINE["离线：数据、训练与评测"]
    direction TB
    FFPP["FF++ C23<br/>1000 个身份"] --> FRAME["抽帧<br/>2 fps / 最多 20 帧"]
    FRAME --> CROP["YuNet 人脸裁剪<br/>256×256"]
    CROP --> SPLIT["按身份划分<br/>训练 880 / 验证 60 / 测试 60"]
    SPLIT --> TRAIN["训练集<br/>52,691 帧"]
    SPLIT --> VAL["验证集<br/>3,569 帧"]
    SPLIT --> TEST["测试集<br/>3,600 帧"]

    TRAIN --> DM["数据加载<br/>224×224 + 水平翻转"]
    DM --> RGB["RGB 分支<br/>EfficientNet-B0"]
    DM --> FREQ["频域分支<br/>FFT 幅度谱 + 3×SRM 残差"]

    RGB --> FUSE["特征拼接<br/>1280 + 256 维"]
    FREQ --> FUSE
    GATE["质量感知门控<br/>可插拔；最终主模型关闭"] -.->|可选| FUSE

    FUSE --> BIN["真假分类头<br/>推理时使用"]
    FUSE --> GR["梯度反转层 GRL<br/>+ 5 类方法分类头"]
    GR -.->|仅训练阶段| LOSS["真假损失 + λ·方法损失"]

    VAL --> SEL["按验证集 AUC 选模型"]
    SEL --> CKPT["最终权重 best.pt"]
    BIN --> CKPT
    TRAIN -.->|训练更新| GR

    CKPT --> EVAL["同库 / 视频级 / 跨库评测"]
    TEST --> EVAL
    CELEB["Celeb-DF Test<br/>完整 10,103 张"] --> EVAL
    EVAL --> REPORT["实验报告与对比表"]
  end

  subgraph ONLINE["在线：上传、推理、解释与审计"]
    direction TB
    USER["用户上传图片"] --> API["FastAPI<br/>POST /v1/detect/image"]
    API --> DET["YuNet 人脸检测 + 裁剪<br/>224×224"]
    DET --> MODEL["加载 best.pt<br/>EfficientNet-B0 双流 + GRL"]
    MODEL --> PROB["伪造概率 / 判定"]
    MODEL --> CAM["Grad-CAM 热图"]
    MODEL --> SPEC["FFT 频谱图"]

    PROB --> PAGE["网页报告内容<br/>分数 / 阈值 / SHA-256<br/>人脸框 / 输入尺寸 / 耗时"]
    CAM --> PAGE
    SPEC --> PAGE
    PAGE --> AUDIT["JSONL 审计哈希链"]
    PAGE --> PDF["PDF 报告<br/>可选导出"]
  end

  CKPT -.->|权重| MODEL
```

## 图例

- **离线部分**：FF++ C23 数据经抽帧、裁脸、身份划分后训练；主模型是 RGB + 频域双流，训练时附加 GRL 方法分类头；验证集选模型后，在同库、视频级和完整 Celeb-DF 上评测。
- **在线部分**：上传图片 → 人脸裁剪 → 双流模型 → 概率、热图、频谱 → 网页报告内容。
- **门控**：保留为可插拔模块；最终主模型关闭门控，门控开启版本作为消融实验。
- **GRL**：只参与训练，不参与推理。
- **审计**：每次检测写入 JSONL 哈希链，网页显示审计哈希；PDF 为可选导出。
