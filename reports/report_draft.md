# 基于空域-频域联合分析的深度伪造检测与可解释系统

**课程设计报告（草稿 v1）**

---

## 摘要

深度伪造（Deepfake）技术已从早期的自编码器换脸，发展到扩散模型生成、商用工具一键换脸，伪造内容的逼真度和获取门槛同时恶化。现有检测方法在单一数据集上普遍能达到很高的准确率，但在跨数据集、强压缩、以及训练时未见过的生成方法上性能急剧下降。本文以"检测器到底学到了什么"为核心问题，构建了一套可复现的图像级深度伪造检测与评测流程：以 FaceForensics++ C23 的 580 个身份、约 3.5 万张人脸帧训练 ResNet18 基线，在 Celeb-DF 上做跨库测试，并系统评测 JPEG 压缩、噪声、模糊、下采样、裁剪六类退化。在此基础上实现了 RGB + FFT + SRM 的双流结构与质量感知门控，通过消融实验发现频域分支未带来稳定收益、门控退化为常数；进一步的平均频谱分析表明，真假图的频域差异主要来自压缩块效应而非生成器指纹，留出一种伪造方法的开集实验（未见 FaceShifter，AUC 0.598）也印证了模型存在捷径学习。最终系统以 FastAPI 实现，提供伪造概率、Grad-CAM 热图、频谱图和带哈希链审计的 PDF 报告，单图推理约 11 ms。本文的主要价值不在于刷新指标，而在于用一组受控实验定位了"同库高指标、跨域失效"的成因，并给出了可复现的评测协议。

**关键词**：深度伪造检测；频域分析；跨库泛化；捷径学习；可解释性

---

## 第 1 章 绪论

### 1.1 研究背景

#### 1.1.1 生成技术的快速演进

深度伪造指利用深度学习生成或篡改人脸、语音等内容的技术。2014 年生成对抗网络（GAN）提出后，换脸、表情重演、全脸合成、属性编辑四类技术相继成熟。2019 年的 FaceForensics++ 数据集用 4 种方法生成了数千条伪造视频；此后 FaceShifter、SimSwap、FaceDancer 等方法不断降低伪造门槛；2022 年以来，以 Stable Diffusion 为代表的扩散模型把"全脸合成"的逼真度推到新高度；DeepFaceLab、HeyGen 等商用工具更是让非专业用户只需一张照片和一段音频就能生成以假乱真的视频。

生成技术的演进呈现三个趋势：**方法多样化**（从单一换脸到换脸、重演、合成、编辑并存）、**质量真实化**（混合边界、光照一致性越来越难被肉眼识别）、**门槛平民化**（开源工具与在线服务）。这三者共同导致检测方的"先验假设"不断失效。

#### 1.1.2 安全威胁

深度伪造的滥用已造成实际损失：冒充企业高管进行视频会议诈骗、伪造名人言论制造舆论、生成色情内容进行敲诈、伪造证据干扰司法等。据公开报道，2024 年香港一家公司曾因 AI 换脸视频会议被骗走约 2 亿港元。伪造内容的传播还会侵蚀"眼见为实"的社会信任基础，其危害已超出个人层面。

#### 1.1.3 法规与治理背景

我国对深度合成与生成式内容的治理走在世界前列：

- 《互联网信息服务深度合成管理规定》，2022 年 11 月公布，**2023 年 1 月 10 日施行**，要求深度合成服务提供者对生成内容进行标识、建立辟谣机制；
- 《生成式人工智能服务管理暂行办法》，2023 年 8 月 15 日施行，明确服务提供者的内容安全责任；
- 《人工智能生成合成内容标识办法》，2025 年 3 月公布，**2025 年 9 月 1 日施行**，配套强制性国家标准，要求对 AI 生成合成内容添加显式或隐式标识。

法规落地依赖技术手段：标识可以被移除或篡改，平台仍需具备"内容真实性鉴别"能力。因此检测技术不是可选项，而是治理链条中的基础设施。

#### 1.1.4 技术挑战

从检测方视角看，困难集中在六个方面：

1. **来源异构**：不同数据集、不同平台、不同拍摄设备的内容分布差异巨大；
2. **生成模型迭代快**：训练时见过的伪造方法，几个月后可能已被淘汰；
3. **伪造类型多样**：换脸、重演、全脸合成、属性编辑的伪影形态完全不同；
4. **真实场景退化**：压缩、噪声、低分辨率、裁剪在传播链中几乎必然发生；
5. **标注稀缺**：新伪造方法出现时没有标注数据，监督学习难以及时跟进；
6. **可解释与合规**：判定结果需要能被人理解、能审计，才能用于申诉与追责。

### 1.2 国内外研究现状

国际上，深度伪造检测经历了从"手工特征 + 浅层分类器"到"深度网络端到端"的转变。早期 MesoNet、Xception 等直接对 RGB 图像做二分类；随后研究者发现伪造过程会在频域留下痕迹，F3-Net、SPSL、SRM 等方法引入 DCT/FFT 与高通滤波；RECCE、DIRE、AEROBLADE 等转向"重构误差"；UnivFD 等则利用 CLIP 的通用视觉表示提升跨生成器泛化。评测方面，FaceForensics++、Celeb-DF、DFDC、ForgeryNet、GenImage、DF40 等数据集推动了协议标准化，DeepfakeBench 则统一了 15 种检测器的实现与评测。

国内高校与企业在该方向同样活跃：中国科学技术大学张勇东、谢洪涛团队提出身份一致性 Transformer（CVPR 2022）与多模态人脸篡改检测方法；西安交通大学蔺琛皓、沈超、管晓宏等在《计算机学报》发表虚假数字人脸内容生成与检测技术综述；西安电子科技大学高新波团队近年转向大模型时代的多模态伪造检测；腾讯优图实验室参与构建了 DF40 基准。总体而言，国内工作在国际顶会/顶刊上已占相当比例，且在"多模态""可解释""治理"等方向有特色布局。

### 1.3 本文主要工作

本文不追求在单一数据集上刷高指标，而是围绕"检测器学到了什么、为什么换场景就失效"做系统性的工程与实验：

1. **构建可复现的数据与评测管线**：从 FF++ C23 按身份抽样 580 个训练身份、6 万级候选人脸帧，按源视频 id 划分训练/验证/测试，杜绝身份泄漏；引入 Celeb-DF 作为跨库测试，自行生成 6 类退化。
2. **实现 RGB 基线、双流与质量门控**：RGB 分支用 ResNet18 迁移学习，频域分支用 log|FFT| 幅度谱 + SRM 噪声残差，门控用高频能量作为质量代理。
3. **系统消融与负结果分析**：通过"有门控/无门控/纯 RGB"的对照、门控值统计、平均频谱差异、高频能量分布，定位频域分支无效与门控退化的原因。
4. **多维度评测**：同库、视频级聚合、跨库、8 种退化矩阵、留出一种伪造方法的开集实验，并统一"部署口径/排序口径"两套阈值报告方式。
5. **可解释性与系统落地**：Grad-CAM + 频谱图 + deletion/insertion 定量验证；FastAPI 服务提供 PDF 报告与哈希链审计日志。

### 1.4 报告结构

第 2 章综述生成技术、检测方法、数据集与现有问题；第 3 章介绍数据与评测协议；第 4 章给出模型与训练方法；第 5 章报告实验与分析；第 6 章介绍系统实现；第 7 章总结并展望。

---

## 第 2 章 相关工作

### 2.1 深度伪造生成技术

按照 DF40 基准的分类，深度伪造可分为四类：

**换脸（Face-Swapping, FS）**：把源人脸的身份迁移到目标视频。早期 DeepFakes 类方法依赖"编码器-解码器 + 掩码融合"，会在人脸与背景交界处留下混合伪影；FaceShifter、SimSwap、FaceDancer、BlendFace 等新方法通过身份-背景解耦直接生成整幅图像，**不再有显式的混合步骤**——这直接瓦解了"检测混合边界"这一类方法的假设。

**表情重演（Face-Reenactment, FR）**：驱动目标人物做出源人物的表情或口型，代表方法有 Face2Face、NeuralTextures、FOMM、SadTalker、Wav2Lip 等。重演类伪造通常不替换身份，只在局部改变纹理与几何，伪影更弱，是检测的难点。

**全脸合成（Entire Face Synthesis, EFS）**：从噪声直接生成不存在的人脸，代表方法有 StyleGAN 系列、VQGAN、DDPM、Stable Diffusion、PixArt-α、DiT 等。扩散模型生成的图像在频域上更接近真实分布，传统基于 GAN 指纹的检测器容易失效。

**属性编辑（Face Editing, FE）**：修改年龄、性别、表情等属性，如 StarGAN、StyleCLIP、e4e 等。

从检测角度看，生成技术的演进带来两个关键变化：**伪影从"结构性"转向"统计性"**（从明显的融合边界，变成难以人眼察觉的频域/噪声分布差异），**方法从"少数几种"变成"持续涌现"**（DF40 已收录 40 种方法，远超 FF++ 的 4 种）。

### 2.2 深度伪造检测方法

#### 2.2.1 空域方法

最直接的思路是把检测当作图像二分类。MesoNet（Afchar 等，2018）用浅层卷积捕捉局部纹理；FaceForensics++ 提出的 Xception 基线（Rossler 等，2019）成为此后多年的标准 backbone；Multi-attentional 方法（Zhao 等，2021）用多注意力头捕捉不同区域的伪影；身份一致性 Transformer（Dong 等，CVPR 2022）则显式建模"源身份与目标身份"的一致性，在跨库场景表现较好。

空域方法的优点是实现简单、推理快，缺点是容易学到与数据集相关的捷径（压缩方式、人脸对齐方式、身份分布），跨库时性能下降明显。

#### 2.2.2 频域方法

伪造过程中的上采样、插值、生成器上采样层会在频域留下规律性痕迹，因此频域方法成为一条重要分支：

- **F3-Net**（Qian 等，ECCV 2020）：用 DCT 提取频域特征，并与 RGB 特征融合；
- **SPSL**（Liu 等，CVPR 2021）：发现相位谱包含更丰富的伪造线索，提出空间-相位双流；
- **SRM**（Luo 等，CVPR 2021）：用 SRM 高通滤波器提取噪声残差，抑制图像内容、突出伪造噪声。

频域方法的共同假设是"伪造会留下稳定的频域指纹"。但这一假设在强压缩下是否成立，文献中讨论不足。本文的实验（第 5 章）发现，FF++ C23 上真假图的平均频谱差异主要集中在水平/垂直轴，呈压缩块效应形态，提示频域分支学到的可能更多是"压缩方式"而非"生成器指纹"。

#### 2.2.3 重构与解耦方法

这类方法不直接分类，而是先"重建"再比较：

- **RECCE**（Cao 等，CVPR 2022）：用重构-分类联合学习，聚类真实图像的特征分布，把远离聚类中心的样本判为伪造；
- **DIRE**（Wang 等，ICCV 2023）：用预训练扩散模型重建输入图像，以重建误差作为伪造线索；
- **AEROBLADE**（Ricker 等，CVPR 2024）：利用潜扩散模型自编码器的重建误差，无需训练即可检测扩散生成图像。

重构类方法的优势是**对未见生成器更鲁棒**，因为它们建模的是"真实图像流形"，而不是某类伪造的判别边界。缺点是依赖大规模生成模型、推理成本高，且对非扩散生成的伪造（如换脸）不一定适用。

#### 2.2.4 通用视觉表示方法

UnivFD（Ojha 等，CVPR 2023）发现，冻结的 CLIP 视觉编码器 + 线性分类器在跨生成器场景下优于专门训练的检测器。这类方法把"检测"转化为"真实图像与生成图像在通用语义空间中的分布差异"，泛化性较好，但对压缩、低分辨率等退化的鲁棒性仍需验证。

#### 2.2.5 数据增广与自监督方法

为缓解"新伪造方法没有标注"的问题，SBI（Shiohara 与 Yamasaki，CVPR 2022）用自混合（self-blending）合成大量伪训练样本，让模型学习"混合边界"这类通用线索；也有工作用自监督预训练、对比学习提升特征的可迁移性。这类方法思路与本文的"退化增广"相近，但本文的实验表明，仅靠随机退化增广不足以带来强压缩下的鲁棒性。

#### 2.2.6 时序与多模态方法

视频检测可利用帧间一致性、眨眼频率、光流等时序线索；多模态方法进一步融合音频、文本、元数据。FakeAVCeleb、AV-Deepfake1M 等数据集推动了这一方向。本文聚焦图像级检测，时序与多模态仅作为展望。

### 2.3 数据集与评测基准

| 数据集 | 年份 | 规模与特点 |
|---|---|---|
| FaceForensics++ | 2019 | 1,000 真 + 6,000 假视频，4 种方法，c23/c40/raw 三档压缩，长期作为训练集 |
| Celeb-DF | 2020 | 590 真 + 5,639 假视频，换脸质量更高，常作跨库测试 |
| DFDC | 2020 | 10 万+ 视频，真实场景、多人脸，竞赛推动 |
| ForgeryNet | 2021 | 15 种方法、百万级图像/视频，规模大 |
| GenImage | 2023 | 8 种生成器、百万级图像，面向 AIGC 图像检测 |
| DF40 | 2024 | 40 种方法（换脸/重演/合成/编辑），覆盖扩散与商用工具，强调"下一代"评测 |

评测基准方面，DeepfakeBench（Yan 等，NeurIPS 2023）统一了 15 种检测器、9 个数据集的实现与评测流程，缓解了"各论文各测各的"问题。DF40 则指出，仅用 FF++ 训练、在旧数据集上测试的"黄金协议"可能高估了检测器的真实能力，因为 FF++ 的伪造方法已过时、且只覆盖部分伪造类型。

### 2.4 域泛化与开集识别

跨库性能下降的本质是域偏移：压缩方式、分辨率、人脸对齐、身份分布、生成方法都可能不同。常见对策包括：

- **域泛化**：退化增广、风格随机化、频域扰动、元学习；
- **域适应**：用目标域无标签数据更新 BN 统计量（测试时适应）、对抗对齐、伪标签自训练；
- **开集识别**：不仅判真假，还要判断"是否属于未见过的伪造类型"，通常用能量分数、原型距离、拒识阈值。

本文没有实现完整的开集识别，而是用"留出一种伪造方法"近似零样本场景，并发现模型在该场景下接近随机（AUC 0.598）。这一结果与 DF40 的结论一致：**在旧数据集上训练、只做闭集评测，会严重高估模型的泛化能力**。

### 2.5 可解释性研究

深度伪造检测的可解释性主要有三条路径：

1. **热图**：Grad-CAM、注意力可视化，展示模型关注区域；
2. **频域可视化**：展示频谱异常、DCT 系数分布；
3. **定量 faithfulness**：deletion/insertion、RISE、Shapley 等，用"遮挡后分数变化"衡量解释是否忠实。

现有工作大多停留在"放几张热图"，缺少定量验证；而热图好看不等于解释可信。本文实现了 deletion/insertion 的定量对比，并讨论了填充策略对结果的影响（第 5 章）。

### 2.6 现有研究存在的问题

综合文献与本文实验，当前研究存在以下问题：

1. **数据集与真实场景脱节**。FF++ 的伪造方法停留在 2019 年，且只覆盖换脸与重演；在它上面刷出的高分，对扩散生成、商用工具、无混合的换脸方法未必成立（DF40 的核心论点）。
2. **捷径学习普遍存在**。模型容易利用压缩方式、人脸对齐、身份分布等与标签相关的伪线索。本文的跨库（AUC 0.716）、强压缩（F1 掉 11–23pt）、未见方法（AUC 0.598）三组结果从不同角度印证了这一点。
3. **频域线索的有效性缺少验证**。频域方法假设"伪造留下稳定频域指纹"，但强压缩会破坏高频信息；本文的频谱分析显示，真假差异更多来自压缩块效应。
4. **评测协议不统一**。阈值选择、帧级/视频级、FPR 口径不同，导致论文之间难以比较；"跨库不重调阈值"这一基本要求常被忽略。
5. **开集与零样本泛化仍是难点**。留一方法、留一生成器的性能普遍大幅下降，现有域泛化方法的提升有限。
6. **可解释性缺乏定量标准**。热图多、数字少；解释是否忠实于模型决策，缺少统一评测。
7. **工程落地研究不足**。时延、吞吐、审计、合规、报告生成等系统问题在学术论文中很少讨论，而这正是实际部署的关键。
8. **数据与算力门槛**。大规模训练依赖多卡与海量数据，课程/中小团队难以复现，导致"论文指标"与"可复现结果"之间存在鸿沟。

本文的定位正是针对第 2、3、4、6、7 条：用一套可控的实验揭示捷径学习、统一评测口径、做定量的可解释性验证，并落地一个可演示的系统。

---

## 第 3–7 章 提纲（待展开）

> 以下章节内容已经全部在 `reports/experiment_log.md` 中，按小节对应即可扩写。

### 第 3 章 数据与评测协议
- 3.1 数据来源与抽样（FF++ C23、Celeb-DF；身份配对抽样；580/60/60）
- 3.2 抽帧与人脸对齐（2 fps、YuNet、256×256）
- 3.3 身份隔离划分（为什么不能按帧划分）
- 3.4 退化生成（JPEG/噪声/模糊/下采样/裁剪）
- 3.5 评测指标与两套口径（部署口径 vs 排序口径）
- 3.6 数据规模扩展（280→580 身份，测试集不变）

### 第 4 章 方法
- 4.1 总体框架
- 4.2 RGB 分支（ResNet18 迁移学习）
- 4.3 频域分支（log|FFT| + SRM）
- 4.4 质量感知门控（设计、实现、预期）
- 4.5 训练策略（AdamW、cosine、AMP、退化增广、类别加权、AUC 选模型）
- 4.6 阈值选择与冻结

### 第 5 章 实验与结果
- 5.1 实验设置
- 5.2 同库结果（E1/E2，帧级/视频级）
- 5.3 双流与门控消融（E3/E3b/E3c，含门控退化统计与频谱图）
- 5.4 鲁棒性矩阵（E4）
- 5.5 跨库结果（E2/E9）
- 5.6 未见方法（E6/E10）
- 5.7 数据量消融（E9）
- 5.8 可解释性（Grad-CAM、deletion/insertion、频谱）
- 5.9 讨论：捷径学习的证据链

### 第 6 章 系统设计与实现
- 6.1 需求与架构
- 6.2 接口设计（FastAPI）
- 6.3 PDF 报告与审计哈希链
- 6.4 性能测试（单图 11 ms、批量、PDF）
- 6.6 部署与演示

### 第 7 章 总结与展望
- 7.1 工作总结
- 7.2 局限性（数据、模型、评测）
- 7.3 未来工作（SBI、域适应、开集、视频时序、多模态）

---

## 参考文献（草稿）

[1] Goodfellow I, Pouget-Abadie J, Mirza M, et al. Generative Adversarial Nets[C]. NeurIPS, 2014.

[2] Rossler A, Cozzolino D, Verdoliva L, et al. FaceForensics++: Learning to Detect Manipulated Facial Images[C]. ICCV, 2019.

[3] Li Y, Yang X, Sun P, et al. Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics[C]. CVPR, 2020.

[4] Dolhansky B, Bitton J, Pflaum B, et al. The DeepFake Detection Challenge (DFDC) Dataset[J]. arXiv:2006.07397, 2020.

[5] Afchar D, Nozick V, Yamagishi J, et al. MesoNet: a Compact Facial Video Forgery Detection Network[C]. WIFS, 2018.

[6] Qian Y, Yin G, Sheng L, et al. Thinking in Frequency: Face Forgery Detection by Mining Frequency-Aware Clues[C]. ECCV, 2020.

[7] Liu H, Li X, Zhou W, et al. Spatial-Phase Shallow Learning: Rethinking Face Forgery Detection in Frequency Domain[C]. CVPR, 2021.

[8] Luo Y, Zhang Y, Yan J, et al. Generalizing Face Forgery Detection with High-Frequency Features[C]. CVPR, 2021.

[9] Zhao H, Zhou W, Chen D, et al. Multi-Attentional Deepfake Detection[C]. CVPR, 2021.

[10] Cao J, Ma C, Yao T, et al. End-to-End Reconstruction-Classification Learning for Face Forgery Detection[C]. CVPR, 2022.

[11] Shiohara K, Yamasaki T. Detecting Deepfakes with Self-Blended Images[C]. CVPR, 2022.

[12] Dong X, Bao J, Chen D, et al. Protecting Celebrities from DeepFake with Identity Consistency Transformer[C]. CVPR, 2022.

[13] Ojha U, Li Y, Lee Y J. Towards Universal Fake Image Detectors that Generalize Across Generative Models[C]. CVPR, 2023.

[14] Wang Z, Bao J, Zhou W, et al. DIRE for Diffusion-Generated Image Detection[C]. ICCV, 2023.

[15] Ricker J, Damm S, Holz T, et al. AEROBLADE: Training-Free Detection of Latent Diffusion Images Using Autoencoder Reconstruction Error[C]. CVPR, 2024.

[16] Yan Z, Zhang Y, Yuan X, et al. DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection[C]. NeurIPS Datasets and Benchmarks, 2023.

[17] Yan Z, Yao T, Chen S, et al. DF40: Toward Next-Generation Deepfake Detection[J]. arXiv:2406.13495, 2024.

[18] Zhu M, Chen H, Yan Q, et al. GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image[C]. NeurIPS Datasets and Benchmarks, 2023.

[19] He Y, Gan B, Chen S, et al. ForgeryNet: A Versatile Benchmark for Comprehensive Forgery Analysis[C]. CVPR, 2021.

[20] Jiang L, Li R, Wu W, et al. DeeperForensics-1.0: A Large-Scale Dataset for Real-World Face Forgery Detection[C]. CVPR, 2020.

[21] Thies J, Zollhöfer M, Stamminger M, et al. Face2Face: Real-Time Face Capture and Reenactment of RGB Videos[C]. CVPR, 2016.

[22] Thies J, Zollhöfer M, Nießner M. Deferred Neural Rendering: Image Synthesis Using Neural Textures[C]. SIGGRAPH, 2019.

[23] Li L, Bao J, Yang H, et al. FaceShifter: Towards High Fidelity and Occlusion Aware Face Swapping[C]. CVPR, 2020.

[24] Ho J, Jain A, Abbeel P. Denoising Diffusion Probabilistic Models[C]. NeurIPS, 2020.

[25] Rombach R, Blattmann A, Lorenz D, et al. High-Resolution Image Synthesis with Latent Diffusion Models[C]. CVPR, 2022.

[26] 蔺琛皓, 沈超, 管晓宏, 等. 虚假数字人脸内容生成与检测技术[J]. 计算机学报.

[27] 国家互联网信息办公室, 工业和信息化部, 公安部. 互联网信息服务深度合成管理规定[S]. 2022.

[28] 国家互联网信息办公室, 工业和信息化部, 公安部, 国家广播电视总局. 人工智能生成合成内容标识办法[S]. 2025.

[29] 国家互联网信息办公室, 等. 生成式人工智能服务管理暂行办法[S]. 2023.

[30] Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization[C]. ICCV, 2017.
