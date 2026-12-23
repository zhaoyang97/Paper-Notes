---
title: >-
  [论文解读] A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models
description: >-
  [ICLR 2027][图像生成][潜在生成模型] 本文从“编码器潜变量与生成器潜变量的分布偏移”出发，提出生成感知重建（GAR）轨迹以将诊断指标 GAR-FID 与真实生成质量 gFID 高度对齐（跨 13 种 VAE 与 SiT-B/XL 混合评测 SRCC 达 0.94–0.99），并利用中间噪声阶段的成对监督微调解码器，在零额外推理开销下将 1-NFE iMF-XL/2 的 ImageNet 256×256 gFID 从 1.72 降至 1.50。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "潜在生成模型"
  - "潜在分布偏移"
  - "生成感知重建"
  - "解码器适配"
  - "视觉分词器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models

**会议**: ICLR 2027  
**arXiv**: [2609.24088](https://arxiv.org/abs/2609.24088)  
**领域**: 图像生成  
**关键词**: 潜在生成模型, 潜在分布偏移, 生成感知重建, 解码器适配, 视觉分词器  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/](https://papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/)  

## 一句话总结
本文从“编码器潜变量与生成器潜变量的分布偏移”出发，提出生成感知重建（GAR）轨迹以将诊断指标 GAR-FID 与真实生成质量 gFID 高度对齐（跨 13 种 VAE 与 SiT-B/XL 混合评测 SRCC 达 0.94–0.99），并利用中间噪声阶段的成对监督微调解码器，在零额外推理开销下将 1-NFE iMF-XL/2 的 ImageNet 256×256 gFID 从 1.72 降至 1.50。

## 研究背景与动机
潜在生成模型（如 LDM、DiT、SiT、MeanFlow 等）通常由独立训练的连续视觉分词器（VAE）与潜在扩散/流匹配模型组成。长期以来，研究者默认用重建质量（rFID）来衡量分词器优劣，并隐含假设“重建更好的解码器在生成阶段也能产出更高质量的图像”。然而，近期多项研究（如 VA-VAE、EQ-VAE、DM-VAE、MAE-TOK、iFID）反复发现 rFID 与生成质量 gFID 之间相关性极弱甚至呈负相关（例如在本文评测中 Spearman 相关系数 $\rho=-0.34$），导致分词器评测与下游生成优化严重脱节。

这种失配的核心矛盾在于潜在空间中的分布偏移：重建阶段解码器接收的是编码器产生的潜变量分布 $\mathcal{P}_e$，而生成阶段同一个冻结解码器接收的却是生成器采样得到的潜变量分布 $\mathcal{P}_g$。更棘手的是，作者发现解码器会逐层放大这种差异（解码器放大效应，在 SD-VAE 解码器的 Up Block 0 处两类表示的 LDA 分类 AUC 高达 0.999）。现有研究大多只比较重建与生成两个端点，既无法观察解码器在分布迁移过程中的演化行为，也主要集中在生成器端做架构或采样改进，而忽略了解码器从未见过生成态分布的事实；但若直接用完全生成的潜变量去微调解码器，又失去了与真实图像之间的成对监督信号。

本文的切入角度是打通重建与生成两个端点之间的连续路径：通过对编码器潜变量加噪再由生成器去噪，可以在不脱离原图语义的前提下让潜变量平滑地向生成态分布迁移。**核心 idea：构建生成感知重建（GAR）轨迹，一方面在高噪声区间通过 GAR-FID 诊断解码器在生成态分布上的表现，另一方面在中等噪声区间利用兼具“生成感知”与“原图对应”的中间潜变量对解码器做轻量适配（DA），从而同时解决评测失配与生成质量受限两个问题。**

## 方法详解

### 整体框架
给定输入图像及其冻结编码器提取的潜变量 $z_e \sim \mathcal{P}_e$，方法首先通过生成感知重建（GAR）按噪声水平 $\eta_t$ 加噪并经冻结生成器去噪，构造从重建端点 $\mathcal{P}_e$ 到生成端点 $\mathcal{P}_g$ 的连续中间分布轨迹 $\mathcal{P}_g^t$。该轨迹自然分出诊断与优化两条通路：在评测侧，结合潜在分布偏移分析与高噪声区间的 GAR-FID 预测最终生成质量 gFID；在训练侧，采样中等噪声区间的 GAR 潜变量，利用保留的原图成对监督仅微调解码器参数 $\phi$，最终输出零推理开销的适配解码器。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像 x<br/>经冻结编码器得 z_e ~ P_e"] --> B["生成感知重建 (GAR)<br/>加噪 η_t + 冻结生成器去噪得 z_g^t ~ P_g^t"]
    B -->|高噪声 η_t ≈ 0.8| C["潜在分布偏移与 GAR-FID 诊断<br/>Latent-FD 刻画 + 解码输出计算 GAR-FID"]
    B -->|中等噪声 η_t ∈ [0.25, 0.45]| D["解码器适配 (DA)<br/>冻结编码器与生成器，用原图 x 成对监督微调解码器"]
    C --> E["预测下游 gFID 排序"]
    D --> F["适配后解码器 D_φ*<br/>直接用于生成（零额外推理开销）"]
```

### 关键设计

**1. 生成感知重建 (GAR)：构建从重建到生成的连续潜在轨迹**

为了打破以往只能孤立观测重建端点（rFID）与生成端点（gFID）的局限，GAR 对编码器潜变量 $z_e=\mathcal{E}_\theta(x)$ 施加可控高斯噪声 $z_{\mathrm{noisy}}^t = a_t z_e + b_t \varepsilon$，再送入冻结的潜在生成模型从时间步 $t$ 去噪得到中间潜变量 $z_g^t = \mathcal{G}_\varphi(z_{\mathrm{noisy}}^t, t) \sim \mathcal{P}_g^t$，最后交由解码器输出 $\bar{x} = \mathcal{D}_\phi(z_g^t)$。

作者用相对噪声水平 $\eta_t = b_t / (a_t + b_t)$ 参数化整条轨迹：当 $\eta_t=0$ 时退化为标准重建（$\mathcal{P}_g^t=\mathcal{P}_e$）；当 $\eta_t=1$ 时编码器潜变量被完全替换为纯噪声，等价于完整生成过程（$\mathcal{P}_g^t=\mathcal{P}_g$）。随着 $\eta_t$ 增大，中间分布 $\mathcal{P}_g^t$ 单调远离 $\mathcal{P}_e$ 并逼近 $\mathcal{P}_g$，同时原图结构对应关系逐渐减弱，从而把重建与生成之间的分布迁移变成了可观测、可调控的连续过程。

**2. 潜在分布偏移与 GAR-FID 诊断：解释失配并可靠代理 gFID**

为定量刻画 $\mathcal{P}_e$ 与 $\mathcal{P}_g$ 之间的差异，作者在高维潜空间直接计算高斯假设下的 Fréchet 距离（Latent-FD），并结合线性判别分析（LDA）追踪解码器各层特征的可分性。在 SD-VAE + iMF 的受控实验中，更大容量的 iMF-XL/2 相比 iMF-B/2 具有更小的 Latent-FD（91.55 vs. 103.64），且两类潜变量进入解码器后差异被急剧放大（Up Block 0 处 LDA AUC 达 0.999）。在理论层面，假设潜分布为高斯且解码器 $\mathcal{D}_\phi$ 与 Inception 特征提取器 $\psi$ 分别满足 $L_\mathcal{D}$、$L_\psi$-Lipschitz 连续，作者证明了生成误差的上界（Proposition 1）：

$$\sqrt{\mathrm{gFID}} \le \sqrt{\mathrm{rFID}} + L_\psi L_\mathcal{D} \sqrt{\mathrm{Latent\text{-}FD}(\mathcal{P}_e, \mathcal{P}_g)}$$

该界说明潜在分布偏移经解码器放大后会直接拉大 rFID 与 gFID 之间的差距。进一步地，将源图像与 GAR 解码输出之间的 FID 定义为 GAR-FID，作者在固定分词器下验证了三段经验关联链：GAR-FID 与中间偏移 $\mathrm{Latent\text{-}FD}(\mathcal{P}_g^t,\mathcal{P}_e)$ 呈近乎完全的单调排序一致（Spearman $\rho=1.0, p<10^{-8}$），中间偏移保持了不同生成器在端点偏移上的排序，而端点偏移又与最终 gFID 同向变化。因此当 $\eta_t$ 接近生成区间（如 $\eta_t=0.8$）时，GAR-FID 能跨异构分词器与生成器规模稳定反映真实生成质量。

**3. 解码器适配 (DA)：利用中间 GAR 潜变量的成对监督对齐分布**

即使不断放大或改进生成器，冻结解码器在训练时始终只见过编码器潜变量 $\mathcal{P}_e$，推理时却要面对存在偏移且会被逐层放大的生成潜变量 $\mathcal{P}_g$。如果直接用纯生成潜变量 $z_g$ 训练解码器，又不存在与之对应的目标真值图像。中等噪声水平（$\eta_t \in [0.25, 0.45]$）的 GAR 潜变量恰好处于两者的甜蜜点：它已经携带了生成器特有的分布特征，同时仍保留了与源图像 $x$ 的空间与语义对应关系。

基于此，DA 冻结编码器 $\mathcal{E}_\theta$ 和生成器 $\mathcal{G}_\varphi$，仅将解码器输入从 $z_e$ 替换为中间 GAR 潜变量 $z_g^t$，并用常规分词器损失对 $\mathcal{D}_\phi$ 进行微调。这种做法无需引入显式的分布对齐正则项，也不改变推理阶段的网络结构或采样步数；此外，若在构造 GAR 潜变量时引入无分类器引导（CFG-aware DA），只需 1 个 epoch 即可让解码器精准适配推理时的引导生成分布。

### 损失函数 / 训练策略
解码器适配沿用现代视觉分词器的标准复合目标，将像素重建、感知相似度、对抗损失与 Gram 矩阵特征统计匹配结合起来：

$$\mathcal{L}_{\text{DA}}(\phi) = \lambda_1 \|\bar{x}(\phi) - x\|_2^2 + \lambda_2 \mathcal{L}_{\text{LPIPS}} + \lambda_3 \mathcal{L}_{\text{GAN}} + \lambda_4 \mathcal{L}_{\text{Gram}}$$

其中权重固定为 $\lambda_1=1.0, \lambda_2=1.0, \lambda_3=0.7, \lambda_4=10.0$；对抗分支采用基于冻结 DINO-S 主干的判别器，配合 Hinge 损失、DiffAug、一致性正则与 LeCAM 正则。训练时噪声水平从 $\eta_t \sim \mathrm{Uniform}[0.25, 0.45]$ 均匀采样，在 ImageNet-1k（$256\times 256$）上使用 8 张 H100 GPU、AdamW 优化器（学习率 $10^{-5}$、$\beta_1=0.9, \beta_2=0.95$、权重衰减 $10^{-4}$、单卡 batch size 32）。无 CFG 的标准 DA 训练 10 个 epoch（iMF-B/2 约 12 小时，iMF-XL/2 约 14 小时），而 CFG-aware DA 仅需训练 1 个 epoch。

## 实验关键数据

### 主实验

**评测相关性（13 种预训练 VAE × SiT-B / SiT-XL，ImageNet 256×256）**：下表汇总各指标与 gFID 的皮尔逊相关系数（PCC）和斯皮尔曼秩相关系数（SRCC），其中 `⋆` 为本文复现结果。

| 评测指标 | SiT-B w/o CFG (PCC / SRCC) | SiT-B w/ CFG (PCC / SRCC) | SiT-XL w/o CFG (PCC / SRCC) | SiT-XL w/ CFG (PCC / SRCC) | 混合 SiT-B/XL w/o CFG (PCC / SRCC) | 混合 SiT-B/XL w/ CFG (PCC / SRCC) |
|---|---|---|---|---|---|---|
| rFID⋆ | -0.11 / -0.36 | -0.11 / -0.30 | -0.13 / -0.34 | -0.15 / -0.39 | -0.10 / -0.30 | -0.10 / -0.28 |
| iFID⋆ | 0.86 / 0.83 | 0.80 / 0.79 | 0.90 / 0.88 | 0.88 / 0.90 | 0.72 / 0.77 | 0.64 / 0.70 |
| GAR-FID ($\eta_t=0.6$) | 0.81 / 0.79 | 0.77 / 0.78 | 0.79 / 0.84 | 0.80 / 0.79 | 0.86 / 0.89 | 0.84 / 0.85 |
| GAR-FID ($\eta_t=0.7$) | 0.93 / 0.90 | 0.89 / 0.87 | 0.91 / 0.90 | 0.91 / 0.86 | 0.95 / 0.96 | 0.93 / 0.91 |
| GAR-FID ($\eta_t=0.8$) | 0.98 / 0.96 | 0.96 / 0.94 | 0.98 / 0.99 | 0.97 / 0.96 | 0.99 / 0.99 | 0.97 / 0.95 |
| GAR-FID ($\eta_t=0.9$) | **1.00 / 0.99** | **0.98 / 0.98** | **1.00 / 1.00** | **0.98 / 0.96** | **1.00 / 1.00** | **0.98 / 0.97** |

**解码器适配效果（ImageNet 256×256，1-NFE，官方 iMF 评测协议）**：在共享 SD-VAE 的 4 种规模 iMF 模型上评估 gFID（越低越好），并验证跨生成器泛化性。

| 模型与配置 | iMF-B/2 (w/o CFG / w/ CFG) | iMF-M/2 (w/o CFG / w/ CFG) | iMF-L/2 (w/o CFG / w/ CFG) | iMF-XL/2 (w/o CFG / w/ CFG) |
|---|---|---|---|---|
| 基线 (w/o DA) | 16.58 / 3.37 | 11.92 / 2.27 | 9.28 / 1.86 | 9.78 / 1.73 |
| DA w/o CFG (10 ep.) | **12.21** / 2.90 | **9.52** / 2.12 | **7.34** / 1.65 | **7.47** / 1.56 |
| CFG-aware DA (1 ep.) | - / **2.81** | - / **1.98** | - / **1.58** | - / **1.50** |

在跨生成器泛化实验中，同样的 1-epoch CFG-aware DA 将从头训练的 1-NFE **MeanFlow-XL/2** 的 gFID 从 3.43 降至 **2.96**，将蒸馏式 1-NFE **DMF-XL/2+** 的 gFID 从 2.16 降至 **1.90**；在所有 1-NFE 模型中，iMF-XL/2 + DA 以 1.50 的 gFID 取得最佳成绩（且 OpenAI 评测协议下趋势完全一致，iMF-XL/2 w/ CFG 从 1.80 降至 1.61）。

### 消融实验

**适配噪声水平敏感性（OpenAI 评测协议，固定 $\eta_t$，无 CFG）**：下表展示了不同固定噪声水平对 gFID 与标准重建 rFID 的影响（`η_t=0.0‡` 为未适配基线）。

| 适配噪声水平 $\eta_t$ | iMF-B/2 gFID (↓) | iMF-XL/2 gFID (↓) | iMF-B/2 rFID (↓) | iMF-XL/2 rFID (↓) | 说明 |
|---|---|---|---|---|---|
| 未适配基线 ($\eta_t=0.0^\ddagger$) | 16.41 | 9.41 | 0.73 | 0.73 | 原始冻结 SD-VAE 解码器 |
| $\eta_t=0.0$（仅用 $z_e$ 微调） | 15.27 | 8.82 | **0.58** | 0.62 | 仅提升重建，对生成收益有限 |
| $\eta_t=0.2$ | 13.50 | 8.03 | 0.71 | 0.64 | 开始暴露于生成态分布，gFID 明显下降 |
| $\eta_t=0.4$ | 12.08 | 7.24 | 0.94 | 0.74 | 处于生成感知与原图对应的高效平衡区 |
| $\eta_t=0.5$ | **11.58** | **7.19** | 1.20 | 0.89 | 固定噪声下四档规模均达最优无 CFG gFID |
| $\eta_t=0.6$ | 11.88 | 7.40 | 1.81 | 1.21 | 噪声过大导致原图对应变弱，gFID 回升且 rFID 恶化 |

### 关键发现
- **噪声水平存在清晰的“生成感知 vs. 原图对应”权衡**：$\eta_t$ 过小时解码器仍主要面对编码器分布 $\mathcal{P}_e$，对生成改善有限；$\eta_t$ 超过 0.5 后源图像结构对应关系迅速瓦解，成对像素/LPIPS 监督变噪声，导致 gFID 反弹。在固定噪声下 $\eta_t=0.5$ 取得最佳无 CFG gFID，而均匀采样 $[0.25, 0.45]$ 在多规模与 CFG 场景下稳健有效。
- **1-epoch CFG-aware DA 效率极高**：在构造 GAR 潜变量时对齐推理端的 CFG 分布后，仅需 1 个 epoch 即可在所有 4 个 iMF 规模上全面超越 10-epoch 的无 CFG DA，且 3 个随机种子重复实验的标准差极小（例如 iMF-XL/2 w/ CFG 为 $1.73\pm 0.03$ vs. 基线 $1.81\pm 0.03$）。
- **跨分词器鲁棒性与计算开销**：在 14 个分词器（含 RAE）上的留一法（leave-one-out）检验中，$\eta_t=0.8$ 时任意剔除一个分词器后 SRCC 均稳定保持在 0.99（无 CFG）和 0.96–0.97（有 CFG）；而在混合 SiT-B/XL 设定下，iFID 的 SRCC 跌至 0.70–0.77，GAR-FID 仍高达 0.95–0.99。计算开销方面，在 250 步 REPAE-VAE 上，$\eta_t=0.8$ 的 GAR-FID 耗时约 4.545 小时，约为完整 gFID（5.570 小时）的 82%。
- **重建与生成的显式取舍**：在 iMF-B/2 上的重建评测（Table 14）表明，DA 会略微降低标准重建质量（$\eta_t=0$ 时 PSNR 27.64→26.72、rFID 0.73→0.85），但在生成相关区间（$\eta_t \ge 0.3$）大幅改善感知质量（如 $\eta_t=0.5$ 时 GAR-FID 从 4.38 降至 3.10）；且适配后不同规模模型对应的 rFID 开始与 gFID 同向变化。

## 亮点与洞察
- **用“分布偏移 + 解码器放大效应”给出简洁统一的解释**：没有停留在“rFID 和 gFID 不相关”的经验吐槽，而是用 Latent-FD、解码器逐层 LDA（AUC 0.999）和 Lipschitz 上界清晰揭示了问题根源，逻辑闭环非常扎实。
- **一条轨迹同时解决“诊断”与“改进”**：最巧妙的地方在于发现 GAR 轨迹的不同噪声区间恰好对应不同用途——高噪声区间（$\eta_t \approx 0.8$）贴近生成分布适合做诊断代理，中等噪声区间（$\eta_t \in [0.25, 0.45]$）兼顾生成分布与原图成对监督适合微调解码器，无需设计任何复杂的无监督分布对齐损失。
- **零推理开销的后训练范式，易于迁移**：仅更新冻结管线中的解码器即可在 1-NFE 生成模型上获得显著 gFID 提升，且 1-epoch CFG-aware 适配成本极低；这一思路可直接迁移到视频潜在生成（如视频 VAE 解码器适配）、音频扩散声码器微调以及高分辨率文生图模型的后训练阶段。

## 局限与展望
- **适用范式尚局限于连续扩散/流匹配模型**：实验仅覆盖连续潜空间的扩散与流匹配模型（SiT、iMF、MeanFlow、DMF），尚未在自回归（AR）或离散掩码潜变量生成器上验证分布偏移与 GAR 轨迹的适用性。
- **跨分词器的潜空间不可直接比对，理论依赖较强假设**：Latent-FD 只能在固定分词器的共享潜空间内直接横向比较；Proposition 1 的上界依赖潜分布高斯假设与全局 Lipschitz 常数，实际关联链仍以经验观察为主。
- **GAR-FID 的评测开销仍依赖生成器前向计算**：与无需生成器的 rFID 或 iFID 不同，GAR-FID 在 $\eta_t=0.8$ 时仍需执行大部分去噪步（约占多步模型 gFID 耗时的 82%），且仅适用于已训练好生成器的联合诊断，无法在训练生成器之前单独筛选分词器；未来可探索用轻量代理或单步蒸馏模型加速 GAR 轨迹构建。
- **重建与生成的权衡及噪声区间调参**：DA 会牺牲部分标准重建保真度（rFID 略升），且最优适配噪声区间可能随不同模型家族的噪声调度变化，后续可尝试混合 $\eta_t=0$ 样本或采用自适应噪声课程以兼顾重建与生成。

## 相关工作与启发
- **vs iFID（Xu et al., 2026）**：iFID 同样致力于寻找比 rFID 更贴合 gFID 的评测指标，但它在跨生成器规模的混合评测（SiT-B + SiT-XL）中相关性明显下降（SRCC 降至 0.70–0.77）；本文的 GAR-FID 显式耦合了目标生成器的去噪轨迹，在跨分词器与跨规模混合设定下仍保持 0.95–0.99 的 SRCC，缺点是计算需要调用生成器。
- **vs 表征对齐型分词器（VA-VAE、REPA-E、EQ-VAE、DM-VAE、MAE-TOK）**：这类工作通过在分词器训练阶段引入 DINO 对齐、等变正则或分布匹配来重塑潜空间，使潜变量更易被生成器建模；本文从互补的解码器后训练视角切入，不改动原有编码器和潜空间结构，直接让解码器适应给定生成器的输出分布，二者可以叠加使用。
- **vs 生成器端改进（MeanFlow、iMF、DMF 等）**：这些方法通过流匹配目标、蒸馏或模型缩放来缩小 $\mathcal{P}_g$ 与 $\mathcal{P}_e$ 的差距；本文证明即便在最强的 1-NFE 生成器上，解码器端的分布失配依然是显著瓶颈，1 个 epoch 的解码器适配就能在零推理开销下再进一步压低 gFID。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从潜在分布偏移与解码器放大效应切入，用一条 GAR 轨迹自然统一评测诊断与解码器适配，视角清晰且简洁有力。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 14 种 VAE、SiT-B/XL 混合与留一法验证、4 档 iMF 规模、MeanFlow/DMF 跨模型泛化、双 FID 协议及多维度消融，论证极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定、经验分析、理论直觉与方法导出层层递进，图表清晰，对局限性的讨论也十分坦诚。
- 价值: ⭐⭐⭐⭐⭐ 揭示了被长期忽视的解码器分布适配空间，1-epoch 零推理开销即可显著提升强 1-NFE 模型性能，具有很强的工程复用与研究启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Toward Diffusible High-Dimensional Latent Spaces: A Frequency Perspective](../../CVPR2026/image_generation/toward_diffusible_high-dimensional_latent_spaces_a_frequency_perspective.md)
- [\[ICML 2025\] Hessian Geometry of Latent Space in Generative Models](../../ICML2025/image_generation/hessian_geometry_of_latent_space_in_generative_models.md)
- [\[ICLR 2027\] Purify Before You Align: Improving Representation Alignment for Diffusion Models](purify_before_you_align_improving_representation_alignment_for_diffusion_models.md)
- [\[CVPR 2026\] Evaluating Generative Models via One-Dimensional Code Distributions](../../CVPR2026/image_generation/evaluating_generative_models_via_one-dimensional_code_distributions.md)
- [\[ICLR 2026\] MILR: Improving Multimodal Image Generation via Test-Time Latent Reasoning](../../ICLR2026/image_generation/milr_improving_multimodal_image_generation_via_test-time_latent_reasoning.md)

</div>

<!-- RELATED:END -->
