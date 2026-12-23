---
title: >-
  [论文解读] FeaTok: Feature-Loss Tokenization for Image Generation
description: >-
  [ICLR 2027][图像生成][离散词元化] 本文提出仅以预训练视觉特征重建来塑造离散图像词元的 FeaTok，并将像素解码器与词元学习梯度解耦、引入离散全局词元进行层次化自回归建模，在 ImageNet 256×256 上将最强离散基线的无引导 gFDr6 降低 29%，并以 38× 更低的采样算力超越最强无引导连续基线 RAEv2。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "离散词元化"
  - "特征重建损失"
  - "全局增强自回归生成"
  - "预训练视觉特征"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FeaTok: Feature-Loss Tokenization for Image Generation

**会议**: ICLR 2027  
**arXiv**: [2610.22060](https://arxiv.org/abs/2610.22060)  
**OpenReview**: [https://openreview.net/forum?id=lDmTLLH3lz](https://openreview.net/forum?id=lDmTLLH3lz)  
**论文**: [Project Page](https://featok.github.io/)  
**领域**: 图像生成  
**关键词**: 图像生成, 离散词元化, 特征重建损失, 全局增强自回归生成, 预训练视觉特征  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/](https://papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/)  

## 一句话总结
本文提出仅以预训练视觉特征重建来塑造离散图像词元的 FeaTok，并将像素解码器与词元学习梯度解耦、引入离散全局词元进行层次化自回归建模，在 ImageNet 256×256 上将最强离散基线的无引导 gFDr6 降低 29%，并以 38× 更低的采样算力超越最强无引导连续基线 RAEv2。

## 研究背景与动机
离散自回归图像生成模型与大语言模型共享同一套离散词元接口，不仅天然契合统一多模态建模，在单图采样算力上也比连续扩散模型低一个数量级。然而，离散生成质量同时取决于词元的两个性质：一是表达能力（expressivity），即能否忠实重建图像；二是生成可学习性（generative learnability），即给定算力预算下生成器拟合词元分布的难易程度。现有离散词元器（如 VQGAN、Open-MAGVIT2、BAR、VFMTok2 等）普遍以像素级重建损失为核心目标，哪怕近期工作引入了预训练视觉编码器特征对齐或蒸馏，像素重建依然直接反传梯度并主导词元空间结构。

这种做法背后的核心矛盾在于，像素重建会优先保留高频、高方差的局部纹理细节，反而破坏有利于感知与分布建模的高层语义与空间结构；而在自监督表示学习中，特征空间预测目标（如对比学习 SigLIP 与自蒸馏 DINO）已被证明比像素重建（如 MAE）能学到更有结构的表征，连续生成领域的 RAE 与 RAEv2 也验证了这类特征对生成的显著收益。如果像素重建损失本身会干扰词元的生成可学习性，那么在面向生成的离散词元器训练中，像素损失究竟是不是必需的？

本文顺着这一问题彻底解耦了「离散表示学习」与「像素图像渲染」两个职责：让词元完全由预训练视觉特征的重建目标来塑造，同时额外离散化编码器的全局表征以提供整图级上下文。**核心 idea：用多层归一化的预训练视觉特征重建损失单独训练编码器、量化器与特征解码器，对像素解码器输入施加梯度截断（stop-gradient）使其只负责渲染而不反传影响词元分布，并在自回归生成中先采样离散全局词元再条件生成局部 patch 词元。**

## 方法详解

### 整体框架
FeaTok 将离散图像词元器拆分为「特征学习分支」与「像素渲染分支」，并在下游采用全局增强的自回归生成器。训练阶段，输入图像同时送入可训练编码器 $E$ 与同源初始化的冻结编码器 $\hat{E}$；编码器输出全局特征与 $N$ 个 patch 特征，经由两个独立量化器映射为离散全局词元与 patch 词元。特征解码器联合接收两类词元，重建冻结编码器的多层融合特征目标并反传梯度塑造词元空间；像素解码器则仅接收经梯度截断后的 patch 词元来重建原图，确保像素损失不参与词元塑造。推理阶段，自回归生成器给定类别或文本条件后，先采样全局词元，再以其为上下文逐位置生成 patch 词元，最后交由像素解码器渲染出图像。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像 x"] --> B["可训练编码器 E +<br/>FSQ 量化器 Q_global / Q_patch"]
    A --> C["多层归一化预训练特征目标<br/>冻结编码器 4 层均值 y"]
    B --> D["纯特征重建驱动的离散词元化<br/>D_feat 重建 y + 编码器 L2 正则"]
    C --> D
    B -->|"stop-gradient (sg)"| E["像素解码器 D_pix<br/>仅训练渲染，不回传词元"]
    B -->|"固定词元器"| F["全局增强自回归生成<br/>先采 z_global 再采 z_1:N"]
    F --> E
    E --> G["生成图像"]
```

### 关键设计

**1. 多层归一化预训练特征目标：兼顾底层视觉细节与高层语义结构**

论文首先明确界定了「预训练视觉特征」的范围：仅包含在特征空间中通过自监督学习得到的视觉编码器（如语言-图像对比学习的 SigLIP/SigLIP2、自蒸馏的 DINOv2/DINOv3），明确排除以像素重建预训练的 MAE——消融实验表明 MAE 特征在任何监督下生成效果都很差。如果只用冻结编码器的最后一层作为重建目标，虽然语义强但会丢失纹理细节；只用第一层则又退化回偏局部的表征，不利于生成建模。

为此，FeaTok 借鉴 RAEv2 的发现，从冻结编码器 $\hat{E}$ 中均匀抽取 4 个网络层 $\mathcal{K}$，先对每一层的 patch 特征各自做 LayerNorm 归一化以消除跨层尺度差异，再取平均作为 patch 特征重建目标：

$$y_{1:N}(x) = \frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} \operatorname{LN}_{k}\!\left(\hat{E}^{(k)}(x)_{1:N}\right)$$

全局特征目标 $y_{\mathrm{global}}$ 则直接取冻结编码器最后一层的全局表征（DINO 系列的 CLS token 或 SigLIP 系列的全局池化 token）。这种多层融合目标在保留足够图像细节（表达能力）的同时，赋予离散词元更强的语义与空间相关性（生成可学习性），在四个测试编码器上均一致优于单层首层或末层目标。

**2. 纯特征重建驱动的离散词元化：彻底切断像素损失对词元空间的干扰**

传统混合式词元器（如 BAR、VFMTok2、Gigatok）虽然引入了特征对齐或语义正则，但仍以像素重建损失作为主损失直接更新编码器与量化器。FeaTok 通过实验指出，像素梯度会削弱相邻 patch 词元之间的空间统计依赖性，从而拉低生成质量。

具体实现上，编码器输出经输入投影后通过有限标量量化（FSQ，256×256 分辨率下每个词元 16 bit 即词表大小 $2^{16}=65536$，512×512 下为 10 bit 即 $1024$）得到离散编码，并借助直通估计器（straight-through estimator）把特征解码器 $D_{\mathrm{feat}}$ 的梯度传回编码器和输入投影。特征损失 $\mathcal{L}_{\mathrm{feat}}$ 同时结合 $\ell_1$、$\ell_2$ 与余弦距离，并辅以可训练编码器与冻结编码器末层特征之间的 $\ell_2$ 语义保持正则 $\mathcal{L}_{\mathrm{reg}}$。与此同时，像素解码器 $D_{\mathrm{pix}}$ 与其专属输出投影只接收经过 `stop-gradient` 截断的 patch 词元，由常规像素、感知（LPIPS + ConvNeXt）、Gram、对抗与解码器特征对齐损失联合训练。这样既保留了端到端同步训练出高质量渲染解码器的便利，又保证离散词元的分布完全由特征目标决定。

**3. 全局增强自回归生成：显式离散化全局上下文以降低局部预测难度**

以像素重建为目标的词元器通常忽略编码器的全局表征，因为像素重建只作用于空间 patch，无法给全局词元提供直接监督。改为特征重建后，FeaTok 自然地为全局特征引入独立量化器 $Q_{\mathrm{global}}$，将其量化为同样位宽的离散全局词元 $z_{\mathrm{global}}$，并和 patch 词元一起输入 $D_{\mathrm{feat}}$ 接受直接的特征重建监督（像素解码器仍只用 patch 词元以保证对比公平）。

在自回归生成阶段，模型将外部条件（类别标签或文本嵌入）$c$ 与离散全局词元联合建模，把序列概率分解为先生成整图语义骨架、再逐 patch 填充细节的两级过程：

$$p_{\phi}(z_{\mathrm{global}}, z_{1:N} \mid c) = p_{\phi}(z_{\mathrm{global}} \mid c) \prod_{i=1}^{N} p_{\phi}(z_{i} \mid z_{\mathrm{global}}, z_{<i}, c)$$

生成器复用 BAR 的自回归主干与轻量级掩码比特建模头（masked bit modeling head），避免直接预测 65,536 维超大 softmax 词表，而是分步揭晓每个词元内部的二进制位；训练时对条件做 10% dropout（60% 同时丢弃类别与全局条件、20% 仅丢类别、20% 仅丢全局），使推理期既能独立采样全局词元，又能灵活施加无分类器引导（CFG）。

### 损失函数 / 训练策略
词元器与像素解码器联合训练的总目标为：

$$\mathcal{L}_{\mathrm{FeaTok}} = \mathbb{E}_{x}\!\left[\mathcal{L}_{\mathrm{feat}}\!\left(D_{\mathrm{feat}}(z), y\right) + \lambda_{\mathrm{reg}}\mathcal{L}_{\mathrm{reg}}(h, \hat{h}) + \lambda_{\mathrm{pix}}\mathcal{L}_{\mathrm{pix}}\!\left(D_{\mathrm{pix}}(\mathrm{sg}(z_{1:N})), x\right)\right]$$

其中 $z=(z_{\mathrm{global}}, z_{1:N})$，前两项更新编码器、量化器与特征解码器，$\mathcal{L}_{\mathrm{feat}}$ 中 $\ell_1/\ell_2/\text{cosine}$ 权重均为 1.0，$\lambda_{\mathrm{reg}}$ 对 DINOv2 取 0.5、其余编码器取 0.25；第三项权重 $\lambda_{\mathrm{pix}}=1.0$，因 `sg` 截断仅更新像素解码器（20 epoch 后引入基于冻结 DINO ViT-S/8 的对抗损失）。词元器在 ImageNet-1k 上用 AdamW 训练 40 epoch（200K 步，batch size 256，编码器学习率为基础学习率 $10^{-4}$ 的 $0.1\times$，EMA 衰减 0.999）。

词元器冻结后，自回归生成器用掩码比特交叉熵损失训练，总目标按权重 $\lambda_{\mathrm{global}}$ 与 $\lambda_{\mathrm{patch}}=1-\lambda_{\mathrm{global}}$ 组合全局与 patch 词元的位级交叉熵（可见位权重 $\eta=0.1$）。256×256 生成器（BAR-B 0.4B / BAR-L 1.1B）训练 400 epoch（batch size 2048），采用随机顺序到光栅顺序的退火策略；512×512 生成器训练 200 epoch（1024 个 10-bit patch 词元）。文生图扩展直接复用在 ImageNet-1k 上训练好的 FeaTok-SigLIP2 词元器，接入 Qwen3-0.6B 文本嵌入，在 BLIP-3o 数据集上预训练 75K 步（batch size 2048）并在 BLIP-3o-60K 上仅微调 500 步。

## 实验关键数据

### 主实验
论文采用多特征空间均值 Fréchet 距离比 **gFDr6**（覆盖 Inception-v3、ConvNeXt V2、DINOv2、MAE、SigLIP2、CLIP 六个特征空间，比单一 Inception gFID 更贴合人类感知）作为核心指标。在 ImageNet-1k 256×256 上，FeaTok 全面刷新离散模型 SOTA，且在无引导设置下以 38× 更低算力超越最强连续模型 RAEv2：

| 模型（ImageNet 256×256） | 类型 | 参数量 | 无引导 TFLOPs | 无引导 gFDr6 ↓ | 有引导 gFDr6 ↓ |
|---|---|---|---|---|---|
| VAR-d30 | 像素离散 | 2.0B | 2.29 | 12.14 | 6.75 |
| LlamaGen-3B | 像素离散 | 3.1B | 4.18 | 13.70 | 5.97 |
| VFMTok2-XXL | 混合离散 | 1.4B | 1.09 | 4.38 | 4.37 |
| BAR-L | 混合离散 | 1.1B | 1.14 | 4.57 | 4.11 |
| RAE-XL | 特征连续 | 839M | 15.59 | 4.32 | 3.26 |
| RAEv2-XL（100 步） | 特征连续 | 875M | 47.72 | 3.95 | **2.17** |
| RAEv2-XL（6 步，近算力） | 特征连续 | 875M | 3.07 | 8.49 | 3.43 |
| **FeaTok-B-DINOv3** | 特征离散 | 0.4B | **0.71** | 3.58 | 3.39 |
| **FeaTok-L-SigLIP2** | 特征离散 | 1.1B | 1.27 | 3.45 | 3.27 |
| **FeaTok-L-DINOv2** | 特征离散 | 1.1B | 1.27 | 3.47 | 3.20 |
| **FeaTok-L-DINOv3** | 特征离散 | 1.1B | 1.27 | **3.13** | 3.08 |

在更高分辨率的 **ImageNet-1k 512×512** 与 **文生图（T2I）** 任务上，FeaTok 优势进一步扩大：

| 任务与模型 | 指标 1 | 指标 2 | 指标 3 | 说明 |
|---|---|---|---|---|
| ImageNet 512：BAR-L | 无引导 gFDr6: 3.82 | 有引导 gFDr6: 2.94 | — | 混合离散基线 |
| ImageNet 512：RAE-XL | 无引导 gFDr6: 3.03 | 有引导 gFDr6: 2.13 | — | 连续特征基线 |
| **ImageNet 512：FeaTok-L-DINOv3** | 无引导 gFDr6: **2.17** | 有引导 gFDr6: **1.80** | — | 较 BAR-L 降 43% / 39% |
| T2I 微调后：RAEv2（~3K 步） | GenEval: 0.827 | GenAI: 0.680 | DPG: 82.3 | 连续特征基线 |
| T2I 微调后：BAR（~3K 步） | GenEval: 0.817 | GenAI: 0.688 | DPG: 81.7 | 混合离散基线 |
| **T2I 微调后：FeaTok（500 步）** | GenEval: **0.837** | GenAI: **0.698** | DPG: **83.4** | 复用 ImageNet 词元器 |

### 消融实验
在 ImageNet 256×256 上固定 BAR-B 生成器与无引导采样配置（温度 2.0、位分组 `[4,4,4,4]`，50K 样本），横向对比监督目标、全局词元与特征深度（表内为 `rFID / gFID`，越低越好）：

| 词元器目标 | 生成器类型 | SigLIP | SigLIP2 | DINOv2 | DINOv3 |
|---|---|---|---|---|---|
| pixel | patch-only | 1.40 / 1.88 | 1.16 / 1.68 | 0.85 / 1.76 | 0.72 / 2.92 |
| pixel + feature | patch-only | 1.26 / 1.74 | 1.08 / 1.74 | 0.83 / 1.72 | 0.73 / 1.98 |
| feature（4 层均值） | patch-only | 1.01 / 1.70 | 0.92 / 1.80 | 0.93 / 1.63 | 0.99 / 1.48 |
| pixel + feature | global-augmented | 1.26 / 1.77 | 1.08 / 1.65 | 0.83 / 1.60 | 0.73 / 1.67 |
| first layer | global-augmented | 0.93 / 2.50 | 1.03 / 1.85 | 1.26 / 1.69 | 1.03 / 1.42 |
| last layer | global-augmented | 1.56 / 1.81 | 1.57 / 1.75 | 1.65 / 1.65 | 1.26 / 1.43 |
| **feature（FeaTok）** | **global-augmented** | **1.01 / 1.61** | **0.92 / 1.62** | **0.93 / 1.51** | **0.99 / 1.39** |

### 关键发现
- **去除像素梯度显著改善生成与空间结构**：在 SigLIP、DINOv2、DINOv3 上，仅用特征监督在 patch-only 阶段就明显优于纯像素和混合监督（DINOv3 无引导 gFID 从 2.92 骤降至 1.48），且相邻 patch 词元间的位级互信息显著提升；SigLIP2 因预训练含文本解码器（生成图像/区域描述）在 patch-only 下略逊，但加入全局词元后反超像素基线。
- **重建保真度与生成质量存在明确权衡**：纯特征监督使四类编码器的 PSNR/SSIM 均明显下降（如 DINOv3 PSNR 从 20.61 降至 17.45），但分布级重建指标 rFDr6 在 3/4 编码器上反而变好，且下游生成 gFDr6 与人类偏好奖励（PickScore、HPSv2、HPSv3）均大幅领先。
- **离散空间线性可分性不代表生成可学习性**：附录诊断显示，线性探针分类准确率与下游 gFID 并不一致（SigLIP/DINOv2 上特征监督降低探针精度却提升生成），而相邻 patch 词元的空间依赖性更能预测生成表现。
- **端到端吞吐优势突出**：在单卡 L40S（bf16）上，FeaTok-L 峰值吞吐达 15.35 img/s（无引导）与 7.75 img/s（有引导），分别是 100 步 RAEv2（1.89 / 1.85 img/s）的 8.1× 与 4.2×；在约 2–3 TFLOPs 匹配算力下，FeaTok 也大幅领先 6 步 RAEv2 与各类单步流模型（Drift、iMF、pMF）。

## 亮点与洞察
- **用极简的 `stop-gradient` 解耦表示与渲染**：仅通过切断像素解码器输入的梯度，就把「学好词元分布」与「画好像素图像」两个互相掣肘的目标彻底分开，证明像素重建损失并非高质量离散图像词元器的必要条件。
- **为「为什么特征监督更利于生成」提供了结构化证据**：通过相邻 patch 二进制位互信息与线性探针的对照诊断，指出生成可学习性更依赖于词元的局部空间统计依赖，而非传统意义上的线性语义可分性或单图 PSNR。
- **无需奖励微调即赢得人类偏好模型**：未做任何 RLHF 或奖励优化，FeaTok 在 PickScore、HPSv2 与 HPSv3 上同时高于所有离散与连续基线且最接近真实训练集分布，显示出特征空间离散词元在视觉自然度上的天然优势。
- **可迁移至统一多模态与视频生成**：多层特征重建 + 独立全局词元 + 梯度解耦解码器的范式几乎不绑定特定量化器或生成器，可直接迁移到视频词元化（如帧级/片段级全局词元）以及统一理解-生成多模态大模型的视觉词表设计中。

## 局限与展望
- **逐像素保真度下降**：由于放弃了像素梯度，FeaTok 在 PSNR 和 SSIM 上明显低于像素监督词元器，这意味着在需要严格逐像素还原的图像编辑、局部重绘或高保真压缩场景下可能不如传统 VQ/VAE 词元器。
- **有引导极限质量仍落后于高算力连续模型**：在 ImageNet 256×256 上，当不限制采样算力时，有引导 FeaTok-L-DINOv3（gFDr6 3.08）仍明显逊于 100 步的 RAEv2-XL（2.17），且 FeaTok 引导带来的增益远小于连续扩散模型（3.13 → 3.08）。
- **依赖冻结预训练特征质量与超参敏感性**：方法高度依赖特征预测型 SSL 编码器（对 MAE 失效），且不同编码器的全局损失权重 $\lambda_{\mathrm{global}}$（从 $1/257$ 到 $0.5$）与双分支采样温度/位分组仍需针对性调节；未来可探索自适应特征层加权与统一多模态理解-生成联合评测。

## 相关工作与启发
- **vs BAR / VFMTok2 / Gigatok**：它们均采用像素重建叠加特征对齐/蒸馏的混合监督；FeaTok 直接复用 BAR 的量化器与生成器主干，证明去掉像素梯度并加入全局词元即可在 256/512 分辨率与 T2I 上全面反超。
- **vs RAE / RAEv2**：两者都将预训练特征预测型 SSL 表征引入图像生成，但 RAE/RAEv2 在连续特征空间做多步扩散，采样代价高昂；FeaTok 将这一思想落到离散自回归范式，在无引导及低算力区间建立了更优的质量-算力帕累托前沿。
- **vs Wang et al. (2024) / TA-Tok**：早期工作曾尝试用特征重建训练离散词元，但多限于单层特征或仍依赖像素训练的 VQ/潜空间做最终解码；FeaTok 通过四层归一化融合、离散全局词元以及同构的梯度截断像素解码器，首次在现代大词表与高分辨率基准上验证了纯特征离散词元的 SOTA 潜力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 思想简洁锋利，用梯度解耦与全局词元把纯特征离散词元化推到了 SOTA 高度。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 类 SSL 编码器+MAE 反例、256/512 分辨率、T2I、人类偏好奖励、算力/吞吐与空间依赖诊断，非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、定义严谨（如 Def. 1 与 gFDr6 讨论），主文与附录细节完整自洽。
- 价值: ⭐⭐⭐⭐⭐ 为统一多模态大模型与高效离散图像生成指明了去像素化词元训练的新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Language-Guided Image Tokenization for Generation](../../CVPR2025/image_generation/language-guided_image_tokenization_for_generation.md)
- [\[CVPR 2026\] MacTok: Robust Continuous Tokenization for Image Generation](../../CVPR2026/image_generation/mactok_robust_continuous_tokenization_for_image_generation.md)
- [\[ICLR 2026\] Condition Errors Refinement in Autoregressive Image Generation with Diffusion Loss](../../ICLR2026/image_generation/condition_errors_refinement_in_autoregressive_image_generation_with_diffusion_lo.md)
- [\[CVPR 2026\] Spherical Leech Quantization for Visual Tokenization and Generation](../../CVPR2026/image_generation/spherical_leech_quantization_for_visual_tokenization_and_generation.md)
- [\[NeurIPS 2026\] Representation Fréchet Loss for Visual Generation](../../NeurIPS2026/image_generation/representation_fréchet_loss_for_visual_generation.md)

</div>

<!-- RELATED:END -->
