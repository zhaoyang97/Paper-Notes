---
title: >-
  [论文解读] AffineTok: Semantic Affine Consistency for Diffusion-Friendly Visual Tokenizer
description: >-
  [ICLR 2027][图像生成][视觉分词器] 本文提出语义仿射一致性（SAC）这一被现有视觉分词器忽视的关键条件，设计了免下游训练的诊断指标 $\mathcal{M}_{\mathrm{SAC}}$ 以及仅限训练期的 GSCT 与 PMSA 模块构建 AffineTok，在 ImageNet 256×256 上将 20 epoch 的 gFID 降低 26%，最终达到无 CFG 1.21、有 CFG 1.10 的 SOTA 生成质量。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "视觉分词器"
  - "潜在扩散模型"
  - "语义仿射一致性"
  - "表示对齐"
  - "后验均值估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AffineTok: Semantic Affine Consistency for Diffusion-Friendly Visual Tokenizer

**会议**: ICLR 2027  
**arXiv**: [2608.23864](https://arxiv.org/abs/2608.23864)  
**OpenReview**: [https://openreview.net/forum?id=Z61ILDDhQ1](https://openreview.net/forum?id=Z61ILDDhQ1)  
**论文**: [Project Page](https://michaelyu781.github.io/AffineTok-site/)  
**领域**: 图像生成  
**关键词**: 视觉分词器, 潜在扩散模型, 语义仿射一致性, 表示对齐, 后验均值估计  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer/](https://papernotes.org/ICLR2027/image_generation/affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer/)  

## 一句话总结
本文提出语义仿射一致性（SAC）这一被现有视觉分词器忽视的关键条件，设计了免下游训练的诊断指标 $\mathcal{M}_{\mathrm{SAC}}$ 以及仅限训练期的 GSCT 与 PMSA 模块构建 AffineTok，在 ImageNet 256×256 上将 20 epoch 的 gFID 降低 26%，最终达到无 CFG 1.21、有 CFG 1.10 的 SOTA 生成质量。

## 研究背景与动机
在潜在扩散模型（LDM）中，视觉分词器远不止是像素压缩器，它直接决定了下游去噪任务所要学习的潜在空间几何。近期研究（如 VA-VAE、EQ-VAE、SSVAE、RecTok、Send-VAE 等）逐步跳出纯重建目标，尝试将冻结视觉基础模型（VFM）的语义特征注入干净潜变量或加噪潜变量，希望让语义在潜在空间中更易获取，从而提升分词器的「可扩散性」（diffusability）。

然而，现有方法在语义监督路径上存在一个被忽视的错位。扩散去噪在均方误差下的贝叶斯最优输出是干净潜变量的后验均值，最终生成图像的语义是由该后验均值经过解码器还原后再提取的，即「平均潜变量的语义」；但 RecTok、Send-VAE 等方法是用投影头直接从加噪潜变量预测干净图像语义，均方损失下其最优解对应的是「干净图像语义的平均」。由于解码器与 VFM 复合而成的语义映射高度非线性，求平均与语义解码并不满足交换律，因此即便直接从加噪潜变量预测语义的误差很小，解码后验均值得到的图像仍可能出现严重语义偏离。

为了弥合这一鸿沟，作者从去噪的语义恢复误差出发做了精确正交分解，指出上述两类语义预测之间的差异正是现有训练目标完全遗漏的误差项，并将其一致性定义为语义仿射一致性（Semantic Affine Consistency, SAC）。**核心 idea：将 SAC 转化为无需训练下游扩散模型的分词器侧诊断指标 $\mathcal{M}_{\mathrm{SAC}}$，并通过仅在分词器训练阶段启用的全局语义协调 Token（GSCT）与后验均值语义对齐（PMSA），在不改动下游扩散接口的前提下显式约束后验均值路径的语义恢复。**

## 方法详解

### 整体框架
给定输入图像 $X$、编码器 $E$、解码器 $D$ 与冻结视觉基础模型 $\phi$，干净潜变量为 $z_0 = E(X)$，图像语义为 $Y_X = \phi(X)$，加噪潜变量为 $z_t = (1-t)z_0 + t\epsilon$。扩散模型在均方去噪损失下的最优干净潜变量预测为后验均值 $m_{z_0}(z_t, t) = \mathbb{E}[z_0 \mid z_t, t]$，其解码语义为 $Y_{m_{z_0}}(z_t, t) = \phi \circ D(m_{z_0}(z_t, t))$；而直接从加噪潜变量预测语义的最优解为条件均值 $Y_{z_t}(z_t, t) = \mathbb{E}[Y_X \mid z_t, t]$。论文证明语义恢复误差可以精确正交分解为两项：

$$\mathcal{E}_{\mathrm{sem}}(z_t, t) = \mathbb{E}\!\left[\|Y_X - Y_{z_t}(z_t, t)\|_2^2 \mid z_t, t\right] + \left\|Y_{z_t}(z_t, t) - Y_{m_{z_0}}(z_t, t)\right\|_2^2$$

其中第一项反映加噪潜变量本身携带语义信息不足带来的不确定性，已被现有加噪语义对齐损失约束；第二项则是此前被遗漏的 SAC 误差，当且仅当 $\phi \circ D(\mathbb{E}[z_0 \mid z_t, t]) = \mathbb{E}[\phi \circ D(z_0) \mid z_t, t]$ 时为零。围绕这一分解，AffineTok 在保留 RecTok 基础重建与噪声语义对齐框架的同时，在训练期引入 GSCT 统一跨图像的语义坐标，并引入 PMSA 直接监督后验均值路径的语义；训练结束后两个模块全部移除，仅保留干净 patch 潜变量供下游扩散模型使用，同时可用 $\mathcal{M}_{\mathrm{SAC}}$ 在分词器侧评估潜在空间的 SAC 满足程度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    X["输入图像 X"] --> VFM["冻结 VFM 提取语义<br/>全局 [CLS] + Patch 特征"]
    X --> GSCT["全局语义协调 Token（GSCT）<br/>拼接可学习 Token 联合编码<br/>对齐全局 [CLS] 后丢弃"]
    GSCT --> Z0["干净 Patch 潜变量 z_0"]
    Z0 --> ZT["加噪状态 z_t<br/>基础重建与噪声语义对齐"]
    subgraph PMSA["后验均值语义对齐（PMSA）"]
        direction TB
        GP["后验预测器 G_post<br/>由 z_t 估计后验均值"]
        SP["语义投影器 S_post<br/>在 z_0 上校准潜空间语义"]
        LSAC["后验语义监督 L_SAC<br/>反向更新编码器 E"]
        GP --> LSAC
        SP --> LSAC
    end
    Z0 --> SP
    ZT --> GP
    VFM --> LSAC
    VFM --> GSCT
    Z0 --> MSAC["分词器侧 SAC 探测指标（M_SAC）<br/>近邻球面插值解码并分解方向误差"]
    Z0 --> DOWN["下游扩散模型 DiT-XL<br/>仅使用干净 z_0，接口不变"]
```

### 关键设计

**1. 全局语义协调 Token（GSCT）：统一跨图像语义坐标以保证语义平均有意义**

RecTok 等方法通过掩码重建与 VFM 特征对齐促使 patch 潜变量捕获全局语义，但掩码本身缺乏显式的全局协调机制，导致不同图像在潜在空间中组织全局语义的方式可能不一致，使得跨图像潜变量求平均时语义轴相互冲突。为此，AffineTok 在送入编码器的未掩码 patch 序列前拼接一个可学习的全局协调 Token，使其在编码过程中与全部 patch Token 充分交互，共同输出全局 Token 表示与干净 patch 潜变量。

训练期语义投影头同时读取拼接后的完整编码输出，在保留原有 patch 级语义监督的同时，将全局 Token 的预测特征通过余弦距离对齐到冻结 VFM（如 DINOv3）的全局 `[CLS]` 特征（对目标侧施加 stop-gradient）。由于全局 Token 充当了所有图像共享的语义锚点，它从全局视角约束了 patch 潜变量捕获语义的坐标系，显著降低了跨图像语义方向的不一致性。该 Token 在像素解码前即被丢弃，既不增加推理开销，也不改变下游扩散模型的潜变量维度与接口。

**2. 后验均值语义对齐（PMSA）：在潜在空间高效监督后验均值路径的语义恢复**

即便干净潜变量具备一致的语义坐标，若只用 $\mathcal{L}_{\mathrm{sem}}$ 直接监督加噪潜变量，仍无法约束后验均值预测经解码后的语义 $Y_{m_{z_0}}(z_t, t)$。直接优化该路径面临两个工程瓶颈：一是如何从单个加噪样本估计后验均值，二是每步都经过像素解码器与冻结 VFM 会带来高昂计算开销。PMSA 通过引入两个仅限训练期的轻量级模块——后验预测器 $G_{\mathrm{post}}$（4 层 Transformer，隐层维 768）与语义投影器 $S_{\mathrm{post}}$（2 层 Transformer，隐层维 384）——将这一监督完全留在潜在空间内完成。

具体来说，PMSA 将训练解耦为三个互不干扰的参数更新目标：首先利用单样本干净潜变量做均方回归训练 $G_{\mathrm{post}}$，因为均方回归的总体最优解恰好就是后验均值 $\mathbb{E}[z_0 \mid z_t, t]$；其次在干净潜变量 $z_0$ 上用全局与 patch 余弦距离校准 $S_{\mathrm{post}}$，使其在潜在空间内准确近似 $\phi \circ D$ 的语义映射；最后冻结 $G_{\mathrm{post}}$ 与 $S_{\mathrm{post}}$，将组合预测 $S_{\mathrm{post}}(G_{\mathrm{post}}(z_t, t))$ 与真实图像语义 $Y_X$ 对齐，只把梯度回传给分词器编码器 $E$。论文指出，当 $\mathcal{L}_{\mathrm{sem}}$ 已经让 $z_t$ 保留足够语义时，直接以 $Y_X$ 监督后验预测路径即可将其最优点拉向 $Y_{z_t}(z_t, t)$，从而在不调用像素解码器的前提下显式推动 SAC。

**3. 分词器侧 SAC 探测指标（$\mathcal{M}_{\mathrm{SAC}}$）：无需训练扩散模型即可精准预测下游生成质量**

直接计算理论上的 SAC 需要针对每个分词器训练下游扩散模型来估计完整后验分布，代价过高。受 iFID 启发，作者用潜在空间中干净潜变量 $z_0$ 与其最近邻 $z_0^{\mathrm{nn}}$ 的两点球面线性插值（固定 $\alpha = 0.5$）作为局部后验平均的代理点 $z_\alpha = \operatorname{slerp}(z_0, z_0^{\mathrm{nn}}; \alpha)$，比较解码该插值点得到的语义 $Y_\alpha = \phi(D(z_\alpha))$ 与两端点真实语义的线性插值目标之间的偏差。

与单纯计算欧氏距离不同，作者将实际语义位移 $u = Y_\alpha - Y$ 投影到端点语义方向 $d = Y^{\mathrm{nn}} - Y$ 上（投影系数 $\hat{\alpha} = \langle u, d \rangle / \|d\|_2^2$），将误差正交分解为沿语义轴的进度误差 $\delta_{\parallel}$ 与偏离语义轴的方向误差 $\delta_{\perp}$：

$$\delta_{\parallel} = |\hat{\alpha} - \alpha| \cdot \|d\|_2, \qquad \delta_{\perp} = \|u - \hat{\alpha} d\|_2, \qquad \mathcal{M}_{\mathrm{SAC}} = \mathbb{E}_{X, X^{\mathrm{nn}}}\left[\delta_{\parallel} + \delta_{\perp}\right]$$

指标越低意味着潜在空间插值越忠实地保持线性语义过渡。这种平行与正交分解把「语义过渡步幅失准」和「语义跑偏到无关方向」区分开来，使其对下游扩散性能的预测显著优于纯 $\ell_2$ 距离与 iFID。

### 损失函数 / 训练策略
基础分词器沿用 RecTok 架构与训练协议（16× 空间压缩，潜在维度 $d = 128$，冻结 VFM 采用 DINOv3-S），基础目标为 $\mathcal{L}_{\mathrm{tok}} = \mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{sem}} \mathcal{L}_{\mathrm{sem}}$，其中 $\mathcal{L}_{\mathrm{rec}}$ 包含像素重建、LPIPS、GAN 与 KL 损失。总训练目标为：

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{tok}} + \lambda_{\mathrm{GSCT}}\mathcal{L}_{\mathrm{GSCT}} + \lambda_{\mathrm{PMSA}}\mathcal{L}_{\mathrm{PMSA}}$$

其中 $\mathcal{L}_{\mathrm{PMSA}} = \mathcal{L}_{G_{\mathrm{post}}} + \mathcal{L}_{S_{\mathrm{post}}} + \mathcal{L}_{\mathrm{SAC}}$，实验中设 $\lambda_{\mathrm{GSCT}} = \lambda_{\mathrm{PMSA}} = 1$。关键在于 PMSA 内部的三项损失分别更新独立参数集（$\mathcal{L}_{G_{\mathrm{post}}}$ 仅更新 $G_{\mathrm{post}}$，$\mathcal{L}_{S_{\mathrm{post}}}$ 仅更新 $S_{\mathrm{post}}$，$\mathcal{L}_{\mathrm{SAC}}$ 仅更新编码器 $E$），避免辅助网络迎合编码器退化。训练完成后导出标准编码器与解码器，下游使用与 RecTok 完全一致的 $\mathrm{DiT}^{\mathrm{DH}}\text{-XL}$（839M 参数）训练协议。

## 实验关键数据

### 主实验
在 ImageNet 256×256 类别条件图像生成（50K 样本评估）上，AffineTok 与扩散侧改进方法及分词器侧改进方法的对比如下（下游生成器均为 $\mathrm{DiT}^{\mathrm{DH}}\text{-XL}$ 839M 或对应原论文主干）：

| 方法 | 下游 Epochs | 参数量 | 无引导 gFID↓ | 无引导 IS↑ | 有引导 gFID↓ | 有引导 IS↑ |
|------|-------------|--------|--------------|------------|--------------|------------|
| DiT | 1400 | 675M | 9.62 | 121.5 | 2.27 | 278.2 |
| SiT | 1400 | 675M | 8.61 | 131.7 | 2.06 | 270.3 |
| REPA | 800 | 675M | 5.90 | 157.8 | 1.42 | 305.7 |
| VA-VAE | 800 | 675M | 2.17 | 205.6 | 1.35 | 295.3 |
| REPA-E | 800 | 675M | 1.83 | 217.3 | 1.26 | 314.9 |
| RAE | 800 | 839M | 1.51 | 242.9 | 1.13 | 262.6 |
| RecTok（基线） | 20 | 839M | 4.44 | 149.0 | – | – |
| RecTok（基线） | 80 | 839M | 2.09 | 198.6 | 1.48 | 223.8 |
| RecTok（基线） | 600 | 839M | 1.34 | 254.6 | 1.13 | 289.2 |
| **AffineTok（本文）** | **20** | **839M** | **3.28** | **181.3** | – | – |
| **AffineTok（本文）** | **80** | **839M** | **1.86** | **217.6** | – | – |
| **AffineTok（本文）** | **600** | **839M** | **1.21** | **268.4** | **1.10** | **282.7** |

同时，在 14 个公开视觉分词器（SiT-XL）与 13 个分词器（SiT-B）上评估分词器侧诊断指标与下游 gFID 的相关性：

| 分词器侧指标 | SiT-XL Pearson | SiT-XL Spearman | SiT-XL Kendall | SiT-B Pearson | SiT-B Spearman | SiT-B Kendall |
|--------------|----------------|-----------------|----------------|---------------|----------------|---------------|
| iFID | 0.896 | 0.881 | 0.758 | 0.856 | 0.830 | 0.692 |
| $\mathcal{M}_{\mathrm{SAC}_{\ell_2}}$ | 0.933 | 0.943 | 0.846 | 0.896 | 0.874 | 0.744 |
| **$\mathcal{M}_{\mathrm{SAC}}$（本文）** | **0.960** | **0.974** | **0.912** | **0.946** | **0.929** | **0.821** |

### 消融实验
在相同下游模型与 20 epoch 无引导训练协议下，对 GSCT、PMSA 及全局协调 Token 监督目标进行控制变量消融：

| 配置 | gFID↓ | IS↑ | Prec.↑ | Rec.↑ | 说明 |
|------|-------|-----|--------|-------|------|
| RecTok（基线） | 4.44 | 149.0 | 0.79 | 0.57 | 无 GSCT 与 PMSA |
| + GSCT | 3.67 | 168.38 | 0.80 | 0.56 | 单独加入 GSCT，gFID 降 0.77 |
| + PMSA | 3.78 | 162.45 | 0.80 | 0.56 | 单独加入 PMSA，gFID 降 0.66 |
| + GSCT + PMSA（完整模型） | **3.28** | **181.28** | **0.80** | **0.57** | 两者互补，gFID 较基线降 26% |
| GSCT + 4 REG（无监督） | 3.69 | 167.75 | 0.80 | 0.56 | 仅加寄存器 Token 无额外收益 |
| GSCT + 4 REG（DINOv3 REG 监督） | 3.84 | 161.84 | 0.80 | 0.57 | 用寄存器特征监督反而退化 |
| 4 REG 无 GSCT（DINOv3 REG 监督） | 4.06 | 157.55 | 0.80 | 0.57 | 说明核心收益来自全局 `[CLS]` 锚点 |

在分词器自身重建与表示质量方面（ImageNet-1K），AffineTok 相比 RecTok 的 rFID（0.49 vs 0.48）、PSNR（25.83 vs 26.16）、LPIPS（0.1086 vs 0.1016）基本持平，但冻结潜变量的线性探测 Top-1 准确率大幅提升约 10 个百分点（Pooled: 72.63% vs 62.32%，Flat: 68.13% vs 58.22%），$\mathcal{M}_{\mathrm{SAC}}$ 从 52.120 降至 51.495。

### 关键发现
- **GSCT 与 PMSA 机制互补且均直击各自诊断目标**：单独加入 GSCT 或 PMSA 分别将 20 epoch gFID 从 4.44 降至 3.67 与 3.78，二者叠加进一步降至 3.28。定向探测实验（Fig. 5）验证了各自的作用机制：GSCT 将跨划分的类质心语义轴不一致率平均降低 69%，而 GSCT + PMSA 将高噪声下探索去噪器预测的 Top-10 语义检索失误率平均降低 56%。
- **全局 `[CLS]` 锚点而非 Token 数量起决定作用**：表 4 的消融表明，额外加入 4 个无监督寄存器 Token 几乎不改变性能（3.67 → 3.69），而改用 DINOv3 寄存器特征监督甚至导致性能下降（4.06），证实 GSCT 的价值在于提供跨图像统一的全局语义参考坐标。
- **平行与正交误差分解对预测可扩散性至关重要**：仅将 iFID 换为语义空间 $\ell_2$ 误差 $\mathcal{M}_{\mathrm{SAC}_{\ell_2}}$ 就能将 SiT-XL 的 Pearson 相关性从 0.896 提到 0.933；进一步拆分为进度误差 $\delta_{\parallel}$ 与偏离方向误差 $\delta_{\perp}$ 后，相关性跃升至 0.960（Spearman 0.974），跨模型规模（SiT-B / SiT-XL）均保持最优。

## 亮点与洞察
- **精准定位「平均的语义 vs 语义的平均」这一理论盲区**：作者通过三行精确正交分解把扩散语义恢复误差拆成两部分，一眼看穿现有加噪语义对齐（如 RecTok、Send-VAE）只优化了第一项而完全放任第二项（SAC 误差），洞察极为干净且具有普遍指导意义。
- **零推理/下游改动成本的潜在空间代理训练**：PMSA 用两个轻量 Transformer（$G_{\mathrm{post}}$ 与 $S_{\mathrm{post}}$）加分离参数更新，绕过了每步走像素解码器与冻结 VFM 的巨大算力瓶颈；GSCT 与 PMSA 在导出分词器时全部剥离，让下游 DiT 训练零负担享受 26% 的早期收敛加速与更优收敛点。
- **可迁移的设计思路**：SAC 误差分解与 $\mathcal{M}_{\mathrm{SAC}}$ 探测框架不仅适用于图像 VAE/Tokenizer，也可以直接迁移到视频分词器（评估时空潜变量插值的语义一致性）、音频潜扩散分词器，以及用于大批量分词器架构搜索时的低成本早停筛选指标。

## 局限与展望
- **实验仅限于 ImageNet 256×256 类别条件生成**：论文尚未在更高分辨率（如 512×512）、开放域文本到图像（T2I）生成或视频扩散分词器上验证 AffineTok 与 $\mathcal{M}_{\mathrm{SAC}}$ 的泛化性。
- **$\mathcal{M}_{\mathrm{SAC}}$ 依赖最近邻两点插值近似**：用单对最近邻在 $\alpha = 0.5$ 处的球面插值代理全局后验平均，在高噪声阶段（此时后验分布横跨多峰与更大邻域）可能存在近似偏差；探索多点或自适应噪声水平下的 SAC 探针值得跟进。
- **轻微的像素重建指标权衡与训练期额外开销**：虽然 rFID 基本持平（0.48 → 0.49），但 PSNR（26.16 → 25.83）与 LPIPS（0.1016 → 0.1086）略有回落，且分词器训练期需要维护额外的 $G_{\mathrm{post}}$、$S_{\mathrm{post}}$ 与三路分离更新，论文未详细量化分词器训练时间与显存的额外开销。

## 相关工作与启发
- **vs RecTok (Shi et al., 2025/2026)**：RecTok 将 VFM 语义蒸馏到流匹配加噪状态并结合掩码重建，相当于优化了语义恢复误差正交分解中的第一项；AffineTok 直接建立在 RecTok 架构之上，补齐了跨图像语义协调（GSCT）与第二项后验均值语义一致性（PMSA），在不改动下游接口的情况下将 600 epoch 无引导 gFID 从 1.34 降至 1.21。
- **vs iFID (Xu et al., 2026)**：iFID 同样使用最近邻潜变量插值来诊断分词器可扩散性，但它在像素解码分布上计算 FID，侧重局部流形连续性；$\mathcal{M}_{\mathrm{SAC}}$ 则在 VFM 语义空间衡量插值语义的仿射一致性并分解平行/正交误差，与 SiT-XL gFID 的相关性从 0.896 提升至 0.960。
- **vs VA-VAE / Send-VAE**：VA-VAE 仅对干净潜变量做 VFM 对齐，Send-VAE 用非线性映射器对齐加噪潜变量，二者均未约束扩散去噪实际输出的「后验均值潜变量解码语义」；AffineTok 通过显式建模后验均值预测路径填补了这一空白。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从语义恢复误差的精确正交分解引出 SAC，理论切入点极为锐利且直接转化为指标与训练方法。
- 实验充分度: ⭐⭐⭐⭐☆ 在 14 个分词器相关性分析、ImageNet 主实验、模块消融与机制探针上非常扎实，但缺少 T2I 与高分辨率场景验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密紧凑，问题定义、数学推导、探针验证与训练设计环环相扣，几乎没有冗余表述。
- 价值: ⭐⭐⭐⭐⭐ 既提供了免下游训练的高相关分词器评估工具，又给出了不改下游接口即可落地的 SOTA 分词器训练范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] End-to-End Autoregressive Image Generation with 1D Semantic Tokenizer](../../ICML2026/image_generation/end-to-end_autoregressive_image_generation_with_1d_semantic_tokenizer.md)
- [\[CVPR 2026\] MagicFuse: Single Image Fusion for Visual and Semantic Reinforcement](../../CVPR2026/image_generation/magicfuse_single_image_fusion_for_visual_and_semantic_reinforcement.md)
- [\[CVPR 2026\] LacTokGen: Latent Consistency Tokenizer for 1024-pixel Image Generation by 256 Tokens](../../CVPR2026/image_generation/lactokgen_latent_consistency_tokenizer_for_1024-pixel_image_generation_by_256_to.md)
- [\[ECCV 2024\] OMG: Occlusion-friendly Personalized Multi-concept Generation in Diffusion Models](../../ECCV2024/image_generation/omg_occlusion-friendly_personalized_multi-concept_generation_in_diffusion_models.md)
- [\[CVPR 2025\] EvoTok: A Unified Image Tokenizer via Residual Latent Evolution for Visual Understanding and Generation](../../CVPR2025/image_generation/evotok_a_unified_image_tokenizer_via_residual_latent_evolution_for_visual_unders.md)

</div>

<!-- RELATED:END -->
