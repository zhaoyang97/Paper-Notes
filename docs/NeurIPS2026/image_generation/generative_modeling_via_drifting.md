---
title: >-
  [论文解读] Generative Modeling via Drifting
distinctions: [Oral]
description: >-
  [NeurIPS 2026][图像生成][漂移模型] 本文提出漂移模型（Drifting Models），跳出扩散/流动模型在推理端迭代求解的范式，将分布推进过程转移到训练期动态演化，借助反对称漂移场驱动生成样本趋向真实数据平衡态，实现了原生的高质量单步（1-NFE）图像生成。 生成式建模的核心目标是学习一个映射函数…
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "漂移模型"
  - "单步生成"
  - "推进分布演化"
  - "漂移场"
  - "特征空间损失"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/generative_modeling_via_drifting/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/generative_modeling_via_drifting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Generative Modeling via Drifting

**会议**: NeurIPS 2026  
**arXiv**: [2602.04770](https://arxiv.org/abs/2602.04770)  
**OpenReview**: [https://openreview.net/forum?id=FCkkBolf4o](https://openreview.net/forum?id=FCkkBolf4o)  
**代码**: 待确认  
**领域**: 图像生成  
**关键词**: 漂移模型, 单步生成, 推进分布演化, 漂移场, 特征空间损失  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/generative_modeling_via_drifting/](https://papernotes.org/NeurIPS2026/image_generation/generative_modeling_via_drifting/)  

## 一句话总结
本文提出漂移模型（Drifting Models），跳出扩散/流动模型在推理端迭代求解的范式，将分布推进过程转移到训练期动态演化，借助反对称漂移场驱动生成样本趋向真实数据平衡态，实现了原生的高质量单步（1-NFE）图像生成。

## 研究背景与动机
生成式建模的核心目标是学习一个映射函数，使其将简单的先验分布（如高斯分布）推进到复杂的数据分布。当前主流的扩散模型（Diffusion Models）与流匹配（Flow Matching）模型在本质上都采用“推理期迭代分解”哲学：通过将难以一步完成的复杂推进映射，拆解为推理阶段沿微分方程（SDE/ODE）轨迹展开的多步去噪或速度积分链条。尽管蒸馏技术或一致性模型能够在一定程度上压缩采样步数，但其训练依然受制于对多步 ODE/SDE 轨迹的依赖与数值逼近误差。

这种范式长期面临的核心矛盾在于：生成模型为了达到高质量生成，普遍将分布演化的计算开销压在推理阶段（如 50-250 步网络前向评估），而传统的单步生成范式（如 GAN）又面临对抗训练不稳定、模式坍塌等优化难题。既然深度神经网络的参数优化过程（如 SGD 或 AdamW）本身就是逐步迭代的，且优化过程自然对应着生成分布序列在训练时间轴上的动态演化，为何不能直接将分布推进的过程转移到训练期完成，从而在推理阶段恢复纯粹的单步前向推理？

本文的切入角度是打破对时间积分轨迹的路径依赖，将分布匹配直接形式化为动力学系统在样本空间中的漂移与平衡。**核心 idea：将分布推进的演化完全交由训练期优化器承担，构建一个在真实分布与生成分布吻合时自动归零的反对称漂移场（Drifting Field），驱动单步生成器在参数迭代更新中将先验噪声推至数据流形平衡态。**

## 方法详解

### 整体框架
漂移模型不在推理时反复修改同一个噪声样本，而是在训练中反复修改生成器：固定一份噪声，不同训练步的生成器会给出不同输出，因而改变整个生成分布。每步训练先采样正负样本（类别条件下可用训练期无分类器引导改变负样本的构成），再用多尺度特征度量样本间的相似性，通过反对称漂移场算出当前预测该往哪里移动，最后以冻结目标回归更新生成器。推理时只用训练好的 DiT 式生成器做一次前向（1-NFE）；像素版直接输出图像，潜空间版另经 SD-VAE 解码，不使用训练时的特征编码器或漂移场。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}} }%%
flowchart TD
    subgraph TR["训练：每步重算目标"]
        direction TB
        A["噪声、类别、引导强度"] --> G["生成器：当前预测"]
        A -->|类别与引导强度| C["训练期无分类器引导<br/>调节额外负样本权重"]
        G --> C
        R["真实样本"] --> C
        C --> M["多尺度特征度量<br/>预测与正负样本"]
        M --> V["反对称漂移场<br/>正吸引减负排斥"]
        V --> F["冻结目标回归<br/>预测拟合漂移后目标"]
        M -->|预测端| F
        F -.->|更新生成器参数| G
    end
    subgraph INF["推理：仅一次生成器前向"]
        direction TB
        I["噪声、类别、引导强度"] --> J["训练好的生成器"]
        J --> K["图像<br/>潜空间版需 VAE 解码"]
    end
```

### 关键设计

**1. 训练期无分类器引导：在采样负样本时就引入引导**

对类别 $c$，同类真实样本是正样本，当前批次的同类生成样本既是待漂移的预测，也是基础负样本。无分类器引导（classifier-free guidance, CFG）在训练时给负样本池额外加入按权重计入的无条件真实样本，形成混合分布 $\tilde{q}(\cdot|c)=(1-\gamma)q_\theta(\cdot|c)+\gamma p_{\text{data}}(\cdot|\varnothing)$。若这组混合负样本的分布与同类真实分布匹配，解出生成分布可得理想化的外推目标（§3.5，式 15–16）：

$$q_\theta(\cdot|c)=\alpha p_{\text{data}}(\cdot|c)-(\alpha-1)p_{\text{data}}(\cdot|\varnothing),\qquad \alpha=\frac{1}{1-\gamma}\geq 1.$$

这描述的是混合分布匹配时的代数关系，并非任意引导强度下都能精确实现的概率分布。训练时随机采样 $\alpha$，用它设置额外负样本权重，也把它和类别一并输入生成器；推理时直接指定 $\alpha$，不必再分别计算条件与无条件预测。$\alpha=1$ 时不引入无条件样本的作用。

**2. 多尺度特征度量：让相似度体现图像结构**

直接用像素或 VAE 潜变量做距离比较，远离的样本可能几乎都得不到有效的核权重。论文用预训练编码器把当前预测以及正、负样本映射到同一套特征空间。latent-MAE 可直接处理潜变量；若潜空间生成器搭配 MoCo-v2 等像素编码器，训练时须先用 VAE 解码。像素生成版直接在图像上提取特征，可使用 pixel-MAE 和 ConvNeXt-V2 特征。损失分别作用在多尺度空间位置、全局及局部区域的均值和标准差，以及输入的逐通道平方均值上，不需要为每张生成图配一张真实图。

各特征先用批内平均成对距离（除以特征维数的平方根）定标，而不是按全局方差归一化；核温度则按维数的平方根缩放。对基础温度 $\tau\in\{0.02,0.05,0.2\}$ 分别计算漂移，用批内漂移的逐分量均方根定标，再相加作为该特征的目标偏移量（附录 A.5–A.6）。这样既保留不同邻域尺度的信号，也避免绝对幅度较大的特征主导损失。

**3. 反对称漂移场：从正负样本的局部均值差得到移动方向**

对每个待漂移的预测 $\mathbf{x}$，用指数距离核 $k(\mathbf{x},\mathbf{y})=\exp(-\|\mathbf{x}-\mathbf{y}\|/\tau)$ 加权。把指向正样本的局部均值偏移减去指向负样本的局部均值偏移，就既能让预测靠近真实样本，又能抵消生成样本已密集覆盖的区域对预测的拉力。§3.3 的总体形式为：

$$\mathbf{V}_{p,q}(\mathbf{x})=\mathbf{V}^{+}_p(\mathbf{x})-\mathbf{V}^{-}_q(\mathbf{x})=\frac{\mathbb{E}_{\mathbf{y}^+\sim p,\,\mathbf{y}^-\sim q}\!\left[k(\mathbf{x},\mathbf{y}^+)k(\mathbf{x},\mathbf{y}^-)(\mathbf{y}^+-\mathbf{y}^-)\right]}{Z_p(\mathbf{x})Z_q(\mathbf{x})}.$$

其中 $Z_p$ 和 $Z_q$ 分别是两组样本的期望核权重。训练把期望换成批内估计，实际实现沿候选样本和待漂移预测两个方向归一化，并屏蔽预测与自身的配对。交换正负分布会使向量反号，因此 $p=q\Rightarrow\mathbf{V}_{p,q}=\mathbf{0}$；反过来，零漂移本身不能证明分布匹配。§5.1 的二维双峰实验从单峰坍塌初始化恢复了两个模态，但这不是防止模式坍塌的一般性保证。

**4. 冻结目标回归：把漂移向量变成这一轮的监督信号**

训练把预测特征沿漂移方向挪一下，然后对整个目标端停止梯度（stop-gradient），只让预测端去拟合它。记归一化预测特征为 $\tilde{\phi}_j(\mathbf{x})$、归一化后跨温度累加的漂移为 $\tilde{\mathbf{V}}_j$，特征损失为：

$$\mathcal{L}=\sum_j\mathbb{E}\left[\left\|\tilde{\phi}_j(\mathbf{x})-\operatorname{stopgrad}\big(\tilde{\phi}_j(\mathbf{x})+\tilde{\mathbf{V}}_j\big)\right\|^2\right].$$

虽然单项平方残差在数值上等于对应漂移的平方范数，梯度却只经过预测端的特征编码器（如需解码，也经过 VAE 解码器）传至生成器，不通过漂移场或目标端反向传播。优化器更新的是生成器参数，而不是把这张图直接移到目标上；下一步会用更新后的生成器重新采样、重算漂移。这就是训练的不动点迭代，与推理时的采样步数无关。

## 实验关键数据

### 主实验
在 ImageNet 256×256 上，论文以 5 万张生成图像计算 FID。表 5–6 的从头训练对比中，漂移模型 L/2（潜空间）和 L/16（像素空间）都只调用一次生成器，FID 分别为 1.54 和 1.61；L/2 的最佳 FID 在引导强度 $\alpha=1$ 时取得。它们优于论文所列同空间的单步基线，但并不优于所有多步模型（例如潜空间 SiT-XL/2+REPA 的 FID 为 1.42）。潜空间的参数量包含解码器，NFE 只计生成器调用。

| 方法 | 生成空间 | 参数量 | 推理步数 (NFE) | FID ↓ | Inception Score (IS) ↑ |
|---|---|---|---|---|---|
| DiT-XL/2 (Peebles & Xie, 2023) | SD-VAE | 675M+49M | 250×2 | 2.27 | 278.2 |
| SiT-XL/2 (Ma et al., 2024) | SD-VAE | 675M+49M | 250×2 | 2.06 | 270.3 |
| SiT-XL/2+REPA (Yu et al., 2024) | SD-VAE | 675M+49M | 250×2 | 1.42 | 305.7 |
| Shortcut-XL/2 (Frans et al., 2024) | SD-VAE | 675M+49M | 1 | 10.60 | – |
| MeanFlow-XL/2 (Geng et al., 2025a) | SD-VAE | 676M+49M | 1 | 3.43 | – |
| AdvFlow-XL/2 (Lin et al., 2025) | SD-VAE | 673M+49M | 1 | 2.38 | 284.2 |
| iMeanFlow-XL/2 (Geng et al., 2025b) | SD-VAE | 610M+49M | 1 | 1.72 | 282.0 |
| **Drifting Model, B/2 (本文)** | SD-VAE | 133M+49M | **1** | **1.75** | 263.2 |
| **Drifting Model, L/2 (本文)** | SD-VAE | 463M+49M | **1** | **1.54** | 258.9 |
| StyleGAN-XL (Sauer et al., 2022) | Pixel | 166M | 1 | 2.30 | 265.1 |
| GigaGAN (Kang et al., 2023) | Pixel | 569M | 1 | 3.45 | 225.5 |
| EPG-L/16 (Lei et al., 2025) | Pixel | 540M | 1 | 8.82 | – |
| **Drifting Model, L/16 (本文像素版)** | Pixel | 464M | **1** | **1.61** | 307.5 |

### 消融实验
消融实验基于 ImageNet 256×256 上的 B/2 潜空间模型（训练 100 epoch）展开，重点检验反对称性破坏实验与特征空间编码器选择。

| 配置 / 变体 | 漂移场形式 / 编码器结构 | FID ↓ | 说明 |
|---|---|---|---|
| 反对称默认 (Full model) | $\mathbf{V}^+ - \mathbf{V}^-$ | **8.46** | 满足反演对称平衡条件 |
| 1.5× 吸引失衡 | $1.5\mathbf{V}^+ - \mathbf{V}^-$ | 41.05 | 破坏反对称性 |
| 1.5× 排斥失衡 | $\mathbf{V}^+ - 1.5\mathbf{V}^-$ | 46.28 | 破坏反对称性 |
| 2.0× 吸引失衡 | $2.0\mathbf{V}^+ - \mathbf{V}^-$ | 86.16 | 较 1.5× 吸引进一步退化 |
| 纯吸引无排斥 | $\mathbf{V}^+$ | 177.14 | 表 1 中 FID 最差 |
| 编码器: SimCLR (ResNet-50) | 像素空间预训练 (800 ep) | 11.05 | 需经过 VAE 解码器回传梯度 |
| 编码器: MoCo-v2 (ResNet-50) | 像素空间预训练 (800 ep) | 8.41 | 对比自监督特征提供有效引力 |
| 编码器: latent-MAE (宽度 256) | 潜空间自监督 (192 ep) | 8.46 | 潜空间原生特征，避免解码开销 |
| 编码器: latent-MAE (宽度 640) | 潜空间自监督 (1280 ep) | 4.28 | 扩展宽度与训练步数增益显著 |
| 编码器: latent-MAE + 分类微调 | 潜空间 (1280 ep + 3k cls) | **3.36** | 语义强化使核度量更具区分度 |

### 关键发现
- **破坏反对称性会削弱本实验中的分布匹配**：表 1 中，默认 FID 为 8.46，吸引乘以 1.5 后为 41.05，仅保留吸引则为 177.14。这说明该构造对引斥平衡敏感，不是对所有漂移场的收敛证明。
- **更强的特征改善了训练信号**：作者在 ImageNet 上未能训成不使用编码器的版本，推测是距离核无法有效区分样本。表 3 中，加宽并延长预训练的 latent-MAE 使 100 轮生成器训练的 FID 从 8.46 降到 4.28，分类微调后为 3.36。
- **更多同类样本有利于估计漂移**：表 2 中，固定训练轮数和生成批大小 4096，把每类正负样本数同时从 8 增至 64，FID 从 11.82 降到 8.46；同时每批类别数从 512 降到 64，因此这是对采样预算分配的比较。
- **机器人控制结果有升有降**：表 7 的单步漂移策略直接在原始控制表示上计算损失，不用额外的漂移特征编码器。相较 100-NFE Diffusion Policy，BlockPush 第一阶段成功率从 0.36 提升到 0.56，ToolHang（视觉）则从 0.73 降到 0.67。

## 亮点与洞察
- **训练迭代改变分布，推理不沿轨迹积分**：每次参数更新都会改变生成器映射。训练结束后用一次生成器调用得到样本；潜空间版本仍需解码，这不等于端到端只运行一个网络。
- **不用判别器也能构造训练目标**：给定样本和核就能直接计算漂移，不必再训练一个与生成器博弈的网络。代价是训练信号的质量取决于特征距离和批内采样。
- **引导强度成为单步生成器的输入**：引导不再依赖推理时组合两个预测，但更高的引导强度不一定带来更低的 FID；潜空间 L/2 的最佳 FID 出现在 $\alpha=1$。

## 局限与展望
- **零漂移不是通用的分布匹配判据**：反对称性保证 $q=p \Rightarrow \mathbf{V}=\mathbf{0}$，但对任意漂移场，逆命题一般不成立。附录 C.1 为本文的核化构造给出了依赖额外条件的可辨识性论证，并未证明训练必然收敛到目标分布。
- **ImageNet 结果依赖预训练特征提取器**：作者在该基准上未能训成不使用编码器的模型，即使已有 VAE 潜变量也不够；这一局限并未出现在论文的机器人控制实验中。
- **架构与超参仍具广阔优化空间**：核函数形式（目前采用指数欧氏距离）、多尺度特征权重平衡以及非高斯先验噪声的组合方式仍处于初级探索阶段。

## 相关工作与启发
- **与迭代生成的比较**：表 5–6 对照了单步和多步方法。漂移模型不需要轨迹蒸馏，但 NFE 只计生成器调用，不能直接换算成墙钟延迟或训练开销。
- **vs 生成对抗网络 (GANs)**：二者在推理阶段均为单步映射，但 GAN 依靠判别器动态对抗博弈，容易产生梯度消失和模式坍塌；漂移模型利用核化漂移场的解析引斥平衡提供稳定的显式梯度。
- **vs 最大均值差异网络 (MMD / GMMN)**：MMD 仅度量标量分布间距，其反传产生的漂移无法自然引入非线性归一化核；漂移模型构建了独立的向量场视角，天然支持特征自适应归一化与训练期 CFG 机制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 颠覆性地将生成推进转移到训练期动力学，提出极具优雅性的反对称漂移场范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 兼顾图像潜空间、高难度纯像素空间以及机器人控制任务，消融分析深入透彻。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑推导层次清晰，数学推演自洽，动机与机制阐述极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 开辟了扩散/流/GAN 之外第四种极具潜力的单步生成基础范式，影响深远。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Analytical Correction for Subsampling Bias in Drifting Models](https://papernotes.org/NeurIPS2026/image_generation/analytical_correction_for_subsampling_bias_in_drifting_models/)
- [\[NeurIPS 2026\] Fixed-Point Masked Generative Modeling](fixed-point_masked_generative_modeling.md)
- [\[NeurIPS 2026\] Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models](equilibrium_matching_generative_modeling_with_implicit_energy-based_models.md)
- [\[ECCV 2026\] Drift-AR: Single-Step Visual Autoregressive Generation via Anti-Symmetric Drifting](https://papernotes.org/ECCV2026/image_generation/drift-ar_single-step_visual_autoregressive_generation_via_anti-symmetric_driftin/)
- [\[NeurIPS 2026\] Bernoulli Flow Models: Self-Consistent Generative Modeling for Binary Data](https://papernotes.org/NeurIPS2026/image_generation/bernoulli_flow_models_self-consistent_generative_modeling_for_binary_data/)

</div>

<!-- RELATED:END -->
