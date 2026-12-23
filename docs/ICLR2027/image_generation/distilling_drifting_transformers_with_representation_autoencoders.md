---
title: >-
  [论文解读] Distilling Drifting Transformers with Representation Autoencoders
description: >-
  [ICLR 2027][图像生成][表示自编码器] 本文提出 Drift-RAE，利用无需依赖教师 ODE 轨迹的漂移场（Drifting Field）在表示自编码器（RAE）潜空间中直接完成一步生成蒸馏，并结合基于 Diffusion-GAN 视角的三项改进与零额外开销的内部漂移引导（IDG），仅用 16 个 epoch 即在 ImageNet 256×256 上达到 1.48 FID。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "表示自编码器"
  - "漂移模型"
  - "一步生成蒸馏"
  - "流匹配"
  - "内部漂移引导"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Distilling Drifting Transformers with Representation Autoencoders

**会议**: ICLR 2027  
**arXiv**: [2606.15553](https://arxiv.org/abs/2606.15553)  
**OpenReview**: [https://openreview.net/forum?id=OVMrRLGiPf](https://openreview.net/forum?id=OVMrRLGiPf)  
**领域**: 图像生成  
**关键词**: 表示自编码器, 漂移模型, 一步生成蒸馏, 流匹配, 内部漂移引导  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/](https://papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/)  

## 一句话总结
本文提出 Drift-RAE，利用无需依赖教师 ODE 轨迹的漂移场（Drifting Field）在表示自编码器（RAE）潜空间中直接完成一步生成蒸馏，并结合基于 Diffusion-GAN 视角的三项改进与零额外开销的内部漂移引导（IDG），仅用 16 个 epoch 即在 ImageNet 256×256 上达到 1.48 FID。

## 研究背景与动机
表示自编码器（Representation Autoencoders, RAE）用预训练视觉表示模型（如 DINO）及对应解码器替代传统 VAE，在潜空间中保留了更丰富的语义和紧密的类别聚类结构，大幅加速了扩散与流匹配模型的训练并提升了生成质量。然而，RAE 推理仍依赖概率流 ODE 的多步迭代去噪，而社区普遍认为 RAE 难以蒸馏：既有尝试（如 MF-RAE）在 RAE 潜空间中做一步或少步蒸馏时效果不佳且训练不稳定，使 RAE 难以在大规模高效生成场景落地。

这种困境背后的核心矛盾源于潜空间几何特性与常规蒸馏假设的错位。作者对潜空间几何进行了定量测量，发现按类别与空间位置统计时，RAE 潜空间的参与率（PR 为 0.0630 vs SD-VAE 的 0.2068）和谱熵（SE 为 0.2110 vs 0.3781）均显著更低，表现出强烈的各向异性；将各向同性高斯噪声映射到高度各向异性的 RAE 潜空间时，流 ODE 轨迹的曲率比 SD-VAE 大出约两个数量级。常规蒸馏方法（如渐进蒸馏、一致性模型、MeanFlow 等）隐式依赖近似平直的教师去噪轨迹，因此面对高度弯曲的 RAE 轨迹必然失效。另一方面，近期提出的漂移模型（Drifting Models）直接通过正负样本批次间的漂移场拉齐生成分布与真实分布，不依赖任何教师轨迹，但在 SD-VAE 等高度分散的潜空间中需要额外部署一个分类微调过的 MAE 作为特征提取器，否则高维分散样本会导致正样本吸引力在理论上趋于消失（Theorem 1）。

作者敏锐地发现 RAE 与漂移模型恰好形成互补：RAE 的高度语义聚类特征（最近邻距离 NN-d 为 1.0664 vs SD-VAE 的 4.3083，球面 MMD 为 0.07913 vs 0.00576）天然满足漂移场对紧致表征的要求，而预训练 RAE 流模型本身又为生成器提供了优良初始化，两者结合可彻底省去辅助 MAE。**核心 idea：直接在 RAE 潜空间中以预训练流模型初始化一步生成器并用 token 级漂移场进行无轨迹依赖蒸馏，同时从 Diffusion-GAN 视角修正漂移场估计并提出首个面向一步生成的外推式内部漂移引导（IDG）。**

## 方法详解

### 整体框架
Drift-RAE 的目标是将预训练的多步 RAE 流匹配模型（$\text{DiT}^{\text{DH}}$）蒸馏为高质量一步生成器，同时在推理阶段实现几乎零额外成本的引导采样。整体流程以高斯噪声和类别条件作为输入，先由预训练流模型参数化的一步生成器直接输出 RAE 潜空间中的 patch token 序列（附带 CLS token 与寄存器 token）；训练阶段在各 token 上直接计算经 Diffusion-GAN 理论修正的漂移场来更新生成器，无需辅助 MAE 或教师轨迹积分；同时从主干中间层抽取截断梯度的特征，经轻量投影头并行训练内部漂移引导分支，并在推理时通过主干输出与弱内部预测的外推得到最终潜变量，再交由 RAE 解码器重建图像。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["高斯噪声 z + 类别条件"] --> B["无辅助 MAE 的 RAE Token 级漂移蒸馏<br/>一步生成器输出 patch/CLS/寄存器 token"]
    B -->|训练：与真实 RAE 潜变量对比| C["对齐 Diffusion-GAN 理论的漂移场改进<br/>单向 Softmax + Laplace 扰动 + 部分截断负样本"]
    C -->|反向传播更新生成器| B
    B -->|中间层 8 与 14 截断特征| D["零额外开销的内部漂移引导（IDG）<br/>投影头漂移训练 + 推理外推采样"]
    D --> E["RAE 解码器 → 一步生成图像"]
```

### 关键设计

**1. 无辅助 MAE 的 RAE Token 级漂移蒸馏：消除高曲率轨迹依赖与额外特征提取开销**

常规流蒸馏在 RAE 潜空间中受困于高达两个数量级的 ODE 轨迹曲率，而原始漂移模型虽不依赖轨迹，却因 SD-VAE 潜空间过度分散（接近高维均匀球面）导致正样本吸引项的期望范数按 $1/d$ 衰减（Theorem 1），不得不挂载一个额外的 MAE 提取紧致特征。Drift-RAE 利用预训练流匹配模型 $\mathbf{v}_\theta(\mathbf{y}, t)$ 直接构造一步生成器 $\mathbf{G}_\theta(\mathbf{z}) = \mathbf{z} - \mathbf{v}_\theta(\mathbf{z}, 1)$（其中 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$），由预训练权重初始化以规避从头训练漂移模型时的初始化退化问题。

由于 RAE 编码器（如冻结的 DINO）输出的每个空间 patch token 已具备高度语义聚集性，模型无需任何辅助 MAE，直接在每个 patch token 上计算真实样本与生成样本之间的归一化漂移场 $\tilde{\mathbf{V}}_j^c = \mathbf{V}_j^c / \|\mathbf{V}_j^c\|$ 并最小化一步更新后的均方误差：

$$L(\theta) = \sum_{j=1}^{N_{\mathrm{neg}}}\sum_{c=1}^{C}\left\|\mathbf{G}_\theta^c(\mathbf{z}_j) - \operatorname{sg}\!\left[\mathbf{G}_\theta^c(\mathbf{z}_j) + \tilde{\mathbf{V}}_j^c\right]\right\|^2$$

此外，作者参照 DINO 在 patch 序列中拼接 1 个 CLS token 和 4 个寄存器（register）token：生成的 CLS token 直接以冻结 DINO 提取的真实 CLS token 为正样本计算漂移损失以强化全局语义一致性，而寄存器 token 不设显式目标、仅提供表征冗余。这一设计同时避开了弯曲 ODE 轨迹和高昂的外部特征提取器。

**2. 对齐 Diffusion-GAN 理论的漂移场改进：提升高维分布估计的理论一致性与稳定性**

作者在附录 Proposition 1 中证明，当用指数核 $k_l(\mathbf{x};\tau)=\exp(-\|\mathbf{x}\|_2^l/\tau)$ 平滑真实与生成的经验分布时，漂移场精确正比于最优 GAN 判别器 logit 的梯度：$\nabla_{\mathbf{x}}\operatorname{logit} D^*_{\hat{q}_l,\hat{p}_l}(\mathbf{x}) = \frac{l}{\tau}\mathbf{V}_l(\mathbf{x})$。这一等价性把漂移模型与 Diffusion-GAN 统一起来，并直接揭示了原始漂移实现中的三处缺陷。

第一，原始漂移模型为求稳定引入了双向 softmax（含额外的 $y$-softmax），但这破坏了从核混合对数密度求导得到的真实梯度方向；Drift-RAE 仅保留样本维度的单向 softmax，使优化方向严格对齐最优判别器梯度。第二，直接用干净生成样本计算漂移场在真实流形与生成流形不相交时易引发梯度消失（正如早期 GAN 的经典痛点）；作者借鉴 Diffusion-GAN 在计算漂移场前对生成 token 注入受温度 $\tau$ 缩放的噪声扰动 $\bar{\mathbf{G}}_\theta^c(\mathbf{z}_j) = \mathbf{G}_\theta^c(\mathbf{z}_j) + \tau \mathbf{n}_j^c$，其中 $\mathbf{n}_j^c$ 方向随机、模长服从标准 Laplace 分布，在保持样本效率的同时显著稳定训练。第三，蒙特卡洛分布估计需要充足且正负均衡的样本数，但单卡显存最多仅允许 64 个带梯度的负样本；作者固定正样本 $N_{\mathrm{pos}}=256$、带梯度负样本 $N_{\mathrm{neg}}=64$，并额外生成 $N_{\mathrm{extra\_neg}}=192$ 个截断梯度的负样本参与漂移场计算，在不增加反向传播显存的前提下凑齐均衡的 $N_{\mathrm{total\_neg}}=256$，有效消除正负失衡带来的方向偏差。

**3. 零额外开销的内部漂移引导（IDG）：首次在一步生成中实现外推式引导采样**

多步扩散/流模型广泛依赖 CFG 或 AutoGuidance 提升保真度，但一步生成器直接输出去噪样本而不存在中间分数函数，长期被认为与外推式引导采样不兼容。受内部引导（Internal Guidance, IG）启发，Drift-RAE 抽取主干 Transformer 中间层（第 8 层与第 14 层）的特征并沿通道拼接，经由一个三层 SiLU MLP 投影头 $\mathbf{P}_\psi$ 映射到潜空间输出维度，在推理时以引导权重 $\omega$ 执行外推：

$$\mathbf{G}_\theta^{\text{IDG}}(\mathbf{z}, \omega) = \omega \mathbf{G}_\theta(\mathbf{z}) - (\omega - 1)\mathbf{P}_\psi(\phi(\mathbf{z}))$$

与 IG 直接用 MSE 联合监督不同，Drift-RAE 用主干最终输出 $\mathbf{G}_\theta(\mathbf{z})$ 作为正样本、以漂移损失监督投影头 $\mathbf{P}_\psi$，从而在理论上显式保证了内部预测严格弱于主干输出的质量序，使上述外推等价于一次「单负样本漂移」——将主干输出推离较弱的内部预测。同时，作者在输入投影头前对中间特征 $\phi(\mathbf{z})$ 截断梯度，既保证单阶段联合训练不会损害主干蒸馏效果，又避免了二阶段训练与额外的模型前向开销。

### 损失函数 / 训练策略
训练在 ImageNet 256×256 上进行，对 $\text{DiT}^{\text{DH}}\text{-XL}$ 直接加载官方预训练 RAE 权重，对 $\text{DiT}^{\text{DH}}\text{-L}$ 按官方流程预训练后启动蒸馏。漂移场在三个温度 $\tau \in \{0.02, 0.05, 0.2\}$ 下分别计算并取平均损失，所有 token 按当前 minibatch 内真实样本的平均范数归一化。每个 step 采样 $N_{\mathrm{class}}=32$ 个类别，每类配置 $N_{\mathrm{pos}}=256$、$N_{\mathrm{neg}}=64$、$N_{\mathrm{extra\_neg}}=192$，使用 AdamW（$\beta_1=0.9, \beta_2=0.95$，权重衰减为 0）共训练 10,000 步（仅约 16 个 epoch），学习率从 $3\times 10^{-5}$ 线性衰减至 $3\times 10^{-7}$，梯度裁剪阈值 1.0，不使用 EMA（实验发现 EMA 无一致增益）。IDG 投影头与主干单阶段联合训练，默认引导权重 $\omega=1.4$。

## 实验关键数据

### 主实验
所有指标在 ImageNet 256×256 上以类别均衡方式采样 50,000 张图像（1,000 类 × 50 张）评测，下表汇总 Drift-RAE 与主流多步、少步及一步生成/蒸馏方法（† 表示蒸馏方法）的对比：

| 方法 | 潜空间 | NFE | Epochs | FID ($\downarrow$) | Precision ($\uparrow$) | Recall ($\uparrow$) |
|------|--------|-----|--------|---------------------|------------------------|---------------------|
| $\text{DiT}^{\text{DH}}\text{-XL}$ (Teacher) | RAE | 50 | 800 | 1.13 | 0.78 | 0.67 |
| MF-RAE† | RAE | 2 | 41 | 1.89 | – | – |
| FACM† | VAE | 2 | 60 | 1.32 | – | – |
| iMF-XL/2 | VAE | 2 | 800 | 1.61 | 0.79 | 0.63 |
| Drifting Model, L/16 (含辅助 MAE) | Pixel | 1 | 640 | 1.61 | 0.81 | 0.60 |
| Drifting Model, L/2 (含辅助 MAE) | VAE | 1 | 1280 | 1.54 | 0.79 | 0.63 |
| PaGoDa† | Pixel | 1 | – | 1.56 | – | 0.59 |
| iMF-XL/2 | VAE | 1 | 800 | 1.82 | 0.78 | 0.63 |
| $\pi$-Flow† | VAE | 1 | 448 | 2.85 | – | – |
| FreeFlow-XL/2† | VAE | 1 | 300 | 1.45 | – | – |
| MF-RAE† | RAE | 1 | 41 | 2.03 | – | – |
| **Drift-RAE ($\text{DiT}^{\text{DH}}\text{-L}$)†** | **RAE** | **1** | **16** | **1.82** | **0.77** | **0.64** |
| **Drift-RAE ($\text{DiT}^{\text{DH}}\text{-XL}$)†** | **RAE** | **1** | **16** | **1.48** | **0.77** | **0.66** |

### 消融实验
在 ImageNet 256×256 上基于 $\text{DiT}^{\text{DH}}\text{-XL}$ 逐步验证各改进模块（Table 3、Table 5、Table 7、Table 10 与 Table 12）：

| 配置 | 关键指标 FID ($\downarrow$) | 说明 |
|------|-----------------------------|------|
| Baseline（含 $y$-softmax，$N_{\mathrm{pos}}=N_{\mathrm{neg}}=64$） | 2.00 | 原始漂移场直接用于 RAE 蒸馏 |
| 仅移除 $y$-softmax | 1.90 | 对齐最优判别器梯度，降 0.10 |
| 仅加入 Laplace 噪声扰动 | 1.88 | 缓解流形不交导致的梯度消失，降 0.12 |
| 两者同时启用（无额外样本，无 IDG） | 1.86 | 性能最优且蒸馏过程更稳定 |
| + 192 正样本 + 192 截断负样本（$N_{\mathrm{pos}}=N_{\mathrm{total\_neg}}=256$） | 1.74 | 正负样本均衡扩充，再降 0.12 |
| 正负样本失衡：$N_{\mathrm{pos}}=256, N_{\mathrm{total\_neg}}=64$ | 4.49 | 仅增正样本导致严重退化（反向 64/256 为 4.66） |
| Full model：+ IDG（层 $\{8,14\}$，$\omega=1.4$，含 CLS + 4 寄存器） | **1.48** | 零额外推理开销再降 0.26（无 CLS/寄存器为 1.56） |

### 关键发现
- **正负样本均衡至关重要，而负样本无需全部保留梯度**：当 $N_{\mathrm{pos}}$ 与 $N_{\mathrm{total\_neg}}$ 失衡（如 256 vs 64 或 64 vs 256）时，FID 会从 1.86 恶化至 4.49–4.66，因为吸引项与排斥项的估计偏差会扭曲漂移方向；而在保持 $N_{\mathrm{pos}}=N_{\mathrm{total\_neg}}=256$ 均衡时，将截断负样本数 $N_{\mathrm{extra\_neg}}$ 在 $\{192, 128, 64, 0\}$ 间变化，FID 始终稳定在 1.74–1.77，说明扩充负样本的主要收益在于更准确地逼近生成分布而非对更多样本反传梯度。
- **IDG 贡献最大（1.74 → 1.48），且对中间层选择与损失形式有清晰规律**：在 $\{8, 10, 12, 14\}$ 层的全组合消融中，两层组合整体优于单层，其中 $\{8, 14\}$ 达到最佳 1.48 FID；单阶段联合训练（1.48）略优于冻结主干的两阶段训练（1.50）。对于投影头损失，漂移损失（1.48）、带范数约束的余弦损失（1.49）与 MSE（1.51）效果接近，但纯余弦相似度会因丢失幅值信息彻底崩溃（FID 267.65）。
- **在 RAE 潜空间从头训练无 MAE 漂移模型仍具挑战**：直接在 SD-VAE（220.55 FID）或 RAE（100.31 FID）中无 MAE 从头训练均会失败；引入「解码再编码（decode-encode）」把离流形生成样本拉回数据流形后可将 RAE 从头训练降至 7.04 FID，验证了 Theorem 1 关于差初始化会破坏漂移场的理论判断。

## 亮点与洞察
- **从潜空间几何切入解开 RAE 蒸馏难题**：论文没有停留在调参层面，而是通过曲率、参与率（PR）、谱熵（SE）、NN-d 与 S-MMD 五项定量统计加上 Theorem 1，清晰刻画了「为何 RAE 毁掉了轨迹蒸馏却恰恰成全了无 MAE 漂移蒸馏」这一双向互补机制。
- **把漂移场映射为 Diffusion-GAN 的最优判别器梯度**：Proposition 1 建立的理论桥梁非常干净，直接推导出「去掉 $y$-softmax」「加 Laplace 噪声扰动」「大批量均衡采样」三项可复用改进，每一项都既有理论出处又有扎实的消融收益。
- **用截断负样本换取零显存增长的大批量分布估计**：仅保留 64 个带梯度负样本、把其余 192 个 detach 掉就能获得与全量 256 负样本反传完全一致的 1.74 FID，这一 trick 可直接迁移到任何依赖 batch 级分布统计（如 MMD、对比漂移、核密度估计）的生成训练中。
- **IDG 开辟了「一步生成外推引导」的新范式**：通过截断梯度的中间层投影头 + 以主干输出为正样本的漂移损失，显式构造出严格弱于主干的内部预测并在推理时外推，无需额外前向或二阶段训练即可白赚 0.26 FID，该思路同样适用于其他一步流/一致性 Transformer 模型。

## 局限与展望
- **依赖同类别大批量正样本，限制向文本到图像（T2I）扩展**：作者在 Section 4.4 明确指出，每次漂移更新需要每个类别提供多达 256 个同类正样本，这在类别条件 ImageNet 上容易满足，但在开放词表、每条 prompt 几乎唯一的 T2I 场景中难以直接复用。
- **无辅助 MAE 的从头漂移训练尚未完全解决**：虽然蒸馏场景下预训练权重解决了初始化问题，但在 RAE 中无 MAE 从头训练即使配合 decode-encode 也仅达到 7.04 FID，仍远落后于蒸馏结果与带 MAE 的原生漂移模型。
- **实验规模与泛化验证较窄**：目前实验仅覆盖 ImageNet 256×256 上的 $\text{DiT}^{\text{DH}}\text{-L/XL}$ 类别条件生成，尚未验证更高分辨率（512×512）、不同 RAE 编码器（如 SigLIP/CLIP）以及多步微调（如 2-4 NFE）下的表现。
- **潜在改进方向**：在 T2I 场景可探索基于语义近邻检索或跨 prompt 局部 patch 聚类来构造伪正样本集合；在从头训练中可将 decode-encode 或早期轻量对齐阶段作为 warmup，再切换至原生 RAE 漂移场。

## 相关工作与启发
- **vs MF-RAE（Hu et al., 2025）**：MF-RAE 在 RAE 潜空间中采用 MeanFlow 轨迹思想做蒸馏，需 41 个 epoch 仅取得 2.03 FID（1-NFE）和 1.89 FID（2-NFE）；Drift-RAE 放弃轨迹匹配改用漂移场，仅 16 个 epoch 即在 1-NFE 下达到 1.48 FID，证明无轨迹依赖目标更契合高曲率 RAE 空间。
- **vs Drifting Models（Deng et al., 2026）**：原始漂移模型从头训练一步生成器，但在 SD-VAE/像素空间必须依赖分类微调的 MAE 提取特征且需 640–1280 个 epoch（1.54–1.61 FID）；Drift-RAE 利用 RAE 天然紧致的语义潜空间与预训练初始化，彻底移除辅助 MAE 并以 16 个 epoch 取得更优的 1.48 FID。
- **vs Internal Guidance（Zhou et al., 2026）与 AutoGuidance（Karras et al., 2024）**：传统引导作用于多步采样中的分数函数，IG 用 MSE 联合训练中间层预测但无法严格保证其弱于主干且可能拖累主干；IDG 将内部引导拓展至一步生成，通过截断梯度与以主干输出为正样本的漂移损失保证严格质量序并实现零主干损伤。
- **vs FreeFlow（Tong et al., 2025）**：FreeFlow 在 VAE 潜空间做无数据流映射蒸馏，以 300 epoch 取得 1.45 FID（1-NFE）；Drift-RAE 在更具挑战性的 RAE 潜空间以不到二十分之一的训练 epoch（16 vs 300）达到几乎持平的 1.48 FID，训练效率优势突出。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准抓住 RAE 各向异性高曲率与漂移模型需紧致特征的双向互补，并首次提出零开销一步外推引导 IDG。
- 实验充分度: ⭐⭐⭐⭐☆ ImageNet 256×256 上对比全面且消融极细（含几何统计、样本均衡、detach、层选择、损失形式与从头训练），但缺少高分辨率及 T2I 验证。
- 写作质量: ⭐⭐⭐⭐⭐ 动机递进严密，理论（Theorem 1 + Proposition 1）与工程改动环环相扣，图表清晰易读。
- 价值: ⭐⭐⭐⭐⭐ 打破了「RAE 难以高效蒸馏」的固有印象，16 epoch 达成 1.48 一步 FID 与可复用的 IDG/部分截断技巧对后续生成模型研究启发很大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Diffusion Transformers with Representation Autoencoders](../../ICLR2026/image_generation/diffusion_transformers_with_representation_autoencoders.md)
- [\[CVPR 2026\] MeanFlow Transformers with Representation Autoencoders](../../CVPR2026/image_generation/meanflow_transformers_with_representation_autoencoders.md)
- [\[NeurIPS 2026\] Generative Modeling via Drifting](../../NeurIPS2026/image_generation/generative_modeling_via_drifting.md)
- [\[NeurIPS 2026\] Improved Baselines with Representation Autoencoders](../../NeurIPS2026/image_generation/improved_baselines_with_representation_autoencoders.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)

</div>

<!-- RELATED:END -->
