---
title: >-
  [论文解读] One-Step Generative Modeling via Unbalanced Optimal Transport
description: >-
  [ICLR 2027][图像生成][一步生成] 本文提出非平衡最优传输梯度流（UOT-GF），通过「固定源分布边缘、仅松弛目标数据边缘」的对称化源固定传输估计一步生成模型的漂移速度场，在 ImageNet 256x256 上以单步前向（1-NFE）将 DiT-XL/2 的 FID 推进至 1.22，并建立起连接动力学 Vlasov-Fokker-Planck 方程与漂移训练的统一理论框架。
tags:
  - "ICLR 2027"
  - "图像生成"
  - "一步生成"
  - "非平衡最优传输"
  - "Wasserstein 梯度流"
  - "漂移模型"
  - "Sinkhorn 散度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# One-Step Generative Modeling via Unbalanced Optimal Transport

**会议**: ICLR 2027  
**arXiv**: [2609.32708](https://arxiv.org/abs/2609.32708)  
**OpenReview**: [https://openreview.net/forum?id=MfjkNRJYDT](https://openreview.net/forum?id=MfjkNRJYDT)  
**领域**: 图像生成  
**关键词**: 一步生成、非平衡最优传输、Wasserstein 梯度流、漂移模型、Sinkhorn 散度  
**网页版**: [https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/](https://papernotes.org/ICLR2027/image_generation/one-step_generative_modeling_via_unbalanced_optimal_transport/)  

## 一句话总结
本文提出非平衡最优传输梯度流（UOT-GF），通过「固定源分布边缘、仅松弛目标数据边缘」的对称化源固定传输估计一步生成模型的漂移速度场，在 ImageNet 256x256 上以单步前向（1-NFE）将 DiT-XL/2 的 FID 推进至 1.22，并建立起连接动力学 Vlasov-Fokker-Planck 方程与漂移训练的统一理论框架。

## 研究背景与动机
扩散模型与流匹配模型在图像生成质量上表现优异，但推理时往往需要数十乃至数百次网络前向计算；GAN 虽可实现一步生成，却面临对抗训练不稳定的难题。近期兴起的漂移模型（Drifting Models）与 W-Flow 提供了另一种思路：将分布传输过程摊销到训练阶段，在每次迭代中计算当前生成样本指向真实数据的传输速度场，并让生成器回归显式欧拉更新目标，从而在推理时仅需一次前向传播即可完成采样。W-Flow 进一步将漂移过程解释为平衡熵正则 Sinkhorn 散度诱导的 Wasserstein 梯度流，并在 ImageNet-256 上取得了极具竞争力的一步生成性能。

然而，漂移训练的效果高度依赖每步迭代中速度场的估计质量。在大规模训练中，速度场只能基于有限大小的生成样本与真实样本小批次（mini-batch）来估计。像 ImageNet 这类类内外观、姿态、视角与背景变化极大的数据集，单个 mini-batch 中的真实样本很难准确反映底层数据分布的真实比例——某些模式可能被偶然过采样，另一些则可能缺失或包含离群样本。平衡最优传输（Balanced OT）要求在每个 mini-batch 内部严格满足双侧边缘质量守恒，迫使生成器将固定质量强行输送给偶然过采样或偏离主流的真实样本，使估计出的速度场受制于批次偶然构成。

如果直接像传统非平衡最优传输（如 Sejourne 提出的双侧 KL-UOT）那样同时松弛生成端与真实端两个边缘约束，在松弛强度增大时性能反而会跌破平衡传输。本文发现生成样本与真实样本在漂移训练中应当被非对称对待：**核心 idea：提出对称化的「源固定、目标松弛」非平衡最优传输梯度流（UOT-GF），在每次有向传输中严格保持源边缘质量守恒、仅通过 KL 散度软约束松弛目标边缘，并对正反两个方向的传输力取平均，在允许批次内样本重加权的同时保证交互耦合至少保留各参考分布一半的质量。**

## 方法详解

### 整体框架
UOT-GF 沿用 W-Flow 的潜空间一步生成管线：DiT 生成器在 SD-VAE 潜空间内单步生成样本，随后经由冻结的预训练 latent-MAE 特征编码器提取多尺度特征块，在每个特征块上分别估计传输速度场。与平衡传输不同，UOT-GF 用源固定非平衡 Sinkhorn 求解器构造对称化的正反向跨分布交互力与自交互力，结合速度空间无分类器引导（CFG）合成最终漂移速度，并构造带 stop-gradient 的显式欧拉回归目标来更新生成器参数。推理阶段只需对生成器执行一次前向传播与 VAE 解码即可得到图像。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["随机噪声 + 类别标签 c + 引导权重 w"] --> B["DiT 生成器单步生成潜变量<br/>并经冻结 MAE 编码器提取多块特征"]
    B --> C["对称化源固定 UOT 能量与力场<br/>正反向求解，源边缘严格固定、目标 KL 松弛"]
    C --> D["对数域源固定 Sinkhorn 求解<br/>末尾追加源投影，严格保证源质量守恒"]
    D --> E["速度空间引导与自交互去偏<br/>合成条件、自交互与无条件三路速度"]
    E --> F["显式欧拉目标回归<br/>stop-gradient MSE 更新生成器"]
```

### 关键设计

**1. 对称化源固定 UOT 能量与力场：解决小批次偶然分布失真同时避免双侧松弛退化**

平衡最优传输要求生成批次与真实批次两侧边缘严格匹配，导致单批次中偶然过采样或离群的真实样本把生成粒子拉向错误方向；而双侧同时松弛（如双侧 KL-UOT）在松弛系数 $\tau$ 偏小时容易过度丢弃样本质量，性能反而不如平衡传输。为此，UOT-GF 在单个有向传输问题 $\mathrm{UOT}^{\iota,\mathrm{KL}}(\alpha_1,\alpha_2)$ 中，对源分布 $\alpha_1$ 使用凸指示函数 $\iota$ 施加硬约束（要求每个源粒子必须完整送出其全部质量），仅对目标分布 $\alpha_2$ 施加权重为 $\rho$ 的 KL 散度软惩罚（松弛强度定义为 $\tau := \rho/(\rho+\varepsilon)$，当 $\tau \to 1$ 时精确退化为平衡 Sinkhorn 传输）。

为了保证配置能量在真实分布处满足平衡驻点条件（即 $q=p$ 时能量与净力同时为零），作者将有向代价对称化为 $\mathcal{A}(\alpha_1,\alpha_2) = \tfrac{1}{2}[\mathrm{UOT}^{\iota,\mathrm{KL}}(\alpha_1,\alpha_2) + \mathrm{UOT}^{\iota,\mathrm{KL}}(\alpha_2,\alpha_1)]$，再以同样的非对称代价构造去偏配置能量 $\mathcal{E}_p(q) = \mathcal{A}(q,p) - \tfrac{1}{2}\mathcal{A}(q,q) - \tfrac{1}{2}\mathcal{A}(p,p)$。对其取一阶变分的负空间梯度，得到生成粒子所受的 UOT 传输力：

$$
F_p[q] = \tfrac{1}{2}\bigl[F^{(1)}_{q,p} + F^{(2)}_{p,q}\bigr] - \tfrac{1}{2}\bigl[F^{(1)}_{q,q} + F^{(2)}_{q,q}\bigr], \qquad F^{(k)}_{\alpha_1,\alpha_2}(\mathbf{x}) := r^{(k)}_{\alpha_1,\alpha_2}(\mathbf{x})\bigl(B^{(k)}_{\alpha_1,\alpha_2}(\mathbf{x}) - \mathbf{x}\bigr)
$$

其中 $B^{(k)}$ 为条件重心映射，$r^{(k)} = d\pi_k/d\alpha_k$ 为最优耦合边缘相对参考测度的质量比。在源固定设置下，前向项的 $r^{(1)} \equiv 1$，反向项的 $r^{(2)} > 0$ 且积分为 $1$。将前向计划与转置后的反向计划平均得到有效跨分布耦合 $\bar{\pi} = \tfrac{1}{2}(\pi^{\to} + (\pi^{\leftarrow})^\top)$，它天然满足边缘下界 $\bar{\pi}_1 \ge \tfrac{1}{2}q$ 与 $\bar{\pi}_2 \ge \tfrac{1}{2}p$：生成样本与真实样本各充当一次「固定源」和一次「松弛目标」，既允许根据批次局部结构对样本做温和重加权，又从结构上阻止任一侧边缘在强松弛下发生过度坍缩。

**2. 对数域源固定 Sinkhorn 求解：在有限迭代下保证源边缘精确守恒与数值稳定**

在 mini-batch 离散实现中，每个特征块上的样本间平方欧氏距离构成代价矩阵 $\mathbf{C}$，需要高效求解非平衡熵正则传输计划 $\mathbf{P}$。UOT-GF 在对数域执行 $L$ 步交替投影（默认 $L=10$，$\varepsilon=0.05$，$\tau=0.985$）：每轮先对源端做精确的对数和指数（LSE）归一化，再对目标端施加带阻尼系数 $\tau$ 的 KL 松弛更新：

$$
\log a_i \leftarrow \log\tfrac{1}{N} - \operatorname{LSE}_j(K_{ij} + \log b_j), \qquad \log b_j \leftarrow \log\tfrac{1}{M} - \tau\operatorname{LSE}_i(K_{ij} + \log a_i)
$$

其中 $K_{ij} = -C_{ij}/\varepsilon$。一个关键的工程细节是，在 $L$ 轮循环结束后额外追加一次源端投影，使最终输出的离散耦合在任意有限迭代次数下都严格满足行和 $\mathbf{P}\mathbf{1}_M = \tfrac{1}{N}\mathbf{1}_N$（精确到浮点精度）。这不仅保证前向速度估计中每个生成粒子的权重严格为 $1$、避免速度尺度漂移，也使上述「至少保留一半参考质量」的有效耦合下界在有限步迭代中同样严格成立。

**3. 速度空间引导与自交互去偏：保持单步采样并消除对角自匹配偏差**

在将 UOT 力场转化为可训练的一步生成器目标时，如果直接用同一批生成样本计算自交互项 $F_{q,q}$，样本与自身的零距离对角项会主导耦合、破坏排斥力估计。UOT-GF 在每个训练步为同一类别采样两组独立的噪声并生成两批潜变量，利用第二批独立生成样本计算自交互速度 $\widehat{\mathbf{v}}_{\mathrm{self}}$，从而自然避免平凡对角匹配（无需手动掩码对角线）。

对于条件生成引导，模型不依赖推理期的双路前向 CFG，而是将引导强度 $w \in [0,3]$ 在训练时按分布采样并直接作为条件输入生成器。在每个特征块上，除条件真实批次速度 $\widehat{\mathbf{v}}_{\mathsf{c}}$ 和自交互速度 $\widehat{\mathbf{v}}_{\mathrm{self}}$ 外，再额外采样一批跨类别无条件真实样本计算无条件速度 $\widehat{\mathbf{v}}_{\varnothing}$，合成带引导的漂移速度：

$$
\widehat{\mathbf{v}}^{\ell}_{\mathsf{c},i} = (\widehat{\mathbf{v}}_{\mathsf{c},i} - \widehat{\mathbf{v}}_{\mathrm{self},i}) + w\,(\widehat{\mathbf{v}}_{\mathsf{c},i} - \widehat{\mathbf{v}}_{\varnothing,i})
$$

自交互项在引导差分中自动抵消，推理时只需固定搜索好的引导尺度 $s=w+1$ 执行一次前向传播即可获得高质量条件图像。

**4. 动力学提升与长时收敛理论：从 Vlasov-Fokker-Planck 方程推导漂移极限与驻点障碍**

为了给非对称 UOT 漂移提供严格的连续时间理论基础，作者将位置空间动力学提升至相空间 $(\mathbf{x},\mathbf{u})$，建立由 UOT 力场驱动的非线性 Vlasov-Fokker-Planck 方程，并证明其自由能 $\mathcal{H}_{m,\beta}(\mu)$ 沿轨迹单调耗散。通过定量 Kramers-Smoluchowski 极限（惯性 $m \to 0$ 的过阻尼极限，收敛速率 $\mathcal{O}(\sqrt{m})$）与零温极限（$\beta \to \infty$），该动力学严格退化为一阶连续性方程 $\partial_t q_t = -\gamma^{-1}\nabla\cdot(q_t F_p[q_t])$，其显式欧拉离散正是漂移训练更新，且 $\tau \to 1$ 时无缝还原 W-Flow。

更进一步，理论分析揭示了整个漂移范式在零温极限下固有的非目标驻点障碍：只要目标分布关于原点对称（且非单点分布），单点狄拉克测度 $q_t \equiv \delta_{\mathbf{0}}$ 对任意边缘惩罚选择（包括平衡 W-Flow）都是驻点，因为 Wasserstein 驻定只要求力场在 $\mathrm{supp}(q)$ 上为零，而连续性方程无法分裂原子。在此基础上，作者在混合凸性、轨迹覆盖条件（$\chi^2(p\|q_t)$ 有界）与一致 Poincare 不等式下，给出了能量-耗散不等式与 $\mathcal{E}_p(q_t) = \mathcal{O}(t^{-1})$、$\mathcal{W}_2(q_t,p)\to 0$ 的充分收敛条件。

### 损失函数 / 训练策略
所有传输计划与速度场均在 `no_grad` 下计算，梯度仅通过特征块上的显式欧拉回归损失回传至生成器：

$$
\bar{\mathbf{x}}^{\ell}_{\mathsf{c},i} = \operatorname{sg}\big(\mathbf{x}_i + \eta\,\widehat{\mathbf{v}}^{\ell}_{\mathsf{c},i}\big), \qquad \mathcal{L}(\bm{\theta}) = \frac{1}{n_{\psi} N_{\mathsf{c}} N_{\mathrm{neg}}} \sum_{\ell, \mathsf{c}, i} \big\|\psi_{\ell}(f_{\bm{\theta}}(\mathbf{z}_{\mathsf{c},i};\mathsf{c},w)) - \bar{\mathbf{x}}^{\ell}_{\mathsf{c},i}\big\|^2
$$

其中 $\psi_\ell$ 为冻结的 ResNet 结构 latent-MAE 编码器第 $\ell$ 个特征块，默认步长 $\eta=1.0$、熵正则 $\varepsilon=0.05$、松弛系数 $\tau=0.985$、Sinkhorn 迭代 $L=10$。生成器采用 DiT-B/2、L/2、XL/2（含 16 个 register tokens 与 32 个 style embedding tokens），在 $32\times 32\times 4$ 的 SD-VAE 潜空间内从零训练 200K 步（1280 epochs，有效 batch size 8192，AdamW 优化器，EMA 衰减 0.999）。

## 实验关键数据

### 主实验
在 ImageNet $256\times 256$ 类别条件生成任务上（统一 ADM 评测协议、50K 生成样本），UOT-GF 在一步（1-NFE）从零训练模型中取得新的 FID SOTA（1.22），并在同配置 DiT-B/2 上稳定优于平衡 W-Flow 基线。

| 方法 | 类别 / 采样步数 (NFE) | 参数量 | FID ↓ | IS ↑ | $\mathrm{FDr}^6$ ↓ | Precision ↑ | Recall ↑ |
|------|------|--------|-------|------|------|-----------|--------|
| SiT-XL/2 | 潜空间多步 ($250\times 2$) | 675M | 2.12 | 256.7 | 8.44 | 0.81 | 0.60 |
| SiT-XL/2-REPA | 潜空间多步+蒸馏 ($250\times 2$) | 675M | 1.42 | 306.1 | 5.45 | 0.80 | 0.65 |
| RAE-XL | 潜空间多步+蒸馏 ($50\times 2$) | 839M | 1.16 | 261.0 | 3.26 | 0.77 | 0.67 |
| Drift-L (pixel) | 像素空间一步 (1) | 465M | 1.46 | 298.7 | 4.40 | 0.81 | 0.60 |
| Drift-L (latent) | 潜空间一步 (1) | 463M | 1.53 | 257.2 | 10.92 | 0.79 | 0.63 |
| iMF-XL | 潜空间一步 (1) | 610M | 1.82 | 278.9 | 8.39 | 0.78 | 0.63 |
| W-Flow-B (官方) | 潜空间一步 (1) | 133M | 1.52 | 271.9 | 11.71 | 0.72 | 0.61 |
| W-Flow-L (官方) | 潜空间一步 (1) | 463M | 1.36 | 271.7 | 10.49 | 0.71 | 0.63 |
| W-Flow-XL (官方, 180K) | 潜空间一步 (1) | 679M | 1.33 | 265.6 | 9.54 | 0.68 | 0.67 |
| UOT-GF-B ($\tau=1$, 自复现平衡基线) | 潜空间一步 (1) | 133M | 1.53 | 271.1 | 11.64 | 0.72 | 0.61 |
| **UOT-GF-B ($\tau=0.985$)** | 潜空间一步 (1) | 133M | **1.46** | 271.5 | 11.51 | 0.72 | 0.62 |
| **UOT-GF-L ($\tau=0.985$)** | 潜空间一步 (1) | 463M | **1.34** | 268.4 | 10.91 | 0.71 | 0.63 |
| **UOT-GF-XL ($\tau=0.985$, 100K)** | 潜空间一步 (1) | 679M | **1.26** | 287.6 | 9.65 | 0.72 | 0.63 |
| **UOT-GF-XL ($\tau=0.985$, 200K)** | 潜空间一步 (1) | 679M | **1.22** | 284.2 | 9.47 | 0.71 | 0.64 |

注：在 XL/2 规模 100K 步完全同配置的受控对比中，平衡传输（$\tau=1$）达到 1.39 FID，而 UOT-GF（$\tau=0.985$）达到 1.26 FID，说明边缘松弛收益在大模型规模下依然显著。

### 消融实验
在 DiT-B/2、30K 步（100 epochs，有效 batch 4096，$\varepsilon=0.05$，$L=10$，CFG $s=1.50$）下对比平衡 OT、双侧松弛 UOT、仅前向源固定 UOT 与对称化源固定 UOT 的不同散度及超参配置（Table 1）：

| 配置 | FID ↓ | $\mathrm{FDr}^6$ ↓ | KD-DINOv2 ($\times 100$) ↓ | IS ↑ | 说明 |
|------|-------|------|------|------|------|
| Balanced OT (W-Flow 复现) | 7.07 | 24.21 | 40.70 | 140.37 | 双侧边缘固定基线 |
| 双侧 KL-UOT ($\tau=0.95$) | 7.17 | 24.90 | 43.12 | 145.28 | 强松弛下劣于平衡基线 |
| 双侧 KL-UOT ($\tau=0.985$) | 7.03 | 23.77 | 39.75 | 142.57 | 弱松弛略有提升 |
| 双侧 KL-UOT ($\tau=0.99$) | 7.00 | 23.70 | 39.77 | 142.65 | 双侧松弛最佳配置 |
| 仅前向源固定 KL ($\tau=0.985$) | 7.11 | 23.81 | 40.04 | 140.83 | 缺反向对称项，FID 差于基线 |
| 对称源固定 Pearson-$\chi^2$ ($\tau=0.95$) | 7.06 | 23.80 | 39.55 | 144.07 | 换用 $\chi^2$ 散度仍优于基线 |
| 对称源固定 Hellinger ($\tau=0.95$) | 7.05 | 23.50 | 38.65 | 144.90 | $\mathrm{FDr}^6$ 表现最佳之一 |
| 对称源固定 KL ($\tau=0.95$) | 6.94 | 23.63 | 39.46 | 145.08 | 强松弛下仍显著优于平衡基线 |
| **对称源固定 KL ($\tau=0.985$)** | **6.86** | **23.54** | **39.32** | 143.28 | 默认完整配置（3 种子均值 $6.86\pm 0.06$） |
| 对称源固定 KL ($\tau=0.985, L=1$) | 6.72 | 22.70 | 35.89 | 156.59 | 30K 步最优，但 200K 步劣于 $L=10$ |
| 对称源固定 KL ($\tau=0.985, \eta=0.5$) | 7.10 | 24.21 | 40.31 | 141.49 | 步长减半导致收敛变慢 |
| 对称源固定 KL ($\tau=0.985, \varepsilon=0.1$) | 7.54 | 25.29 | 43.52 | 143.13 | 熵正则过大导致模糊与退化 |

### 关键发现
- **松弛哪一侧边缘至关重要**：在 30K 步受控消融中，全部 7 组对称源固定 UOT 配置在六大特征空间指标（Inception、ConvNeXt、DINOv2、MAE、SigLIP、CLIP）的均值 $\mathrm{FDr}^6$ 上都稳定优于平衡基线（23.50–23.89 vs. 24.21）；当松弛加强至 $\tau=0.95$ 时，双侧 KL-UOT 退化至 7.17 FID / 24.90 $\mathrm{FDr}^6$（差于平衡基线），而对称源固定 KL-UOT 仍保持 6.94 FID / 23.63 $\mathrm{FDr}^6$，鲁棒性明显更强。
- **对称化不可或缺**：仅保留前向源固定项（Forward-only）虽然在 $\mathrm{FDr}^6$ 上接近对称版本（23.81），但 FID 反升至 7.11（不如 7.07 基线），验证了正反向平均在保证驻点自洽与双侧质量下界上的作用。
- **短程与长程训练的 Sinkhorn 迭代权衡**：30K 步时单步 Sinkhorn（$L=1$）比 $L=10$ 更快压低 FID（6.72 vs. 6.86），但训练拉长至 200K 步后结论反转——$L=10$ 在 B/2（1.46 vs. 1.54）和 L/2（1.34 vs. 1.40）上全面胜出。此外，在真实 ImageNet 批次诊断中，前向源固定 UOT 对目标样本的重加权幅度非常温和（0.92–1.03）且跨上下文排序高度稳定（Spearman $\rho=0.926$）。
- **跨指标权衡**：在 B/2 同配置同 CFG（1.19）下，UOT-GF 的 Precision、Recall 与 Coverage 相对平衡基线变化小于 0.003，未以牺牲覆盖度换取 FID；XL/2 上 Recall 略低于官方 W-Flow-XL（0.639 vs. 0.668）则与更高的推理引导系数（1.14 vs. 1.09）一致。

## 亮点与洞察
- **非对称边缘约束的设计洞察**：将「生成样本必须全部被传输、真实批次样本允许适度重加权」这一直观观察转化为 $(\iota, \mathrm{KL})$ 源固定 UOT 及其对称化构造，在不引入额外可学习网络、不改变单步推理开销的前提下，仅通过几行对数域 Sinkhorn 阻尼更新就带来了跨尺度的稳定 FID 提升。
- **零温漂移范式的非目标驻点揭示**：Proposition 3 用一个极其简洁的对称目标与单点狄拉克测度反例指出，哪怕在平衡 W-Flow 中，流场在 $\mathrm{supp}(q)$ 上为零也并不等价于收敛到目标分布，从而把「为什么需要覆盖条件」从经验猜测提升到了严格的理论层面。
- **可迁移的批次鲁棒传输模块**：对称化源固定 Sinkhorn 求解器对任何依赖 mini-batch 最优传输耦合的生成或分布对齐任务（如特征空间蒸馏、域自适应、流匹配耦合重配对）都具有直接复用价值，只需将目标端投影乘以阻尼系数 $\tau$ 并保持末尾源投影即可测试对批次噪声和模式过采样的缓解效果。

## 局限与展望
- **理论与实践之间仍存在鸿沟**：作者在 Appendix I 中坦言，源固定非对称能量 $\mathcal{E}_p(q)$ 的严格正定性、长时收敛所需的轨迹覆盖假设（$\chi^2(p\|q_t)$ 一致有界）目前均仍是开放问题，且理论分析针对连续总体流，尚未覆盖有限批次与有限步 Sinkhorn 迭代的离散误差。
- **轻度重加权奏效的深层机理尚未完全解释**：在 ImageNet 实测中，前向目标重加权仅在 0.92–1.03 的窄区间内微调，却带来了可复现的生成质量提升；这种温和重加权究竟如何影响长程优化轨迹以及是否会削弱长尾或少数子群样本的覆盖度，仍需更细粒度的子群评测。
- **实验范围与受控对比局限**：全部实验均集中在 SD-VAE 潜空间与 ImageNet-256 的类别条件生成；此外，在 L/2 规模下未对 $L=10$ 的平衡基线做完整对照，方法在更高分辨率、文生图开放条件以及其他潜空间（如像素空间或 RAE 空间）上的表现有待后续验证。

## 相关工作与启发
- **vs W-Flow (Han et al., 2026)**：W-Flow 将一步漂移建模为平衡 Sinkhorn 散度的 Wasserstein 梯度流，要求小批次双侧边缘严格匹配；本文在相同潜空间、MAE 特征编码器与 DiT 架构下，将其推广为对称化源固定 UOT 梯度流（$\tau \to 1$ 时精确还原 W-Flow），改善了对批次模式失衡的敏感性，并在 B/2（1.53→1.46）与 XL/2（1.22 FID）上取得更优一步生成效果。
- **vs Drifting Models (Deng et al., 2026)**：原始 Drifting 模型依赖启发式核吸引-排斥速度场；本文与 W-Flow 一样将其纳入严格的最优传输变分能量框架，并进一步通过 Vlasov-Fokker-Planck 动力学提升与驻点分析刻画了漂移收敛的理论边界。
- **vs 双侧非平衡 Sinkhorn 散度 (Sejourne et al., 2019) 与对抗/JKO-UOT 方法**：传统双侧 KL-UOT 同时松弛两个边缘，在强松弛（如 $\tau=0.95$）下容易退化；基于半对偶或 JKO 步的 UOT 生成方法往往需要内层对抗优化或多步网络迭代。本文直接将非平衡传输嵌入无模拟的显式漂移更新，兼顾单步推理效率与对松弛超参的鲁棒性。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准切入小批次平衡传输的隐性痛点，对称化源固定 UOT 与动力学理论结合扎实自然。
- 实验充分度: ⭐⭐⭐⭐☆ 在 ImageNet-256 上覆盖多组散度/超参消融、多尺度扩展与统一协议对比，仅受限于单一数据集与 L/2 平衡对照缺失。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、理论推导与实证诊断呼应紧密，对开放问题和局限的界定非常克制诚实。
- 价值: ⭐⭐⭐⭐☆ 以极低实现成本刷新一步从零训练生成 SOTA，为漂移类一步生成模型提供了可直接复用的传输几何升级。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] One-Step Generative Modeling via Wasserstein Gradient Flows](one-step_generative_modeling_via_wasserstein_gradient_flows.md)
- [\[NeurIPS 2026\] Beckmann Transport Models: From Autonomous Flows to One-Step Maps](../../NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps.md)
- [\[ICLR 2027\] Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models](trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode.md)
- [\[CVPR 2026\] ChordEdit: One-Step Low-Energy Transport for Image Editing](../../CVPR2026/image_generation/chordedit_one-step_low-energy_transport_for_image_editing.md)
- [\[NeurIPS 2025\] Counterfactual Identifiability via Dynamic Optimal Transport](../../NeurIPS2025/image_generation/counterfactual_identifiability_via_dynamic_optimal_transport.md)

</div>

<!-- RELATED:END -->
