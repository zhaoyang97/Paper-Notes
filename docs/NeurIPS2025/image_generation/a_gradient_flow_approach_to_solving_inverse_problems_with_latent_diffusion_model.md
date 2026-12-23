---
title: >-
  [论文解读] A Gradient Flow Approach to Solving Inverse Problems with Latent Diffusion Models
description: >-
  [NeurIPS 2025][图像生成][扩散模型] 提出 DWGF（Diffusion-regularized Wasserstein Gradient Flow），将隐空间扩散模型的后验采样问题严格形式化为 KL 散度在 Wasserstein-2 空间上的正则化梯度流，推导出隐空间中的 ODE 系统用于求解图像逆问题，在 FFHQ-512 上的修复和超分辨率任务中 PSNR 大幅超越基线。
tags:
  - "NeurIPS 2025"
  - "图像生成"
  - "扩散模型"
  - "Wasserstein gradient flow"
  - "inverse problem"
  - "posterior sampling"
  - "KL divergence"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/image_generation/a_gradient_flow_approach_to_solving_inverse_problems_with_latent_diffusion_model/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/image_generation/a_gradient_flow_approach_to_solving_inverse_problems_with_latent_diffusion_model/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Gradient Flow Approach to Solving Inverse Problems with Latent Diffusion Models

**会议**: NeurIPS 2025  
**arXiv**: [2509.19276](https://arxiv.org/abs/2509.19276)  
**代码**: 无  
**领域**: 扩散模型 / 逆问题 / 贝叶斯推断  
**关键词**: latent diffusion model, Wasserstein gradient flow, inverse problem, posterior sampling, KL divergence  
**网页版**: [https://papernotes.org/NeurIPS2025/image_generation/a_gradient_flow_approach_to_solving_inverse_problems_with_latent_diffusion_model/](https://papernotes.org/NeurIPS2025/image_generation/a_gradient_flow_approach_to_solving_inverse_problems_with_latent_diffusion_model/)  

## 一句话总结
提出 DWGF（Diffusion-regularized Wasserstein Gradient Flow），将隐空间扩散模型的后验采样问题严格形式化为 KL 散度在 Wasserstein-2 空间上的正则化梯度流，推导出隐空间中的 ODE 系统用于求解图像逆问题，在 FFHQ-512 上的修复和超分辨率任务中 PSNR 大幅超越基线。

## 研究背景与动机

**领域现状**：图像逆问题（修复、超分辨率、去模糊等）需要强大的先验。近年来扩散模型成为 SOTA 先验，通过修改采样过程引导后验分布。常用方法包括 DPS（梯度引导）、RED-Diff（变分推断）、SMC 方法等。

**现有痛点**：大多数方法针对像素空间扩散模型设计，但实际中计算效率更高的隐空间扩散模型（如 Stable Diffusion）定义的是隐变量 $z_0$ 的先验而非 $x_0$ 的先验，将像素空间方法适配到隐空间并不直接。现有隐空间方法（PSLD、RLSD）要么图像质量不够好，要么缺乏严格的理论基础。

**核心矛盾**：隐空间 LDM 的先验定义在 $z_0$ 上，但观测约束（似然函数）定义在 $x_0$ 上，两个空间通过非线性编码-解码器相连，如何在隐空间做后验采样需要仔细处理。

**本文目标**
   - 如何从第一性原理出发，严格推导出用隐空间扩散模型求解逆问题的方法？
   - 如何在隐空间中同时考虑数据似然和扩散先验？

**切入角度**：将后验采样视为概率测度空间上的优化问题——在 Wasserstein-2 空间中最小化近似后验与真实后验之间的 KL 散度，加上基于扩散模型的正则项。

**核心 idea**：将隐空间后验采样形式化为正则化 Wasserstein 梯度流，推导出粒子 ODE 系统，用 Adam 优化器模拟梯度流轨迹。

## 方法详解

### 整体框架
DWGF 框架：在隐空间 $\mathcal{Z}$ 中维护 $N$ 个粒子 $\{z_0^{(i)}\}$，通过模拟 Wasserstein 梯度流 ODE 迭代更新粒子位置，使粒子分布逼近后验 $\mu(z_0|y)$。梯度流的目标函数有两项：(1) KL 散度项 $\mathcal{F}[\mu]$——衡量通过解码器映射到像素空间后的分布与真实后验的差距；(2) 扩散先验正则项 $\mathcal{R}[\mu]$——利用预训练扩散模型在扩散过程各噪声水平上的 KL 散度。

### 关键设计

1. **KL 散度梯度流的推导（$\nabla \delta\mathcal{F}/\delta\mu$）**

    - 功能：推导像素空间后验约束在隐空间的梯度。
    - 核心思路：目标是最小化 $D_{\text{KL}}(q_\mu(x_0|y) \| p(x_0|y))$，其中 $q_\mu(x_0|y) = \int p_{\phi^-}(x_0|z_0) \mu(z_0|y) dz_0$。通过第一变分和重参数化技巧，梯度简化为：$\nabla_{z_0} \frac{\delta\mathcal{F}}{\delta\mu} = -\mathbb{E}_\epsilon[\nabla_{x_0} \log p(x_0|y) \cdot \frac{\partial \mathcal{D}_{\phi^-}(z_0)}{\partial z_0}]$。后验得分分解为似然得分（高斯可算）+ 数据先验得分（用 VAE 编码器近似）。
    - 设计动机：从 KL 散度出发保证了理论上的正确性——梯度流收敛到最小化信息散度的分布。利用 VAE 编解码器的链式法则自然地在隐空间和像素空间之间传递梯度。

2. **加权 KL 散度正则项（$\mathcal{R}[\mu]$）**

    - 功能：利用预训练扩散模型作为隐空间先验正则。
    - 核心思路：$\mathcal{R}(\mu) = \int_0^T w(s) D_{\text{KL}}(\mu(z_s|y) \| p_{\theta^-}(z_s)) ds$，在扩散过程的所有噪声水平 $s$ 上都要求粒子分布接近扩散模型的边际分布。通过前向核 $p(z_s|z_0)$ 将 $z_0$ 的分布推到各噪声水平，与扩散模型在该水平的得分做比较。梯度：$\nabla_{z_0} \frac{\delta\mathcal{R}}{\delta\mu} = \mathbb{E}_{s,\epsilon}[\tilde{w}(s)(\nabla_{z_s} \log \int p(z_s|z_0) \mu(z_0|y) dz_0 - \nabla_{z_s} \log p_{\theta^-}(z_s)) \cdot \alpha_s]$。
    - 设计动机：加权 KL 散度是一个理论上良好的正则化——非负、凸、且与标准 KL 散度在同一点取最小（Theorem 2.1）。在所有噪声水平上正则化提供了多尺度的先验约束。

3. **粒子 ODE 系统 + Adam 优化器**

    - 功能：用 $N$ 个粒子近似梯度流并高效求解。
    - 核心思路：ODE $\frac{dz_{0,t}}{dt} = -(\nabla_{z_0} \frac{\delta\mathcal{F}}{\delta\mu} + \gamma \nabla_{z_0} \frac{\delta\mathcal{R}}{\delta\mu})$ 的粒子积分用蒙特卡洛近似。不用简单的欧拉步而是用 Adam 优化器模拟——将梯度流的漂移项视为梯度，利用 Adam 的自适应学习率加速收敛。
    - 设计动机：逆问题的优化景观复杂，简单欧拉步收敛慢；Adam 的动量和自适应步长显著加速。

### 损失函数 / 训练策略
- 无训练（training-free）：直接使用预训练的 Stable Diffusion，不需要额外训练
- 粒子数 $N$：多个粒子同时演化，通过蒙特卡洛近似多粒子交互项
- 正则化强度 $\gamma$ 和权重函数 $w(s)$ 是超参数

## 实验关键数据

### 主实验：FFHQ-512

| 方法 | 任务 | FID↓ | PSNR↑ | LPIPS↓ |
|------|------|------|-------|--------|
| PSLD | 修复(Box) | 57.70 | 22.72 | 0.082 |
| RLSD | 修复(Box) | **29.18** | 24.98 | **0.079** |
| **DWGF** | 修复(Box) | 118.05 | **27.56** | 0.184 |
| PSLD | 超分8× | 81.31 | 24.82 | 0.314 |
| RLSD | 超分8× | **65.42** | 28.39 | 0.286 |
| **DWGF** | 超分8× | 101.94 | **32.71** | **0.193** |

### 消融/分析

| 指标 | DWGF vs RLSD |
|------|-------------|
| PSNR | DWGF 大幅领先（修复 +2.58，超分 +4.32）|
| FID | RLSD 大幅领先（DWGF 的 FID 较差）|
| LPIPS | 任务相关（超分 DWGF 更好，修复 RLSD 更好）|

### 关键发现
- **PSNR 极高但 FID 很差**：说明 DWGF 在逐像素精度上表现优异，但生成的图像整体不够"真实"——这是 KL 散度的 mode-seeking 特性导致的，倾向于找到后验的一个模式而非覆盖整个分布，产生偏模糊的重建
- **多样性采样有效**：图 1(a) 显示多个粒子能产生不同的合理重建，说明方法确实在采样而非优化
- **确定性编码近似合理**：VAE 编码器的对数方差约 -17，接近确定性映射，简化了数据得分的计算

## 亮点与洞察
- **从第一性原理出发的严格推导**：不是启发式地修改采样过程，而是从 Wasserstein 梯度流框架出发推导出 ODE 系统，理论基础扎实。
- **加权 KL 正则化**的理论保证（非负、凸、与标准 KL 同最小化子）提供了良好的正则化性质。
- **Training-free**：直接利用预训练 Stable Diffusion，不需要任何微调或额外训练。
- **隐空间与像素空间的梯度传递**通过编解码器的雅可比矩阵自然实现，避免了之前工作中的 ad-hoc 近似。

## 局限与展望
- **FID 差**：KL 散度的 mode-seeking 特性导致重建偏模糊——作者建议加入熵正则化或排斥势来缓解
- **仅测试了两个任务**：只在修复和超分辨率上验证，缺少去噪、去模糊、压缩感知等常见逆问题
- **计算成本未报告**：多粒子 ODE 模拟 + Adam 优化步的计算开销未讨论
- **FFHQ 单一数据集**：未在 ImageNet 或 LSUN 等其他数据集上验证
- **Mode-seeking vs mode-covering**：反向 KL 天然 mode-seeking，可能需要切换到前向 KL 或 MMD 等替代散度

## 相关工作与启发
- **vs PSLD (Rout et al.)**：PSLD 是对 DPS 的隐空间适配，加了数据一致性正则；DWGF 从 Wasserstein 梯度流出发更有理论基础，PSNR 更高但 FID 更差
- **vs RLSD (Zilberstein et al.)**：RLSD 在像素+隐空间的乘积空间上做粒子模拟，加了排斥势防止模式坍塌；DWGF 纯在隐空间操作但缺少排斥势导致 FID 差
- **vs Wang et al. (2023)**：DWGF 的理论框架与 Wang et al. 类似（Wasserstein 梯度流 of KL），但本文将其扩展到隐空间扩散模型
- **有趣的联系**：确定性编码下的数据得分项与 PSLD/ReSample 的数据一致性项形式相似——说明这些启发式方法实际上可以从梯度流推导出来

## 评分
- 新颖性: ⭐⭐⭐⭐ 将 Wasserstein 梯度流框架应用于隐空间扩散模型的逆问题是新的，但核心数学工具来自已有文献
- 实验充分度: ⭐⭐⭐ 只有两个任务、一个数据集，FID 表现差，实验不够全面
- 写作质量: ⭐⭐⭐⭐ 数学推导严谨清晰，但实验部分过于简略
- 价值: ⭐⭐⭐ 理论贡献有价值但实验性能（FID）不足以令人信服，需要进一步改进

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Integrating Intermediate Layer Optimization and Projected Gradient Descent for Solving Inverse Problems with Diffusion Models](../../ICML2025/image_generation/integrating_intermediate_layer_optimization_and_projected_gradient_descent_for_s.md)
- [\[ICCV 2025\] FlowDPS: Flow-Driven Posterior Sampling for Inverse Problems](../../ICCV2025/image_generation/flowdps_flow-driven_posterior_sampling_for_inverse_problems.md)
- [\[AAAI 2026\] Constrained Particle Seeking: Solving Diffusion Inverse Problems with Just Forward Passes](../../AAAI2026/image_generation/constrained_particle_seeking_solving_diffusion_inverse_problems_with_just_forwar.md)
- [\[NeurIPS 2025\] Entropy Rectifying Guidance for Diffusion and Flow Models](entropy_rectifying_guidance_for_diffusion_and_flow_models.md)
- [\[NeurIPS 2025\] Gradient Variance Reveals Failure Modes in Flow-Based Generative Models](gradient_variance_reveals_failure_modes_in_flow-based_generative_models.md)

</div>

<!-- RELATED:END -->
