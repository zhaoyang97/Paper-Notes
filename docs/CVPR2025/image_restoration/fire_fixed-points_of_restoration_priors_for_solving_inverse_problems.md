---
title: >-
  [论文解读] FiRe: Fixed-points of Restoration Priors for Solving Inverse Problems
description: >-
  [CVPR 2025][图像恢复][逆问题] 本文提出 FiRe 框架，通过将通用图像恢复模型（去模糊、超分、修复等）与其训练时的退化算子复合，利用不动点理论推导出显式先验公式，扩展了传统 PnP 中仅限去噪先验的范围，并支持多恢复模型的集成，在多种逆问题上显著超越现有 PnP 和扩散方法。 领域现状：图像逆问题（去模糊、超…
tags:
  - "CVPR 2025"
  - "图像恢复"
  - "逆问题"
  - "Plug-and-Play"
  - "图像先验"
  - "不动点"
  - "恢复模型集成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_restoration/fire_fixed-points_of_restoration_priors_for_solving_inverse_problems/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_restoration/fire_fixed-points_of_restoration_priors_for_solving_inverse_problems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FiRe: Fixed-points of Restoration Priors for Solving Inverse Problems

**会议**: CVPR 2025  
**arXiv**: [2411.18970](https://arxiv.org/abs/2411.18970)  
**代码**: [https://github.com/matthieutrs/fire](https://github.com/matthieutrs/fire)  
**领域**: 图像复原  
**关键词**: 逆问题、Plug-and-Play、图像先验、不动点、恢复模型集成  
**网页版**: [https://papernotes.org/CVPR2025/image_restoration/fire_fixed-points_of_restoration_priors_for_solving_inverse_problems/](https://papernotes.org/CVPR2025/image_restoration/fire_fixed-points_of_restoration_priors_for_solving_inverse_problems/)  

## 一句话总结

本文提出 FiRe 框架，通过将通用图像恢复模型（去模糊、超分、修复等）与其训练时的退化算子复合，利用不动点理论推导出显式先验公式，扩展了传统 PnP 中仅限去噪先验的范围，并支持多恢复模型的集成，在多种逆问题上显著超越现有 PnP 和扩散方法。

## 研究背景与动机

**领域现状**：图像逆问题（去模糊、超分、修复等）通常建模为最大后验估计 $\min_x \frac{1}{2}\|Ax-y\|_2^2 - \log p(x)$，关键在于选择合适的图像先验 $p(x)$。当前最流行的隐式先验框架是 Plug-and-Play (PnP)，它用预训练去噪网络作为先验的代理。去噪器通过 Tweedie 公式与分数函数 $\nabla_x \log p(x)$ 建立联系，被广泛用于 PnP 和扩散采样中。

**现有痛点**：PnP 方法存在两个根本问题。第一，推理时迭代至收敛后，去噪器处理的输入已经是平滑图像而非含噪图像，偏离了其训练分布，造成分布失配。第二，更关键的是，平滑图像不是去噪网络的不动点——反复应用去噪器会产生严重伪影（如图 1(b) 所示），PSNR 迅速下降。实际中只能靠递减步长或提前停止等启发式方法来维持结果质量，理论与实践之间存在鸿沟。

**核心矛盾**：PnP 框架被限制在去噪先验中，而社区已有大量预训练的通用恢复模型（超分、去模糊、修复等），却无法直接用作 PnP 先验。简单替换去噪器为其他恢复模型会导致重建质量严重下降，且 Tweedie 公式无法推广到一般恢复模型。

**本文目标** (1) 如何将通用图像恢复模型（而非仅去噪器）用作图像逆问题中的隐式先验？(2) 如何从理论上推导对应的先验形式？(3) 如何支持多个恢复模型的集成以获得更好的先验质量？

**切入角度**：作者观察到，平滑图像是"退化算子 ∘ 恢复模型"这一复合操作的不动点——即将干净图像先退化再恢复，应该近似得到原图。直接迭代恢复模型 $x_{k+1} = R(x_k)$ 会发散，但迭代复合操作 $x_{k+1} = R(H x_k + w_k)$ 会收敛到有意义的自然图像。这一不动点性质为构建先验提供了理论基础。

**核心 idea**：将恢复模型与其训练退化算子复合，利用复合操作的不动点集距离函数作为显式先验。

## 方法详解

### 整体框架

FiRe 框架的核心是将多个恢复模型-退化算子对 $(R_n, D_n)$ 的不动点集合 $C_n$ 的距离函数作为先验，构建优化问题：$x^* = \arg\min_x \lambda f(x) + \frac{\gamma}{2} \mathbb{E}_\xi[d_{C_\xi}^2(x)]$，其中 $f(x) = \frac{1}{2}\|Ax-y\|^2$ 是数据保真项。由距离函数的梯度可得 $\frac{1}{2}\nabla d_C^2(x) = x - R(D(x))$，这意味着每步迭代只需先退化再恢复，减去原始信号即可得到先验的梯度。

### 关键设计

1. **不动点先验的理论推导**:

    - 功能：为通用恢复模型提供显式先验公式
    - 核心思路：假设恢复模型 $R$ 与退化算子 $D$ 的复合 $T = R \circ D$ 可视为到某个闭合 prox-regular 集合 $C$ 的投影（基于训练目标使恢复图像接近 $C$），则根据距离函数与投影的关系有 $T(x) = x - \frac{1}{2}\nabla d_C^2(x)$。这就将复合操作直接关联到了显式的先验函数 $p(x) \propto \exp(-\frac{1}{2} d_C^2(x))$，从而回到经典的变分框架。
    - 设计动机：直接用恢复模型替换 PnP 中的去噪器会失败，因为平滑图像不是恢复模型的不动点。但平滑图像是 $R \circ D$ 的不动点——这一关键观察让先验的推导成为可能。

2. **FiRe-HQS 算法**:

    - 功能：基于不动点先验的迭代优化算法
    - 核心思路：每步迭代中，对每个恢复-退化模型对 $(R^n, D^n)$，计算残差 $r_k^n = x_k - R^n(H_k^n x_k + w_k^n)$，加权聚合后做数据保真的近端步 $x_{k+1} = \text{prox}_{\lambda f}(x_k - \sum_n \gamma_n r_k^n)$。退化算子中可包含随机噪声，对应期望先验的随机梯度估计，算法退化为随机近端梯度下降。
    - 设计动机：每步迭代都将恢复模型的输入对齐到其训练分布（先退化再恢复），解决了传统 PnP 中的分布失配问题。同时算法具有收敛性保证。

3. **多恢复模型集成**:

    - 功能：通过组合多个不同任务的恢复模型，获得更"好"的先验
    - 核心思路：不同恢复模型的不动点集合 $C_n$ 可能包含不同的伪不动点（如 JPEG 恢复的不动点可能有块效应），但真实自然图像应该同时处于所有不动点集的附近。通过最小化到多个不动点集的加权距离和 $\sum_n \gamma_n d_{C_n}^2(x)$，可以过滤掉各模型特有的伪影，得到更高质量的重建。参数 $\gamma_n$ 控制各先验的影响力。
    - 设计动机：单个恢复模型的不动点集可能不够精确，集成多个互补的模型可以取长补短。例如 SCUNet 的 JPEG 先验产生分段常数区域，去模糊模型保留更多纹理，组合后效果更好。

### 损失函数 / 训练策略

FiRe 本身不需要训练，而是直接利用现成的预训练恢复模型进行推理时优化。核心超参数：$\lambda$ 控制数据保真强度，$\gamma_n$ 控制各先验强度，迭代步数通常 30 步。当使用期望先验时，退化的强度起到类似正则化参数的作用。

## 实验关键数据

### 主实验

| 数据集 | 问题 | FiRe-HQS (集成) | DRP | DPIR | DiffPIR |
|--------|------|---------|-----|------|---------|
| Imnet100 | 高斯去模糊 PSNR | **25.80** | 25.48 | 25.18 | 25.32 |
| Imnet100 | 运动去模糊 PSNR | **30.49** | 25.38 | 30.39 | 29.70 |
| Imnet100 | 4× 超分 PSNR | **23.92** | 23.23 | 23.60 | 23.89 |
| BSD20 | 高斯去模糊 PSNR | **27.00** | 26.18 | 26.14 | 26.67 |
| BSD20 | 运动去模糊 PSNR | **31.67** | 26.05 | 30.95 | 30.85 |
| BSD20 | 4× 超分 PSNR | 25.15 | 23.65 | 24.64 | **26.18** |

FiRe-HQS 使用 SCUNet + SwinIR×2 + Restormer 三模型集成，在大部分场景下优于所有 PnP 和扩散方法。

### 消融实验（单先验对比，Set3C 数据集）

| 恢复先验 | 高斯去模糊 | 运动去模糊 | 4× 超分 |
|---------|-----------|-----------|---------|
| PnP-DRUNet (基线) | 25.93 | 27.95 | 22.54 |
| FiRe-SCUNet JPEG | 27.19 | **31.23** | 24.01 |
| FiRe-SCUNet 盲去噪 | **28.03** | 30.84 | **24.30** |
| FiRe-Restormer 高斯去模糊 | 27.01 | 29.83 | 24.29 |
| FiRe-SwinIR SR×2 | 28.19 | 27.17 | 24.02 |
| FiRe-LAMA 修复 | 24.72 | 26.19 | 21.80 |

### 关键发现
- 大部分恢复先验在 FiRe 框架内都能匹配甚至超越传统去噪 PnP 基线，除了 LAMA 修复先验
- SCUNet 盲去噪器在 FiRe 框架中表现显著优于在 PnP 框架中（28.03 vs 23.91），证明不动点公式有效
- 多先验集成（图 4）通过调整 $\gamma_n$ 可以稳定获得优于单先验的重建质量
- 退化强度起到正则化参数的作用：过弱则先验不够，过强则引入过多噪声
- LAMA 修复先验虽然只做了二值掩码修复训练，但仍能提供有意义的先验（优于伪逆重建），说明恢复模型即使任务差异很大也能隐式编码图像先验

## 亮点与洞察
- **不动点视角的理论洞见**极为精妙：平滑图像不是恢复模型 $R$ 的不动点，但是 $R \circ D$ 的不动点。这一观察将问题从"如何推广 Tweedie 公式"转化为"距离函数梯度=残差"，简洁而有力
- **将传统 PnP 统一到更广的框架中**：当恢复模型是去噪器且 $D$ 是加噪时，FiRe 退化为标准 PnP + 噪声注入策略，为后者提供了理论解释
- **解决了 PnP 的分布失配问题**：每步迭代的恢复模型输入都经过退化处理，始终在其训练分布内
- 将不同恢复模型组合的方式可以推广到任何"多先验"场景，对实际应用（如医学图像重建）有直接价值

## 局限与展望
- prox-regularity 假设较强，实际中不动点集的结构可能不满足；作者也承认 $T = \text{proj}_C$ 对自然图像可能过于理想化
- LAMA 修复先验在 FiRe 中效果不佳，说明恢复模型的训练退化类型与目标问题差距过大时先验质量下降
- 多先验的 $\gamma_n$ 调参仍需手动，缺乏自适应选择策略
- 运行时需调用多个恢复网络的推理，计算成本随模型数量线性增长
- 文中主要在中低分辨率图像上验证，高分辨率和其他模态（如 MRI）的验证不够充分

## 相关工作与启发
- **vs DRP/ShaRP**: DRP 和 ShaRP 同样使用非去噪恢复模型作先验，但其梯度中包含 $H^\top H$ 项限制了信息仅来自 $\text{ker}(H)^\perp$，而 FiRe 的梯度 $x - R(Dx)$ 没有这一限制，能从 $\text{ker}(H)$ 方向也提取先验
- **vs DPIR/DiffPIR**: 这些是主流的 PnP 和扩散 PnP 方法，均限于去噪先验。FiRe 可以利用任意恢复先验且在多数场景下性能更优
- **vs 扩散模型方法**: 扩散模型本质上也依赖 Tweedie 公式和去噪先验，FiRe 的不动点视角提供了一个在理论上更自洽的替代路径

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 不动点视角将通用恢复模型纳入 PnP 框架，理论贡献突出
- 实验充分度: ⭐⭐⭐⭐ 多种逆问题和先验的组合验证全面，但可增加更多高分辨率实验
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨，图示直观，动机-方法-实验的逻辑链条紧密
- 价值: ⭐⭐⭐⭐⭐ 为图像逆问题中利用预训练恢复模型提供了新范式，影响深远

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Variational Garrote for Sparse Inverse Problems](variational_garrote_for_sparse_inverse_problems.md)
- [\[CVPR 2026\] PnP-CM: Consistency Models as Plug-and-Play Priors for Inverse Problems](../../CVPR2026/image_restoration/pnp-cm_consistency_models_as_plug-and-play_priors_for_inverse_problems.md)
- [\[ICML 2026\] Solving Inverse Problems with Flow-based Models via Model Predictive Control](../../ICML2026/image_restoration/solving_inverse_problems_with_flow-based_models_via_model_predictive_control.md)
- [\[CVPR 2026\] Dual Ascent Diffusion for Inverse Problems](../../CVPR2026/image_restoration/dual_ascent_diffusion_for_inverse_problems.md)
- [\[CVPR 2026\] GSNR: Graph Smooth Null-Space Representation for Inverse Problems](../../CVPR2026/image_restoration/gsnr_graph_smooth_null_space_representation_for_inverse_problems.md)

</div>

<!-- RELATED:END -->
