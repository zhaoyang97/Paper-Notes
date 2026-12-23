---
title: >-
  [论文解读] Elucidated Rolling Diffusion Models for Probabilistic Forecasting of Complex Dynamics
description: >-
  [NeurIPS 2025][图像恢复][扩散模型] 提出 ERDM，首次将滚动扩散（Rolling Diffusion）框架与 EDM 的原则性设计（噪声调度、预条件化、Heun 采样器）成功统一，通过渐进噪声调度显式建模不确定性增长，在 Navier-Stokes 和 ERA5 天气预报任务上显著优于自回归 EDM 基线。
tags:
  - "NeurIPS 2025"
  - "图像恢复"
  - "扩散模型"
  - "EDM"
  - "probabilistic forecasting"
  - "weather prediction"
  - "Navier-Stokes"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/image_restoration/elucidated_rolling_diffusion_models_for_probabilistic_forecasting_of_complex_dyn/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/image_restoration/elucidated_rolling_diffusion_models_for_probabilistic_forecasting_of_complex_dyn/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Elucidated Rolling Diffusion Models for Probabilistic Forecasting of Complex Dynamics

**会议**: NeurIPS 2025  
**arXiv**: [2506.20024](https://arxiv.org/abs/2506.20024)  
**代码**: [NVlabs/ERDM](https://github.com/NVlabs/ERDM)  
**领域**: 图像生成  
**关键词**: rolling diffusion, EDM, probabilistic forecasting, weather prediction, Navier-Stokes  
**网页版**: [https://papernotes.org/NeurIPS2025/image_restoration/elucidated_rolling_diffusion_models_for_probabilistic_forecasting_of_complex_dyn/](https://papernotes.org/NeurIPS2025/image_restoration/elucidated_rolling_diffusion_models_for_probabilistic_forecasting_of_complex_dyn/)  

## 一句话总结

提出 ERDM，首次将滚动扩散（Rolling Diffusion）框架与 EDM 的原则性设计（噪声调度、预条件化、Heun 采样器）成功统一，通过渐进噪声调度显式建模不确定性增长，在 Navier-Stokes 和 ERA5 天气预报任务上显著优于自回归 EDM 基线。

## 背景与动机

复杂动力系统的概率预测（如中期天气预报 ≤15 天）面临两大核心挑战：

1. **不确定性随时间增长**：大气的混沌特性使得远期预测的不确定性远大于近期，标准扩散模型对所有时间步施加均匀噪声，无法捕捉这种渐进增长
2. **自回归生成效率低**：当前主流方法逐步生成单个快照（如 GenCast），需要完整的反向扩散过程来生成每一步，计算成本高昂

滚动序列扩散模型（RSDM）通过为不同 lead time 施加递增噪声来缓解上述问题，但现有 RSDM 均基于 DDPM，未能利用 EDM 框架中更优的网络预条件化、损失加权和二阶采样器等关键设计。

## 核心问题

如何将 EDM 的原则性设计（噪声调度、预条件化、损失加权、采样器）系统性地移植到滚动扩散的渐进噪声设置中，同时解决时序损失加权和首窗初始化等技术难题？

## 方法详解

### 1. 滚动 EDM 噪声调度

ERDM 在窗口大小为 $W$ 的序列上操作，为每个快照 $w$ 分配递增的噪声水平。核心噪声调度定义为：

$$\bar{\sigma}_w(t) = \left(\sigma_{\max}^{1/\rho} + t_{w,t}(\sigma_{\min}^{1/\rho} - \sigma_{\max}^{1/\rho})\right)^\rho$$

其中 $t_{w,t} = 1 - \frac{w-t}{W}$ 是局部扩散时间。关键参数是曲率 $\rho$：EDM 默认 $\rho=7$ 在 ERDM 中效果不佳，作者发现 $\rho=-10$ 更优——这使得各快照在较低噪声水平下运行，为去噪提供更多信息。

噪声调度满足：$\sigma_{\min} = \bar{\sigma}_1(1) < \bar{\sigma}_1(0) = \bar{\sigma}_2(1) < \cdots < \bar{\sigma}_W(0) = \sigma_{\max}$，保证窗口推进时噪声水平自然衔接。

### 2. 概率流 ODE 与采样

对于含渐进噪声的窗口序列 $\bar{\bm{x}}_{1:W}$，概率流 ODE 为：

$$\mathrm{d}\bar{\bm{x}} = -\text{diag}(\bar{\sigma}_1(t)\dot{\sigma}_1(t)\mathbf{I}_D, \ldots, \bar{\sigma}_W(t)\dot{\sigma}_W(t)\mathbf{I}_D) \nabla_{\bar{\bm{x}}} \log p(\bar{\bm{x}}; \bar{\bm{\sigma}}(t)) \mathrm{d}t$$

采样过程：每完成一轮 ODE 积分（$t: 0 \to 1$），第一个快照完全去噪并输出，剩余快照左移一位，末尾追加新的纯噪声快照，重复此过程。NFE 相比自回归 EDM 减少 **5×**。

### 3. 不确定性感知损失加权

EDM 原有的损失加权 $\lambda(\sigma)$ 保证目标网络 $F_\theta$ 输入输出方差为 1。ERDM 在此基础上引入对数正态 PDF 加权：

$$\text{有效加权} = \lambda(\bar{\sigma}_w) \cdot f(\bar{\sigma}_w; P_{\text{mean}}, P_{\text{std}})$$

$f(\bar{\sigma}_w)$ 突出中间噪声水平的快照——这些位置是确定性向随机性过渡的关键区域，对模型学习最为重要。消融发现 $P_{\text{mean}} > 0$（EDM 默认 $-1.2$）对 ERDM 至关重要。

### 4. 首窗初始化策略

用外部预测器（如预训练的 EDM）生成 $\hat{\bm{y}}_{1:W}$，然后添加噪声：$\bar{\bm{x}}_w \sim \mathcal{N}(\hat{\bm{y}}_w, \bar{\sigma}_w^2(0)\mathbf{I}_D)$。相比从纯噪声初始化，这种方法避免了分散去噪器的学习容量。

### 5. 混合时空架构

在 2D ADM U-Net 中插入因果时序注意力层（位于每个下采样/上采样块之前），时序层同样接收噪声水平信息。这种混合 3D 架构比简单地将时间维度堆叠到通道维度效果好 **4×**。

## 实验关键数据

### Navier-Stokes 流体动力学（64 步轨迹，50 成员集成）

| 方法 | 末端 CRPS | 校准性 |
|------|----------|--------|
| EDM W=1（自回归） | 基线 | 明显欠分散 |
| EDM W=4 | 第二 | 欠分散 |
| DYffusion | 与 EDM W=4 相当 | 中等 |
| **ERDM W=6** | **比 EDM W=4 好 50%** | **最优** |

ERDM 从第 15 步后持续保持 ~50% 的 CRPS 优势，长期预测能力显著更强。

### ERA5 天气预报（1.5° 分辨率，15 天，10 成员集成）

| 对比对象 | 相对 CRPS 提升 | 训练成本 |
|---------|---------------|---------|
| EDM 基线 | **ERDM 提升 ~10%** | 4 H200 × 5天 |
| IFS ENS（数值模型） | 中长期竞争力相当 | 计算密集 |
| NeuralGCM ENS | 中长期表现相当 | 128 v5 TPU × 10天 |
| GenCast | 相似架构，不同分辨率 | 32 v5 TPU × 3.5天 |

ERDM 的功率谱与物理模型 IFS ENS 相当，物理真实性极高；NeuralGCM 则在中高频段低估能量。

### 推理效率（15 天，5 成员，A100）

| 模型 | NFE | 推理时间(s) | GPU 内存(GB) |
|------|-----|-----------|-------------|
| EDM | 600 | 237 | 21 |
| **ERDM** | **120** | **209** | 49 |

ERDM 的 NFE 减少 5×，总推理时间反而略快，但内存占用翻倍。

### 关键消融结论

1. **噪声调度 $\rho=-10$** vs $\rho=7$（EDM 默认）：CRPS 差 2×
2. **固定 vs 随机噪声调度**：随机训练性能降 ~2×
3. **对数正态损失加权**：去掉后性能降 >2×
4. **时空架构 vs 通道堆叠**：架构不当导致 4× 性能退化

## 亮点

1. **首个成功将 EDM 与滚动扩散统一**的框架，系统性解决了噪声调度、预条件化、采样器的适配问题
2. 识别出**三个关键设计选择**：$\rho=-10$ 曲率、对数正态损失加权、时空混合架构，缺一不可
3. 训练仅需 **4 GPU × 5 天**，远低于 NeuralGCM（128 TPU × 10 天），但中长期预测性能相当
4. 物理真实性（功率谱）达到数值模型 IFS ENS 的水平，这对 ML 天气模型极为罕见

## 局限与展望

1. 3D 去噪器架构的 **GPU 内存需求翻倍**（49GB vs 21GB），限制了向更高分辨率扩展
2. 短期天气预报（<2 天）性能不如 IFS ENS，受制于 EDM 初始化策略和架构非针对天气优化
3. 依赖外部模型初始化首窗，增加了系统复杂度
4. 显式损失加权可能不如重要性采样方法，留有改进空间

## 与相关工作的对比

| 维度 | RSDM/FIFO-Diffusion | GenCast | ERDM |
|------|---------------------|---------|------|
| 扩散基础 | DDPM | EDM | **EDM** |
| 渐进噪声 | ✓ | ✗ | **✓** |
| 预条件化 | 无 | EDM 标准 | **向量化 EDM** |
| 损失加权 | 简单 | EDM 标准 | **不确定性感知** |
| 时空架构 | 基础 | 图网络 | **混合 3D U-Net** |

## 启发与关联

1. **渐进噪声 = 自然的不确定性建模**：在任何具有递增不确定性的序列预测任务中，渐进噪声调度都是比均匀噪声更合理的选择
2. **EDM 设计原则的可移植性**：预条件化和损失加权不仅适用于图像生成，可系统性地移植到科学计算中的扩散建模
3. **滚动窗口机制**：通过窗口推进而非逐步自回归，本质上是一种"并行化的自回归"，在信息传递效率和计算成本之间取得了更好平衡

## 评分

- 新颖性: ⭐⭐⭐⭐ — 首次成功统一 EDM 与滚动扩散，三个关键贡献均有实质性创新
- 实验充分度: ⭐⭐⭐⭐⭐ — 双基准（流体+天气）、多基线、全面消融、功率谱分析、校准评估
- 写作质量: ⭐⭐⭐⭐ — 数学推导严谨，算法描述清晰，图示直观
- 价值: ⭐⭐⭐⭐⭐ — 为科学动力系统的扩散预测提供了强大通用框架

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Encoder-Decoder Diffusion Language Models for Efficient Training and Inference](encoder-decoder_diffusion_language_models_for_efficient_training_and_inference.md)
- [\[ICCV 2025\] UniRes: Universal Image Restoration for Complex Degradations](../../ICCV2025/image_restoration/unires_universal_image_restoration_for_complex_degradations.md)
- [\[CVPR 2026\] BHCast: Unlocking Black Hole Plasma Dynamics from a Single Blurry Image with Long-Term Forecasting](../../CVPR2026/image_restoration/bhcast_unlocking_black_hole_plasma_dynamics_from_a_single_blurry_image_with_long.md)
- [\[NeurIPS 2025\] Adaptive Discretization for Consistency Models](adaptive_discretization_for_consistency_models.md)
- [\[ICML 2026\] Consistent Diffusion Language Models](../../ICML2026/image_restoration/consistent_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
