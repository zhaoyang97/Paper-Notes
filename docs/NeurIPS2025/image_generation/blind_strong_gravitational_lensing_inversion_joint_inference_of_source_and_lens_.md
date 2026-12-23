---
title: >-
  [论文解读] Blind Strong Gravitational Lensing Inversion: Joint Inference of Source and Lens Mass with Score-Based Models
description: >-
  [NeurIPS 2025][图像生成][强引力透镜] 首次将 score-based 生成模型先验应用于强引力透镜的盲反演——联合推断背景源天体形态和透镜质量分布参数，通过将 GibbsDDRM 扩展到连续时间域实现采样，重建残差与观测噪声一致，透镜参数边际后验无系统偏差。 领域现状：Score-based 模型已成功用于…
tags:
  - "NeurIPS 2025"
  - "图像生成"
  - "强引力透镜"
  - "盲反演"
  - "Score-based模型"
  - "联合推断"
  - "暗物质"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/image_generation/blind_strong_gravitational_lensing_inversion_joint_inference_of_source_and_lens_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/image_generation/blind_strong_gravitational_lensing_inversion_joint_inference_of_source_and_lens_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Blind Strong Gravitational Lensing Inversion: Joint Inference of Source and Lens Mass with Score-Based Models

**会议**: NeurIPS 2025  
**arXiv**: [2511.04792](https://arxiv.org/abs/2511.04792)  
**代码**: 有  
**领域**: 科学计算 / 天文学 / 生成模型  
**关键词**: 强引力透镜, 盲反演, Score-based模型, 联合推断, 暗物质  
**网页版**: [https://papernotes.org/NeurIPS2025/image_generation/blind_strong_gravitational_lensing_inversion_joint_inference_of_source_and_lens_/](https://papernotes.org/NeurIPS2025/image_generation/blind_strong_gravitational_lensing_inversion_joint_inference_of_source_and_lens_/)  

## 一句话总结
首次将 score-based 生成模型先验应用于强引力透镜的盲反演——联合推断背景源天体形态和透镜质量分布参数，通过将 GibbsDDRM 扩展到连续时间域实现采样，重建残差与观测噪声一致，透镜参数边际后验无系统偏差。

## 研究背景与动机

**领域现状**：Score-based 模型已成功用于天文学逆问题（干涉成像、引力透镜源重建、宇宙学场推断等）。在强引力透镜中，它们作为数据驱动的先验可以从扭曲的多重像中推断背景源。

**现有痛点**：
   - 之前的 score-based 透镜分析假设透镜质量分布（即前向算子）已知，但实际中透镜参数也是未知的
   - 联合推断源和透镜（"盲反演"）极具挑战——透镜参数后验包含多个局部极小值，源和透镜之间存在退化性
   - 之前的盲反演只能用解析先验（高斯假设或平滑约束），限制了源重建的灵活性

**核心矛盾**：score-based 先验很有表达力但需要已知前向算子（透镜模型），而天文学中前向算子本身就是未知的——需要同时推断数据和算子。

**本文目标** 在 score-based 先验框架下实现源和透镜的联合推断（盲反演）。

**切入角度**：将离散时间的 GibbsDDRM（一种用于未知前向算子逆问题的扩散采样器）改编到连续时间域，结合两种似然 score 近似（CLA 和 ΠiGDM）。

**核心 idea**：连续时间 GibbsDDRM + score-based 源先验 + 参数化透镜模型 = 首次实现 score-based 盲透镜反演。

## 方法详解

### 整体框架
联合后验采样：$p(\mathbf{x}, \boldsymbol{\ell} | \mathbf{y})$，其中 $\mathbf{x}$ 是像素化源，$\boldsymbol{\ell}$ 是 12 个透镜参数（椭率幂律轮廓 + 外部剪切 + 多极矩）。交替采样：(1) 固定 $\boldsymbol{\ell}$，用 guidance-based 扩散采样器采 $\mathbf{x}$；(2) 固定 $\mathbf{x}$，用 Langevin 动力学采 $\boldsymbol{\ell}$。前向模型 $\mathbf{y} = A_{\boldsymbol{\ell}} \mathbf{x} + \boldsymbol{\eta}$ 是线性的（给定 $\boldsymbol{\ell}$），噪声高斯。

### 关键设计

1. **连续时间 GibbsDDRM**:

    - 功能：将离散时间的 GibbsDDRM 扩展到连续时间 SDE 框架
    - 核心思路：在反向 SDE 中交替更新源（扩散 guidance）和透镜参数（Langevin），利用 score-based 先验 $\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t)$ 加上近似似然 score $\nabla_{\mathbf{x}_t} \log p_t(\mathbf{y} | \mathbf{x}_t)$
    - 设计动机：连续时间允许使用 VE-SDE（variance-exploding）的灵活噪声调度，避免离散时间的步长限制

2. **两种似然 score 近似**:

    - 功能：近似不可处理的 $\nabla_{\mathbf{x}_t} \log p_t(\mathbf{y} | \mathbf{x}_t)$
    - CLA (Conditional Likelihood Approximation)：假设 $p_t(\mathbf{y} | \mathbf{x}_t)$ 与 $p(\mathbf{y} | \hat{\mathbf{x}}_0(\mathbf{x}_t))$ 成比例
    - ΠiGDM：使用投影近似，更精确但计算稍贵
    - 设计动机：精确计算需要对所有可能的 $\mathbf{x}_0$ 积分，两种近似在不同场景有不同的精度-效率权衡

3. **透镜参数采样**:

    - 功能：在给定源重建下采样 12 个透镜宏参数
    - 核心思路：利用前向模型的可微性，对 $\boldsymbol{\ell}$ 做梯度基 Langevin 步骤。每个源样本后追加 500 个条件透镜样本以充分探索参数空间
    - 设计动机：参数空间中存在多个局部极小值，MCMC 采样（而非单点优化）可以量化不确定性

### 损失函数 / 训练策略
- Score 模型在模拟的未透镜星系图像上预训练
- 透镜模拟使用 Caustics 代码（EPL + 外部剪切 + m=3 多极矩 + PSF）
- 联合采样产生 406 个源-透镜联合样本

## 实验关键数据

### 主实验
在模拟强透镜系统上的重建质量：

| 指标 | 结果 | 说明 |
|------|------|------|
| 残差一致性 | 残差/噪声 ~ N(0,1) | 重建与观测差异等于测量噪声 |
| 透镜参数偏差 | 真值在边际后验内 | 无系统偏差 |
| 源重建保真度 | 与真实源高度一致 | 捕捉了精细结构 |
| 后验样本数 | 406 联合样本 | 各增 500 条件透镜样本 |

### 消融：CLA vs ΠiGDM

| 近似方法 | 源重建质量 | 透镜参数精度 | 计算成本 |
|--------|----------|-----------|---------|
| CLA | 良好 | 良好 | 较低 |
| ΠiGDM | 更好 | 更好 | 较高 |

### 关键发现
- **首次成功的 score-based 盲透镜反演**：之前只有在已知透镜下的条件反演
- **残差统计验证**：规范化残差的分布与单位高斯一致，是重建质量的金标准
- **12 个透镜参数的边际后验均无偏**：真值落在后验的可信区间内
- **多模态后验被捕获**：联合采样能发现源和透镜参数之间的退化方向
- **连续时间比离散时间更稳定**：VE-SDE 的噪声调度比 DDPM 步骤更灵活

## 亮点与洞察
- **将盲逆问题的 ML 方法（GibbsDDRM）成功搬到天文学**——展示了 ML 逆问题方法在科学领域的直接迁移价值
- **"联合推断源+透镜"**解锁了 score-based 模型在引力透镜科学中的完整应用——之前假设透镜已知是一个严重的实用性限制
- 对即将到来的 Rubin/LSST 和 Euclid 巡天（预计发现 20 万个强透镜系统）的自动分析管道有直接指导意义

## 局限与展望
- 目前仅在模拟数据上验证，真实 HST/JWST 观测的测试待完成
- 12 参数的透镜模型是参数化的，更复杂的质量分布（如暗物质子结构）需要扩展
- 计算成本仍较高：406 个联合样本需要显著的 GPU 时间
- 仅测试了单透镜系统，群透镜的多透镜平面情况更复杂
- Score 模型的先验训练数据对源重建质量有直接影响——域外源可能重建不佳

## 相关工作与启发
- **vs 传统 MCMC 透镜分析（PyAutoLens）**：PyAutoLens 用参数化源（Sersic），本文用 score-based 非参数先验
- **vs GibbsDDRM (Murata et al.)**：本文首次将其扩展到连续时间且应用于科学逆问题
- **vs Adam et al. (2022)**：之前的 score-based 透镜分析假设已知透镜，本文松弛了此假设
- 对其他科学盲反演问题（如射电干涉成像中的校准+成像联合推断）有方法论参考

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次 score-based 盲透镜反演，科学意义大
- 实验充分度: ⭐⭐⭐ Workshop 级别但残差验证严谨，真实数据待测
- 写作质量: ⭐⭐⭐⭐ 天文学和 ML 的概念衔接好
- 价值: ⭐⭐⭐⭐ 对引力透镜分析和大型巡天数据处理有直接推动

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Denoising Weak Lensing Mass Maps with Diffusion Model and Generative Adversarial Network](denoising_weak_lensing_mass_maps_with_diffusion_model_and_generative_adversarial.md)
- [\[NeurIPS 2025\] Generative Model Inversion Through the Lens of the Manifold Hypothesis](generative_model_inversion_through_the_lens_of_the_manifold_hypothesis.md)
- [\[NeurIPS 2025\] Ψ-Sampler: Initial Particle Sampling for SMC-Based Inference-Time Reward Alignment in Score Models](psi-sampler_initial_particle_sampling_for_smc-based_inference-time_reward_alignm.md)
- [\[ECCV 2024\] Source Prompt Disentangled Inversion for Boosting Image Editability with Diffusion Models](../../ECCV2024/image_generation/source_prompt_disentangled_inversion_for_boosting_image_editability_with_diffusi.md)
- [\[ICCV 2025\] Joint Diffusion Models in Continual Learning](../../ICCV2025/image_generation/joint_diffusion_models_in_continual_learning.md)

</div>

<!-- RELATED:END -->
