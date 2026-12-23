---
title: >-
  [论文解读] Representation Learning for Spatiotemporal Physical Systems
description: >-
  [CVPR2025][自监督学习][时空物理系统] 系统评估通用自监督方法在时空物理系统上学习物理相关表征的能力，发现在潜空间做预测的 JEPA 显著优于像素级重建的 MAE 和自回归模型，接近专用物理建模方法 DISCO。 - 机器学习在时空物理系统上的应用主要聚焦逐帧预测：（surrogate modeling）…
tags:
  - "CVPR2025"
  - "自监督学习"
  - "时空物理系统"
  - "JEPA"
  - "表征学习"
  - "参数估计"
  - "掩码自编码器"
  - "物理建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/self_supervised/representation_learning_for_spatiotemporal_physical_systems/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/self_supervised/representation_learning_for_spatiotemporal_physical_systems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Representation Learning for Spatiotemporal Physical Systems

**会议**: CVPR2025  
**arXiv**: [2603.13227](https://arxiv.org/abs/2603.13227)  
**代码**: [GitHub](https://github.com/helenqu/physical-representation-learning)  
**领域**: 自监督  
**关键词**: 自监督学习, 时空物理系统, JEPA, 表征学习, 参数估计, 掩码自编码器, 物理建模  
**网页版**: [https://papernotes.org/CVPR2025/self_supervised/representation_learning_for_spatiotemporal_physical_systems/](https://papernotes.org/CVPR2025/self_supervised/representation_learning_for_spatiotemporal_physical_systems/)  

## 一句话总结
系统评估通用自监督方法在时空物理系统上学习物理相关表征的能力，发现在潜空间做预测的 JEPA 显著优于像素级重建的 MAE 和自回归模型，接近专用物理建模方法 DISCO。

## 背景与动机
- 机器学习在时空物理系统上的应用主要聚焦**逐帧预测**（surrogate modeling），目标是学习系统演化的精确模拟器
- 但这些模拟器训练昂贵且在自回归 rollout 时存在误差累积问题
- 更重要的问题: 对于下游科学任务（如估计系统的物理参数），什么样的学习范式能最有效地提取物理相关信息？
- 参数估计能力是衡量模型"理解"底层物理的可量化指标——这些参数控制系统的时间演化
- 现有工作很少关注不同学习范式在物理表征质量上的差异

## 核心问题
通用自监督学习方法能否有效学习到物理上有意义的时空表征？潜空间预测 vs 像素级重建，哪种范式更适合提取物理信息？

## 方法详解

### 1. JEPA（联合嵌入预测架构）
- 基于 VICReg 损失的时序 JEPA: 给定 T 步的样本 x_{0:T}，将相邻 k 帧为一组，用编码器 f 编码，用预测器 g 在潜空间预测下一组 k 帧的表征
- 损失函数 = 不变性项（MSE）+ 方差正则 + 协方差正则，防止模式塌缩
- 编码器: 3D CNN（ConvNeXt 风格），输出 l/16 × w/16 × 128
- 预测器: 带逆瓶颈的 CNN
- **关键**: 在潜空间而非像素空间做预测，避免学习低级细节

### 2. 掩码自编码器（VideoMAE）
- 标准 VideoMAE ViT-tiny/16 架构
- 时序管掩码: 所有帧使用相同空间掩码
- 最小化被掩码区域的像素级重建误差
- 编码器输出 l/16 × w/16 × t/2 × 384

### 3. 物理建模基线
- **DISCO**: 上下文算子学习，从短上下文窗口推断轨迹特定的演化规则，嵌入维度 1×384
- **MPP**: 自回归基础模型，像素级逐帧预测，使用发布的预训练 AViT-tiny 权重

### 4. 微调与评估
- 冻结编码器，在其上训练一个 attentive probe（100 epochs）
- 评估任务: 物理参数回归（MSE 损失）
- MPP 因未在目标数据集上预训练，改用端到端微调

### 评估的物理系统（来自 The Well 数据集）
1. **活性物质**: 活性杆状粒子在 Stokes 流体中的集体动力学，参数: α（活性偶极强度）、ζ（粒子对齐强度）
2. **Rayleigh-Bénard 对流**: 下方加热、上方冷却的水平流体层形成对流胞，参数: Rayleigh 数 ν、Prandtl 数 κ
3. **剪切流**: 不同速度平行流动的流体层间的边界，参数: Reynolds 数、Schmidt 数

## 实验关键数据

### 物理参数估计 MSE（↓）

| 方法 | 活性物质 | 剪切流 | Rayleigh-Bénard |
|------|---------|--------|-----------------|
| **JEPA** | **0.079** | **0.38** | **0.13** |
| VideoMAE | 0.160 | 0.67 | 0.18 |
| DISCO | 0.057 | 0.13 | 0.01 |
| MPP (端到端微调) | 0.230 | 0.59 | 0.08 |

- JEPA 相比 VideoMAE: 活性物质提升 51%、剪切流提升 43%、Rayleigh-Bénard 提升 28%
- JEPA 接近 DISCO（专用物理建模方法），在活性物质上差距仅 0.022

### 数据效率（剪切流）

| 微调数据比例 | JEPA | VideoMAE |
|-------------|------|---------|
| 10% | 0.57 | 0.98 |
| 50% | 0.40 | 0.75 |
| 100% | 0.38 | 0.67 |

- JEPA 用 10% 数据（0.57）已优于 VideoMAE 用 100% 数据（0.67）

## 亮点
1. **潜空间预测 >> 像素级重建**: 核心发现简洁有力，JEPA 在所有系统上都大幅优于 VideoMAE
2. **不是所有物理建模方法都更好**: MPP（自回归模型）甚至不如通用 JEPA，与 NLP 领域中自回归模型在非生成任务上逊于编码器模型的发现一致
3. **极佳的数据效率**: JEPA 的微调数据 scaling 行为优于 VideoMAE
4. **DISCO 和 JEPA 都是潜空间预测模型**: 两个最佳方法的共同特征是在潜空间操作，揭示了核心设计原则
5. **有代码**: 提供了完整的实验代码

## 局限与展望
- 仅评估了 3 个物理系统，覆盖范围有限（均为 2D PDE 系统）
- JEPA 编码器为 3D CNN，未探索 ViT 架构的 JEPA
- 下游任务仅限参数估计，未探索分类（如层流 vs 湍流）等其他科学任务
- DISCO 在 Rayleigh-Bénard 上（MSE=0.01）远超 JEPA（0.13），说明物理归纳偏置在某些系统上仍然关键
- 未分析 JEPA 学到的表征"看到"了什么物理信息

## 与相关工作的对比
- vs. **VideoMAE**: JEPA 全面胜出，证明潜空间预测优于像素重建
- vs. **MPP（自回归基础模型）**: 通用 JEPA 甚至优于端到端微调的 MPP，说明下一帧预测范式不一定适合表征学习
- vs. **DISCO**: 专用物理建模方法仍有优势（特别在 Rayleigh-Bénard 上），但通用 JEPA 差距不大
- vs. **V-JEPA/I-JEPA**: 本文的 JEPA 是针对物理系统设计的变体，使用 3D CNN 而非 ViT

## 启发与关联
- 对科学机器学习社区的重要启示: 不一定要追求最精确的 surrogate model，潜空间预测范式对下游任务可能更好
- 与 LeCun 的 JEPA 哲学一致: 抽象表征比像素级重建更有效
- 自回归 vs 编码器 的取舍在物理 AI 和 NLP 中出现了相似规律
- 为物理系统的基础模型设计提供了新方向: 也许应该用 JEPA 而非自回归范式

## 评分
- 新颖性: ⭐⭐⭐⭐ (首次系统性比较自监督范式在物理系统参数估计上的效果)
- 实验充分度: ⭐⭐⭐ (3 系统 × 4 方法，但下游任务较单一)
- 写作质量: ⭐⭐⭐⭐⭐ (简洁清晰，核心发现一目了然)
- 价值: ⭐⭐⭐⭐ (对科学 ML 社区有重要指导意义)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] QAEncoder: Towards Aligned Representation Learning in Question Answering Systems](../../ACL2025/self_supervised/qaencoder_aligned_representation.md)
- [\[CVPR 2025\] CheXWorld: Image World Modeling for Radiograph Representation Learning](chexworld_exploring_image_world_modeling_for_radiograph_representation_learning.md)
- [\[CVPR 2025\] Spectral State Space Model for Rotation-Invariant Visual Representation Learning](spectral_state_space_model_for_rotation-invariant_visual_representation_learning.md)
- [\[ICML 2025\] Generalization Analysis for Supervised Contrastive Representation Learning under Non-IID Settings](../../ICML2025/self_supervised/generalization_analysis_for_supervised_contrastive_representation_learning_under.md)
- [\[ICCV 2025\] Scaling Language-Free Visual Representation Learning](../../ICCV2025/self_supervised/scaling_languagefree_visual_representation_learning.md)

</div>

<!-- RELATED:END -->
