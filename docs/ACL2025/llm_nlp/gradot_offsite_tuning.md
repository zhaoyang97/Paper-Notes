---
title: >-
  [论文解读] GradOT: Training-free Gradient-preserving Offsite-tuning for Large Language Models
description: >-
  [ACL 2025][LLM 其他][Offsite-tuning] 从优化理论角度首次系统分析 Offsite-tuning 问题，提出梯度保持压缩分数（GCS），并基于此设计了 GradOT 方法，对 MHA 使用动态秩分解（DRD）、对 MLP 使用选择性通道剪枝（SCP），在免训练条件下同时实现性能保持和隐私保护。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "Offsite-tuning"
  - "梯度保持压缩"
  - "隐私保护"
  - "模型压缩"
  - "免训练方法"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/gradot_offsite_tuning/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/gradot_offsite_tuning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GradOT: Training-free Gradient-preserving Offsite-tuning for Large Language Models

**会议**: ACL 2025  
**arXiv**: [2507.04455](https://arxiv.org/abs/2507.04455)  
**领域**: LLM 效率  
**关键词**: Offsite-tuning, 梯度保持压缩, 隐私保护, 模型压缩, 免训练方法  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/gradot_offsite_tuning/](https://papernotes.org/ACL2025/llm_nlp/gradot_offsite_tuning/)  

## 一句话总结

从优化理论角度首次系统分析 Offsite-tuning 问题，提出梯度保持压缩分数（GCS），并基于此设计了 GradOT 方法，对 MHA 使用动态秩分解（DRD）、对 MLP 使用选择性通道剪枝（SCP），在免训练条件下同时实现性能保持和隐私保护。

## 研究背景与动机

大语言模型的微调通常需要数据和模型共存于同一位置，这对数据所有者和模型所有者双方都存在隐私风险。Offsite-tuning（OT）是一种有前景的解决方案：模型所有者将原始模型压缩为较弱的"模拟器"（emulator），数据所有者在模拟器上微调 adapter 后返还，模型所有者将 adapter 插回原始模型。

现有 OT 方法存在两个核心问题：

**缺乏理论分析**：现有方法（OT、CRaSh、ScaleOT）高度依赖经验验证，没有系统的理论基础

**计算开销大**：原始 OT 方法需要知识蒸馏，计算代价高昂，难以应用于大规模 LLM

## 方法详解

### 整体框架

GradOT 的核心思想是：**好的模拟器应当保持 adapter 梯度一致性的同时引入足够大的损失差异**（前者保证性能，后者保护隐私）。

工作流程：
1. 模型所有者对原始模型的中间层进行梯度保持压缩，生成模拟器
2. 模拟器连同 adapter 发送给数据所有者
3. 数据所有者在模拟器上微调 adapter
4. 微调后的 adapter 返回模型所有者，与原始中间层组合为最终 Plug-in 模型

### 关键设计

**梯度保持压缩分数（GCS）**：

$$\text{GCS}(\delta_i) = \underbrace{||\frac{\partial^2 \ell}{\partial w_i^2} \delta_i||_1}_{\text{性能保持}} \underbrace{- \lambda \frac{\partial \ell}{\partial w_i} \odot \delta_i}_{\text{隐私保护}}$$

- Term 1（Hessian 项）：最小化压缩引入的梯度变化，保证 adapter 在模拟器上的梯度方向与原始模型一致
- Term 2（一阶梯度项）：最大化损失差异以保护隐私
- λ 控制隐私-效用权衡

**动态秩分解（DRD）**——用于 MHA：
- 对注意力层权重执行截断 SVD 分解
- 基于 GCS 分数选择保留的奇异值索引，而非传统的按奇异值大小排序
- 始终选择 top 5% 的秩以确保评分准确性

**选择性通道剪枝（SCP）**——用于 MLP：
- 利用 MLP 中间维度远大于输入/输出维度的特性
- 在中间维度上搜索最优通道子集，同时最小化 up/down 投影矩阵的 GCS 分数

**Hessian 近似**：采用 Kronecker 因子分解近似（KFAC）Fisher 矩阵，避免直接计算 P×P 的完整 Hessian

## 实验关键数据

### 主实验

在 OPT-1.3B 上的 8 个数据集评估（Avg. 准确率）：

| 方法 | 类别 | Plug-in Avg. | Δ (Emu.FT → Plug-in) |
|------|------|-------------|----------------------|
| Full FT（上界） | - | 49.9 | - |
| OT（含蒸馏） | Post-Training | 49.0 | 2.4 |
| ScaleOT | Post-Training | 49.9 | 3.7 |
| OT†（免训练） | Training-free | 46.5 | 3.3 |
| CRaSh | Training-free | 48.4 | 4.8 |
| **GradOT** | **Training-free** | **49.8** | **4.8** |

关键发现：
- GradOT 的 Plug-in 性能（49.8）几乎追平完整微调（49.9）和需要后训练的 ScaleOT（49.9）
- GradOT 的 Δ 值高达 4.8，与 CRaSh 持平，说明隐私保护能力强
- GradOT 的模拟器零样本性能最低（27.3），进一步验证了隐私保护效果

### 关键发现

1. **性能与隐私的兼得**：GradOT 在 Plug-in 模型性能和隐私保护（Emulator ZS 性能低 = 隐私好）两方面均表现优异
2. **理论驱动优于经验驱动**：GradOT 作为有理论支撑的免训练方法，显著超越了同为免训练的 OT†（46.5 vs 49.8）
3. **梯度保持的有效性**：Emulator FT 到 Plug-in 的性能提升（Δ=4.8）证实了在模拟器上训练的 adapter 能有效迁移到原始模型
4. **不同组件差异化压缩的合理性**：对 MHA 和 MLP 使用不同压缩策略（秩分解 vs 通道剪枝）并设置独立的 λ 参数，优于统一策略

## 亮点与洞察

- **首个对 OT 问题的形式化理论分析**：将 OT 目标清晰分解为性能保持和隐私保护两个优化项
- **GCS 分数的通用性**：基于权重/梯度的分析不依赖于特定模型结构，适用于不同 Transformer 模型
- **免训练优势**：相比需要知识蒸馏等后训练步骤的方法，GradOT 仅需一次前向-反向传播即可完成压缩，计算效率显著更高
- **差异化压缩策略的启发**：MHA 层更适合秩压缩（保留核心注意力模式），MLP 层更适合通道剪枝（中间维度冗余大）

## 局限性

- 主实验仅在 OPT-1.3B 上验证，缺少在更大规模模型（7B+）上的全面评估
- KFAC 近似 Hessian 的精度在深层网络中可能下降
- λ 参数的选择依赖经验调优，缺少自适应机制
- 仅考虑了适配器为模型首尾层的设定，没有讨论 LoRA 等更灵活的适配器形式

## 相关工作

- Offsite-tuning 系列：OT (Xiao et al. 2023) 使用 LayerDrop + 知识蒸馏；CRaSh (Zhang et al. 2023) 用重复共享层替换；ScaleOT (Yao et al. 2025) 用强化学习估计层级重要性
- 隐私保护：联邦学习（保护数据隐私）vs OT（同时保护模型和数据隐私）
- 模型压缩理论：Fisher 信息矩阵、KFAC 近似等用于估计权重重要性

## 评分

| 维度 | 分数 |
|------|------|
| 新颖性 | ⭐⭐⭐⭐ |
| 技术深度 | ⭐⭐⭐⭐⭐ |
| 实验充分性 | ⭐⭐⭐ |
| 写作质量 | ⭐⭐⭐⭐ |
| 实用影响 | ⭐⭐⭐⭐ |
| 综合评分 | 7.5/10 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Robust Utility-Preserving Text Anonymization Based on Large Language Models](robust_utility-preserving_text_anonymization_based_on_large_language_models.md)
- [\[ACL 2025\] PiFi: Plug-in and Fine-tuning: Bridging the Gap between Small Language Models and Large Language Models](plugin_finetuning_bridge.md)
- [\[ACL 2025\] Training-free LLM Merging for Multi-task Learning](training-free_llm_merging_for_multi-task_learning.md)
- [\[ACL 2025\] GORP: Continual Gradient Low-Rank Projection Fine-Tuning for LLMs](gorp_continual_gradient_projection.md)
- [\[ACL 2025\] Gradient-Adaptive Policy Optimization: Towards Multi-Objective Alignment of Large Language Models](gapo_multi_objective_alignment.md)

</div>

<!-- RELATED:END -->
