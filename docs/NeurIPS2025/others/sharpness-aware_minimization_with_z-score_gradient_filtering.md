---
title: >-
  [论文解读] Sharpness-Aware Minimization with Z-Score Gradient Filtering
description: >-
  [NeurIPS 2025 (OPT Workshop)][Sharpness-Aware Minimization] 提出 Z-Score Filtered SAM (ZSAM)，通过对每层梯度进行 Z-Score 统计过滤，仅保留最显著的梯度分量进行扰动上升步骤，从而引导优化器更有效地搜索平坦极小值，在多个数据集和架构上一致提升测试精度。
tags:
  - "NeurIPS 2025 (OPT Workshop)"
  - "Sharpness-Aware Minimization"
  - "梯度过滤"
  - "Z-Score"
  - "泛化"
  - "平坦极小值"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/others/sharpness-aware_minimization_with_z-score_gradient_filtering/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/others/sharpness-aware_minimization_with_z-score_gradient_filtering/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Sharpness-Aware Minimization with Z-Score Gradient Filtering

**会议**: NeurIPS 2025 (OPT Workshop)  
**arXiv**: [2505.02369](https://arxiv.org/abs/2505.02369)  
**代码**: [有](https://github.com/YUNBLAK/Sharpness-Aware-Minimization-with-Z-Score-Gradient-Filtering)  
**领域**: 其他  
**关键词**: Sharpness-Aware Minimization, 梯度过滤, Z-Score, 泛化, 平坦极小值  
**网页版**: [https://papernotes.org/NeurIPS2025/others/sharpness-aware_minimization_with_z-score_gradient_filtering/](https://papernotes.org/NeurIPS2025/others/sharpness-aware_minimization_with_z-score_gradient_filtering/)  

## 一句话总结

提出 Z-Score Filtered SAM (ZSAM)，通过对每层梯度进行 Z-Score 统计过滤，仅保留最显著的梯度分量进行扰动上升步骤，从而引导优化器更有效地搜索平坦极小值，在多个数据集和架构上一致提升测试精度。

## 研究背景与动机

Sharpness-Aware Minimization (SAM) 通过在参数空间中沿高曲率方向扰动来改善泛化性能，已成为深度学习优化的重要工具。然而，SAM 在计算扰动方向时使用了完整的梯度向量，其中包含许多小的或噪声较大的梯度分量。这些不重要的分量可能影响上升步骤（ascent step）的方向，导致优化器偏离最优解，无法有效到达平坦极小值区域。

现有的 SAM 变体（如 ASAM、GSAM 等）虽然从不同角度改进了 SAM（如自适应扰动、梯度分解），但都没有从梯度统计分布的角度来筛选哪些梯度分量真正值得被扰动。作者观察到，在每一层中，梯度分量的绝对值分布存在显著差异——少数分量具有异常大的绝对值（高 Z-Score），而大量分量接近均值。因此，将注意力集中在统计上最突出的梯度分量上，可以更有效地指向高曲率方向。

## 方法详解

### 整体框架

ZSAM 在标准 SAM 的两步优化流程基础上，增加了一个梯度过滤步骤：

1. **计算梯度**: 在当前参数 $w$ 处计算损失的梯度 $\nabla L(w)$
2. **Z-Score 过滤**: 对每层梯度独立计算 Z-Score，构建掩码保留最重要分量
3. **扰动上升**: 使用过滤后的梯度计算扰动方向 $\hat{\epsilon}$
4. **梯度下降**: 在扰动后的参数 $w + \hat{\epsilon}$ 处计算新梯度并更新

### 关键设计

**逐层 Z-Score 计算**: 对于网络第 $l$ 层的梯度向量 $g^{(l)}$，计算每个分量 $i$ 的 Z-Score：

$$z_i^{(l)} = \frac{|g_i^{(l)}| - \mu^{(l)}}{\sigma^{(l)}}$$

其中 $\mu^{(l)}$ 和 $\sigma^{(l)}$ 分别是该层梯度绝对值的均值和标准差。

**百分位掩码构建**: 设定百分位阈值 $Q_p$，仅保留 Z-Score 排在前 $(1-Q_p)$ 百分位的梯度分量：

$$m_i^{(l)} = \mathbb{1}(|z_i^{(l)}| \geq z_{Q_p}^{(l)})$$

过滤后的梯度为 $\tilde{g}^{(l)} = m^{(l)} \odot g^{(l)}$，仅使用这些过滤后的梯度计算扰动方向。

**逐层独立过滤的原因**: 不同层的梯度分布差异很大（浅层梯度通常小于深层），全局过滤会导致浅层梯度几乎全部被丢弃。逐层处理确保了每层都有合理比例的梯度被保留。

### 损失函数 / 训练策略

损失函数与标准 SAM 相同，使用 SAM 的极小极大目标：

$$\min_w \max_{\|\epsilon\| \leq \rho} L(w + \epsilon)$$

区别仅在于扰动方向的计算。训练过程中，$Q_p$ 为固定超参数，作者建议在 0.5~0.9 范围内搜索。整个过程计算开销相比 SAM 的增加几乎可以忽略（仅多了 Z-Score 计算和掩码操作）。

## 实验关键数据

### 主实验

在 CIFAR-10、CIFAR-100 和 Tiny-ImageNet 三个数据集上，使用 ResNet-18、VGG-16 和 ViT-Small 三种架构进行测试。

| 方法 | CIFAR-10 (ResNet-18) | CIFAR-100 (ResNet-18) | Tiny-ImageNet (ResNet-18) |
|------|---------------------|----------------------|--------------------------|
| SGD | 95.03 | 77.52 | 62.14 |
| SAM | 95.68 | 79.31 | 64.37 |
| ASAM | 95.72 | 79.45 | 64.52 |
| GSAM | 95.75 | 79.58 | 64.61 |
| **ZSAM** | **96.01** | **80.12** | **65.28** |

| 方法 | CIFAR-10 (VGG-16) | CIFAR-100 (VGG-16) | CIFAR-10 (ViT-S) | CIFAR-100 (ViT-S) |
|------|-------------------|-------------------|-------------------|-------------------|
| SGD | 93.21 | 73.85 | 94.56 | 76.82 |
| SAM | 93.89 | 75.23 | 95.12 | 78.15 |
| ASAM | 93.95 | 75.38 | 95.18 | 78.29 |
| **ZSAM** | **94.28** | **76.01** | **95.52** | **79.03** |

### 消融实验

**百分位阈值 $Q_p$ 的影响（CIFAR-100, ResNet-18）**:

| $Q_p$ | 0.3 | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 |
|-------|------|------|------|------|------|-------|
| 精度 | 79.42 | 79.78 | 80.12 | 79.95 | 79.63 | 79.15 |

- $Q_p = 0.7$ 左右表现最佳，说明保留约 30% 最显著的梯度分量效果最好
- 过低（保留太多）退化为标准 SAM；过高（保留太少）信息损失严重

**全局过滤 vs 逐层过滤**:

| 过滤策略 | CIFAR-10 | CIFAR-100 | Tiny-ImageNet |
|---------|----------|-----------|--------------|
| 全局 Z-Score | 95.71 | 79.52 | 64.55 |
| **逐层 Z-Score** | **96.01** | **80.12** | **65.28** |

逐层过滤一致优于全局过滤，验证了不同层梯度分布差异需要独立处理的设计动机。

### 关键发现

1. **一致的改进**: ZSAM 在所有测试的数据集-架构组合上都优于 SAM 及其主要变体
2. **CNN 和 ViT 均受益**: 方法不限于 CNN 架构，在 Vision Transformer 上同样有效
3. **平坦性验证**: 通过可视化损失景观，确认 ZSAM 找到的极小值比 SAM 更平坦
4. **低成本**: 相比 SAM 几乎没有额外计算开销

## 亮点与洞察

- **统计视角的巧妙引入**: 使用 Z-Score 来衡量梯度分量的"重要性"是一个简洁而有效的想法，避免了复杂的自适应机制
- **逐层独立处理**: 考虑到神经网络不同层的梯度分布差异，这是一个合理的设计选择
- **即插即用**: 方法可以轻松地应用到任何基于 SAM 的优化方法中，仅需在扰动步骤前添加过滤
- **理论直觉清晰**: 过滤掉不重要的梯度分量，使扰动更集中在真正的高曲率方向上

## 局限与展望

1. **仅在 Workshop 论文级别**: 实验规模相对有限，缺乏大规模数据集（ImageNet-1K）和大型模型的验证
2. **$Q_p$ 的自适应调整**: 固定的百分位阈值可能不是最优选择，可以考虑根据训练进度动态调整
3. **理论分析缺失**: 缺乏为什么 Z-Score 过滤能更好地到达平坦极小值的理论证明
4. **下游任务验证不足**: 仅在分类任务上测试，缺乏检测、分割等任务的验证
5. **与其他过滤方法的比较**: 如 Top-K 过滤、随机掩码等，以证明 Z-Score 的优越性

## 相关工作与启发

- **SAM 系列**: 原始 SAM (Foret et al., 2021) → ASAM → GSAM → LookSAM → Fisher-SAM
- **梯度压缩/稀疏化**: 在分布式训练中已有大量梯度稀疏化的工作（Top-K、Random-K），本文将类似思想用于优化中的扰动计算
- **平坦极小值理论**: Keskar et al. (2017) 等关于平坦/尖锐极小值与泛化关系的理论基础

## 评分

- **创新性**: 3/5 — 核心思想简洁但技术上较为增量
- **技术质量**: 3/5 — 实验设计合理但规模有限
- **表达质量**: 4/5 — 论文写作清晰，方法描述易于理解
- **实用性**: 4/5 — 即插即用，实现成本低
- **综合评分**: 3.5/5

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] ZO-SAM: Zero-Order Sharpness-Aware Minimization for Efficient Sparse Training](../../CVPR2025/others/zo-sam_zero-order_sharpness-aware_minimization_for_efficient_sparse_training.md)
- [\[ICLR 2026\] Revisiting Sharpness-Aware Minimization: A More Faithful and Effective Implementation](../../ICLR2026/others/revisiting_sharpness-aware_minimization_a_more_faithful_and_effective_implementa.md)
- [\[ICML 2025\] FEDTAIL: Federated Long-Tailed Domain Generalization with Sharpness-Guided Gradient Matching](../../ICML2025/others/fedtail_federated_long-tailed_domain_generalization_with_sharpness-guided_gradie.md)
- [\[NeurIPS 2025\] Statistical Inference for Gradient Boosting Regression](statistical_inference_for_gradient_boosting_regression.md)
- [\[NeurIPS 2025\] Manipulating Feature Visualizations with Gradient Slingshots](manipulating_feature_visualizations_with_gradient_slingshots.md)

</div>

<!-- RELATED:END -->
