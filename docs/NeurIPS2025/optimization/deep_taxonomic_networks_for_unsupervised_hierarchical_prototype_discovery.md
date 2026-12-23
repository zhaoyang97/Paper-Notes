---
title: >-
  [论文解读] Deep Taxonomic Networks for Unsupervised Hierarchical Prototype Discovery
description: >-
  [NeurIPS 2025][优化/理论][层次聚类] Deep Taxonomic Networks 提出一种基于完全二叉树混合高斯先验的深度潜变量模型，通过变分推断自动从无标签数据中发现层次化分类体系和各级原型聚类，无需预设类别数量，并在多个数据集上大幅超越 TreeVAE 等基线。 领域现状：人类天然具备将知识组织为层…
tags:
  - "NeurIPS 2025"
  - "优化/理论"
  - "层次聚类"
  - "原型学习"
  - "变分推断"
  - "二叉树先验"
  - "分类体系发现"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/optimization/deep_taxonomic_networks_for_unsupervised_hierarchical_prototype_discovery/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/optimization/deep_taxonomic_networks_for_unsupervised_hierarchical_prototype_discovery/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Deep Taxonomic Networks for Unsupervised Hierarchical Prototype Discovery

**会议**: NeurIPS 2025  
**arXiv**: [2509.23602](https://arxiv.org/abs/2509.23602)  
**代码**: 无（未提及公开代码）  
**领域**: 无监督学习 / 层次聚类  
**关键词**: 层次聚类, 原型学习, 变分推断, 二叉树先验, 分类体系发现  
**网页版**: [https://papernotes.org/NeurIPS2025/optimization/deep_taxonomic_networks_for_unsupervised_hierarchical_prototype_discovery/](https://papernotes.org/NeurIPS2025/optimization/deep_taxonomic_networks_for_unsupervised_hierarchical_prototype_discovery/)  

## 一句话总结
Deep Taxonomic Networks 提出一种基于完全二叉树混合高斯先验的深度潜变量模型，通过变分推断自动从无标签数据中发现层次化分类体系和各级原型聚类，无需预设类别数量，并在多个数据集上大幅超越 TreeVAE 等基线。

## 研究背景与动机

**领域现状**：人类天然具备将知识组织为层次化分类体系的能力（如 collie → dog → mammal → animal），且通过原型来表示类别。深度学习领域已有 TreeVAE、DeepECT 等方法尝试学习层次聚类结构。

**现有痛点**：(a) 现有深度层次聚类方法通常将叶子节点数固定为类别数，不同分类粒度需重新训练；(b) 叶子节点被视为终端表示，丰富的中间层级原型信息被忽略。

**核心矛盾**：现有方法将层次结构绑定到固定类别标签，既限制了灵活性（无法适应不同粒度），又浪费了中间原型的判别价值。

**本文目标** 如何从无标签数据中发现具有丰富中间原型的层次化分类体系，且不需预设类别数量。

**切入角度**：受认知科学中"基本层级"（basic-level categories）和 Cobweb 概念形成系统的启发，设计一个大规模潜在分类层次结构（完全二叉树），让数据自动"选择"最适合的抽象层级。

**核心 idea**：用完全二叉树高斯混合先验的变分推断，让每个数据点在整棵树上找到最"原型性"的聚类节点。

## 方法详解

### 整体框架
输入为无标签图像，编码器 $g_\phi$ 将图像映射到潜空间 $\mathbf{z}$，通过分类体系 $\mathcal{T}$（深度为 10 的完全二叉树，共 2047 个节点）中各聚类节点的高斯分布计算聚类分配概率 $p(c|\mathbf{z})$，解码器 $f_\theta$ 从 $\mathbf{z}$ 重建图像。优化 ELBO 目标，同时可选地加入对比学习提升表示质量。

### 关键设计

1. **层次化混合高斯先验**:

    - 功能：定义完全二叉树结构 $\mathcal{T}$，每个节点 $c$ 对应高斯分布 $p(\mathbf{z}|c) = \mathcal{N}(\mathbf{z}|\mu_c, \sigma_c^2 \mathbf{I})$
    - 核心思路：父节点参数由子节点凸组合约束——$\mu_{c_\text{parent}} = \alpha \mu_{c_\text{left}} + (1-\alpha) \mu_{c_\text{right}}$，方差通过矩匹配推导。仅叶节点参数和分支权重 $\alpha$ 为可学习参数，中间节点从叶向根推断
    - 设计动机：确保父聚类代表更广泛的分布（包含子聚类），形成语义上有意义的层次结构

2. **ELBO 与原型性最大化的联系**:

    - 功能：理论证明最大化 ELBO 等价于最大化类别效用（Categorical Utility）
    - 核心思路：将 ELBO 中的 KL 项展开，推导得到 $\text{Eq.3} \approx I(\mathcal{Z};\mathcal{T}) - I(\mathcal{Z};\mathcal{X}) + G$，其中 $I(\mathcal{Z};\mathcal{T})$ 即类别效用，$-I(\mathcal{Z};\mathcal{X})$ 为信息瓶颈项
    - 设计动机：从信息论角度解释为什么 ELBO 优化能发现有意义的原型。CU 度量知道聚类 $c$ 后对特征的信息增益，偏好内熵低且高区分度的聚类

3. **柔性聚类评估机制**:

    - 功能：通过后标注策略让模型在不同分类粒度下无需重训练即可评估
    - 核心思路：用训练集标签构建标注矩阵 $\mathcal{A}_{|Y| \times |\mathcal{T}|}$，测试时预测类别分布为 $\hat{P}(y|\mathbf{z}) = \sum_{c \in \mathcal{T}} p(c|\mathbf{z}) P(Y=y|c)$
    - 设计动机：利用所有层级（非仅叶子）的原型信息，使得同一个冻结模型可适配 CIFAR-20 和 CIFAR-100 两种分类任务

4. **对比学习扩展**:

    - 功能：对真实世界图像引入 NT-Xent 损失学习变换不变表示
    - 核心思路：在表示级别和聚类分配级别分别应用对比损失。聚类级将 $p(c|\mathbf{z})$ 投影后计算 NT-Xent，鼓励同一增强对的聚类分配一致
    - 设计动机：高维图像的类内/类间方差大，仅靠 VAE 重建不足以学到判别性表示

### 训练策略
- 树深度 10（2047 个聚类节点），Adam 优化器，lr=$10^{-3}$，400 epochs，batch size 256
- 对比学习温度：表示级 0.5，聚类级 0.3，对比损失权重 100
- 两个正则化项防止偏倚的父聚类和不可区分的低层聚类

## 实验关键数据

### 主实验

| 数据集 | 模型 | DP | LP | ACC | NMI |
|--------|------|-----|-----|------|------|
| MNIST | TreeVAE | **87.9** | 96.0 | 90.2 | **90.0** |
| MNIST | **DeepTaxonNet** | 76.6 | **96.7** | **94.8** | 88.1 |
| Fashion | TreeVAE | 54.4 | 71.4 | 63.6 | 64.7 |
| Fashion | **DeepTaxonNet** | **59.8** | **81.6** | **81.2** | **72.2** |
| CIFAR-10 | TreeVAE | 35.30 | 53.85 | 52.98 | 41.44 |
| CIFAR-10 | **DeepTaxonNet** | **42.89** | **54.31** | **67.97** | **51.83** |
| CIFAR-20 | TreeVAE | 10.44 | 24.16 | 21.82 | 17.80 |
| CIFAR-20 | **DeepTaxonNet** | **17.40** | **27.87** | **40.72** | **29.36** |

Fashion 上 ACC 超 TreeVAE 17.6%，CIFAR-10 上超 15.0%。

### 零重训练跨粒度评估

| 数据集 | 模型 | DP | LP | ACC | NMI |
|--------|------|-----|-----|------|------|
| CIFAR-100 | TreeVAE (100叶) | 3.77 | 12.11 | 11.98 | 27.57 |
| CIFAR-100 | **DeepTaxonNet†** | **8.29** | **15.68** | **26.36** | **37.03** |

†: 使用 CIFAR-20 训练的冻结模型直接评估 CIFAR-100，无需重训练。ACC 超 TreeVAE 14.4%。

### 关键发现
- 中间原型节点显著提升分类精度：DeepTaxonNet 的 ACC 不受 LP 上界约束（如 CIFAR-10 ACC 67.97 > LP 54.31），说明中间节点补偿了叶节点的错分
- MNIST 上 DP 略低于 TreeVAE，因为叶子过于精细（捕捉书写风格而非数字语义）
- 树深度 8-10 时性能趋于稳定（MNIST/Fashion），CIFAR 数据随深度持续提升

## 亮点与洞察
- **全层级原型利用**：不仅用叶子聚类，而是让中间节点也参与推断，这是与传统层次聚类方法的本质区别。这使得模型在中间节点正确分类叶节点会错分的样本
- **零重训练适配不同粒度**：同一冻结模型从 20 类直接泛化到 100 类评估，展示了层次先验的强大灵活性
- **ELBO-CU 等价性理论**：将变分推断目标与认知科学中的类别效用联系起来，为模型设计提供了信息论指导

## 局限与展望
- 完全二叉树结构是固定的，深度 10 产生 2047 个节点，大部分可能是冗余的；可探索自适应树生长/剪枝
- 假设各向同性高斯协方差 $\sigma_c^2 \mathbf{I}$，限制了聚类形状表达
- 在 CIFAR-100 上绝对精度仍较低（26.36%），与监督方法差距大
- 对比学习的加入使得在简单数据集（MNIST）上可能不必要，缺乏自适应机制

## 相关工作与启发
- **vs TreeVAE**: TreeVAE 用多层 VAE 构建树结构但仅用叶子聚类，DeepTaxonNet 单 VAE + 二叉树先验利用全层级
- **vs DeepECT**: DeepECT 基于自编码器的投影分裂聚类，无概率建模，在复杂数据上表现差
- **vs Cobweb**: Cobweb 在原始像素上聚类假设特征独立，DeepTaxonNet 在嵌入空间端到端学习克服了这一限制

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 完全二叉树混合高斯先验 + ELBO-CU 等价性理论，是层次聚类的新范式
- 实验充分度: ⭐⭐⭐⭐ 多数据集全面对比，概率评估指标设计合理，但缺少大规模数据验证
- 写作质量: ⭐⭐⭐⭐ 理论推导严谨，可视化丰富，但符号较多读起来门槛高
- 价值: ⭐⭐⭐⭐ 为无监督层次表示学习提供了理论扎实的新框架，跨粒度零重训练非常实用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Sparse Causal Discovery with Generative Intervention for Unsupervised Graph Domain Adaptation](../../ICML2025/optimization/sparse_causal_discovery_with_generative_intervention_for_unsupervised_graph_doma.md)
- [\[NeurIPS 2025\] VIKING: Deep Variational Inference with Stochastic Projections](viking_deep_variational_inference_with_stochastic_projections.md)
- [\[NeurIPS 2025\] CHiQPM: Calibrated Hierarchical Interpretable Image Classification](chiqpm_calibrated_hierarchical_interpretable_image_classification.md)
- [\[NeurIPS 2025\] Adaptive Algorithms with Sharp Convergence Rates for Stochastic Hierarchical Optimization](adaptive_algorithms_with_sharp_convergence_rates_for_stochas.md)
- [\[NeurIPS 2025\] Training Robust Graph Neural Networks by Modeling Noise Dependencies](training_robust_graph_neural_networks_by_modeling_noise_dependencies.md)

</div>

<!-- RELATED:END -->
