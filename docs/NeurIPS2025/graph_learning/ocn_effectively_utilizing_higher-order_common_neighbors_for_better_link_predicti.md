---
title: >-
  [论文解读] OCN: Effectively Utilizing Higher-Order Common Neighbors for Better Link Prediction
description: >-
  [NeurIPS 2025][图学习][链接预测] 揭示高阶公共邻居（CN）在链接预测中的冗余和过平滑问题，提出正交化（Gram-Schmidt 去除阶间线性相关）+ 归一化（除以路径数，广义资源分配启发式）解决方案，在 7 个数据集上平均提升 HR@100 7.7%，DDI 数据集上提升 13.3%。
tags:
  - "NeurIPS 2025"
  - "图学习"
  - "链接预测"
  - "高阶公共邻居"
  - "正交化"
  - "Gram-Schmidt"
  - "资源分配启发式"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/graph_learning/ocn_effectively_utilizing_higher-order_common_neighbors_for_better_link_predicti/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/graph_learning/ocn_effectively_utilizing_higher-order_common_neighbors_for_better_link_predicti/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OCN: Effectively Utilizing Higher-Order Common Neighbors for Better Link Prediction

**会议**: NeurIPS 2025  
**arXiv**: [2505.19719](https://arxiv.org/abs/2505.19719)  
**代码**: [GitHub](https://github.com/qingpingmo/OCN)  
**领域**: 图学习 / 链接预测  
**关键词**: 链接预测, 高阶公共邻居, 正交化, Gram-Schmidt, 资源分配启发式  
**网页版**: [https://papernotes.org/NeurIPS2025/graph_learning/ocn_effectively_utilizing_higher-order_common_neighbors_for_better_link_predicti/](https://papernotes.org/NeurIPS2025/graph_learning/ocn_effectively_utilizing_higher-order_common_neighbors_for_better_link_predicti/)  

## 一句话总结
揭示高阶公共邻居（CN）在链接预测中的冗余和过平滑问题，提出正交化（Gram-Schmidt 去除阶间线性相关）+ 归一化（除以路径数，广义资源分配启发式）解决方案，在 7 个数据集上平均提升 HR@100 7.7%，DDI 数据集上提升 13.3%。

## 研究背景与动机
**领域现状**：链接预测是图学习核心任务。公共邻居（CN）是经典强基线——两个节点共享的邻居越多，越可能有边。高阶 CN（2-hop, 3-hop 可达的公共邻居）能捕获更远的结构信息。

**现有痛点**：(a) 不同阶的 CN 高度冗余——2-hop CN 和 1-hop CN 的计数高度相关，叠加使用收益递减；(b) 高阶 CN 导致过平滑——3-hop+ 的 CN 特征在不同节点对间趋于相同（因为高阶邻居覆盖范围太广，失去区分性）。

**核心矛盾**：高阶 CN 理论上包含更丰富的结构信息，但冗余和过平滑使得实际使用时效果有限甚至有害。

**本文目标**：设计方法从高阶 CN 中提取**独立于低阶的增量信息**，同时控制过平滑。

**切入角度**：信号处理视角——将不同阶 CN 看作信号，正交化提取每阶的独立分量；归一化（除以路径数）控制高阶信号的发散。

**核心 idea**：Gram-Schmidt 正交化 + 路径归一化 = 从高阶 CN 中提取干净的增量链接预测信号。

## 方法详解

### 整体框架
在现有 MPNN+CN 框架（如 NCN, NCNC）上添加两个模块：(1) 正交化——去除高阶 CN 与低阶的冗余；(2) 归一化——每个 CN 系数除以路径数。输出整合到 MPNN 特征做链接预测。

### 关键设计

1. **Gram-Schmidt 正交化**:

    - 功能：对 $k$-阶 CN 系数向量，减去其在所有低阶 CN 系数上的投影，得到正交分量
    - 核心思路：设 $\mathbf{c}_k$ 是所有节点对的 $k$-hop CN 系数向量，$\mathbf{c}_k^{\perp} = \mathbf{c}_k - \sum_{j<k} \frac{\langle \mathbf{c}_k, \mathbf{c}_j^{\perp} \rangle}{\langle \mathbf{c}_j^{\perp}, \mathbf{c}_j^{\perp} \rangle} \mathbf{c}_j^{\perp}$
    - 可扩展变体：用 batch normalization 的 running inner product 近似全局正交化，避免存储全图
    - OCNP 变体：用正交多项式基（Chebyshev 等）替代 Gram-Schmidt，更快但不严格正交
    - 设计动机：2-hop CN 和 1-hop CN 的 Pearson 相关常 >0.8，大部分信息冗余

2. **路径归一化（广义资源分配）**:

    - 功能：$k$-hop CN 系数除以路径数 $|P_k(c)|$——一个节点通过 $k$ 步可达的路径越多，每条路径的信息价值越低
    - 核心思路：对 $k=1$，这退化为经典的 Resource Allocation（RA）指标：$\sum_{c \in CN} 1/d(c)$
    - 设计动机：高阶 CN 系数本身会随阶数爆炸增长（每多一跳，路径数指数增加），归一化控制这种发散

3. **与 MPNN 整合**:

    - 功能：正交化+归一化后的 CN 特征与 MPNN 节点特征拼接，输入链接预测头
    - 公式：OCN 集成到 NCN 框架的公式 7

### 损失函数 / 训练策略
标准链接预测二元交叉熵损失。训练时使用负采样。

## 实验关键数据

### 主实验（HR@100, %）

| 数据集 | OCN | OCNP | NCNC (之前 SOTA) | 提升 |
|--------|-----|------|-----------------|------|
| Cora | 89.82 | **90.06** | 89.65 | +0.5% |
| Citeseer | **93.62** | — | 93.47 | +0.2% |
| Pubmed | **83.96** | — | 81.29 | +3.3% |
| Collab | **72.43** | — | 66.61 | +8.7% |
| PPA | **69.79** | — | 61.42 | +13.6% |
| DDI | **97.42** | — | 84.11 | **+15.8%** |
| Citation2 | 88.57 | — | 89.12 | -0.6% |
| **平均** | — | — | — | **+7.7%** |

### 消融实验

| 配置 | 关键发现 | 说明 |
|------|---------|------|
| 有/无正交化 | 正交化在 PPA/DDI 上提升显著 | 冗余去除最重要 |
| 有/无归一化 | 归一化在高阶 (3-hop) 时关键 | 控制过平滑 |
| 1-hop only vs 1+2-hop | +2-hop 有帮助 | 增量信息有效 |
| 1+2+3-hop | 3-hop 引入不稳定 | 实际只用 1+2 hop |
| OCN vs OCNP | OCNP 略劣但更快 | 严格正交 vs 计算效率的 trade-off |

### 关键发现
- DDI 和 PPA 数据集受益最大（+13-16%），这些是稀疏图且高阶结构信息丰富
- 3-hop CN 引入不稳定——实际只用 1-hop 和 2-hop 最优
- 归一化退化为 Resource Allocation 的推广，理论联系经典图启发式方法

## 亮点与洞察
- **冗余问题的定量化**：通过 Pearson 相关定量展示了不同阶 CN 之间的冗余度（>0.8），解释了为什么简单叠加高阶 CN 效果有限。
- **与经典启发式的统一**：归一化退化为 RA 指标是一个优美的理论联系——说明经典链接预测启发式本质上在做"归一化的 1-hop CN"。
- **简洁有效**：正交化和归一化都是线性运算，不改变模型复杂度，但带来 7.7% 平均提升。

## 局限与展望
- Gram-Schmidt 正交化需要全图内积计算，时间复杂度较高
- 实际只用到 1-hop 和 2-hop——3-hop 的不稳定性未完全解决
- 理论分析基于随机图和 BA 模型，真实图的适用性有限
- Citation2 上性能略降（-0.6%），说明正交化不是万能的

## 相关工作与启发
- **vs NCN/NCNC (Wang et al., 2023)**：NCN 直接使用 CN 特征，OCN 在此基础上正交化去冗余
- **vs SEAL (Zhang & Chen, 2018)**：SEAL 用子图提取局部结构，OCN 更轻量地通过 CN 系数捕获
- **vs Resource Allocation / Adamic-Adar**：OCN 的归一化是这些经典方法到任意阶的推广

## 评分
- 新颖性: ⭐⭐⭐⭐ 正交化高阶 CN 是简洁但被忽视的改进
- 实验充分度: ⭐⭐⭐⭐ 7 个数据集 + 完整消融
- 写作质量: ⭐⭐⭐⭐ 理论联系经典方法的叙事清晰
- 价值: ⭐⭐⭐⭐ 对链接预测社区有直接实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] TAMI: Taming Heterogeneity in Temporal Interactions for Temporal Graph Link Prediction](tami_taming_heterogeneity_in_temporal_interactions_for_temporal_graph_link_predi.md)
- [\[ICML 2025\] L-STEP: Learnable Spatial-Temporal Positional Encoding for Link Prediction](../../ICML2025/graph_learning/learnable_spatial-temporal_positional_encoding_for_link_prediction.md)
- [\[ICML 2025\] Open Your Eyes: Vision Enhances Message Passing Neural Networks in Link Prediction](../../ICML2025/graph_learning/open_your_eyes_vision_enhances_message_passing_neural_networks_in_link_predictio.md)
- [\[AAAI 2026\] UniHR: Hierarchical Representation Learning for Unified Knowledge Graph Link Prediction](../../AAAI2026/graph_learning/unihr_hierarchical_representation_learning_for_unified_knowledge_graph_link_pred.md)
- [\[NeurIPS 2025\] Graph Neural Networks for Efficient AC Power Flow Prediction in Power Grids](graph_neural_networks_for_efficient_ac_power_flow_prediction_in_power_grids.md)

</div>

<!-- RELATED:END -->
