---
title: >-
  [论文解读] BLISS: Bandit Layer Importance Sampling Strategy for Efficient Training of Graph Neural Networks
description: >-
  [NeurIPS 2025][图学习][图采样] 提出 BLISS，将 GNN 的层级邻居采样建模为多臂老虎机问题，用 EXP3 算法动态调整每条边的采样概率，根据邻居对节点表示的方差贡献作为奖励信号，在 GCN 和 GAT 上维持或超越全批次训练精度。 领域现状：GNN 在大图上训练时面临邻域爆炸问题——每层递归聚合邻居使…
tags:
  - "NeurIPS 2025"
  - "图学习"
  - "图采样"
  - "层级重要性采样"
  - "多臂老虎机"
  - "图神经网络"
  - "可扩展性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/graph_learning/bliss_bandit_layer_importance_sampling_strategy_for_efficient_training_of_graph_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/graph_learning/bliss_bandit_layer_importance_sampling_strategy_for_efficient_training_of_graph_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BLISS: Bandit Layer Importance Sampling Strategy for Efficient Training of Graph Neural Networks

**会议**: NeurIPS 2025  
**arXiv**: [2512.22388](https://arxiv.org/abs/2512.22388)  
**代码**: [https://github.com/linhthi/BLISS-GNN](https://github.com/linhthi/BLISS-GNN)  
**领域**: 图神经网络 / 高效训练  
**关键词**: 图采样, 层级重要性采样, 多臂老虎机, GNN训练, 可扩展性  
**网页版**: [https://papernotes.org/NeurIPS2025/graph_learning/bliss_bandit_layer_importance_sampling_strategy_for_efficient_training_of_graph_/](https://papernotes.org/NeurIPS2025/graph_learning/bliss_bandit_layer_importance_sampling_strategy_for_efficient_training_of_graph_/)  

## 一句话总结
提出 BLISS，将 GNN 的层级邻居采样建模为多臂老虎机问题，用 EXP3 算法动态调整每条边的采样概率，根据邻居对节点表示的方差贡献作为奖励信号，在 GCN 和 GAT 上维持或超越全批次训练精度。

## 研究背景与动机

**领域现状**：GNN 在大图上训练时面临邻域爆炸问题——每层递归聚合邻居使感受野指数增长。常见解决方案是邻居采样，分三类：节点级（GraphSAGE）、层级（FastGCN/LADIES）、子图（ClusterGCN/GraphSAINT）。

**现有痛点**：
   - 节点级采样有冗余（同一节点被不同目标重复采样）
   - 现有层级采样（LADIES、LABOR）使用静态采样分布，无法适应训练过程中节点重要性的变化
   - BS-GNN 将老虎机用于节点级采样但不适用于层级采样

**核心矛盾**：需要在采样效率（少采样减少计算）和表示质量（信息量丰富减少方差）之间取得平衡，且这个平衡随训练进行在动态变化。

**本文目标** 在层级采样框架下，动态学习每个邻居的重要性并相应调整采样概率。

**切入角度**：将每条边视为一个"臂"，节点表示方差贡献作为奖励，用 EXP3 老虎机算法在线调整采样策略。

**核心 idea**：层级采样 + EXP3 老虎机 = 自适应邻居重要性采样。

## 方法详解

### 整体框架
自顶向下逐层采样：从最后一层 $L$ 开始，计算每层的采样概率 $p_j$，选择 $k$ 个节点。前向传播时用 Monte Carlo 估计聚合，反向传播后用 EXP3 更新采样权重。

### 关键设计

1. **层级采样概率计算**:

    - 功能：联合考虑所有目标节点的邻居重要性来决定采样
    - 核心思路：$p_j = \sqrt{\sum_i (q_{ij} / \sum_{k \in \mathcal{N}_i} q_{ik})^2}$，采样概率取决于节点 $j$ 对所有目标节点 $i$ 的归一化权重的 L2 范数
    - 设计动机：层级采样比节点级减少冗余——同一节点只需采样一次就能服务所有依赖它的目标

2. **EXP3 奖励与权重更新**:

    - 功能：根据邻居的实际贡献来更新采样策略
    - 核心思路：奖励 $r_{ij} = \frac{\alpha_{ij}^2}{k \cdot q_j^2} \|h_j\|_2^2$，反映邻居 $j$ 对节点 $i$ 表示方差的贡献。权重更新 $w_{ij}^{(t+1)} = w_{ij}^{(t)} \exp(\delta \hat{r}_{ij}^{(t)} / |\mathcal{N}_i|)$，概率更新含 $\eta$ 控制的探索项
    - 设计动机：高奖励邻居携带更多信息，应被多采样；EXP3 保证渐近最优的后悔界

3. **GAT 适配 (PLADIES)**:

    - 功能：将 BLISS 扩展到注意力 GNN
    - 核心思路：用 $\alpha'_{ij} = \sum_{j \in S_i} q_{ij} \cdot \tilde{\alpha}_{ij} / \sum_{j \in S_i} \tilde{\alpha}_{ij}$ 近似真实注意力权重，保证每个节点至少保留一个邻居（skip connection）
    - 设计动机：GAT 的注意力系数依赖邻居信息，必须至少有一个邻居才能计算

### 损失函数 / 训练策略
- 标准节点分类损失（交叉熵）
- Adam 优化器，lr=0.002
- 老虎机参数：$\eta=0.4$，$\delta=\eta/10^6$

## 实验关键数据

### 主实验
6 个数据集上 BLISS vs PLADIES 的 F1 分数（GAT / GraphSAGE）：

| 数据集 | BLISS-GAT | PLADIES-GAT | BLISS-SAGE | PLADIES-SAGE |
|--------|-----------|-------------|------------|-------------|
| Citeseer | 0.706 | 0.683 | 0.580 | 0.601 |
| Cora | 0.813 | 0.809 | 0.795 | 0.772 |
| Pubmed | 0.731 | 0.718 | 0.597 | 0.557 |
| Flickr | 0.511 | 0.507 | 0.503 | 0.505 |

### 消融：BLISS vs 静态采样

| 特性 | BLISS | PLADIES |
|------|-------|---------|
| 采样策略 | 动态（EXP3）| 静态 |
| GAT 适配 | 有（feedback attention）| 有（skip connection）|
| Citeseer GAT 测试 F1 | **0.706** | 0.683 |
| Pubmed SAGE 测试 F1 | **0.597** | 0.557 |

### 关键发现
- **BLISS 在 GAT 架构上优势更明显**：Citeseer GAT +2.3%、Pubmed GAT +1.3%——动态采样对注意力机制的帮助更大
- **GraphSAGE 上结果参差不齐**：Citeseer 上 PLADIES 反而更好（0.601 vs 0.580），说明动态采样在简单聚合上未必总是有利
- **大数据集差异缩小**：Flickr 上两者差距 <0.5%，说明数据充分时采样策略影响减弱
- **探索-利用平衡关键**：$\eta$ 过大导致过度探索，过小导致过早收敛

## 亮点与洞察
- **层级老虎机采样**比节点级老虎机（BS-GNN）减少冗余，概念清晰
- **奖励定义**直接对应方差减少，有理论依据
- 可与其他 GNN 架构集成，框架通用性好

## 局限与展望
- 仅与 PLADIES 对比，缺少与 GraphSAINT、ClusterGCN 等子图方法的比较
- GraphSAGE 上不稳定，说明奖励信号在简单聚合下可能噪声大
- EXP3 的超参数（$\eta$, $\delta$）需要手动调
- 未测试在超大规模图（百万节点+）上的效率

## 相关工作与启发
- **vs BS-GNN (Liu, 2020)**：节点级老虎机采样，BLISS 扩展到层级减少冗余
- **vs LADIES/LABOR**：静态层级采样，BLISS 动态适应变化的重要性
- **vs GraphSAINT**：子图采样，不同范式无法直接比较

## 评分
- 新颖性: ⭐⭐⭐⭐ 层级老虎机是 BS-GNN 的自然扩展，概念创新适中
- 实验充分度: ⭐⭐⭐⭐ 6 数据集 2 架构，但只与一个基线比较
- 写作质量: ⭐⭐⭐⭐⭐ 方法描述清晰，公式规范
- 价值: ⭐⭐⭐⭐ 对大规模 GNN 训练有参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Graph Neural Networks for Efficient AC Power Flow Prediction in Power Grids](graph_neural_networks_for_efficient_ac_power_flow_prediction_in_power_grids.md)
- [\[NeurIPS 2025\] Over-squashing in Spatiotemporal Graph Neural Networks](over-squashing_in_spatiotemporal_graph_neural_networks.md)
- [\[NeurIPS 2025\] Self-Supervised Discovery of Neural Circuits in Spatially Patterned Neural Responses with Graph Neural Networks](self-supervised_discovery_of_neural_circuits_in_spatially_patterned_neural_respo.md)
- [\[NeurIPS 2025\] Logical Expressiveness of Graph Neural Networks with Hierarchical Node Individualization](logical_expressiveness_of_graph_neural_networks_with_hierarchical_node_individua.md)
- [\[NeurIPS 2025\] Sound Logical Explanations for Mean Aggregation Graph Neural Networks](sound_logical_explanations_for_mean_aggregation_graph_neural_networks.md)

</div>

<!-- RELATED:END -->
