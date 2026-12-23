---
title: >-
  [论文解读] How Wide and How Deep? Mitigating Over-Squashing of GNNs via Channel Capacity Constrained Estimation
description: >-
  [AAAI 2026][过度压缩] 本文从信息论视角出发，将谱图神经网络建模为通信信道，提出信道容量约束估计框架 C3E，将 GNN 隐藏维度与深度的选择形式化为一个非线性规划问题，在训练前即可估计最优架构参数，有效缓解信息过度压缩（over-squashing），在 9 个数据集上一致提升了表示学习效果。
tags:
  - "AAAI 2026"
  - "过度压缩"
  - "图神经网络"
  - "信道容量"
  - "信息论"
  - "隐藏维度估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/others/how_wide_and_how_deep_mitigating_over-squashing_of_gnns_via_channel_capacity_con/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/others/how_wide_and_how_deep_mitigating_over-squashing_of_gnns_via_channel_capacity_con/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How Wide and How Deep? Mitigating Over-Squashing of GNNs via Channel Capacity Constrained Estimation

**会议**: AAAI 2026  
**arXiv**: [2511.06443](https://arxiv.org/abs/2511.06443)  
**代码**: [GitHub](https://github.com/pixelhero98/C3E)  
**领域**: 其他  
**关键词**: 过度压缩, 图神经网络, 信道容量, 信息论, 隐藏维度估计  
**网页版**: [https://papernotes.org/AAAI2026/others/how_wide_and_how_deep_mitigating_over-squashing_of_gnns_via_channel_capacity_con/](https://papernotes.org/AAAI2026/others/how_wide_and_how_deep_mitigating_over-squashing_of_gnns_via_channel_capacity_con/)  

## 一句话总结

本文从信息论视角出发，将谱图神经网络建模为通信信道，提出信道容量约束估计框架 C3E，将 GNN 隐藏维度与深度的选择形式化为一个非线性规划问题，在训练前即可估计最优架构参数，有效缓解信息过度压缩（over-squashing），在 9 个数据集上一致提升了表示学习效果。

## 研究背景与动机

图神经网络（GNN）在各种图学习任务中表现出色，但随着传播深度增加会出现严重的性能退化。这种退化通常归因于两个现象：**过度平滑**（over-smoothing，节点表示趋于相同）和**过度压缩**（over-squashing，信息被压缩到有限大小的向量中导致灾难性信息损失）。

过度平滑已被各种归一化和残差技术有效缓解，但过度压缩的理论理解仍然不足。现有应对方法主要集中在修改图结构（如图重连 graph rewiring）或特征上，但越来越多的理论工作表明，**网络架构本身（隐藏维度和深度）才是关键因素**。Loukas 2020 指出，GNN 只有在深度与隐藏维度的乘积超过与图规模相关的多项式时才能有效传播信息；Di Giovanni 2023 进一步证明更大的隐藏维度可以缓解过度压缩。

然而，尽管理论上知道特定的隐藏维度和深度可以缓解过度压缩，**目前没有方法能够在训练前估计这些最优参数**。实践中 GNN 的隐藏维度和深度完全依赖启发式选择（如 16/32/64/128/256），这往往导致次优或信息损失严重的结果。本文的核心 idea 是：将谱 GNN 建模为通信信道，利用 Shannon 定理和最大熵原理，将最优架构参数选择转化为一个有明确约束的非线性规划问题。

## 方法详解

### 整体框架

C3E 框架包含三个核心步骤：(1) 推导谱 GNN 作为通信信道的理论信道容量表达式；(2) 分析信息压缩与过度压缩的关系，引入表示压缩比作为度量指标；(3) 将有效信道容量约束为合理范围，构建非线性规划问题求解最优隐藏维度与深度。整个过程在**训练前完成**，仅需图的结构信息和传播矩阵。

### 关键设计

1. **谱 GNN 的理论信道容量（Theorem 1）**:

    - 功能：推导谱 GNN 能传播信息量的理论上界
    - 核心思路：谱 GNN 的层间表示学习为 $\mathbf{H}_l = \Delta(\mathbf{S}_l \mathbf{H}_{l-1} \mathbf{W}_l)$，其中 $\mathbf{S}_l$ 为传播矩阵。假设编码器完美映射使得条件熵 $H(\mathcal{G}'|f(\mathcal{G})) = 0$，由最大熵原理，信道容量为：$\phi = \max\left[\frac{1}{2}\ln(2\pi e) + \frac{1}{2}\sum_{l=1}^{L}\ln(n w_{l-1} \sigma^2_{\mathbf{S}_l})\right]$
    - 设计动机：公式直接关联了隐藏维度 $w_l$、深度 $L$、图结构（通过传播矩阵方差 $\sigma^2_{\mathbf{S}_l}$）和信道容量。小的隐藏维度会导致信道容量随深度下降，造成信息损失

2. **表示压缩比与信息压缩分析（Corollary 2）**:

    - 功能：量化信息压缩的程度并揭示宽度和深度的双重角色
    - 核心思路：定义表示压缩比 $\theta = \phi / \bar{w}$，其中 $\bar{w} = (\prod_{l=1}^{L} w_l)^{1/L}$ 为隐藏维度几何均值。通过对 $\theta$ 求偏导分析：(a) 对于固定深度，$\theta$ 在阈值 $\bar{w}^*$ 处取最大值，增大宽度可降低压缩；(b) 对于固定宽度，深度的作用取决于 $\ln(\bar{w})$ 与 $-\bar{K}$ 的比较——宽网络加深会加剧压缩（$\theta$ 升），窄网络加深会导致信息消失（$\phi$ 降）
    - 设计动机：揭示了过度压缩的本质是**表示矩阵中信息的累积压缩**，而非仅由图结构导致。同时解释了为什么简单增大深度或宽度不一定有效

3. **有效信道容量与约束优化（C3E 公式）**:

    - 功能：考虑层间架构瓶颈，构建实际可用的非线性规划问题
    - 核心思路：引入有效信道容量 $\phi_0$（考虑相邻层宽度差异的信息瓶颈效应），用 Shannon 定理建立约束 $\ln(n) \leq \phi_0 \leq \frac{1}{\eta}\ln(n)$，其中 $\eta \in (0,1]$ 为正则化超参数。最终的优化问题为：$\max_{\mathbf{w}^{(L)}, L} \phi$，约束条件包括 $\bar{w} > \bar{w}^*$（防止过度压缩）、$\ln(\bar{w}) > -\bar{K}$（防止信息损失）和信道容量范围约束
    - 设计动机：避免了无限扩大宽度或深度的平凡解；有效信道容量 $\phi_0$ 的分子刻画架构瓶颈（相邻层宽度差异），分母反映累积衰减效应。使用 SLSQP 求解器即可在数秒内获得解

### 损失函数 / 训练策略

C3E 是一个训练前的架构设计方法，不涉及训练损失。传播矩阵方差 $\sigma^2_{\mathbf{S}_l}$ 通过总体方差在训练前稀疏预计算。隐藏维度作为连续值求解后取整。求解时间从 3.7 秒（Cora）到 879.6 秒（ogbn-papers100M），远低于试错法的 2.45~120 小时。

## 实验关键数据

### 主实验

在 9 个数据集上对 8 种谱 GNN 进行评估，⋆ 表示使用 C3E 估计的架构参数：

| 模型 | Cora | Citeseer | Chameleon | Squirrel | ogbn-arxiv | ogbn-papers100M |
|------|------|----------|-----------|----------|------------|-----------------|
| GCN | 0.808 | 0.707 | 0.381 | 0.311 | 0.714 | 0.733 |
| GCN⋆ | **0.837** | **0.723** | **0.432** | **0.346** | **0.729** | **0.760** |
| S2GC | 0.829 | 0.718 | 0.398 | 0.312 | 0.707 | 0.715 |
| S2GC⋆ | **0.841** | 0.724 | **0.435** | **0.352** | **0.726** | **0.753** |
| JacobiConv | 0.827 | 0.722 | 0.423 | 0.328 | 0.718 | 0.722 |
| JacobiConv⋆ | **0.841** | **0.729** | **0.469** | 0.351 | **0.730** | **0.759** |

所有 8 种模型在 9 个数据集上，C3E 估计版本均取得了更好的平均表现，多数结果统计显著（t检验, $p < 0.05$）。

### 消融实验

表示压缩比与模型表现的关系（Citeseer 数据集，GCN）：

| 深度 $L$ | 基线 $\bar{w}$ | 基线 $\theta$ | 基线精度 | C3E $\bar{w}$ | C3E $\theta$ | C3E精度 |
|----------|---------------|--------------|---------|---------------|-------------|--------|
| 1 | 16 | 0.558 | 0.707 | 32765 | 0.000 | - |
| 2 | 16 | 0.856 | 0.663 | 3960.89 | 0.004 | 0.716 |
| 4 | 16 | 1.450 | 0.612 | 3203.64 | 0.010 | **0.723** |
| 7 | 16 | 2.347 | 0.550 | 2399.07 | 0.021 | 0.714 |

### 关键发现

- 过度压缩的本质是**表示矩阵中信息的累积压缩**：随着深度增加，$\theta$ 单调上升，模型性能持续下降
- 增大隐藏维度能有效降低 $\theta$，缓解信息压缩；C3E 估计的模型保持了极低的 $\theta$（0.004~0.021 vs 基线的 0.558~2.347）
- 启发式维度选择的模型（绿色点）在参数空间中散布且次优，C3E 估计的解（红色点）一致落入高性能区域
- 朴素堆叠深层模型的表示熵会迅速崩塌至近零，而 C3E 模型在各层保持高熵
- 深度的作用有两面性：对低压缩比模型有益（帮助压缩高维信号），对高压缩比模型有害（加剧信息损失）

## 亮点与洞察

- 首次从信息论角度将 GNN 的隐藏维度 × 深度选择变为**有理论支撑的自动化过程**，而非试错
- 表示压缩比 $\theta$ 是一个简洁有力的诊断工具：它把过度压缩从一个难以度量的现象变成了可计算的标量
- 有效信道容量 $\phi_0$ 的推导非常优雅：分子捕捉层间瓶颈，分母反映信息衰减，两者共同刻画了实际信息流
- 方法具有很强的实用性：秒级求解、不修改传播机制或图结构、即插即用于任何谱 GNN
- Corollary 2 的分析揭示了一个此前未被清晰阐述的洞察：深而宽的 GNN 可能因累积压缩而过度压缩，深而窄的 GNN 则因信息消失而失效，两种失效模式需要不同的应对策略

## 局限与展望

- 理论基于最大熵原理，可能高估实际网络的信道容量，提供的是上界而非紧界
- 目前仅适用于谱 GNN（传播可折叠为矩阵算子），尚未扩展到空间 GNN 或 Graph Transformer
- 虽然异质图（Chameleon、Squirrel）上有提升，但提升幅度小于同质图，说明框架对异质性的处理有改进空间
- $\eta$ 超参数虽然鲁棒，但仍需调参；如何自动选择最优 $\eta$ 是后续方向
- 矩阵熵的逐项定义忽略了条目间的高阶相关性，可能低估实际信息内容

## 相关工作与启发

- 与图重连（graph rewiring）方法正交：C3E 从架构角度缓解过度压缩，可与图重连方法结合使用
- 信息瓶颈原理在 DNN 中的应用（Tishby 2000）启发了本文的信道视角，但本文更进一步给出了可操作的架构选择方法
- Sun et al. 2021 基于最大熵原理自动设计 CNN 架构，本文将此思路推广到 GNN 并直接解决了过度压缩
- 对 NAS（神经架构搜索）领域的启发：信息论视角可以作为搜索的先验约束，大幅缩小搜索空间

## 评分

- 新颖性: ⭐⭐⭐⭐⭐
- 实验充分度: ⭐⭐⭐⭐⭐
- 写作质量: ⭐⭐⭐⭐
- 价值: ⭐⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] How to Marginalize in Causal Structure Learning?](how_to_marginalize_in_causal_structure_learning.md)
- [\[AAAI 2026\] How Hard is it to Explain Preferences Using Few Boolean Attributes?](how_hard_is_it_to_explain_preferences_using_few_boolean_attributes.md)
- [\[AAAI 2026\] Think How Your Teammates Think: Active Inference Can Benefit Decentralized Execution](think_how_your_teammates_think_active_inference_can_benefit_decentralized_execut.md)
- [\[AAAI 2026\] How Hard Is It to Rig a Tournament When Few Players Can Beat or Be Beaten by the Favorite?](how_hard_is_it_to_rig_a_tournament_when_few_players_can_beat_or_be_beaten_by_the.md)
- [\[ICML 2026\] DISCO: Mitigating Bias in Deep Learning with Conditional Distance Correlation](../../ICML2026/others/disco_mitigating_bias_in_deep_learning_with_conditional_distance_correlation.md)

</div>

<!-- RELATED:END -->
