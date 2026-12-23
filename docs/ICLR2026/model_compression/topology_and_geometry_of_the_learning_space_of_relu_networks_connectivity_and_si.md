---
title: >-
  [论文解读] Topology and Geometry of the Learning Space of ReLU Networks: Connectivity and Size
description: >-
  [ICLR 2026][模型压缩][ReLU 网络] 从代数几何和代数拓扑的视角，系统研究了基于一般 DAG 架构的前馈 ReLU 网络参数空间的连通性和奇异性，揭示了瓶颈节点和平衡条件在决定参数空间拓扑结构中的关键作用，并建立了奇异性与可微剪枝的理论联系。 领域现状：理解 ReLU 网络参数空间的几何与拓扑性质…
tags:
  - "ICLR 2026"
  - "模型压缩"
  - "ReLU 网络"
  - "参数空间拓扑"
  - "连通性"
  - "奇异性"
  - "DAG 架构"
  - "可微剪枝"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/model_compression/topology_and_geometry_of_the_learning_space_of_relu_networks_connectivity_and_si/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/model_compression/topology_and_geometry_of_the_learning_space_of_relu_networks_connectivity_and_si/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Topology and Geometry of the Learning Space of ReLU Networks: Connectivity and Size

**会议**: ICLR 2026  
**arXiv**: [2602.00693](https://arxiv.org/abs/2602.00693)  
**代码**: 无  
**领域**: Model Theory / Neural Network Theory  
**关键词**: ReLU 网络, 参数空间拓扑, 连通性, 奇异性, DAG 架构, 可微剪枝  
**网页版**: [https://papernotes.org/ICLR2026/model_compression/topology_and_geometry_of_the_learning_space_of_relu_networks_connectivity_and_si/](https://papernotes.org/ICLR2026/model_compression/topology_and_geometry_of_the_learning_space_of_relu_networks_connectivity_and_si/)  

## 一句话总结

从代数几何和代数拓扑的视角，系统研究了基于一般 DAG 架构的前馈 ReLU 网络参数空间的连通性和奇异性，揭示了瓶颈节点和平衡条件在决定参数空间拓扑结构中的关键作用，并建立了奇异性与可微剪枝的理论联系。

## 研究背景与动机

**领域现状**：理解 ReLU 网络参数空间的几何与拓扑性质，对于分析和指导训练动态至关重要。梯度流训练下，ReLU 的齐次性 (homogeneity) 把可达的参数配置决定性地限制在一个代数簇 (algebraic variety) 上。这个代数簇的结构直接决定三件事：优化景观（梯度下降能否在不同解之间自由移动）、模型等价性（哪些参数配置表示同一个函数）、网络压缩（何时可以安全地移除某些参数）。

**现有痛点**：之前的研究主要针对简单的顺序 (sequential) 架构（即标准多层感知机），对更一般的 DAG 架构缺乏系统分析。而这恰恰是关键缺口——现代网络（ResNet 的跳跃连接、DenseNet 的密集连接）本质上都是有向无环图 (DAG) 结构，其参数空间拓扑无法靠"逐层"的旧分析直接覆盖。

**本文问题**：作者把刻画一般 DAG 架构参数空间拓扑归结为两个核心问题——连通性（参数空间是否连通？若不连通，连通分支如何由网络结构决定？）与奇异性（奇异点在哪里、和网络结构有何关系、能否在训练中被到达？）。

## 方法详解

### 整体框架

本文把"ReLU 网络的参数空间长什么样"这个问题，翻译成一条可推导的概念链。ReLU 及其推广是正齐次的，这让梯度流训练具有 rescaling 对称（把某个隐藏神经元的输入权重乘以 $\alpha>0$、输出权重乘以 $\alpha^{-1}$，不改变网络所表示的函数）；对称又导出守恒律，使每个隐藏神经元上的"平衡值" $c_v=\langle\!\langle\theta,\theta\rangle\!\rangle_v$ 沿训练轨迹不变。所有这些守恒律合起来是一组二次方程，把可达参数钉死在它们的公共零点集上——作者称之为不变集 (invariant set) $H_G(c)$，一个代数簇。问题至此转化为研究这个代数簇的几何：它的连通性由 DAG 里的瓶颈节点决定，它的奇异点对应 DAG 退化出的子网络，而后者又恰好刻画了网络的"剪枝"状态。沿这条链，作者把对任意 DAG 架构（含跳跃连接、并行路径）参数空间拓扑的刻画，化归为对底层图结构的分析；而由于这些剪枝状态训练时一般到不了，论文最后补上一个正则项主动逼近它们。

### 关键设计

**1. 不变集：把训练动态钉在一个由图决定的代数簇上**

这是整条链的起点。ReLU 及 Leaky ReLU 满足正齐次性 $\sigma(\alpha x)=\alpha\,\sigma(x)$（$\alpha>0$），由此带来 rescaling 对称，并在梯度流下产生守恒律：每个隐藏神经元 $v$ 的平衡值 $c_v=\langle\!\langle\theta,\theta\rangle\!\rangle_v$（输入边权与输出边权的范数平方之差，由初始化一次性确定）沿训练轨迹保持不变。把所有神经元的守恒律写在一起，就是一组二次方程，它们的公共解集即不变集 $H_G(c)$——训练轨迹只能在这个代数簇内移动。作者还证明任意平衡配置 $c$ 都对应非空的 $H_G(c)$（feasible balance）。于是整篇分析从"研究欧氏空间里的优化"转为"研究这个代数簇的几何"，连通性与奇异性都成了它的拓扑性质。相比以往只处理浅网络/MLP，这里用图的关联矩阵 (incidence matrix) 把守恒律写成对任意 DAG 都成立的紧凑形式。

**2. 瓶颈节点 + 平衡约束：判定参数空间连不连通**

这一步回答框架里的连通性问题——它决定梯度下降能否在不同解之间自由游走。作者证明连通性由 DAG 中的**瓶颈节点**控制：入度为 1（in-bottleneck）或出度为 1（out-bottleneck）的隐藏神经元，是某条信息流的唯一通道。直觉上，瓶颈把所有信息挤过一个标量通道，而这个标量的符号不能在梯度流下翻转（要换号必须过零，但零被平衡条件排除），于是它的纯祖先/纯后代集合的"供需"（平衡值之和）一旦不可行，就把不变集切成互不相连的分支。Theorem 1 给出连通的充要条件：$H_G(c)$ 连通当且仅当每个瓶颈节点对应的平衡约束都可行；推论是只要没有瓶颈节点就必然连通。标准 MLP 是其特例（连通性退化为由最窄层决定），新意在于把结论推广到任意 DAG，并用绑定到特定子集的平衡约束刻画并行路径/跳跃连接是否绕过了某个瓶颈、从而是否修复了连通性。

**3. 奇异点即断开的子网络：而且训练一般到不了**

这一步回答奇异性问题。代数簇上 Jacobian 不满秩的点称为奇异点，Theorem 2 指出 $H_G(c)$ 的奇异点恰好对应一类配置——其中一组神经元被"断开"（相关边权同时为零，等价于删掉这些连接），网络退化成一个子网络。因此奇异点的分层结构可由 DAG 的诱导子图逐一刻画，把奇异性与子网络拓扑严格对应起来。一个反直觉但关键的结论是：从一般初始化出发，标准梯度流**到不了**这些奇异点（generically unreachable）——它们正是网络的有效"剪枝"状态，但训练不会自己走过去。这也直接说明了为什么需要下面的正则项来主动逼近它们。

**4. 核范数正则：把"训练到奇异点"变成可微剪枝**

这一步补上 KD3 留下的缺口（剪枝状态 = 奇异点，但训练到不了）。作者提出一个基于核范数 (nuclear norm) 的正则项，鼓励训练收敛到奇异配置，从而实现可微的、与具体结构无关 (structure-agnostic) 的剪枝：逼近奇异点 = 把某个子网络的连接学没 = 压缩网络。实验中还观察到，虽然 L1 正则并不显式针对神经元稀疏，却经验性地诱导出类似的奇异行为，因此也能促成近乎无损的剪枝。这样一来，剪枝不再依赖启发式稀疏约束，而是利用优化空间本身的几何结构来引导。

### 损失函数 / 训练策略

本文主体是理论刻画，但确实引入一个训练目标：核范数正则项，用于把参数推向不变集的奇异点（即断开某些子网络）以实现可微剪枝；论文也报告 L1 正则有类似经验效果。数值实验仅用于验证理论——在小型 ReLU 网络上可视化训练轨迹、核对平衡条件是否守恒、检查不连通分支与奇异点位置是否与图论刻画一致。

## 实验关键数据

### 主实验

本文以理论贡献为主，数值实验起辅助验证作用。

| 实验配置 | 关键结论 |
|----------|----------|
| 2层 ReLU，瓶颈宽度=1 | 参数空间分裂为 2 个不连通分支，训练无法跨越 |
| 2层 ReLU，瓶颈宽度≥2 | 参数空间连通 |
| DAG 含跳跃连接 | 连通性依赖于跳跃连接是否绕过瓶颈 |
| 多种 DAG 架构的奇异点 | 奇异点位置与理论预测一致 |

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|----------|------|
| 顺序架构 | 连通性由最小宽度层决定 | 与已知结果一致 |
| DAG 含并行路径 | 无宽度-1 瓶颈则连通 | 新结果 |
| 权重接近零的训练轨迹 | 收敛到奇异点附近 | 验证可达性 |

### 关键发现

1. **连通性的必要充分条件**：参数空间连通当且仅当 DAG 中不存在宽度为 1 的严格瓶颈节点（考虑平衡条件后）
2. **奇异性与子网络的精确对应**：每个奇异性分层恰好对应 DAG 的某个诱导子图拓扑
3. **奇异点一般不可达**：从一般初始化出发，标准梯度流到不了这些奇异（剪枝）点，需专门的核范数正则项才能主动逼近它们
4. **对训练的实际影响**：在不连通的参数空间中，不同初始化可能导致模型陷入不同的（可能质量不同的）连通分支

## 亮点与洞察

1. **数学深度与网络理论的完美结合**：将代数几何 (algebraic variety) 和代数拓扑 (connectivity, singularity) 的工具引入神经网络分析，建立了精确而优美的理论
2. **从顺序到 DAG 的一般化**：不仅扩展了已有结果的适用范围，更揭示了 DAG 拓扑（非仅层宽度）在决定参数空间结构中的核心作用
3. **剪枝的几何视角**：首次在严格数学框架下将奇异性与网络剪枝联系起来，为理解剪枝为何有效提供了全新角度
4. **概念明晰**：瓶颈节点、平衡条件、奇异性分层等概念虽然数学上复杂，但在直觉上与网络设计实践（如避免信息瓶颈、跳跃连接的作用）高度吻合

## 局限与展望

1. **仅限 ReLU 类激活函数**：理论依赖正齐次性，不适用于 GELU、Swish 等平滑激活函数
2. **实际大规模网络的验证不足**：仅在小型网络上进行数值验证，未检验理论对 ResNet-50、Transformer 等实际架构的指导意义
3. **平衡条件的实际训练适用性**：严格的平衡条件仅在精确梯度流下成立，随机梯度下降、学习率调度、批归一化等实际技术可能打破这些条件
4. **未讨论与泛化的关系**：参数空间的拓扑性质 (连通性/奇异性) 是否影响模型的泛化能力？这是一个重要的开放问题
5. **未涉及偏置项**：分析中忽略了偏置，而偏置会打破齐次性

## 相关工作与启发

- **损失景观分析**：本文的工作与神经网络损失景观的连通性研究 (如 mode connectivity) 有深层联系，但关注的是参数空间本身而非损失函数值
- **神经网络等价类**：与 permutation symmetry 研究互补——前者讨论函数等价，本文讨论训练动态等价
- **代数几何在 ML 中的应用**：延续了将代数几何工具引入机器学习的研究传统，如 Watanabe 的奇异学习理论
- **启发**：为设计更好的初始化策略（选择正确的连通分支）和结构化剪枝方法（利用奇异性引导）提供了理论依据

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ — 将代数几何/拓扑工具系统应用于一般 DAG 架构的 ReLU 网络
- 实验充分度: ⭐⭐⭐ — 作为理论工作可以接受，但大规模验证欠缺
- 写作质量: ⭐⭐⭐⭐ — 数学严谨、论述清晰，但对非数学背景读者有一定门槛
- 价值: ⭐⭐⭐⭐ — 基础理论贡献重要，与剪枝的联系具有实践指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Distilling and Adapting: A Topology-Aware Framework for Zero-Shot Interaction Prediction in Multiplex Biological Networks](distilling_and_adapting_a_topology-aware_framework_for_zero-shot_interaction_pre.md)
- [\[NeurIPS 2025\] Global Minimizers of ℓp-Regularized Objectives Yield the Sparsest ReLU Neural Networks](../../NeurIPS2025/model_compression/global_minimizers_of_ellp-regularized_objectives_yield_the_sparsest_relu_neural_.md)
- [\[ICLR 2026\] MaskPro: Linear-Space Probabilistic Learning for Strict (N:M)-Sparsity on LLMs](maskpro_linear-space_probabilistic_learning_for_strict_nm-sparsity_on_llms.md)
- [\[ICLR 2026\] Navigating the Accuracy-Size Trade-Off with Flexible Model Merging](navigating_the_accuracy-size_trade-off_with_flexible_model_merging.md)
- [\[ICLR 2026\] Alignment-Enhanced Integration of Connectivity and Spectral Sparsity in Dynamic Sparse Training of LLM](alignment-enhanced_integration_of_connectivity_and_spectral_sparsity_in_dynamic_.md)

</div>

<!-- RELATED:END -->
