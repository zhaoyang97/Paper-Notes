---
title: >-
  ICLR2027 图学习论文汇总 · 8篇论文解读
description: >-
  8篇ICLR2027的图学习方向论文解读，收录 Constant-Depth Rational-Weight、Constant-Factor Local Approxim、Graph Hierarchical Recurrence等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "ICLR2027"
  - "图学习"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/"
    t: "Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture"
  - u: "constant-factor_local_approximation_for_bipartite_densest_subgraph/"
    t: "Constant-Factor Local Approximation for Bipartite Densest Subgraph"
  - u: "graph_hierarchical_recurrence_for_long-range_generalization/"
    t: "Graph Hierarchical Recurrence for Long-Range Generalization"
  - u: "graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/"
    t: "GraphVec: Cross-Domain Graph Vectorization for Graph-Level Representation Learning"
  - u: "multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria/"
    t: "Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria"
  - u: "path_laplacian_encodings_for_directed_graphs/"
    t: "Path Laplacian Encodings for Directed Graphs"
  - u: "trajectory_matching_discrete_flow_matching_with_structured_actions/"
    t: "Trajectory Matching: Discrete Flow Matching with Structured Actions"
  - u: "when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models/"
    t: "When Graph Tokens Sink: A Mechanistic Analysis of Graph Language Models"
item_total: 8
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🕸️ 图学习

**🔬 ICLR2027** · **8** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (6)](../../AAAI2027/graph_learning/index.md) · [🧠 NeurIPS2026 (66)](../../NeurIPS2026/graph_learning/index.md) · [💬 EMNLP2026 (19)](../../EMNLP2026/graph_learning/index.md) · [🎞️ ECCV2026 (1)](../../ECCV2026/graph_learning/index.md) · [📷 CVPR2026 (8)](../../CVPR2026/graph_learning/index.md) · [🔬 ICLR2026 (118)](../../ICLR2026/graph_learning/index.md)

**[Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture](constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture.md)**

:   本文在超越数论著名猜想 Schanuel 猜想成立的条件下，证明了仅使用常数深度、内部维度为 1 和简单有理（乃至整数）权重的聚合-组合图神经网络即可在所有图规模上统一匹配 1-WL 测试的节点级与图级表达力，并借助虚拟节点建立了指向受限 Schanuel 猜想的部分逆定理及高精度浮点实验验证。

**[Constant-Factor Local Approximation for Bipartite Densest Subgraph](constant-factor_local_approximation_for_bipartite_densest_subgraph.md)**

:   针对大规模二分图中的局部最密子图发现问题，本文结合非对称顶点剥离与基于弱-$\ell_p$ 范数的 Lovász–Simonovits 前缀扫描，提出了首个近似比完全独立于图最大度数 $\Delta$ 的常数因子局部近似算法，并在 $O_\epsilon(k^{4+\epsilon})$ 次邻接查询内输出 $O_\epsilon(k^{2+\epsilon})$ 规模的高密子图，同时证明输出规模的二次依赖 $k^2$ 在信息论与计算复杂度层面均基本不可避免。

**[Graph Hierarchical Recurrence for Long-Range Generalization](graph_hierarchical_recurrence_for_long-range_generalization.md)**

:   本文提出图层次循环框架 GHR，通过在原始细图与静态商图粗化抽象之间进行嵌套权重共享循环消息传递，以线性复杂度显著缓解长程信息衰减，在 ECHO、LRIM 等长程图基准与超出训练交互距离的泛化测试中全面提升各类消息传递骨干网络的表现。

**[GraphVec: Cross-Domain Graph Vectorization for Graph-Level Representation Learning](graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin.md)**

:   本文提出不依赖大语言模型的跨领域图向量化模型 GraphVec，通过多尺度全局关系谱特征、最大密度正交均值对齐以及分层参考分布编码，将不同领域的异构图映射到统一固定维度的向量空间，在跨领域少样本图分类和图聚类任务上持续超越现有图预训练与图基础模型基线。

**[Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria](multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria.md)**

:   本文证明单个权重共享的循环消息传递图神经网络（MP-GNN）可通过多吸引子景观表示置换等变的集合值解映射，揭示全局收缩的唯一平衡态模型必然以正概率错过所有有效解，并在 Ising 基态、蛋白质图模块检测与化学反应网络多稳态三项科学任务上验证了无标签能量/残差训练的高收敛率与多解发现能力。

**[Path Laplacian Encodings for Directed Graphs](path_laplacian_encodings_for_directed_graphs.md)**

:   本文提出基于有向路径复形拉普拉斯算子的实值谱位置编码 PathLapPE 及边级不变编码器 EdgeSPE，无需调节复相位超参数即可同时提供节点级和边级高阶有向结构特征，在多个节点级与图级有向图基准上稳定超越或持平磁拉普拉斯等现有谱位置编码。

**[Trajectory Matching: Discrete Flow Matching with Structured Actions](trajectory_matching_discrete_flow_matching_with_structured_actions.md)**

:   本文提出轨迹匹配（Trajectory Matching）框架，通过在训练时对连接源状态与目标状态的完整动作轨迹（而非仅端点对）进行条件化，将离散流匹配推广至可变尺寸、多组件协同且存在前置依赖的用户自定义动作空间，在树生成上实现 100% 构造级合法性，并将 MOSES 分子生成合法率从 92.8% 提升至 99.2%。

**[When Graph Tokens Sink: A Mechanistic Analysis of Graph Language Models](when_graph_tokens_sink_a_mechanistic_analysis_of_graph_language_models.md)**

:   本文对代表性图语言模型（LLaGA 与 TEA-GLM）开展系统性机制审计，发现图汇聚 token（graph sink tokens）虽在特定隐藏维度上呈现稀疏极端激活并偏向序列前端，却既不主导查询注意力、也非下游预测的语义或结构载体，揭示了激活显著性与图语义效用之间的严重解耦。
