---
title: >-
  NeurIPS2026 图学习论文汇总 · 4篇论文解读
description: >-
  4篇NeurIPS2026的图学习方向论文解读，涵盖生物分子等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "图学习"
  - "论文解读"
  - "论文笔记"
  - "生物分子"
item_list:
  - u: "understanding_and_mitigating_under-confidence_in_gnns_from_the_final_layer/"
    t: "Understanding and Mitigating Under-Confidence in GNNs from the Final Layer"
  - u: "hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/"
    t: "HOPSE: Scalable Higher-Order Positional and Structural Encoder for Combinatorial Representations"
  - u: "equivariant_spherical_transformer_for_efficient_molecular_modeling/"
    t: "Equivariant Spherical Transformer for Efficient Molecular Modeling"
  - u: "bridging_academia_and_industry_a_comprehensive_benchmark_for_attributed_graph_cl/"
    t: "Bridging Academia and Industry: A Comprehensive Benchmark for Attributed Graph Clustering"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🕸️ 图学习

**🧠 NeurIPS2026** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (8)](../../ICLR2027/graph_learning/index.md) · [🤖 AAAI2027 (7)](../../AAAI2027/graph_learning/index.md) · [💬 EMNLP2026 (2)](../../EMNLP2026/graph_learning/index.md) · [📷 CVPR2026 (8)](../../CVPR2026/graph_learning/index.md) · [🔬 ICLR2026 (119)](../../ICLR2026/graph_learning/index.md) · [💬 ACL2026 (24)](../../ACL2026/graph_learning/index.md)

**[Understanding and Mitigating Under-Confidence in GNNs from the Final Layer](understanding_and_mitigating_under-confidence_in_gnns_from_the_final_layer.md)**

:   SCAR 从 GNN 的末层分类器解释欠置信，训练时单独减小末层权重衰减，推理时按节点与训练集的邻接关系将表示拉向预测类别原型，在多种节点分类设置中降低 ECE，但不保证预测标签或准确率始终不变。

**[HOPSE: Scalable Higher-Order Positional and Structural Encoder for Combinatorial Representations](hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_.md)**

:   HOPSE 摒弃了计算昂贵的高阶消息传递（HOMP）层，通过哈斯图分解将任意组合复形解耦为图集合并抽取位置与结构编码，实现了计算复杂度随单元数线性扩展且表达能力超越 CCWL 的通用拓扑表征框架。

**[Equivariant Spherical Transformer for Efficient Molecular Modeling](equivariant_spherical_transformer_for_efficient_molecular_modeling.md)**

:   针对传统等变图神经网络依赖 Clebsch-Gordan 张量积卷积导致非线性表达受限与高次表征计算代价高昂的问题，本文提出 Equivariant Spherical Transformer (EST)，通过基于斐波那契晶格与分子动力学校准的均匀球面傅里叶采样将群表征投射至连续空间域，利用跨方向球面注意力与混合专家 FFN 显著提升表征能力并严格保持 SO(3) 等变性。

**[Bridging Academia and Industry: A Comprehensive Benchmark for Attributed Graph Clustering](bridging_academia_and_industry_a_comprehensive_benchmark_for_attributed_graph_cl.md)**

:   提出工业级属性图聚类基准与开源库 PyAGC，将经典与前沿聚类算法统一在“编码-聚类-优化”范式下，通过邻居采样与小批量化打破全图内存墙，在跨越 5 个数量级（最高达 1.11 亿节点）的 12 个数据集上揭示了学术界与工业界在异质性、表格特征与无监督评测上的巨大断层。
