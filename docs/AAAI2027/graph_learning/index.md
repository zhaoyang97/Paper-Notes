---
title: >-
  AAAI2027 图学习论文汇总 · 6篇论文解读
description: >-
  6篇AAAI2027的图学习方向论文解读，涵盖对齐/RLHF、对抗鲁棒、持续学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "图学习"
  - "论文解读"
  - "论文笔记"
  - "对齐/RLHF"
  - "对抗鲁棒"
  - "持续学习"
item_list:
  - u: "circuitformer_a_circuit_language_model_for_analog_topology_design_from_natural_l/"
    t: "CircuitFormer: A Circuit Language Model for Analog Topology Design from Natural Language Prompt"
  - u: "collaboration_without_representation_alignment_sparse_prediction_topology_learni/"
    t: "Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views"
  - u: "graph2hyper_on-the-fly_predictor_synthesis_with_one_hypernetwork_for_drifting_gr/"
    t: "Graph2Hyper: On-the-Fly Predictor Synthesis with One Hypernetwork for Drifting Graph Streams"
  - u: "hopformer_sparse_graph_transformers_with_explicit_receptive_field_control/"
    t: "HopFormer: Sparse Graph Transformers with Explicit Receptive Field Control"
  - u: "information_principle_guided_structure_refinement_for_robust_signed_graph_learni/"
    t: "Information Principle Guided Structure Refinement for Robust Signed Graph Learning"
  - u: "maem_mitigating_recency_bias_via_a_replay-free_capacity-controlled_dynamic_mixtu/"
    t: "MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🕸️ 图学习

**🤖 AAAI2027** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [📷 CVPR2026 (8)](../../CVPR2026/graph_learning/index.md) · [🔬 ICLR2026 (118)](../../ICLR2026/graph_learning/index.md) · [💬 ACL2026 (24)](../../ACL2026/graph_learning/index.md) · [🧪 ICML2026 (35)](../../ICML2026/graph_learning/index.md) · [🤖 AAAI2026 (37)](../../AAAI2026/graph_learning/index.md) · [🧠 NeurIPS2025 (54)](../../NeurIPS2025/graph_learning/index.md)

**[CircuitFormer: A Circuit Language Model for Analog Topology Design from Natural Language Prompt](circuitformer_a_circuit_language_model_for_analog_topology_design_from_natural_l.md)**

:   CircuitFormer 把模拟电路的连接模式编码成可展开的图词元，再用自然语言条件生成 SPICE 拓扑；在 CircuitBench-100 上，按结构断言计算的 Pass@1 为 80%。

**[Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views](collaboration_without_representation_alignment_sparse_prediction_topology_learni.md)**

:   TA-DVFG 不对齐各方的内部表示，而用验证集为分类概率选择稀疏通信拓扑，在 ACM Hard 上用平均 5.2 条边达到 85.54% 准确率，超过 105 条边的全连接基线，但本地部署中也有更强的简单替代方案。

**[Graph2Hyper: On-the-Fly Predictor Synthesis with One Hypernetwork for Drifting Graph Streams](graph2hyper_on-the-fly_predictor_synthesis_with_one_hypernetwork_for_drifting_gr.md)**

:   Graph2Hyper 用任务签名识别测试图所属任务，再以共享超网络生成分类头、用类锚点细化节点表示；在四个类别增量基准中，相比 TPP 在三个数据集提高平均准确率、在 Reddit 按表中精度持平。

**[HopFormer: Sparse Graph Transformers with Explicit Receptive Field Control](hopformer_sparse_graph_transformers_with_explicit_receptive_field_control.md)**

:   HopFormer 让标准 Transformer 仅通过各注意力头的多跳可达掩码感知图拓扑，在不添加位置编码的情况下，于全部 9 个节点分类基准上进入前三，稀疏注意力的计算量则随掩码保留的交互数变化。

**[Information Principle Guided Structure Refinement for Robust Signed Graph Learning](information_principle_guided_structure_refinement_for_robust_signed_graph_learni.md)**

:   RobSign 从节点嵌入补充正负关系，用结构熵提取社区层级，再按不确定性重建有符号邻接图，在四个真实网络的随机符号噪声评测中提高了边符号预测的 Binary-F1。

**[MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning](maem_mitigating_recency_bias_via_a_replay-free_capacity-controlled_dynamic_mixtu.md)**

:   MAEM 用冻结的会话专家和掩码重建路由做类增量节点分类，达到专家数上限时借助拓扑感知的伪嵌入合并专家；有合并的版本在四个数据集中的三个取得第二高的最终 Micro。
