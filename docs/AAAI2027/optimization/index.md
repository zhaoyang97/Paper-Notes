---
title: >-
  AAAI2027 优化/理论论文汇总 · 20篇论文解读
description: >-
  20篇AAAI2027的优化/理论方向论文解读，涵盖 Agent、对抗鲁棒、联邦学习、推理等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "优化/理论"
  - "论文解读"
  - "论文笔记"
  - "Agent"
  - "对抗鲁棒"
  - "联邦学习"
  - "推理"
item_list:
  - u: "accelerating_discrete_langevin_samplers_via_continuous_intermediates/"
    t: "Accelerating Discrete Langevin Samplers via Continuous Intermediates"
  - u: "adaptive_resource_pricing_for_multi-agent_path_finding_via_space-time_resource_c/"
    t: "Adaptive Resource Pricing for Multi-Agent Path Finding via Space-Time Resource Competition"
  - u: "approximation_algorithms_for_facility_activation_sequencing/"
    t: "Approximation Algorithms for Facility Activation Sequencing"
  - u: "assemble_from_motifs_efficient_training-free_milp_instance_generation_via_agenti/"
    t: "Assemble from Motifs: Efficient Training-Free MILP Instance Generation via Agentic Refinement"
  - u: "countable_conflict_hypergraphs_characterize_hidden-seed_randomized_multiclass_ro/"
    t: "Countable Conflict Hypergraphs Characterize Hidden-Seed Randomized Multiclass Robustness"
  - u: "decentralized_planning-coordination_refinement_via_exploration_of_temporary_cons/"
    t: "Decentralized Planning-Coordination Refinement via Exploration of Temporary Constraint Violations"
  - u: "dual-space_discrepancy_sampling_for_explainable_federated_active_learning/"
    t: "Dual-Space Discrepancy Sampling for Explainable Federated Active Learning"
  - u: "from_last-layer_to_cross-layer_one-shot_joint_classifier_reconstruction_for_fede/"
    t: "From Last-Layer to Cross-Layer: One-Shot Joint Classifier Reconstruction for Federated Learning"
  - u: "limbo_llm-guided_interpretable_mechanism-calibrated_bayesian_optimization/"
    t: "LIMBO: LLM-Guided Interpretable Mechanism-Calibrated Bayesian Optimization"
  - u: "local_correction_mitigates_neural_constructive_suboptimality_in_flexible_job-sho/"
    t: "Local Correction Mitigates Neural Constructive Suboptimality in Flexible Job-Shop Scheduling"
  - u: "myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi/"
    t: "Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games: Convergence, Multiplicity, and Uniqueness"
  - u: "rank-adaptive_bayesian_tensor_decomposition_via_row-wise_approximate_message_pas/"
    t: "Rank-Adaptive Bayesian Tensor Decomposition via Row-Wise Approximate Message Passing"
  - u: "recovering_predictions_without_regretting_decisions_a_cone-constrained_predictio/"
    t: "Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning"
  - u: "revisiting_graph_collaborative_filtering_a_propagator-conditioned_optimization_p/"
    t: "Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective"
  - u: "straight_flows_on_curved_spaces_optimal_couplings_and_spectral_chords_for_rieman/"
    t: "Straight Flows on Curved Spaces: Optimal Couplings and Spectral Chords for Riemannian Flow Matching"
  - u: "symmetry_reasoning_for_lazy_conflict-based_search_in_multi-agent_path_finding/"
    t: "Symmetry Reasoning for Lazy Conflict-Based Search in Multi-Agent Path Finding"
  - u: "the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif/"
    t: "The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads"
  - u: "transmt_joint_semantic_reasoning_for_string_transformation_constraints/"
    t: "TranSMT: Joint Semantic Reasoning for String Transformation Constraints"
  - u: "when_does_sgd_learn_a_single_neuron_beyond_gaussian_inputs/"
    t: "When Does SGD Learn a Single Neuron beyond Gaussian Inputs?"
  - u: "when_more_honesty_hurts_robust_interventions_in_public-private_opinion_networks/"
    t: "When More Honesty Hurts: Robust Interventions in Public-Private Opinion Networks"
item_total: 20
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📐 优化/理论

**🤖 AAAI2027** · **20** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (61)](../../ICLR2027/optimization/index.md) · [🧠 NeurIPS2026 (32)](../../NeurIPS2026/optimization/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/optimization/index.md) · [📷 CVPR2026 (37)](../../CVPR2026/optimization/index.md) · [🔬 ICLR2026 (223)](../../ICLR2026/optimization/index.md) · [🧪 ICML2026 (91)](../../ICML2026/optimization/index.md)

🔥 **高频主题：** Agent ×3 · 对抗鲁棒 ×2 · 联邦学习 ×2 · 推理 ×2

**[Accelerating Discrete Langevin Samplers via Continuous Intermediates](accelerating_discrete_langevin_samplers_via_continuous_intermediates.md)**

:   cDLS 在生成每个离散提议前沿梯度走到一个连续中间点，再从该点重算梯度以指导并行离散更新；无校正版在固定 Ising 和 RBM 采样中表现突出，校正版在深度能量模型训练中更稳健。

**[Adaptive Resource Pricing for Multi-Agent Path Finding via Space-Time Resource Competition](adaptive_resource_pricing_for_multi-agent_path_finding_via_space-time_resource_c.md)**

:   MAPF-ARP 把相撞的候选路径当成对时空资源的超额占用，通过涨价和局部重规划消除冲突，在 MovingAI 的 750 个实例上限时 30 秒解出 745 个，并在这些已解实例上均获得所比较方法中的最低总路径成本。

**[Approximation Algorithms for Facility Activation Sequencing](approximation_algorithms_for_facility_activation_sequencing.md)**

:   这篇论文用按阶段的加权 pipage 舍入和对数核舍入，把同一个设施启用排序问题分别做成最大个体代价的高概率 $O(\log n)$ 近似，以及总代价的期望 $3+2\sqrt{2}+\eta$ 近似。

**[Assemble from Motifs: Efficient Training-Free MILP Instance Generation via Agentic Refinement](assemble_from_motifs_efficient_training-free_milp_instance_generation_via_agenti.md)**

:   MIGAR 用可执行的带类型图表示一类混合整数线性规划（MILP）实例的生成器，让编码智能体依据差异报告逐轮修订，在三类标准问题的六个相似度指标中取得五项第一或并列第一，无需为目标类别训练生成模型。

**[Countable Conflict Hypergraphs Characterize Hidden-Seed Randomized Multiclass Robustness](countable_conflict_hypergraphs_characterize_hidden-seed_randomized_multiclass_ro.md)**

:   论文用冲突超图的整数装填与分数装填写出可数原子分布上的两种最优鲁棒准确率，并证明用有限子集估计隐藏种子的随机化增益时，绝对误差至多为遗漏的概率质量。

**[Decentralized Planning-Coordination Refinement via Exploration of Temporary Constraint Violations](decentralized_planning-coordination_refinement_via_exploration_of_temporary_cons.md)**

:   Compass 在去中心化选解时允许带罚分的中间冲突，再用找到的最好可行解改进各智能体的候选计划，在排程和寻路基准上以相近的系统成本降低偏好代价。

**[Dual-Space Discrepancy Sampling for Explainable Federated Active Learning](dual-space_discrepancy_sampling_for_explainable_federated_active_learning.md)**

:   FedMADS 用客户端与全局模型的潜在表示差异和预测交叉熵选取待标注样本，在独立同分布（IID）设置下拿到 12 项规则指标比较中的 11 项最高检查点均值，并给出单轮选样的分数后悔界。

**[From Last-Layer to Cross-Layer: One-Shot Joint Classifier Reconstruction for Federated Learning](from_last-layer_to_cross-layer_one-shot_joint_classifier_reconstruction_for_fede.md)**

:   这篇联邦学习论文报告了分类效用改进和有限的隐私对照证据；二者不能相互替代，更不能从未交换原始数据推出端到端隐私保证。

**[LIMBO: LLM-Guided Interpretable Mechanism-Calibrated Bayesian Optimization](limbo_llm-guided_interpretable_mechanism-calibrated_bayesian_optimization.md)**

:   LIMBO 将大语言模型提出的假设变成可校准的高斯过程特征，并按两种预测后验的分歧引导搜索；同预算下，它在论文的超参数优化基准上取得最高平均最优观测值，但在缺乏变量语义的合成函数上并非普遍领先。

**[Local Correction Mitigates Neural Constructive Suboptimality in Flexible Job-Shop Scheduling](local_correction_mitigates_neural_constructive_suboptimality_in_flexible_job-sho.md)**

:   LoCo 用每步决策后仍可达到的最短工期指导已有神经排程策略微调，再在生成中有选择地替换不可靠的动作，在合成实例及标准基准上缩小了 DANIEL 和 ReSched 的排程差距。

**[Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games: Convergence, Multiplicity, and Uniqueness](myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi.md)**

:   本文把网约车司机的短视最佳响应写成分片仿射动力学，证明三地点全需求模型经固定规则打破平局后总会收敛到一个均衡人口分布，但只有额外条件才能保证所有轨迹收敛到同一个分布。

**[Rank-Adaptive Bayesian Tensor Decomposition via Row-Wise Approximate Message Passing](rank-adaptive_bayesian_tensor_decomposition_via_row-wise_approximate_message_pas.md)**

:   CP-RAMP 从带噪的部分观测中恢复低秩张量，用逐行近似消息传递估计因子，用经验贝叶斯学习噪声并裁剪冗余分量，在第四阶合成补全实验中比同用高斯 ARD 的 FBCP 用时更少、误差更低。

**[Recovering Predictions without Regretting Decisions: A Cone-constrained Prediction Recovery for Decision-Focused Learning](recovering_predictions_without_regretting_decisions_a_cone-constrained_predictio.md)**

:   锥约束预测恢复（CPR）用凸二次规划校正已训练的预测头，在校正集上保证平均平方预测误差不增，并在基准线性规划解唯一且采用严格锚定时保持原决策；测试中五种决策导向基线的预测误差下降，遗憾变化相对较小。

**[Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective](revisiting_graph_collaborative_filtering_a_propagator-conditioned_optimization_p.md)**

:   本文把固定传播的图协同过滤重写为低秩半正定核上的排序测量问题，再据此设计 EQUIP；四个推荐基准与同表示能力的对照实验表明，改变传播器可以改善训练条件性、加快达到验证阈值，并提高排序指标。

**[Straight Flows on Curved Spaces: Optimal Couplings and Spectral Chords for Riemannian Flow Matching](straight_flows_on_curved_spaces_optimal_couplings_and_spectral_chords_for_rieman.md)**

:   RO-CFM 用最优传输给噪声与数据配对，并在网格上用谱弦替代数值模拟；前者在测地线设定下消除最优计划内部的监督方差，后者使环面网格的端到端训练吞吐量达到原始 RFM 的约 13 倍。

**[Symmetry Reasoning for Lazy Conflict-Based Search in Multi-Agent Path Finding](symmetry_reasoning_for_lazy_conflict-based_search_in_multi-agent_path_finding.md)**

:   Lazy-CBS-RTC 把多智能体路径规划中的矩形、目标和走廊对称性编入可跨分支复用的约束，在标准基准上比原版 Lazy-CBS 多解了 26,101 个实例，但总量仍落后 BCP2 790 个。

**[The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads](the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif.md)**

:   论文用一步对称性缺陷描述有限步长随机梯度下降（SGD）的轨道响应，并发现：在净漂移由两项近似抵消时，只保留噪声的扩散近似会误判漂移，用它做反馈甚至会放大本想抑制的轨道游走。

**[TranSMT: Joint Semantic Reasoning for String Transformation Constraints](transmt_joint_semantic_reasoning_for_string_transformation_constraints.md)**

:   TranSMT 从单条字符串变换抽取摘要，比较复合路径，再把所得关系与内容和长度约束联合推理；在 2,854 条受测公式上比宿主 Z3-Noodler 多判定 310 条。

**[When Does SGD Learn a Single Neuron beyond Gaussian Inputs?](when_does_sgd_learn_a_single_neuron_beyond_gaussian_inputs.md)**

:   本文用逐坐标 Stein 消项和轨迹去局域化解释球面在线随机梯度下降（SGD）为何能以近线性样本复杂度恢复分散的单神经元方向，也展示了单坐标目标如何在光滑单调激活下反转学习信号。

**[When More Honesty Hurts: Robust Interventions in Public-Private Opinion Networks](when_more_honesty_hurts_robust_interventions_in_public-private_opinion_networks.md)**

:   这篇论文用二元图博弈刻画公开表达与固定私有意见的偏差，证明零容忍可以化为两条独立阈值级联，而允许偏差后，新增一个如实表达的约束可能让最坏均衡更差。
