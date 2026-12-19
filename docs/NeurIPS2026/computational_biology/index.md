---
title: >-
  NeurIPS2026 计算生物论文汇总 · 8篇论文解读
description: >-
  8篇NeurIPS2026的计算生物方向论文解读，涵盖生物分子、扩散模型、对抗鲁棒、目标检测等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "计算生物"
  - "论文解读"
  - "论文笔记"
  - "生物分子"
  - "扩散模型"
  - "对抗鲁棒"
  - "目标检测"
item_list:
  - u: "robust_inference-time_steering_of_protein_diffusion_models_via_embedding_optimiz/"
    t: "Robust Inference-Time Steering of Protein Diffusion Models via Embedding Optimization"
  - u: "on_objective_mismatch_in_molecular_retrieval_from_tandem_mass_spectrometry/"
    t: "On Objective Mismatch in Molecular Retrieval from Tandem Mass Spectrometry"
  - u: "branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/"
    t: "Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions"
  - u: "atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/"
    t: "Atomic Trajectory Modeling with State Space Models for Biomolecular Dynamics"
  - u: "fast_organic_crystal_structure_prediction_with_unit_cell_flow_matching/"
    t: "Fast Organic Crystal Structure Prediction with Unit Cell Flow Matching"
  - u: "glacier_rethinking_mass_spectrum_prediction_as_an_object_detection_problem/"
    t: "GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem"
  - u: "ursa_chemistry-aware_benchmark_for_utilitarian_retrosynthesis_assessment/"
    t: "URSA: Chemistry-Aware Benchmark for Utilitarian Retrosynthesis Assessment"
  - u: "how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/"
    t: "How to make the most of your masked language model for protein engineering"
item_total: 8
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧬 计算生物

**🧠 NeurIPS2026** · **8** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (18)](../../ICLR2027/computational_biology/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/computational_biology/index.md) · [📷 CVPR2026 (21)](../../CVPR2026/computational_biology/index.md) · [🔬 ICLR2026 (155)](../../ICLR2026/computational_biology/index.md) · [💬 ACL2026 (5)](../../ACL2026/computational_biology/index.md) · [🧪 ICML2026 (51)](../../ICML2026/computational_biology/index.md)

🔥 **高频主题：** 生物分子 ×4

**[Robust Inference-Time Steering of Protein Diffusion Models via Embedding Optimization](robust_inference-time_steering_of_protein_diffusion_models_via_embedding_optimiz.md)**

:   针对传统扩散后验采样在先验低密度区易失稳和破坏几何结构的难题，EmbedOpt 提出在推理过程中直接优化多序列比对条件嵌入以动态调整结构先验，实现了超两个数量级学习率的鲁棒性以及 4 倍采样步数压缩。

**[On Objective Mismatch in Molecular Retrieval from Tandem Mass Spectrometry](on_objective_mismatch_in_molecular_retrieval_from_tandem_mass_spectrometry.md)**

:   本文从统计决策理论视角揭示了串联质谱分子检索中预测分子指纹相似度与候选分子检索（HR@k）之间的目标不匹配现象，推导了由后验不确定度与候选集相似度带控制的紧致遗憾界，并证实二者存在本质的 Pareto 权衡。

**[Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions](branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d.md)**

:   提出 Branching Flows 框架，通过引入森林先验与分裂/删除随机速率，将流匹配扩展至离散、连续及流形混合的变长序列生成任务，有效解决抗体 CDR3 及蛋白质结构中的未知长度中缀生成难题。

**[Atomic Trajectory Modeling with State Space Models for Biomolecular Dynamics](atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics.md)**

:   提出了首个基于状态空间模型（SSM）的全原子生物分子动力学生成框架 ATMOS，结合双向 Pairformer 隐状态转移与条件扩散解码，在单体蛋白与蛋白-配体复合物轨迹模拟中实现了线性时序复杂度与显著优于现有方法的精度。

**[Fast Organic Crystal Structure Prediction with Unit Cell Flow Matching](fast_organic_crystal_structure_prediction_with_unit_cell_flow_matching.md)**

:   Clari 提出了一种直接在单晶胞上联合建模原子坐标与晶格矢量的流匹配模型，摒弃了昂贵的大尺度超晶胞裁剪与三角形更新层，在保持甚至超越生成质量的前提下实现了 15–30 倍采样加速，使数秒级有机晶体结构预测与大规模固态虚拟筛选成为可能。

**[GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem](glacier_rethinking_mass_spectrum_prediction_as_an_object_detection_problem.md)**

:   将分子串联质谱预测（MS/MS）类比为分子图上的单阶段目标检测任务，通过端到端可微断点预测与动态子图池化消除了两阶段候选碎片穷举的瓶颈，在 NIST'20 与 MassSpecGym 基准上大幅刷新检索精度并将推理速度提升近 8 倍。

**[URSA: Chemistry-Aware Benchmark for Utilitarian Retrosynthesis Assessment](ursa_chemistry-aware_benchmark_for_utilitarian_retrosynthesis_assessment.md)**

:   针对逆合成路线评测长期受限于起始原料可达性（Stock Termination）与已知路线精确复现（Route Reproduction）两极的困境，本文提出了融合 ChemCensor 化学先例验证与标准化路线解析的 URSA 评测基准，首次在 Solv-2 化学合理性边界下系统量化了经典 CASP 求解器与前沿大语言模型的真实规划能力。

**[How to make the most of your masked language model for protein engineering](how_to_make_the_most_of_your_masked_language_model_for_protein_engineering.md)**

:   本文针对掩码蛋白质语言模型在抗体定向进化中难以兼顾似然度、多样性与湿实验多目标优化的难题，提出基于伪对数似然度快速邻域近似的随机束搜索算法，不仅实现多目标无梯度引导，更通过业内罕见的大规模湿实验闭环验证了其显著优势。
