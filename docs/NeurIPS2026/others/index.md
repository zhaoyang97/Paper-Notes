---
title: >-
  NeurIPS2026 其他论文汇总 · 7篇论文解读
description: >-
  7篇NeurIPS2026的其他方向论文解读，涵盖推理、对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "其他"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "对抗鲁棒"
item_list:
  - u: "intelligence_per_watt_measuring_intelligence_efficiency_of_local_ai/"
    t: "Intelligence per Watt: Measuring Intelligence Efficiency of Local AI"
  - u: "ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy/"
    t: "RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy"
  - u: "survivalpfn_amortizing_survival_prediction_via_in-context_bayesian_inference/"
    t: "SurvivalPFN: Amortizing Survival Prediction via In-Context Bayesian Inference"
  - u: "strable_benchmarking_tabular_machine_learning_with_strings/"
    t: "STRABLE: Benchmarking Tabular Machine Learning with Strings"
  - u: "learning_robust_reasoning_through_guided_adversarial_self-play/"
    t: "Learning Robust Reasoning through Guided Adversarial Self-Play"
  - u: "on_the_meta-design_of_allocation_problems/"
    t: "On the Meta-Design of Allocation Problems"
  - u: "on_the_meta_design_of_allocation_problems/"
    t: "On the Meta-Design of Allocation Problems"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📂 其他

**🧠 NeurIPS2026** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/others/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/others/index.md) · [🎞️ ECCV2026 (19)](../../ECCV2026/others/index.md) · [📷 CVPR2026 (125)](../../CVPR2026/others/index.md) · [🔬 ICLR2026 (122)](../../ICLR2026/others/index.md) · [💬 ACL2026 (3)](../../ACL2026/others/index.md)

**[Intelligence per Watt: Measuring Intelligence Efficiency of Local AI](intelligence_per_watt_measuring_intelligence_efficiency_of_local_ai.md)**

:   提出了统一的“每瓦智能”（IPW）与“每焦耳智能”（IPJ）能效评测基准与跨平台测试框架，对20+本地大模型与8类加速芯片展开超百万级真实查询的纵向能效测算，揭示了端云混合协同路由降低60%~80%能耗成本的可行路径。

**[RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy](ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy.md)**

:   本文提出了首个覆盖 77 个数据集、169 个预测任务和超 32.5 万条光谱的大规模可复现拉曼光谱机器学习基准 RamanBench，在标准化评测 28 种模型后揭示出表格基础模型全面超越领域专用模型，同时指出现有方法仍存在显著改进空间。

**[SurvivalPFN: Amortizing Survival Prediction via In-Context Bayesian Inference](survivalpfn_amortizing_survival_prediction_via_in-context_bayesian_inference.md)**

:   针对生存分析中右删失数据建模难、高度依赖特定算法假设与繁琐超参数调优的痛点，本文提出首个基于上下文贝叶斯推断的生存分析基础模型 SurvivalPFN，通过在大规模可辨识合成生存数据生成过程上离线预训练，仅需单次前向传播即可自适应输出校准且精准的个体后验生存分布。

**[STRABLE: Benchmarking Tabular Machine Learning with Strings](strable_benchmarking_tabular_machine_learning_with_strings.md)**

:   针对真实表格中普遍包含字符串而现有基准过度依赖纯数值或人工清洗的盲区，本文构建了涵盖 108 个真实数据集的基准 STRABLE，系统评测 445 种流水线，证明轻量级编码器结合先进表格学习器的模块化方案在 Pareto 前沿全面占优，并揭示了解码器架构 LLM 嵌入在表格降维时的表征几何特性。

**[Learning Robust Reasoning through Guided Adversarial Self-Play](learning_robust_reasoning_through_guided_adversarial_self-play.md)**

:   提出 GASP（引导式对抗自博弈）框架，通过单模型扮演污染者与推理智能体进行对抗博弈，结合基于自身分布内修复片段的轻量模仿引导，仅凭最终结果可验证奖励即可让模型学会诊断错误并自适应修复，显著提升推理鲁棒性并抑制表征漂移。

**[On the Meta-Design of Allocation Problems](on_the_meta-design_of_allocation_problems.md)**

:   本文提出了公共资源分配问题的“元设计”（Meta-Design）统一分析框架，构建了刻画预测精度、干预容量与服务质量对下游最优策略影响的“福利曲面”（Welfare Surface），并通过埃塞俄比亚现金转移与德国失业救助两大真实案例指导有限预算在预测与容量间的帕累托最优配置。

**[On the Meta-Design of Allocation Problems](on_the_meta_design_of_allocation_problems.md)**

:   本文突破了传统将数据收集、服务容量与干预质量视为固定约束的策略学习视角，首次形式化了资源分配问题的“元设计”（Meta-Design）空间，提出基于“福利曲面”（Welfare Surface）的几何分析与非线性优化框架，在埃塞俄比亚现金转移与德国失业救助真实案例中量化了预测精度与扩容干预的边际权衡。
