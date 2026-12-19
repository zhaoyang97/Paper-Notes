---
title: >-
  ICLR2027 因果推理论文汇总 · 6篇论文解读
description: >-
  6篇ICLR2027的因果推理方向论文解读，收录 CausaLab、CauTion、Counterfactual Predictions in等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "ICLR2027"
  - "因果推理"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien/"
    t: "CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists"
  - u: "caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery/"
    t: "CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery"
  - u: "counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/"
    t: "Counterfactual Predictions in Scientific Emulators Without Controlled Experiments"
  - u: "discrete_score_matching_enables_causal_discovery_from_count_data/"
    t: "Discrete Score Matching Enables Causal Discovery from Count Data"
  - u: "from_tokens_to_policy_causal_and_interpretable_heterogeneous_treatment_effects_i/"
    t: "From Tokens to Policy: Causal and Interpretable Heterogeneous Treatment Effects Identification"
  - u: "hessian_rank_constraint_for_learning_structure_of_nonlinear_latent_variable_mode/"
    t: "Hessian Rank Constraint for Learning Structure of Nonlinear Latent Variable Models"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔗 因果推理

**🔬 ICLR2027** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (1)](../../AAAI2027/causal_inference/index.md) · [🧠 NeurIPS2026 (48)](../../NeurIPS2026/causal_inference/index.md) · [💬 EMNLP2026 (3)](../../EMNLP2026/causal_inference/index.md) · [🎞️ ECCV2026 (3)](../../ECCV2026/causal_inference/index.md) · [📷 CVPR2026 (4)](../../CVPR2026/causal_inference/index.md) · [🔬 ICLR2026 (63)](../../ICLR2026/causal_inference/index.md)

**[CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists](causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien.md)**

:   CausaLab 构建了一个基于随机采样隐藏结构因果模型（SCM）与轨迹级 DSL 解析的可扩展合成实验环境，系统性地揭示了当前 LLM Agent 在交互式因果发现中“能预测结果却未真正还原因果机制”的显著鸿沟。

**[CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery](caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery.md)**

:   本文提出无标注信任校准集成框架 CauTion，利用多算法共识与留一法分别校准大语言模型和统计因果发现算法的可靠性，并仅在算法证据不足以决断的争议边上选择性调用 LLM 仲裁，在 6 个标准基准及新建合成网络上均取得了最优或并列最优的 SHD 和 F1。

**[Counterfactual Predictions in Scientific Emulators Without Controlled Experiments](counterfactual_predictions_in_scientific_emulators_without_controlled_experiment.md)**

:   本文提出 ReRoute 框架，将预训练科学仿真器中被干预变量的输入钳位到固定参考值，仅通过已知的一阶物理机制通路重新注入该变量的变化，并仅用原始事实数据轻量微调，在无需受控干预实验数据的前提下将强分布偏移下的气候反事实误差降低 18.2%–31.8%。

**[Discrete Score Matching Enables Causal Discovery from Count Data](discrete_score_matching_enables_causal_discovery_from_count_data.md)**

:   本文提出条件曲率分数（CCS）与非对角曲率分数（OCS）来统一刻画并识别无需预设分布族的非线性半参数 GLM 因果图，并基于离散扩散与边际分数投影构建 DISCO 算法，在泊松、负二项、二项及混合分布计数数据上实现高精度 DAG 恢复，且单卡可扩展至 1,000 个节点（$d=1000$ 时中位 $F_1=0.769$，耗时 57.4 分钟）。

**[From Tokens to Policy: Causal and Interpretable Heterogeneous Treatment Effects Identification](from_tokens_to_policy_causal_and_interpretable_heterogeneous_treatment_effects_i.md)**

:   本文把因果且可解释的异质处理效应（HTE）识别形式化为稀疏表示字典上的马尔可夫毯发现问题，提出带渐近精确恢复保证的迭代检验算法 NEXIS，并在 CelebA 半合成基准与乌干达/加纳两项非洲反贫困项目卫星影像分析中成功剥离伪相关代理变量、发现环境直接效应调节因子。

**[Hessian Rank Constraint for Learning Structure of Nonlinear Latent Variable Models](hessian_rank_constraint_for_learning_structure_of_nonlinear_latent_variable_mode.md)**

:   本文提出交叉海森秩约束（HRC），利用观测变量边际对数密度的交叉海森矩阵秩刻画非线性隐变量模型中的最小隐 d-分离集维度，并将其接入 FOFC 聚类与 PC 搜索以实现隐变量定位及隐变量间因果结构（至马尔可夫等价类）的恢复，在五类非线性机制上取得 0.974 平均 F1（强于现有基线 0.442）。
