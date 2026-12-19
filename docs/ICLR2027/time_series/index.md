---
title: >-
  ICLR2027 时间序列论文汇总 · 13篇论文解读
description: >-
  13篇ICLR2027的时间序列方向论文解读，涵盖时序预测、多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "时间序列"
  - "论文解读"
  - "论文笔记"
  - "时序预测"
  - "多模态"
item_list:
  - u: "ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore/"
    t: "CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting"
  - u: "deep_time-series_forecasting_needs_kernelized_moment_balancing/"
    t: "Deep Time-series Forecasting Needs Kernelized Moment Balancing"
  - u: "extending_ssms_with_the_exponentially_weighted_signature/"
    t: "Extending SSMs with the Exponentially Weighted Signature"
  - u: "gaussian_flow_dynamics_simulation-free_neural_sde_learning_beyond_one-time_margi/"
    t: "Gaussian Flow Dynamics: Simulation-Free Neural SDE Learning Beyond One-Time Marginals"
  - u: "language_pretraining_shapes_a_generalizable_manifold_insights_into_cross-modal_t/"
    t: "Language Pretraining Shapes a Generalizable Manifold: Insights into Cross-Modal Transfer to Time Series"
  - u: "learning_collective_dynamics_with_differentiable_gaussian_representations/"
    t: "Learning Collective Dynamics with Differentiable Gaussian Representations"
  - u: "learning_continuous_patient_trajectories_from_electronic_health_records/"
    t: "Learning Continuous Patient Trajectories from Electronic Health Records"
  - u: "muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti/"
    t: "MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting"
  - u: "on_the_divergence_of_accuracy_and_mechanism_consistency_in_time_series_world_mod/"
    t: "On the Divergence of Accuracy and Mechanism Consistency in Time Series World Models"
  - u: "spector_spectral_tree_operator_realization_for_time-series_priors/"
    t: "SPECTOR: Spectral Tree Operator Realization for Time-Series Priors"
  - u: "timevista_exploring_and_exploiting_vision-language_models_as_judges_for_time_ser/"
    t: "TimeVista: Exploring and Exploiting Vision-Language Models as Judges for Time Series Forecasting"
  - u: "tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/"
    t: "TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models"
  - u: "whatif-bench_benchmarking_intervention-aware_time_series_forecasting/"
    t: "WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting"
item_total: 13
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📈 时间序列

**🔬 ICLR2027** · **13** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (11)](../../AAAI2027/time_series/index.md) · [🧠 NeurIPS2026 (104)](../../NeurIPS2026/time_series/index.md) · [💬 EMNLP2026 (3)](../../EMNLP2026/time_series/index.md) · [🎞️ ECCV2026 (7)](../../ECCV2026/time_series/index.md) · [📷 CVPR2026 (7)](../../CVPR2026/time_series/index.md) · [🔬 ICLR2026 (121)](../../ICLR2026/time_series/index.md)

🔥 **高频主题：** 时序预测 ×9

**[CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting](ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore.md)**

:   针对离散时间多变量预测模型在融合异构外生变量时依赖严格时间对齐且易在长周期下发生误差累积的问题，本文提出 CTIA-ODE，在 RK4 常微分方程积分轨迹中嵌入非对称连续时间跨变量注意力（CTIA）以动态查询静态外生上下文，并辅以线性残差增强（LRA）和抗离群点混合损失（ORHL）稳定连续潜动态，在 8 个基准数据集的 80 项指标中取得 44 项第一，且可在 4GB 显存下以 6.8 ms/样本的延迟推理。

**[Deep Time-series Forecasting Needs Kernelized Moment Balancing](deep_time-series_forecasting_needs_kernelized_moment_balancing.md)**

:   针对现有时间序列预测损失函数仅在少数预定义变换上对齐统计量、无法满足完整分布平衡的问题，本文提出核化矩平衡直接预测目标 KMB-DF，在再生核希尔伯特空间中自适应筛选最具判别力的 Top-$K$ 指数核平衡函数并结合软间隔铰链松弛，在 7 个公开基准和 5 种主流预测骨干上一致刷新 SOTA。

**[Extending SSMs with the Exponentially Weighted Signature](extending_ssms_with_the_exponentially_weighted_signature.md)**

:   本文提出指数加权签名（EWS），将连续时间状态空间模型（SSM）与路径签名统一为同一线性受控微分方程框架，在保持群元结构、通用逼近性与并行扫描的同时，通过可学习任意矩阵生成元、因果时钟和高阶截断深度显著扩展了 SSM 的表达能力，并在长时序分类、回归预测和形式语言状态追踪上取得领先表现。

**[Gaussian Flow Dynamics: Simulation-Free Neural SDE Learning Beyond One-Time Marginals](gaussian_flow_dynamics_simulation-free_neural_sde_learning_beyond_one-time_margi.md)**

:   本文提出高斯流动力学（Gaussian Flow Dynamics），通过将协方差平方根分解为 Cholesky 因子与正交矩阵，将保持单时刻边际分布不变的「规范自由度」显式参数化为反对称生成元，并结合 SDE Matching 目标提出无仿真训练方法 Gauge Matching，以 $\mathcal{O}(d^2)$ 复杂度且支持状态相关噪声的方式补全后验时序结构，在共轭线性与非线性动力系统上追平或超越 $\mathcal{O}(d^3)$ 的 Helmholtz-SDE。

**[Language Pretraining Shapes a Generalizable Manifold: Insights into Cross-Modal Transfer to Time Series](language_pretraining_shapes_a_generalizable_manifold_insights_into_cross-modal_t.md)**

:   本文从表示几何视角揭示了语言预训练模型向时间序列预测迁移的底层机制：自回归语言预训练已在隐空间中塑造出可复用的时序流形，使微调得以凭借高一致性梯度与低秩方向对齐快速收敛，而非从零学习时间动力学。

**[Learning Collective Dynamics with Differentiable Gaussian Representations](learning_collective_dynamics_with_differentiable_gaussian_representations.md)**

:   本文提出可微高斯动力学模型 Differentiable Gaussian Dynamics (DGD)，通过可学习的群体高斯混合表示、触达-行为联合可微积分与包含记忆/疲劳/到达误差的反馈递推，仅用聚合计数即可端到端学习群体响应动力学，在 KuaiRand-Pure 与 Online Retail II 四个窗口上以至多 1/5 的参数量全面超越 DeepAR-joint 的联合行为 NLL 和次日行为计数 MAE。

**[Learning Continuous Patient Trajectories from Electronic Health Records](learning_continuous_patient_trajectories_from_electronic_health_records.md)**

:   提出 EHRFlow——一种显式以患者历史病程和预测跨度为条件的多边缘流匹配框架，在百万级真实电子健康记录和受控合成基准上实现任意时间跨度的连续潜在轨迹预测，显著提升临床编码 Top-5 预测准确率并能在受控仿真中通过无分类器引导恢复已知干预效应。

**[MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting](muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti.md)**

:   本文提出完全冻结预训练 MAE 视觉主干的依赖感知适配框架 MUSE，通过并行的变量上下文精炼模块（VCR）与时序-周期精炼模块（TPR）分别补齐跨变量交互和周期化图像的双向时序语义，经预测级门控融合后在 10 个真实数据集上取得 9 项 MSE 与 8 项 MAE 第一。

**[On the Divergence of Accuracy and Mechanism Consistency in Time Series World Models](on_the_divergence_of_accuracy_and_mechanism_consistency_in_time_series_world_mod.md)**

:   本文形式化定义了时间序列世界模型（TSWM），基于 8 个含真实动作的工程与临床数据集系统评测了预测空间、计划融合与计划编码三大设计选择，揭示了预测精度与机制一致性严重背离的现象，并提出不改网络结构的方向监督损失，在几乎不损失 MAE 的前提下将机制一致性提升至 0.99 以上。

**[SPECTOR: Spectral Tree Operator Realization for Time-Series Priors](spector_spectral_tree_operator_realization_for_time-series_priors.md)**

:   本文提出面向组合时间序列先验的实现编译器 SPECTOR，将随机核函数的和积表达式树直接编译到谱空间、特征空间与时域递归中实现 $O(T)$ 线性采样，在 6 种预测架构、3 个基准共 210 个零样本单变量预测任务上取得 74%–91% 的成对胜率，并支持无瓶颈的在线原位预训练。

**[TimeVista: Exploring and Exploiting Vision-Language Models as Judges for Time Series Forecasting](timevista_exploring_and_exploiting_vision-language_models_as_judges_for_time_ser.md)**

:   本文提出将视觉语言模型（VLM）作为时间序列预测的评判器（VLM-as-a-Judge），构建包含 5,563 条时序样本与专家评分准则的基准 TimeVista 及 1,025 例人类标注元评测集 Meta-TimeVista，在宏观领域评测中与人类专家的相关性达到 Spearman $\rho=0.865$（远超传统指标 MSE/MAE/DTW 的负相关），并揭示了当前主流时序基础模型在相位对齐与物理约束遵守上的显著短板。

**[TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models](tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode.md)**

:   针对时间序列基础模型（TSFM）预训练数据污染难以检测的问题，本文提出 TSFMAudit，通过短程微调探针提取“损失下降快而主干参数位移小”的适应效率信号，并借助无时序预训练暴露的参照模型组消除数据集固有难度偏差，在 6 个 TSFM 和 187 个数据集上显著优于 10 个迁移自 LLM 的审计基线。

**[WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting](whatif-bench_benchmarking_intervention-aware_time_series_forecasting.md)**

:   本文提出面向干预感知时间序列预测的半合成基准 WhatIf-Bench（基于 4 类机理仿真器构造 37,665 个可控任务），揭示前沿 LLM 与时间序列基础模型在重复历史协变量（Replay）上表现优异，但在未见协变量外推（Novel）上均大幅掉点（从 48%–85% 降至 -7%–50%）。
