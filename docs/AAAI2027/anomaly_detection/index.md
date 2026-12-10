---
title: >-
  AAAI2027 异常检测论文汇总 · 7篇论文解读
description: >-
  7篇AAAI2027的异常检测方向论文解读，涵盖异常检测、时序预测、少样本学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "异常检测"
  - "论文解读"
  - "论文笔记"
  - "时序预测"
  - "少样本学习"
item_list:
  - u: "core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_/"
    t: "CoRE: Learning to Retrieve Context-Compatible Normal References for Multivariate Time Series Anomaly Detection"
  - u: "dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_/"
    t: "DNMPL: Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection"
  - u: "drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom/"
    t: "DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection"
  - u: "focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl/"
    t: "Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification"
  - u: "rail-gad_relation-aware_inconsistency_learning_for_cross-domain_zero-shot_node_a/"
    t: "RAIL-GAD: Relation-Aware Inconsistency Learning for Cross-Domain Zero-Shot Node Anomaly Detection on Multiplex Graphs"
  - u: "trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult/"
    t: "TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series"
  - u: "when_does_model_space_strip_nuisance_information_a_feasibility_theory_and_closed/"
    t: "When Does Model Space Strip Nuisance Information? A Feasibility Theory and Closed-Form Mechanisms for Fault Diagnosis"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔍 异常检测

**🤖 AAAI2027** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [📷 CVPR2026 (7)](../../CVPR2026/anomaly_detection/index.md) · [🔬 ICLR2026 (10)](../../ICLR2026/anomaly_detection/index.md)

🔥 **高频主题：** 异常检测 ×4 · 时序预测 ×3 · 少样本学习 ×2

**[CoRE: Learning to Retrieve Context-Compatible Normal References for Multivariate Time Series Anomaly Detection](core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_.md)**

:   CoRE 先用历史工况及其演化趋势选出可用于比较的正常参照，再融合响应偏离与上下文不兼容两个分数，在五个多变量时间序列基准的 15 项主结果中取得 14 项第一。

**[DNMPL: Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection](dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_.md)**

:   DNMPL 在冻结的 CLIP 上用互补视觉分支和混淆引导负语义联合判断图像是否分布外，在 ImageNet-1K 的近分布外基准上，相对所比较的少样本基线逐指标最优值将 FPR95 降低 4.81 个百分点、将 AUROC 提高 3.39 个百分点。

**[DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection](drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom.md)**

:   DREP 不用重建误差给多变量时间序列打分，而是判断每个时间点在确定性扩散路径上的响应及其变化是否符合正常参考，在五个基准上取得 94.95% 的平均点调整 F1。

**[Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification](focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl.md)**

:   MACO 用连续异常图和辅助分类词元提取工业缺陷特征，并在训练中从分类器原型估计未知的缺陷类数；在 MTD 上，已知类数时 ARI 为 0.391，未知类数时 NMI 为 0.386。

**[RAIL-GAD: Relation-Aware Inconsistency Learning for Cross-Domain Zero-Shot Node Anomaly Detection on Multiplex Graphs](rail-gad_relation-aware_inconsistency_learning_for_cross-domain_zero-shot_node_a.md)**

:   RAIL-GAD 将多关系图中的跨关系冲突和节点与邻域的不一致转化为两路异常分数，无需在目标图上更新模型参数，在四图留一域评测中取得最高的平均 AUROC 和 AUPRC。

**[TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series](trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult.md)**

:   TRACE 把多变量时序窗口画成联合状态的折线束，用冻结视觉编码器与正常参考比对来检测异常，再用冻结视觉语言模型给告警窗口中的变量排序，在 TSB-AD-M 上取得 0.436 VUS-PR。

**[When Does Model Space Strip Nuisance Information? A Feasibility Theory and Closed-Form Mechanisms for Fault Diagnosis](when_does_model_space_strip_nuisance_information_a_feasibility_theory_and_closed.md)**

:   本文用健康设备的模型参数估计工况轨迹与设备间变异，刻画何时能在没有故障标签的情况下检测和分型，并表明高检测 AUROC 并不足以保证新设备上的告警阈值可靠。
