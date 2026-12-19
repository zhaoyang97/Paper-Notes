---
title: >-
  AAAI2027 时间序列论文汇总 · 14篇论文解读
description: >-
  14篇AAAI2027的时间序列方向论文解读，涵盖时序预测、异常检测、自监督学习、扩散模型、多模态、情感分析等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "时间序列"
  - "论文解读"
  - "论文笔记"
  - "时序预测"
  - "异常检测"
  - "自监督学习"
  - "扩散模型"
  - "多模态"
  - "情感分析"
item_list:
  - u: "beyond_synthetic_priors_context-aware_learning_curve_extrapolation_for_data_coll/"
    t: "Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection"
  - u: "core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_/"
    t: "CoRE: Learning to Retrieve Context-Compatible Normal References for Multivariate Time Series Anomaly Detection"
  - u: "coverage_as_a_constraint_learning_dual-ascent_calibration_for_conformal_quantile/"
    t: "Coverage as a Constraint: Learning Dual-Ascent Calibration for Conformal Quantile Forecasting"
  - u: "domain-informed_multi-view_self-supervision_for_astronomical_light-curve_represe/"
    t: "Domain-Informed Multi-View Self-Supervision for Astronomical Light-Curve Representation Learning with JEPA"
  - u: "drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom/"
    t: "DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection"
  - u: "g2gts_role-aware_multimodal_time-series_forecasting_via_sequential_factual_groun/"
    t: "G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance"
  - u: "hisar_hierarchical_patient_state-action_representations_for_efficient_ehr_world_/"
    t: "HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling"
  - u: "learning_transferable_channels_for_exact-budget_domain_generalization_in_cross-s/"
    t: "Learning Transferable Channels for Exact-Budget Domain Generalization in Cross-Subject EEG Emotion Recognition"
  - u: "prism_rethinking_the_imputation_pipeline_for_irregular_multivariate_time_series_/"
    t: "PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting"
  - u: "protoflowts_retrieval-grounded_residual_flow_for_text-conditioned_time_series_ge/"
    t: "ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation"
  - u: "reconstruction-based_sobolev_supervision_for_time_series_forecasting/"
    t: "Reconstruction-Based Sobolev Supervision for Time Series Forecasting"
  - u: "the_price_of_a_vocabulary_finite-sample_laws_for_time-series_tokenization/"
    t: "The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization"
  - u: "trace_continual_learning_for_pretrained_ecg_foundation_models/"
    t: "TRACE: Continual Learning for Pretrained ECG Foundation Models"
  - u: "trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult/"
    t: "TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series"
item_total: 14
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📈 时间序列

**🤖 AAAI2027** · **14** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (13)](../../ICLR2027/time_series/index.md) · [🧠 NeurIPS2026 (15)](../../NeurIPS2026/time_series/index.md) · [📷 CVPR2026 (11)](../../CVPR2026/time_series/index.md) · [🔬 ICLR2026 (123)](../../ICLR2026/time_series/index.md) · [💬 ACL2026 (8)](../../ACL2026/time_series/index.md) · [🧪 ICML2026 (46)](../../ICML2026/time_series/index.md)

🔥 **高频主题：** 时序预测 ×9 · 异常检测 ×3

**[Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection](beyond_synthetic_priors_context-aware_learning_curve_extrapolation_for_data_coll.md)**

:   本文从真实表格分类学习曲线中训练概率外推器，用学习器身份和最近的训练表现改善短前缀预测，并将预测分布用于更快、更少浪费的分轮数据采集。

**[CoRE: Learning to Retrieve Context-Compatible Normal References for Multivariate Time Series Anomaly Detection](core_learning_to_retrieve_context-compatible_normal_references_for_multivariate_.md)**

:   CoRE 先用历史工况及其演化趋势选出可用于比较的正常参照，再融合响应偏离与上下文不兼容两个分数，在五个多变量时间序列基准的 15 项主结果中取得 14 项第一。

**[Coverage as a Constraint: Learning Dual-Ascent Calibration for Conformal Quantile Forecasting](coverage_as_a_constraint_learning_dual-ascent_calibration_for_conformal_quantile.md)**

:   LaCQF 将多变量、多步时间序列预测的上下尾覆盖拆开处理：先训练名义分位数，再用验证集初始化各单元格的边距，最后在部署中按两侧漏覆盖率独立调节；固定骨干权重时，八个基准上的平均覆盖率为 0.897，接近 0.90 的目标。

**[Domain-Informed Multi-View Self-Supervision for Astronomical Light-Curve Representation Learning with JEPA](domain-informed_multi-view_self-supervision_for_astronomical_light-curve_represe.md)**

:   本文把同一条天文光变曲线的观测序列、周期图与折叠形态联合编码，在不重建观测值的情况下学习全局表示；按论文未舍入的结果，完整模型在 StarEmbed 分类的 16 项指标中有 15 项超过人工特征。

**[DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection](drep_diffusion_response_and_evolution_profiles_for_multivariate_time_series_anom.md)**

:   DREP 不用重建误差给多变量时间序列打分，而是判断每个时间点在确定性扩散路径上的响应及其变化是否符合正常参考，在五个基准上取得 94.95% 的平均点调整 F1。

**[G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance](g2gts_role-aware_multimodal_time-series_forecasting_via_sequential_factual_groun.md)**

:   G2GTS 先用事实叙述锚定历史状态，再按门控强度融合预测叙述；作者报告它在 Time-MMD 的 144 项比较中有 134 项优于对应的纯数值基线。

**[HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling](hisar_hierarchical_patient_state-action_representations_for_efficient_ehr_world_.md)**

:   HiSAR 用临床层级直接编码结构化电子健康记录（EHR），在给定记录动作的条件下预测未来患者状态，在 MIMIC-IV 的离线比较中改善了多步预测，并降低了相对受控文本基线的训练成本。

**[Learning Transferable Channels for Exact-Budget Domain Generalization in Cross-Subject EEG Emotion Recognition](learning_transferable_channels_for_exact-budget_domain_generalization_in_cross-s.md)**

:   TACL-DG 在有标签的源受试者之间模拟迁移，与分类器一起学习严格限额的电极子集，使每个训练好的模型无需目标校准，仅用固定的 12 个通道便在论文的四个离线任务中取得对比表最高的平均准确率。

**[PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting](prism_rethinking_the_imputation_pipeline_for_irregular_multivariate_time_series_.md)**

:   PRISM 用学到的观测模式构造训练视图，将不规则历史编码为规则网格潜状态而非补齐后的数值，并在四个基准上取得所比较方法中最低的预测均方误差。

**[ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation](protoflowts_retrieval-grounded_residual_flow_for_text-conditioned_time_series_ge.md)**

:   ProtoFlowTS 先从训练库为文本查询找一个时序潜空间起点，再用条件残差流生成波形；相较 VerbalTS，单轨迹推理在六个基准上均降低 FID 和 JFTSD，在其中五个上提高 CTTP。

**[Reconstruction-Based Sobolev Supervision for Time Series Forecasting](reconstruction-based_sobolev_supervision_for_time_series_forecasting.md)**

:   Sobolev Loss 把多步预测和真值分别重建成可微曲线，在原采样位置同时对齐重建值、解析导数和重建残差；论文在多个预测骨干上报告了误差下降，但收益随模型和指标变化。

**[The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization](the_price_of_a_vocabulary_finite-sample_laws_for_time-series_tokenization.md)**

:   论文把时序概率预测的输入、输出词表分开定价：输入分辨率受训练样本在各个上下文中的分布约束，输出分辨率的估计代价取决于平滑先验，而从零训练的模型只为这些规律提供了有条件的方向性证据。

**[TRACE: Continual Learning for Pretrained ECG Foundation Models](trace_continual_learning_for_pretrained_ecg_foundation_models.md)**

:   TRACE 用冻结的多视图心电表征、按标签累积的解析读出和决策阈值修正处理无回放的多标签持续学习，在两种骨干与三个数据集的全部六种组合中取得最高的最终 Macro-AUC。

**[TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series](trace_training-free_visual_anomaly_detection_and_root-cause_explanation_for_mult.md)**

:   TRACE 把多变量时序窗口画成联合状态的折线束，用冻结视觉编码器与正常参考比对来检测异常，再用冻结视觉语言模型给告警窗口中的变量排序，在 TSB-AD-M 上取得 0.436 VUS-PR。
