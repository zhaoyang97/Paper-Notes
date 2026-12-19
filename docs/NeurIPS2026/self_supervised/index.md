---
title: >-
  NeurIPS2026 自监督/表示学习论文汇总 · 9篇论文解读
description: >-
  9篇NeurIPS2026的自监督/表示学习方向论文解读，收录 FMMI、Beyond IID、OdysSim等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "自监督/表示学习"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "fmmi_flow_matching_mutual_information_estimation/"
    t: "FMMI: Flow Matching Mutual Information Estimation"
  - u: "beyond_iid_how_general_are_tabular_foundation_models_really/"
    t: "Beyond IID: How General Are Tabular Foundation Models, Really?"
  - u: "odyssim_building_foundation_models_for_human_behavior_simulation/"
    t: "OdysSim: Building Foundation Models for Human Behavior Simulation"
  - u: "one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/"
    t: "One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models"
  - u: "sphere-jepa_spherical_prediction_with_homogeneous_embeddings/"
    t: "SPHERE-JEPA: Spherical Prediction with Homogeneous Embeddings"
  - u: "spatialbench_is_your_spatial_foundation_model_an_all-round_player/"
    t: "SpatialBench: Is Your Spatial Foundation Model an All-Round Player"
  - u: "ambientfm_a_foundation_model_for_ambient_sensing/"
    t: "AmbientFM: A Foundation Model for Ambient Sensing"
  - u: "tadpole_autoencoders_as_foundation_models_for_3d_pdes_with_online_learning/"
    t: "Tadpole: Autoencoders as Foundation Models for 3D PDEs with Online Learning"
  - u: "understanding_the_surprising_generalization_properties/"
    t: "Understanding the Surprising Generalization Properties of Tabular Foundation Models"
item_total: 9
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔄 自监督/表示学习

**🧠 NeurIPS2026** · **9** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (7)](../../ICLR2027/self_supervised/index.md) · [🎞️ ECCV2026 (3)](../../ECCV2026/self_supervised/index.md) · [📷 CVPR2026 (97)](../../CVPR2026/self_supervised/index.md) · [🔬 ICLR2026 (82)](../../ICLR2026/self_supervised/index.md) · [💬 ACL2026 (1)](../../ACL2026/self_supervised/index.md) · [🧪 ICML2026 (28)](../../ICML2026/self_supervised/index.md)

**[FMMI: Flow Matching Mutual Information Estimation](fmmi_flow_matching_mutual_information_estimation.md)**

:   FMMI 用流匹配学习联合分布与边缘分布乘积之间的速度场，再通过散度的期望估计互信息，无需逐条积分 ODE。论文另将同一思路用于多变量 O-信息估计。

**[Beyond IID: How General Are Tabular Foundation Models, Really?](beyond_iid_how_general_are_tabular_foundation_models_really.md)**

:   本文提出了覆盖 142 个真实数据集的统一表格基准 BeyondArena 及标准化数据治理框架 DataFoundry，系统评估了 3 款主流表格基础模型在独立同分布与非独立同分布任务下的泛化能力，揭示了其在复杂场景下仍被调优传统模型超越的局限。

**[OdysSim: Building Foundation Models for Human Behavior Simulation](odyssim_building_foundation_models_for_human_behavior_simulation.md)**

:   论文提出了迄今最大规模的开源行为基座模型研究 OdysSim，基于五大行为能力轴的 Soul 框架构建了含 21.4M 交互与逆向生成社交接地的语料库和 23 项基准的 Soul-Index，并通过“中期训练 + 任务专属强化学习 + 专家蒸馏”端到端配方训练出 8B 参数的 Osim 模型，在 8 项任务上达到或并列第一且在真实人类用户模拟中展现出卓越的反应对齐度。

**[One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models](one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod.md)**

:   针对结构化电子健康档案中事件不规则采样与连续生理数值紧密耦合的特性，本文提出一种标记时间事件预训练目标 ORA，通过离散化复合代码特定似然联合建模未来事件发生时间与关联数值，显著提升分类、生存预测与回归任务的泛化能力。

**[SPHERE-JEPA: Spherical Prediction with Homogeneous Embeddings](sphere-jepa_spherical_prediction_with_homogeneous_embeddings.md)**

:   针对自监督学习中欧氏各向同性高斯先验因局部密度倾斜破坏近邻估计的缺陷，本文从极小化极大预测风险出发，证明了超球面均匀分布是线性回归、k 近邻与指数核岭回归的唯一样本最优几何分布，并据此提出利用 Cramér–Wold 随机切片投影与 Epps–Pulley 检验约束特征超球面均匀性的 SPHERE-JEPA 框架，在 ImageNet-1K 线性探测与非参数化纹理检索上均取得显著性能增益。

**[SpatialBench: Is Your Spatial Foundation Model an All-Round Player](spatialbench_is_your_spatial_foundation_model_an_all-round_player.md)**

:   针对空间基础模型评测协议碎片化与具身泛化盲区，本文提出首个覆盖 6 大范式 41 个模型变体、聚合 19 个数据集与 546 个场景并支持确定性多密度采样的评测基准 SpatialBench，揭示全上下文与有限内存模型的互补边界，并发布 5.5M 帧具身数据集 DA-Next-5M 与基线模型 DA-Next。

**[AmbientFM: A Foundation Model for Ambient Sensing](ambientfm_a_foundation_model_for_ambient_sensing.md)**

:   AmbientFM 在 439 天涵盖 20 类商用 IoT 设备采集的 920 万条未标注真实 WiFi CSI 信号上预训练统一骨干，融合自适应频率聚合、无线定制对比学习、掩码重构及自相关函数预测目标，仅凭轻量级微调即可跨 9 项下游感知任务取得 0.90 以上的 AUROC。

**[Tadpole: Autoencoders as Foundation Models for 3D PDEs with Online Learning](tadpole_autoencoders_as_foundation_models_for_3d_pdes_with_online_learning.md)**

:   针对三维偏微分方程基础模型在数据存储、跨物理系统迁移和多任务拓展上的瓶颈，Tadpole 提出基于轻量 GPU 伪谱求解器的在线流式自编码预训练框架，结合重引入跳跃连接与 LoRA 的 Tadpole-DFT 微调策略，仅用极少可训参数即可在 3D 动力学预测、高保真重构与流匹配生成等任务上显著超越传统动力学预训练基础模型。

**[Understanding the Surprising Generalization Properties of Tabular Foundation Models](understanding_the_surprising_generalization_properties.md)**

:   论文揭示了表格基础模型（TFM）仅凭单个真实数据表进行自监督预训练即可获得强劲的跨域上下文泛化能力，证明决定泛化的是特征数量所衍生的任务多样性而非样本规模，并据此构建了列级数据清洗范式与基于检索-聚合的泛化机制解释。
