---
title: >-
  ICLR2027 自监督/表示学习论文汇总 · 7篇论文解读
description: >-
  7篇ICLR2027的自监督/表示学习方向论文解读，涵盖自监督学习、对齐/RLHF等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "自监督/表示学习"
  - "论文解读"
  - "论文笔记"
  - "自监督学习"
  - "对齐/RLHF"
item_list:
  - u: "from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/"
    t: "From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows"
  - u: "global_average_precision_for_representation_learning/"
    t: "Global Average Precision for Representation Learning"
  - u: "predictive_closure_a_set-level_characterization_of_jepas_feature_selection/"
    t: "Predictive Closure: A Set-Level Characterization of JEPA’s Feature Selection"
  - u: "rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/"
    t: "Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data"
  - u: "sage_salient_factor_discovery_and_generation_with_visual_foundation_representati/"
    t: "SAGE: Salient Factor Discovery and Generation with Visual Foundation Representations"
  - u: "scalable_patch-level_self-supervised_learning/"
    t: "Scalable Patch-Level Self-Supervised Learning"
  - u: "world_modeling_through_spectral_alignment/"
    t: "World Modeling Through Spectral Alignment"
item_total: 7
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔄 自监督/表示学习

**🔬 ICLR2027** · **7** 篇论文解读

📌 **同领域跨会议浏览：** [🧠 NeurIPS2026 (65)](../../NeurIPS2026/self_supervised/index.md) · [💬 EMNLP2026 (3)](../../EMNLP2026/self_supervised/index.md) · [🎞️ ECCV2026 (26)](../../ECCV2026/self_supervised/index.md) · [📷 CVPR2026 (97)](../../CVPR2026/self_supervised/index.md) · [🔬 ICLR2026 (82)](../../ICLR2026/self_supervised/index.md) · [💬 ACL2026 (1)](../../ACL2026/self_supervised/index.md)

🔥 **高频主题：** 自监督学习 ×2

**[From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows](from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows.md)**

:   本文提出熵排序流（EOFlows），通过将随机 Hadamard 正交正则与噪声膨胀引入标准化流，在像素级图像尺度下实现无需预设瓶颈维度的无监督几何解耦与流形熵排序，在 CelebA 上跨随机种子稳定复现高达 154 个稀疏且可解释的特征（比调优后的 $\beta$-VAE 变体多一个数量级）。

**[Global Average Precision for Representation Learning](global_average_precision_for_representation_learning.md)**

:   本文提出全局平均精度（gAP）的可微代理损失 gSAP，通过将整个批次的相似度矩阵展平做统一排序并结合负样本丢弃策略，在不改动编码器与训练配方的前提下直接替代 InfoNCE 与各类按查询排序损失，全面提升了跨模态对齐、自监督预训练、度量学习及含干扰查询检索中的跨查询相似度一致性与表征质量。

**[Predictive Closure: A Set-Level Characterization of JEPA’s Feature Selection](predictive_closure_a_set-level_characterization_of_jepas_feature_selection.md)**

:   本文将 JEPA 的训练目标重新刻画为在隐空间容量约束下选择「预测闭包」——即当前与下一时刻联合互信息最大的特征集合，揭示了不可预测特征可通过帮助预测同伴特征而被保留，并证明借助辅助重构目标或预测器侧信息可实现对目标特征的间接引导。

**[Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data](rethinking_representation_geometry_in_supervised_contrastive_learning_under_long.md)**

:   本文建立了长尾分布下监督对比学习表征几何的理论分析框架，证明 SCL 和 BCL 在全局最优处均无法形成正单纯形，并提出结构平衡与完全平衡对比学习（FBCL），在理论上保证正单纯形为全局最优解，并在 ImageNet-LT、iNaturalist 及 11 个下游迁移任务上取得一致提升。

**[SAGE: Salient Factor Discovery and Generation with Visual Foundation Representations](sage_salient_factor_discovery_and_generation_with_visual_foundation_representati.md)**

:   SAGE 仅利用背景/目标数据集标签，在冻结的 RAEv2（DINOv3）高维空间潜在空间中将图像表示分解为共享因子与显著因子，在实现高保真重建（Digits-ImageNet 与 FFHQ 上 rFID 均低于 2）和无监督子类型发现（Digits-ImageNet 线性探测 0.950、视网膜 OCT 三类病变探测 0.960）的同时，以参考图像的显著表示条件驱动扩散 Transformer 生成保留子类型且内容多样的新样本。

**[Scalable Patch-Level Self-Supervised Learning](scalable_patch-level_self-supervised_learning.md)**

:   本文从多视角 InfoMax 信息论目标出发，提出纯 Patch 级学生-教师自监督方法 JEM，通过跨视角 KL 对齐与全局、结构两项显式防坍塌正则，首次将纯潜空间 Patch 级 SSL 稳定扩展至 7B 参数规模，在多项分割与稠密预测基准上超越 DINOv2，并在全景分割上以 12 倍更少数据超越 DINOv3。

**[World Modeling Through Spectral Alignment](world_modeling_through_spectral_alignment.md)**

:   本文提出基于谱对齐的 JEPA 世界模型框架 SpecWM，通过目标相似度核显式指定观测嵌入的几何关系，仅凭轨迹内时间顺序构建的自监督时序核即可在 OGBench Cube、OGBench Scene 和 CALVIN 上将 CEM 视觉规划成功率分别较 LeWorldModel 提升至 68%、77% 和 51%（平均提升 21 个百分点）。
