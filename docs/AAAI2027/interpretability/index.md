---
title: >-
  AAAI2027 可解释性论文汇总 · 4篇论文解读
description: >-
  4篇AAAI2027的可解释性方向论文解读，涵盖多模态、语音等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "可解释性"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "语音"
item_list:
  - u: "glimpse_holistic_cross-modal_explainability_for_large_vision-language_models/"
    t: "GLIMPSE: Holistic Cross-Modal Explainability for Large Vision-Language Models"
  - u: "haarsae_a_concept_is_a_neighbourhood_not_an_atom/"
    t: "HaarSAE: A Concept Is a Neighbourhood, Not an Atom"
  - u: "the_corrupted_yardstick_clean_references_can_mislead_head_attribution_under_audi/"
    t: "The Corrupted Yardstick: Clean References Can Mislead Head Attribution under Audio-Pipeline Corruption"
  - u: "the_direction-radius_law/"
    t: "The Direction-Radius Law"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔬 可解释性

**🤖 AAAI2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (2)](../../ECCV2026/interpretability/index.md) · [📷 CVPR2026 (34)](../../CVPR2026/interpretability/index.md) · [🔬 ICLR2026 (195)](../../ICLR2026/interpretability/index.md) · [💬 ACL2026 (63)](../../ACL2026/interpretability/index.md) · [🧪 ICML2026 (91)](../../ICML2026/interpretability/index.md) · [🤖 AAAI2026 (37)](../../AAAI2026/interpretability/index.md)

**[GLIMPSE: Holistic Cross-Modal Explainability for Large Vision-Language Models](glimpse_holistic_cross-modal_explainability_for_large_vision-language_models.md)**

:   GLIMPSE 给已生成的自由回答做白盒归因，用注意力头、解码层与生成词元三级加权，把局部证据汇成整答显著性图，在两套基准的全部 16 个骨干模型与数据集组合上取得最低删除 AUC。

**[HaarSAE: A Concept Is a Neighbourhood, Not an Atom](haarsae_a_concept_is_a_neighbourhood_not_an_atom.md)**

:   HaarSAE 只在训练时用逐步撤掉的 Haar 正则项把共响应原子组织到固定二叉树中，在 ImageNet 的冻结视觉特征上几乎不改变重建误差，并比事后聚类基线得到语义更一致的局部邻域。

**[The Corrupted Yardstick: Clean References Can Mislead Head Attribution under Audio-Pipeline Corruption](the_corrupted_yardstick_clean_references_can_mislead_head_attribution_under_audi.md)**

:   论文用同一种注意力头修复比较两种因果归因信号：真实类别的文本分数在 105 个音频分类条件中平均优于同管线参考相似度，但差距依赖骨干、任务和退化类型。

**[The Direction-Radius Law](the_direction-radius_law.md)**

:   论文在六个仅解码器语言模型上发现：以各层训练集均值为原点，单个学习方向能解释典型边界上 92.7%–99.9% 的留出对数半径方差，而且用预测半径替换真实半径通常只轻微改变下一词元预测。
