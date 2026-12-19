---
title: >-
  NeurIPS2026 幻觉检测论文汇总 · 3篇论文解读
description: >-
  3篇NeurIPS2026的幻觉检测方向论文解读，涵盖多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "幻觉检测"
  - "论文解读"
  - "论文笔记"
  - "多模态"
item_list:
  - u: "dual-pathway_circuits_of_object_hallucination_in_vision-language_models/"
    t: "Dual-Pathway Circuits of Object Hallucination in Vision-Language Models"
  - u: "hallucination_in_world_models_is_predictable_and_preventable/"
    t: "Hallucination in World Models is Predictable and Preventable"
  - u: "a_theory_of_time-sensitive_language_generation_sparse_hallucination_beats_mode_c/"
    t: "A Theory of Time-Sensitive Language Generation: Sparse Hallucination Beats Mode Collapse"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 👻 幻觉检测

**🧠 NeurIPS2026** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [💬 EMNLP2026 (4)](../../EMNLP2026/hallucination/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/hallucination/index.md) · [📷 CVPR2026 (33)](../../CVPR2026/hallucination/index.md) · [🔬 ICLR2026 (40)](../../ICLR2026/hallucination/index.md) · [💬 ACL2026 (28)](../../ACL2026/hallucination/index.md) · [🧪 ICML2026 (21)](../../ICML2026/hallucination/index.md)

**[Dual-Pathway Circuits of Object Hallucination in Vision-Language Models](dual-pathway_circuits_of_object_hallucination_in_vision-language_models.md)**

:   通过跨5种主流VLM架构的激活修补与条件通路分析，揭示了物体幻觉背后的视觉扎根与幻觉双通路环路机制，证实扎根通路在错误样本上发生极性反转，并通过微调抑制幻觉通路实现高达76%的幻觉率相对降幅。

**[Hallucination in World Models is Predictable and Preventable](hallucination_in_world_models_is_predictable_and_preventable.md)**

:   论文揭示了生成式世界模型中的幻觉本质上是数据覆盖度缺失问题，系统剖析了感知、动作边缘化和场景发散三种幻觉模式，并提出基于内部表征的无监督预测指标与覆盖感知重采样及好奇心驱动的主动数据采集防御策略。

**[A Theory of Time-Sensitive Language Generation: Sparse Hallucination Beats Mode Collapse](a_theory_of_time-sensitive_language_generation_sparse_hallucination_beats_mode_c.md)**

:   本文在极限语言生成（Language Generation in the Limit）博弈框架中首次引入“时效性（Timeliness）”截止期限约束，从理论上证明了任何最终一致（无幻觉）的生成器在任意截止期限下都必然发生模式坍塌（密度下界为 0），并提出了一种带稀疏投机探索的黑盒归约算法（SBG），通过允许渐近趋零的稀疏幻觉，在任意超线性截止期限下恢复了 $1/2$ 的最优时效生成密度下界。
