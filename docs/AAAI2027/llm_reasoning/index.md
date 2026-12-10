---
title: >-
  AAAI2027 LLMReasoning论文汇总 · 4篇论文解读
description: >-
  4篇AAAI2027的 LLM Reasoning 方向论文解读，涵盖推理、LLM等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "LLM Reasoning"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "LLM"
item_list:
  - u: "learning_structurally_terminating_indexical_policies_with_llms/"
    t: "Learning Structurally Terminating Indexical Policies with LLMs"
  - u: "post-answer_rumination_not_long_reasoning_same-trace_steering_for_large_reasonin/"
    t: "Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models"
  - u: "test-time_calibration_for_parallel_sampling_in_llm_reasoning/"
    t: "Test-Time Calibration for Parallel Sampling in LLM Reasoning"
  - u: "transition-regularized_unit_attention_goal-conditioned_selection_for_multi-step_/"
    t: "Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 💡 LLM Reasoning

**🤖 AAAI2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [📷 CVPR2026 (16)](../../CVPR2026/llm_reasoning/index.md) · [🔬 ICLR2026 (241)](../../ICLR2026/llm_reasoning/index.md) · [💬 ACL2026 (82)](../../ACL2026/llm_reasoning/index.md) · [🧪 ICML2026 (78)](../../ICML2026/llm_reasoning/index.md) · [🤖 AAAI2026 (37)](../../AAAI2026/llm_reasoning/index.md) · [🧠 NeurIPS2025 (82)](../../NeurIPS2025/llm_reasoning/index.md)

🔥 **高频主题：** 推理 ×3

**[Learning Structurally Terminating Indexical Policies with LLMs](learning_structurally_terminating_indexical_policies_with_llms.md)**

:   本文让大语言模型（LLM）用反例迭代编写可复用的指称式规划策略，以混合验证器排除无限执行；15 个领域的最终策略均通过结构终止验证，合计解出全部 1,500 个留出任务。

**[Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models](post-answer_rumination_not_long_reasoning_same-trace_steering_for_large_reasonin.md)**

:   RIFT 从同一条正确轨迹的答案后反刍窗口和自然退出窗口提取激活引导方向，使四个模型在四项基准上的生成长度中位数全部下降，且 16 组中有 13 组准确率上升。

**[Test-Time Calibration for Parallel Sampling in LLM Reasoning](test-time_calibration_for_parallel_sampling_in_llm_reasoning.md)**

:   CarBoN 用验证器筛出的探索轨迹为每道题拟合词元偏移和温度，不改动大语言模型（LLM）权重；在 MATH-500 上，64 条轨迹就能超过四个模型中三个使用 256 条轨迹的加权 Best-of-N 基线。

**[Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text](transition-regularized_unit_attention_goal-conditioned_selection_for_multi-step_.md)**

:   TRUA 将多步文本推理的中间选择建模为目标条件化的单元分布，用有序路径或无序证据监督这一分布，在 CLUTRR 上改善长度外推，并在 ProofWriter 上比匹配的内容注意力更常找齐一份证明所需的前提。
