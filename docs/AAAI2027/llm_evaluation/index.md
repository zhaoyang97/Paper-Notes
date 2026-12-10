---
title: >-
  AAAI2027 LLM评测论文汇总 · 4篇论文解读
description: >-
  4篇AAAI2027的 LLM 评测方向论文解读，涵盖 LLM、Agent、少样本学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "LLM 评测"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "Agent"
  - "少样本学习"
item_list:
  - u: "crossirt_from_fragmented_agent_leaderboards_to_transferable_process_signals/"
    t: "CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals"
  - u: "how_much_usable_scientific_knowledge_do_zero-shot_llms_bring_a_controlled_evalua/"
    t: "How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones"
  - u: "on_evaluating_and_improving_llm-generated_scientific_concept_explanations/"
    t: "On Evaluating and Improving LLM-generated Scientific Concept Explanations"
  - u: "when_majority_vote_hurts_llm-judge_panels_can_trail_a_single_judge_under_frozen_/"
    t: "When Majority Vote Hurts: LLM-Judge Panels Can Trail a Single Judge under Frozen Evaluation Protocols"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📊 LLM 评测

**🤖 AAAI2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2026 (131)](../../ICLR2026/llm_evaluation/index.md) · [💬 ACL2026 (96)](../../ACL2026/llm_evaluation/index.md) · [🧪 ICML2026 (40)](../../ICML2026/llm_evaluation/index.md) · [🤖 AAAI2026 (16)](../../AAAI2026/llm_evaluation/index.md) · [🧠 NeurIPS2025 (38)](../../NeurIPS2025/llm_evaluation/index.md) · [📹 ICCV2025 (27)](../../ICCV2025/llm_evaluation/index.md)

🔥 **高频主题：** LLM ×2

**[CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals](crossirt_from_fragmented_agent_leaderboards_to_transferable_process_signals.md)**

:   CrossIRT 把同一批模型当作连接不同智能体基准的共同受测者；仅重组已有轨迹，就将固定重构过程目标上的跨基准 Spearman 相关从 0.173 提到 0.344，但没有超过官方终局分数预测终局分数的基线。

**[How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones](how_much_usable_scientific_knowledge_do_zero-shot_llms_bring_a_controlled_evalua.md)**

:   本文把大语言模型（LLM）和统计策略放在同一套热带气旋预报证据与行动约束下比较：零样本办公室未能超越静态路径先验的实用等效范围，而同一模型经监督微调后达到有界门控的路径表现。

**[On Evaluating and Improving LLM-generated Scientific Concept Explanations](on_evaluating_and_improving_llm-generated_scientific_concept_explanations.md)**

:   本文用五项原则评测十个大语言模型给非专业读者写的科学概念解释，发现实用性是共同短板，并用分差加权的偏好优化把 Qwen3-4B 的域内留出裁判评分从 2.68 提高到 3.38。

**[When Majority Vote Hurts: LLM-Judge Panels Can Trail a Single Judge under Frozen Evaluation Protocols](when_majority_vote_hurts_llm-judge_panels_can_trail_a_single_judge_under_frozen_.md)**

:   论文用冻结协议、按任务分组的交叉拟合和不可辨识性证明，说明多数投票并不保证代理轨迹评审更准：在分析计划先于评审投票提交的任务不重叠基准上，冻结单评审领先多数票 0.099 平衡准确率。
