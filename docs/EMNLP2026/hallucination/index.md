---
title: >-
  EMNLP2026 幻觉检测论文汇总 · 4篇论文解读
description: >-
  4篇EMNLP2026的幻觉检测方向论文解读，涵盖 LLM等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "幻觉检测"
  - "论文解读"
  - "论文笔记"
  - "LLM"
item_list:
  - u: "agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/"
    t: "AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents"
  - u: "halumem_evaluating_hallucinations_in_memory_systems_of_agents/"
    t: "HaluMem: Evaluating Hallucinations in Memory Systems of Agents"
  - u: "library_hallucinations_in_llm_generated_code_a_risk_analysis_grounded_in_develop/"
    t: "Library Hallucinations in LLM-Generated Code: A Risk Analysis Grounded in Developer Queries"
  - u: "teaching_llms_to_abstain_via_fine_grained_semantic_confidence_reward/"
    t: "Teaching LLMs to Abstain via Fine-Grained Semantic Confidence Reward"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 👻 幻觉检测

**💬 EMNLP2026** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🧠 NeurIPS2026 (3)](../../NeurIPS2026/hallucination/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/hallucination/index.md) · [📷 CVPR2026 (33)](../../CVPR2026/hallucination/index.md) · [🔬 ICLR2026 (40)](../../ICLR2026/hallucination/index.md) · [💬 ACL2026 (28)](../../ACL2026/hallucination/index.md) · [🧪 ICML2026 (21)](../../ICML2026/hallucination/index.md)

🔥 **高频主题：** LLM ×2

**[AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents](agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents.md)**

:   针对大模型多步智能体因中间推理幻觉顺着执行轨迹传播而导致最终失败的问题，本文提出了自动幻觉溯源任务并构建了首个基准 AgentHallu（涵盖 7 种框架、5 大领域、693 条标准化交互轨迹与 5 大类层级分类体系），评测表明顶级模型在责任步定位上的最高准确率仅为 41.1%，揭示了多步智能体幻觉诊断的巨大挑战。

**[HaluMem: Evaluating Hallucinations in Memory Systems of Agents](halumem_evaluating_hallucinations_in_memory_systems_of_agents.md)**

:   HaluMem 提出了首个针对大模型智能体记忆系统的操作级幻觉评测基准，将传统黑盒问答解耦为记忆抽取、记忆更新与记忆问答三大独立阶段，通过六阶段构建长达百万 token 的多轮动态交互轨迹，揭示了上游记忆抽取遗漏向上向下游级联放大的核心规律。

**[Library Hallucinations in LLM-Generated Code: A Risk Analysis Grounded in Developer Queries](library_hallucinations_in_llm_generated_code_a_risk_analysis_grounded_in_develop.md)**

:   本文首次系统研究了真实开发者提示词变体（用户自然语言描述与控制拼写/虚构错误）对大模型代码生成中第三方库及成员幻觉的影响，揭示了模型对时间约束和用户拼写错误的极度脆弱性，并构建了首个代码库幻觉基准 LIBHALLUBENCH。

**[Teaching LLMs to Abstain via Fine-Grained Semantic Confidence Reward](teaching_llms_to_abstain_via_fine_grained_semantic_confidence_reward.md)**

:   针对现有大模型拒答对齐依赖粗粒度全局信号导致知识边界模糊的问题，本文提出基于细粒度语义置信度奖励的强化学习框架 FISCORE，利用语义聚类簇大小刻画样本级置信度并通过 GRPO 对齐，同时提出单调敏感的可靠性度量指标 F1rel。
