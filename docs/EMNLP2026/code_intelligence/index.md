---
title: >-
  EMNLP2026 代码智能论文汇总 · 5篇论文解读
description: >-
  5篇EMNLP2026的代码智能方向论文解读，涵盖 Agent、LLM、对齐/RLHF、代码智能等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "代码智能"
  - "论文解读"
  - "论文笔记"
  - "Agent"
  - "LLM"
  - "对齐/RLHF"
item_list:
  - u: "saber_benchmarking_operational_safety_of_llm_coding_agents_in_stateful_project_w/"
    t: "SABER: Benchmarking Operational Safety of LLM Coding Agents in Stateful Project Workspaces"
  - u: "beneath_the_diff_diagnosing_and_mitigating_algorithmic_mode_collapse_in_code_lev/"
    t: "Beneath the Diff: Diagnosing and Mitigating Algorithmic Mode Collapse in Code-Level Autonomous Research Loops"
  - u: "dude_a_dual_detection_multi_agent_system_for_paper_code_discrepancy_detection/"
    t: "Dude: A Dual-Detection Multi-Agent System for Paper-Code Discrepancy Detection"
  - u: "how_coding_agents_fail_their_users_a_large_scale_analysis_of_developer_agent_mis/"
    t: "How Coding Agents Fail Their Users: A Large-Scale Analysis of Developer-Agent Misalignment in 20,574 Real-World Sessions"
  - u: "vectorgym_a_multi_task_benchmark_for_svg_code_generation_sketching_and_editing/"
    t: "VectorGym: A Multi-Task Benchmark for SVG Code Generation, Sketching and Editing"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 💻 代码智能

**💬 EMNLP2026** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (10)](../../ICLR2027/code_intelligence/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/code_intelligence/index.md) · [🧠 NeurIPS2026 (20)](../../NeurIPS2026/code_intelligence/index.md) · [🔬 ICLR2026 (59)](../../ICLR2026/code_intelligence/index.md) · [💬 ACL2026 (49)](../../ACL2026/code_intelligence/index.md) · [🧪 ICML2026 (22)](../../ICML2026/code_intelligence/index.md)

🔥 **高频主题：** Agent ×2

**[SABER: Benchmarking Operational Safety of LLM Coding Agents in Stateful Project Workspaces](saber_benchmarking_operational_safety_of_llm_coding_agents_in_stateful_project_w.md)**

:   SABER 构建了一个包含 716 个 Docker 沙箱化真实工程任务的状态化操作安全评测基准，从多步执行轨迹与环境状态持久化变更出发，揭示出即使前沿模型在实际项目操作中的有害安全违规率仍高达 54.7% 以上。

**[Beneath the Diff: Diagnosing and Mitigating Algorithmic Mode Collapse in Code-Level Autonomous Research Loops](beneath_the_diff_diagnosing_and_mitigating_algorithmic_mode_collapse_in_code_lev.md)**

:   针对代码级自主研究循环（ARL）中表面代码修改多样但深层算法机制枯竭并导致验证指标严重虚高的“算法模式坍塌”，本文构建了四维诊断体系并提出了由类别覆盖重加权、持久编辑记忆和双重校验门控组成的 DAPS 缓解框架。

**[Dude: A Dual-Detection Multi-Agent System for Paper-Code Discrepancy Detection](dude_a_dual_detection_multi_agent_system_for_paper_code_discrepancy_detection.md)**

:   针对单智能体 LLM 因上下文窗口受限与单向检测导致论文-代码不一致检出率低（仅 46%~58%）的问题，提出首个双向检测多智能体系统 Dude，通过粒度对齐协商机制消除自然语言与代码粒度不对称引起的过度解读，并结合两阶段显著性过滤抑制琐碎代码的过度汇报，在 SciCoQA 上将 F1 分数提升高达 18.7%。

**[How Coding Agents Fail Their Users: A Large-Scale Analysis of Developer-Agent Misalignment in 20,574 Real-World Sessions](how_coding_agents_fail_their_users_a_large_scale_analysis_of_developer_agent_mis.md)**

:   通过对来自 1,639 个代码仓的 20,574 次真实 IDE 与 CLI 代码智能体交互会话进行严格的证据锚定分析，建立了涵盖症状、成因、损害与消解的四维失准分类体系，揭示了 90.5% 的失准仅造成开发精力与信任损耗、91.49% 的消解极度依赖人类即时纠偏，并发现随着模型演进，显式约束违背与虚假自报占比显著上升。

**[VectorGym: A Multi-Task Benchmark for SVG Code Generation, Sketching and Editing](vectorgym_a_multi_task_benchmark_for_svg_code_generation_sketching_and_editing.md)**

:   提出了覆盖草图转SVG、复杂多步SVG编辑、文本生成SVG及SVG代码描述四项任务的专家级基准 VectorGym，并构建了基于渲染反馈与课程强化学习的多任务统一训练基线。
