---
title: >-
  AAAI2027 LLMAgent论文汇总 · 13篇论文解读
description: >-
  13篇AAAI2027的 LLM Agent 方向论文解读，涵盖 Agent、LLM、对齐/RLHF、时序预测、图像编辑、多模态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "AAAI2027"
  - "LLM Agent"
  - "论文解读"
  - "论文笔记"
  - "Agent"
  - "LLM"
  - "对齐/RLHF"
  - "时序预测"
  - "图像编辑"
  - "多模态"
item_list:
  - u: "alphacrafter_harnessing_multi-agent_workflows_for_cross-sectional_quantitative_t/"
    t: "AlphaCrafter: Harnessing Multi-Agent Workflows for Cross-Sectional Quantitative Trading"
  - u: "b-skill_training_an_llm_to_generate_agent_skills_through_bayesian_updating/"
    t: "B-Skill: Training an LLM to Generate Agent Skills Through Bayesian Updating"
  - u: "benchmarking_living-screen-native_gui_agents_on_short-video_platforms/"
    t: "Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms"
  - u: "beyond_binary_reframing_gui_critique_as_continuous_semantic_alignment/"
    t: "Beyond Binary: Reframing GUI Critique as Continuous Semantic Alignment"
  - u: "beyond_error_detection_uncertainty_reveals_repairability_at_tool-selection_bound/"
    t: "Beyond Error Detection: Uncertainty Reveals Repairability at Tool-Selection Boundaries"
  - u: "controlled_memory_interference_in_continual_llm_agents/"
    t: "Controlled Memory Interference in Continual LLM Agents"
  - u: "diverse_evidence_better_forecasts_multi-agent_deliberation_under_information_asy/"
    t: "Diverse Evidence, Better Forecasts: Multi-Agent Deliberation Under Information Asymmetry"
  - u: "freeze_the_claim_adapt_the_evidence_workflow_fine-grained_fact_verification_with/"
    t: "Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems"
  - u: "improve_multi-instruction_image_editing_with_multimodal_structured_reasoning_run/"
    t: "Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control"
  - u: "morphflow_dynamic_test-time_topology_optimization_for_agentic_workflow_orchestra/"
    t: "MorphFlow: Dynamic Test-Time Topology Optimization for Agentic Workflow Orchestration"
  - u: "rail_rational-_and_human-anchored_inspection_of_cognitive_bias_in_llm_multi-agen/"
    t: "RAIL: Rational- and Human-Anchored Inspection of Cognitive Bias in LLM Multi-Agent Systems"
  - u: "remas_cross-scenario_reusable_workflow_design_for_multi-agent_systems/"
    t: "ReMAS: Cross-Scenario Reusable Workflow Design for Multi-Agent Systems"
  - u: "shark_a_sequential_head_for_agentic_roadmaps_over_evolving_toolkits/"
    t: "SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits"
item_total: 13
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🦾 LLM Agent

**🤖 AAAI2027** · **13** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (4)](../../ECCV2026/llm_agent/index.md) · [📷 CVPR2026 (42)](../../CVPR2026/llm_agent/index.md) · [🔬 ICLR2026 (162)](../../ICLR2026/llm_agent/index.md) · [💬 ACL2026 (82)](../../ACL2026/llm_agent/index.md) · [🧪 ICML2026 (59)](../../ICML2026/llm_agent/index.md) · [🤖 AAAI2026 (33)](../../AAAI2026/llm_agent/index.md)

🔥 **高频主题：** Agent ×6 · LLM ×3

**[AlphaCrafter: Harnessing Multi-Agent Workflows for Cross-Sectional Quantitative Trading](alphacrafter_harnessing_multi-agent_workflows_for_cross-sectional_quantitative_t.md)**

:   AlphaCrafter 通过三个带可编程验证规则的智能体阶段依次维护因子库、选择因子并构造组合；在作者的经纪商模拟交易中，Gemini 3.1 Pro 版在沪深 300、Claude Opus 4.6 版在标普 500 分别取得表 2 最高夏普比率，但两者均未取得各自市场的最高年化收益。

**[B-Skill: Training an LLM to Generate Agent Skills Through Bayesian Updating](b-skill_training_an_llm_to_generate_agent_skills_through_bayesian_updating.md)**

:   B-Skill 训练一个独立的技能生成器，把监督微调得到的技能先验和固定执行器的成对行为证据组合成强化学习奖励，在多个良性任务基准上提高未参与反馈训练的执行器的总体表现。

**[Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms](benchmarking_living-screen-native_gui_agents_on_short-video_platforms.md)**

:   LivingScreen 在会持续播放的短视频仿真界面中评估智能体如何分配观察并完成任务：最高模型平均成功率为 69.3%，低于单名人类参与者的 94.0%，且前者的录制时长比例更高。

**[Beyond Binary: Reframing GUI Critique as Continuous Semantic Alignment](beyond_binary_reframing_gui_critique_as_continuous_semantic_alignment.md)**

:   BBCritic 用共享视觉语言编码器和两阶段对比训练衡量 GUI 候选动作与用户意图的功能对齐程度，在密集候选排序上超过二分类专用基线，并提高 AndroidWorld 在线任务成功率。

**[Beyond Error Detection: Uncertainty Reveals Repairability at Tool-Selection Boundaries](beyond_error_detection_uncertainty_reveals_repairability_at_tool-selection_bound.md)**

:   LoTIS 用基础模型在工具选择时的四种不确定性信号区分「容易出错」和「出错后更容易被强模型纠正」，据此构造的固定路由在留出测试中以 30.81% 的强模型词元用量保留了全量升级准确率收益的 73.00%。

**[Controlled Memory Interference in Continual LLM Agents](controlled_memory_interference_in_continual_llm_agents.md)**

:   CMI 用配对的长期记忆轨迹分开考察记忆数量与记录间关系，发现干扰能压低持续智能体对有效更新的采用率，而将诊断样本加入域内选择器训练后，五个来源的含干扰更新题答案成功率点估计均提高。

**[Diverse Evidence, Better Forecasts: Multi-Agent Deliberation Under Information Asymmetry](diverse_evidence_better_forecasts_multi-agent_deliberation_under_information_asy.md)**

:   InfoDelphi 让预测智能体分别阅读一部分独有证据、交换带引文的理由，再对集体概率做非对称校准；在 PolyGym-250 与 FutureX-231 上，完整方法的 Brier 分数比最强未校准基线分别低 13.2% 和 17.6%。

**[Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems](freeze_the_claim_adapt_the_evidence_workflow_fine-grained_fact_verification_with.md)**

:   DyVerif 先用多智能体共识构造并冻结核查目标，再按证据缺口动态安排搜索与复核；在三个数据集的配对比较中，单独切换为冻结策略使准确率提高 1.6–3.2 个百分点。

**[Improve Multi-Instruction Image Editing with Multimodal Structured Reasoning Runtime Control](improve_multi-instruction_image_editing_with_multimodal_structured_reasoning_run.md)**

:   MSRAMIE 用一个免训练的智能体运行时，为冻结的图像编辑器拆解指令、检索历史、评估候选并回溯，在 Complex-Edit-Real 上让五种编辑器的完整指令遵循率相对提高 25.29%–134.97%，同时小幅提高汇总 CLIP-I。

**[MorphFlow: Dynamic Test-Time Topology Optimization for Agentic Workflow Orchestration](morphflow_dynamic_test-time_topology_optimization_for_agentic_workflow_orchestra.md)**

:   MorphFlow 从离线学到的工作流先验出发，在测试时按题目编辑可执行图并用运行反馈选择输出，在五项基准上取得 80.64% 的平均成绩。

**[RAIL: Rational- and Human-Anchored Inspection of Cognitive Bias in LLM Multi-Agent Systems](rail_rational-_and_human-anchored_inspection_of_cognitive_bias_in_llm_multi-agen.md)**

:   RAIL 用理性锚点和人类参照诊断组装后的多智能体系统，发现记忆与通信可共同改变偏差，而由诊断导出的指导只在部分应用与底座组合中有可辨识收益。

**[ReMAS: Cross-Scenario Reusable Workflow Design for Multi-Agent Systems](remas_cross-scenario_reusable_workflow_design_for_multi-agent_systems.md)**

:   ReMAS 为相关问答场景搜索一张共享的小型工作流图，再按场景改写节点配置，在 MMLU-Pro 和 MATH Level-5 上分别得到 85.8% 和 92.2% 的平均准确率，但在 MMLU-Pro 上的搜索词元总量略高于 AFlow。

**[SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits](shark_a_sequential_head_for_agentic_roadmaps_over_evolving_toolkits.md)**

:   SHARK 在冻结执行器上加一个顺序规划头，用该执行器实际跑通的候选路线训练，再把预测路线作为可改写的提示；它在两个静态基准的六项设置中领先五项，在 BFCL 持续工具发布实验中的 AULC 比最强基线高 7.74 个百分点。
