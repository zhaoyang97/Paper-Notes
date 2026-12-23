---
title: >-
  [论文解读] COACH: Collaborative Agents for Contextual Highlighting -- A Multi-Agent Framework for Sports Video Analysis
description: >-
  [AAAI 2026][多智能体][多智能体系统] 提出 COACH 框架——一个基于共享骨干模型的可重配置多智能体系统，通过意图驱动的策略编排和结构化 CoT 微调实现角色专业化，在羽毛球视频分析的 QA 和摘要两个任务上显著超越 Gemini 2.5 Pro 等通才模型。 领域现状：体育视频分析需要从微观（击球、回合）到…
tags:
  - "AAAI 2026"
  - "多智能体"
  - "多智能体系统"
  - "视频问答"
  - "视频摘要"
  - "结构化思维链"
  - "角色专业化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_agent/coach_collaborative_agents_for_contextual_highlighting_--_a_multi-agent_framewor/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_agent/coach_collaborative_agents_for_contextual_highlighting_--_a_multi-agent_framewor/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# COACH: Collaborative Agents for Contextual Highlighting -- A Multi-Agent Framework for Sports Video Analysis

**会议**: AAAI 2026  
**arXiv**: [2512.01853](https://arxiv.org/abs/2512.01853)  
**代码**: [项目主页](https://aiden1020.github.io/COACH-project-page/)  
**领域**: LLM Agent  
**关键词**: 多智能体系统、视频问答、视频摘要、结构化思维链、角色专业化  
**网页版**: [https://papernotes.org/AAAI2026/llm_agent/coach_collaborative_agents_for_contextual_highlighting_--_a_multi-agent_framewor/](https://papernotes.org/AAAI2026/llm_agent/coach_collaborative_agents_for_contextual_highlighting_--_a_multi-agent_framewor/)  

## 一句话总结

提出 COACH 框架——一个基于共享骨干模型的可重配置多智能体系统，通过意图驱动的策略编排和结构化 CoT 微调实现角色专业化，在羽毛球视频分析的 QA 和摘要两个任务上显著超越 Gemini 2.5 Pro 等通才模型。

## 研究背景与动机

**领域现状**：体育视频分析需要从微观（击球、回合）到宏观（整场比赛战术）的多层级时间理解。BLIP-2、Video-LLaVA 等视频语言模型在通用视频理解上取得进展，但在长时间、多层级结构内容上表现不佳。

**现有痛点**：端到端单模型方案存在三大问题——(a) 高冗余成本：每个应用需要独立模型和训练流程，组件无法复用；(b) 锁定单一时间尺度：在回合级训练的模型无法迁移到比赛级理解；(c) 推理不透明：决策过程隐藏，难以解释、验证或集成新推理模块。

**核心矛盾**：体育视频分析既需要短时精细推理（单回合 QA），又需要长时全局整合（比赛摘要），但现有模型只能处理其中一个维度。

**本文目标**：构建一个灵活、可扩展、可解释的跨任务体育视频智能分析系统。

**切入角度**：将每个智能体设计为独立"认知工具"，通过迭代调用和灵活组合构建自适应流水线，而非训练单一端到端模型。

**核心idea**：所有智能体共享同一个骨干模型，通过"结构化 CoT 微调"在同一模型权重中诱导出不同的"多人格推理模式"，用指令条件化和角色特定的思维链模板实现行为分离。

## 方法详解

### 整体框架

COACH 采用单一共享骨干（Flan-T5-XL）+ 多策略编排的架构。系统包含三个核心智能体（编排器、定位器、评判器）和三个基础工具（视觉模块、检索工具、媒体合成工具）。根据用户意图选择预定义的协作策略（分析型 QA 或生成型摘要），策略内部的智能体动态操作。

### 关键设计

**模块一：意图驱动的策略编排**

- **功能**：根据用户查询的语义意图，自动选择对应的预定义协作流程
- **核心思路**：编排器的核心能力是"意图→策略映射"（通过监督模仿学习）。"策略"不是动态决策模型，而是预定义的、目标导向的协作计划（类似 SOP）。两种主要策略——(a) **分析型 Rally QA 策略**：编排器调用检索器→评判器验证事实一致性→综合为结论性回答；(b) **生成型视频摘要策略**：编排器规划结构→批量调用定位器→评判器验证→编排器合成叙事脚本→媒体合成工具生成视频
- **设计动机**：相比"在线规划"范式，预定义策略更稳定、可复现，同时策略内的智能体仍可根据上下文动态操作，兼顾了稳定性和适应性

**模块二：结构化 CoT 微调（多角色专业化）**

- **功能**：在单一共享骨干模型中实现功能完全不同的角色行为，避免任务干扰
- **核心思路**：混合多套角色特定的结构化 CoT 指令数据进行微调，诱导"多人格推理模式"。角色切换不靠不同权重，而靠不同的 CoT 结构模板。三种角色的思维链设计截然不同：
    - **编排器**：自由度最高的"策略师"，使用条件路由 CoT——先分析查询意图，文本任务单步推理，视频任务多步视觉推理，摘要任务分解为子查询
    - **定位器**：高精度"执行者"，使用刚性的"观察→报告"CoT——严格解析指令并仅报告事实性时间位置，找不到则报告空集
    - **评判器**：对抗性"事实核查引擎"，使用"分析断言→比较证据→裁决结论"CoT——与编排器的前向推理相反，进行后向验证
- **设计动机**：单骨干多角色的核心挑战是角色冲突。通过结构化 CoT 约束思维模式，可以在同一权重中实现截然不同的行为，同时节省部署成本（只需一个模型）

**模块三：指令条件化（角色切换机制）**

- **功能**：在推理时通过角色特定的指令前缀引导模型进入特定推理子空间
- **核心思路**：每次调用时附加角色说明（如"你是负责时间定位的定位器智能体"），利用指令微调建立的条件化能力触发对应的推理模式
- **设计动机**：这是实现单骨干多角色的轻量级机制，无需额外参数或模型切换开销

### 损失函数 / 训练策略

- 骨干模型：Flan-T5-XL
- 视觉编码器：TC-CLIP-B/16 + Q-Former
- 在 COACH-Data 数据集上全监督训练 2 个 epoch，学习率 2e-5，batch size 16
- 数据集包含 22 场羽毛球比赛约 19,000 条标注击球，基于 ShuttleSet 构建

## 实验关键数据

### 主实验

分析型 Rally QA 任务：

| 模型 | 动作分类 (EM%) | 动作计数 (EM%) | 摘要 (ROUGE-L) | 时间定位 (Hit@1%) | 知识QA (EM%) | 知识QA (F1%) |
|------|-------|-------|-------|--------|------|------|
| Gemini 2.5 Pro | 24.20 | 37.60 | 23.55 | 18.12 | 7.04 | 13.73 |
| **COACH (有评判器)** | **85.60** | **79.20** | **33.56** | **76.66** | **63.97** | **76.21** |

动作分类 +61%、时间定位 +59%、F1 +62%——专家模型相对通才模型的巨大优势。

### 消融实验

| 变体 | 动作分类 | 动作计数 | 时间定位 (Hit@1) |
|------|---------|---------|----------------|
| COACH 无评判器 | 82.20 | 79.60 | 76.94 |
| COACH 有评判器 | 85.60 | 79.20 | 76.66 |

评判器主要提升动作分类精度（+3.4%），对定位任务影响不大。

### 关键发现

- Gemini 2.5 Pro 在精确任务上表现极差（时间定位精确率仅 17.81%），说明通才模型的推理不可靠，可能依赖文本先验而非视觉证据
- 结构化 CoT 微调是关键——它使专业模型在领域任务上获得碾压级优势
- 共享骨干设计使系统只需部署一个模型即可支持多角色，具有显著的部署效率优势
- 生成型摘要任务因 Gemini 无法处理超长视频而无法直接对比，间接证明了 COACH 分治策略的必要性

## 亮点与洞察

- "单骨干多人格"设计理念简洁优雅，通过 CoT 结构差异实现角色分离，避免多模型部署
- 编排器的"意图路由即策略选择"思路比动态规划更稳定可靠，适合生产环境
- 定位器的"找不到则报告空集"设计简单但重要，显著降低幻觉率
- 评判器的"后向推理"与编排器的"前向推理"形成对抗，这种对立设计是提高系统可靠性的好方法

## 局限与展望

- 仅在羽毛球场景验证，迁移到其他运动（如足球、篮球）需要重新构建数据和调整策略
- Flan-T5-XL 作为骨干模型容量有限，面对更复杂的战术分析可能力不从心
- 预定义策略的灵活性有限，遇到全新类型的查询可能无法处理
- 数据构建中使用 GPT 作为 Teacher 模型生成 CoT，可能引入 Teacher 模型的偏见

## 相关工作与启发

- **MetaGPT**（Hong et al.）：角色协调的多智能体系统，使用 SOP 管理协作
- **AgentOrchestra**（Zhang et al.）：层级编排和动态工作流组合
- **HuggingGPT**（Shen et al.）：LLM 作为中央控制器委派任务给专业子模型
- 启发：对于结构化的领域分析任务，预定义策略+角色专业化远胜于依赖通用大模型的逐步规划

## 评分

⭐⭐⭐⭐ (4/5)

框架设计清晰优雅，"共享骨干+结构化 CoT 多角色"是有启发性的技术方案。实验结果有说服力。扣一分因为应用场景较窄（仅羽毛球），且数据集规模有限，泛化能力需要更多验证。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] LLandMark: A Multi-Agent Framework for Landmark-Aware Multimodal Interactive Video Retrieval](llandmark_a_multi-agent_framework_for_landmark-aware_multimodal_interactive_vide.md)
- [\[AAAI 2026\] EcoAgent: An Efficient Device-Cloud Collaborative Multi-Agent Framework for Mobile Automation](ecoagent_an_efficient_device-cloud_collaborative_multi-agent.md)
- [\[AAAI 2026\] MAPS: Multi-Agent Personality Shaping for Collaborative Reasoning](maps_multi-agent_personality_shaping_for_collaborative_reaso.md)
- [\[AAAI 2026\] LungNoduleAgent: A Collaborative Multi-Agent System for Precision Diagnosis of Lung Nodules](lungnoduleagent_a_collaborative_multi-agent_system_for_precision_diagnosis_of_lu.md)
- [\[AAAI 2026\] Scalable and Accurate Graph Reasoning with LLM-Based Multi-Agents](scalable_and_accurate_graph_reasoning_with_llm-based_multi-agents.md)

</div>

<!-- RELATED:END -->
