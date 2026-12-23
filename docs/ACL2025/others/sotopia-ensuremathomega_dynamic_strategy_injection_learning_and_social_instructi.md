---
title: >-
  [论文解读] SOTOPIA-Ω: Dynamic Strategy Injection Learning and Social Instruction Following Evaluation for Social Agents
description: >-
  [ACL 2025 (Main)][社交智能体] 本文提出 SOTOPIA-Ω 框架，通过将谈判理论中的多步推理策略和直接策略动态注入到专家 agent 中，自动构建高质量社交对话训练语料，并定义了"社交指令跟随（S-IF）"这一新概念和两个评估指标，在 7B 模型上超越了 GPT-4 专家 agent 的社交目标达成能力。
tags:
  - "ACL 2025 (Main)"
  - "社交智能体"
  - "策略注入"
  - "社交指令跟随"
  - "对话数据构建"
  - "谈判理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/sotopia-ensuremathomega_dynamic_strategy_injection_learning_and_social_instructi/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/sotopia-ensuremathomega_dynamic_strategy_injection_learning_and_social_instructi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SOTOPIA-Ω: Dynamic Strategy Injection Learning and Social Instruction Following Evaluation for Social Agents

**会议**: ACL 2025 (Main)  
**arXiv**: [2502.15538](https://arxiv.org/abs/2502.15538)  
**代码**: 无  
**领域**: 其他  
**关键词**: 社交智能体、策略注入、社交指令跟随、对话数据构建、谈判理论  
**网页版**: [https://papernotes.org/ACL2025/others/sotopia-ensuremathomega_dynamic_strategy_injection_learning_and_social_instructi/](https://papernotes.org/ACL2025/others/sotopia-ensuremathomega_dynamic_strategy_injection_learning_and_social_instructi/)  

## 一句话总结

本文提出 SOTOPIA-Ω 框架，通过将谈判理论中的多步推理策略和直接策略动态注入到专家 agent 中，自动构建高质量社交对话训练语料，并定义了"社交指令跟随（S-IF）"这一新概念和两个评估指标，在 7B 模型上超越了 GPT-4 专家 agent 的社交目标达成能力。

## 研究背景与动机

**领域现状**：大语言模型驱动的社交智能体（social agent）是当前 AI 研究的重要方向，需要模型在开放式社交场景中与人或其他 agent 进行自然、有策略的交互。SOTOPIA 等基准平台为评估社交智能体提供了标准化环境，涵盖谈判、说服、信息交换等多种社交场景。现有工作主要通过直接提示 GPT-4 等强模型来实现社交互动。

**现有痛点**：人类在社交互动中天然使用各种策略（如让步、施压、共情、信息交换等），但现有社交 agent 缺乏对这些策略的显式学习和运用。当社交场景出现"僵局"（deadlock，即双方反复重复立场无法推进）时，缺乏策略指导的 agent 往往无法突破。此外，构建高质量社交对话训练数据的成本很高。

**核心矛盾**：人类社交策略丰富且有效，但将其迁移到 AI agent 中面临两个挑战：（1）策略何时使用、如何组合是高度动态的，不能简单硬编码；（2）缺乏大规模、标注了策略使用的社交对话语料来进行监督学习。

**本文目标**：（1）设计一种方法将人类社交策略自动注入 LLM agent，并生成高质量训练语料；（2）定义"社交指令跟随"（S-IF）概念，补充现有社交能力评估的盲区；（3）训练 7B 规模模型达到甚至超越 GPT-4 的社交表现。

**切入角度**：作者从谈判理论（negotiation theory）出发，将常见的社交策略系统化为多步推理策略（如基于利益的谈判、问题诊断法等需要逐步展开的复杂策略）和直接策略（如直接让步、坚持立场等简单策略），然后设计机制在每轮对话前动态选择和注入策略。

**核心 idea**：将社交策略作为"可注入的提示模块"，在对话生成前通过多步推理的方式动态选择最合适的策略，指导 agent 的下一步行动，从而自动构建高质量的策略引导对话语料。

## 方法详解

### 整体框架

SOTOPIA-Ω 的工作流程分为三个阶段：（1）策略设计——从谈判理论和社交心理学中提取并形式化多步推理策略和直接策略；（2）动态策略注入——在每轮对话前，让 agent 分析当前对话状态并选择最合适的策略，然后在策略引导下生成回复；（3）语料构建与模型训练——用策略增强的 GPT-4 作为专家 agent 进行大规模对话生成，用生成的语料训练 7B 模型。

### 关键设计

1. **多步推理策略（Multi-step Reasoning Strategies）**:

    - 功能：为复杂社交场景提供结构化的推理指导
    - 核心思路：从谈判理论中提取若干经典策略，如"基于利益的谈判"（Interest-Based Negotiation，先识别双方核心利益而非表面立场，再寻求共赢方案）、"损益分析策略"（让 agent 在回复前先评估各选项的潜在收益和风险）等。每种策略被形式化为一个多步推理模板，包含"分析当前情况 → 明确目标 → 规划策略 → 生成行动"的链式推理路径。这类策略适用于双方有利益冲突、需要创造性解决方案的复杂场景
    - 设计动机：简单的"说服对方"或"坚持立场"在复杂谈判中效果有限，多步推理策略模拟了人类专家在关键谈判节点上的深度思考过程，能打破对话僵局

2. **直接策略（Direct Strategies）**:

    - 功能：为简单社交场景提供快速响应指导
    - 核心思路：设计两种简单直接的策略——一种是"合作性让步"（适时做出合理妥协以推动对话进展），另一种是"坚定立场"（在核心利益上保持不让步但表达方式友善）。这些策略不需要复杂推理，通过简短的提示前缀即可生效
    - 设计动机：不是所有社交场景都需要复杂推理，有时候直接明确的策略更自然。直接策略和多步推理策略的组合提供了完整的策略谱

3. **动态策略选择与注入机制**:

    - 功能：在每轮对话中自动选择最合适的策略
    - 核心思路：在每轮生成回复之前，系统先分析当前对话状态（已进行的轮数、双方的目标进展、是否存在僵局等），然后从策略池中动态选择一个最适合当前情境的策略注入到 agent 的提示中。选择过程本身也由 LLM 完成——给定对话历史和可用策略列表，LLM 判断哪种策略最有可能推进对话。这种"先选策略再生成回复"的两阶段过程确保了策略使用的上下文敏感性
    - 设计动机：静态策略分配（如固定使用某一策略）无法适应对话的动态变化。动态选择使得策略使用模式更接近人类专家——根据场上形势灵活调整策略

### 损失函数 / 训练策略

使用策略增强的 GPT-4 对话语料对 7B 模型（如 Llama 2 7B、Mistral 7B 等）进行监督微调（SFT）。训练目标是标准的 next-token prediction，但训练数据中包含了策略推理过程（作为思维链的一部分），使得模型在学习回复生成的同时也学习了策略选择。

## 实验关键数据

### 主实验

在 SOTOPIA 基准上的社交目标达成率：

| 模型 | 社交目标得分 | S-IF 得分 | 是否超越 GPT-4 |
|------|-----------|----------|--------------|
| GPT-4 (专家 agent) | 基线 | 基线 | — |
| Llama 2 7B + SOTOPIA-Ω | **显著超越** | **提升** | ✅ |
| Mistral 7B + SOTOPIA-Ω | **显著超越** | **提升** | ✅ |
| Llama 2 7B (无策略语料) | 低于 GPT-4 | 较低 | ❌ |
| 直接 SFT (无策略注入) | 接近 GPT-4 | 中等 | 接近 |

### 消融与变体实验

| 配置 | 社交目标 | 僵局频率↓ | 说明 |
|------|---------|----------|------|
| 完整 SOTOPIA-Ω | **最优** | **最低** | 动态多步 + 直接策略组合 |
| 仅多步推理策略 | 次优 | 较低 | 缺少简单场景的快速响应 |
| 仅直接策略 | 下降 | 中等 | 复杂谈判场景乏力 |
| 静态策略分配 | 明显下降 | 较高 | 不能根据对话动态调整 |
| 无策略（纯 SFT） | 最低 | 最高 | 经常陷入僵局 |

### 关键发现

- **7B 模型可以超越 GPT-4 专家**：通过高质量策略引导语料训练的 7B 模型在社交目标达成上显著超越了直接用 GPT-4 做 agent 的表现，说明"适当的策略"比"更大的模型"更重要
- **动态构建是关键**：动态策略注入相比静态策略分配优势明显，尤其在打破僵局方面效果最为突出。这验证了社交策略的使用需要上下文敏感性
- **S-IF 与社交目标可以同步提升**：训练后模型不仅更善于达成社交目标，还更好地遵循社交指令（如保持礼貌、不泄露秘密等），两者并非此消彼长
- **策略组合优于单一策略**：多步推理策略和直接策略的组合效果最好，单独使用任一种都有明显短板
- **僵局问题的有效缓解**：无策略指导的 agent 经常在 5-8 轮后陷入"拉锯战"，而策略注入显著降低了僵局发生频率

## 亮点与洞察

- **将社交科学理论引入 AI**：从谈判理论中系统提取策略并形式化为可计算的模块，这种"理论驱动"的方法比纯数据驱动更有解释性和可控性。核心洞察是"人类积累了数千年的社交智慧，AI 应该直接学习这些知识而不是从零摸索"
- **策略作为训练信号**：不仅用策略来引导生成数据，还把策略推理过程（chain-of-thought）包含在训练数据中，使小模型也能学会"先想策略再说话"的模式。这种让模型学习"元认知"（先思考如何行动）的思路可以迁移到客服、教育等其他需要策略性对话的场景
- **S-IF 概念的提出**：社交指令跟随将传统的指令跟随概念延伸到社交领域，识别出"社交约束遵从"这一被忽视的维度，为社交 agent 评估提供了新视角

## 局限与展望

- 策略来源集中在谈判理论，对于非谈判类社交场景（如闲聊、情感支持、团队协作）可能需要补充其他策略体系
- 社交目标的评估主要依赖 LLM 自动评分，可能与人类判断存在偏差
- 训练语料由 GPT-4 生成，可能继承了 GPT-4 的风格偏好和局限
- S-IF 的两个评估指标虽然有启发性，但覆盖面有限，更完整的 S-IF 评估框架有待构建
- 仅在英语社交场景中验证，跨文化、跨语言社交场景中策略的适用性需要进一步研究
- 未来可以扩展策略库（加入更多心理学/社会学理论），或让模型自主发现和学习新策略

## 相关工作与启发

- **vs SOTOPIA (原始框架)**: SOTOPIA 提供了社交评估环境但缺乏策略引导的训练方法，SOTOPIA-Ω 填补了"如何训练更好的社交 agent"这一环节
- **vs Self-Play 方法**: Self-play 让两个 agent 自由对话生成训练数据，但缺乏策略指导容易产生低质量或重复的对话。SOTOPIA-Ω 的策略注入确保了生成语料的多样性和质量
- **vs Chain-of-Thought 系列**: CoT 侧重于推理问题，SOTOPIA-Ω 将类似的"先思考再行动"范式迁移到社交领域，但需要处理更多的不确定性和对方反应的不可预测性

## 评分

- 新颖性: ⭐⭐⭐⭐ 将谈判理论系统化引入社交 agent 训练是一个有趣的交叉创新
- 实验充分度: ⭐⭐⭐⭐ 多个模型、详细消融、变体实验全面，但缺少人类评估
- 写作质量: ⭐⭐⭐⭐ 框架描述清晰，概念定义明确
- 价值: ⭐⭐⭐⭐ 框架可复用性强，S-IF 概念有后续影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] GA-S3: Comprehensive Social Network Simulation with Group Agents](ga-s3_comprehensive_social_network_simulation_with_group_agents.md)
- [\[ACL 2025\] Tag-Evol: Achieving Efficient Instruction Evolving via Tag Injection](tag-evol_achieving_efficient_instruction_evolving_via_tag_injection.md)
- [\[NeurIPS 2025\] Fostering the Ecosystem of AI for Social Impact Requires Expanding and Strengthening Evaluation Standards](../../NeurIPS2025/others/fostering_the_ecosystem_of_ai_for_social_impact_requires_expanding_and_strengthe.md)
- [\[ICML 2025\] Revisiting the Predictability of Performative, Social Events](../../ICML2025/others/revisiting_the_predictability_of_performative_social_events.md)
- [\[ACL 2025\] Graphically Speaking: Unmasking Abuse in Social Media with Conversation Insights](graphically_speaking_unmasking_abuse_in_social_media_with_conversation_insights.md)

</div>

<!-- RELATED:END -->
