---
title: >-
  [论文解读] Disentangling Memory and Reasoning Ability in Large Language Models
description: >-
  [ACL 2025][LLM 其他][记忆与推理分离] 提出将 LLM 的推理过程显式分解为"记忆回忆"和"逻辑推理"两个步骤——引入 `<memory>` 和 `<reason>` 两个可学习特殊 token 标记每步是知识回忆还是逻辑推理，用双 LLM 框架生成训练数据后 LoRA 微调，在 StrategyQA/CommonsenseQA/TruthfulQA 上提升性能并增强可解释性，8B 模型在 TruthfulQA 上超越 GPT-4o。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "记忆与推理分离"
  - "特殊token"
  - "可解释推理"
  - "知识遗忘"
  - "CoT改进"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/disentangle_memory_reasoning/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/disentangle_memory_reasoning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Disentangling Memory and Reasoning Ability in Large Language Models

**会议**: ACL 2025  
**arXiv**: [2411.13504](https://arxiv.org/abs/2411.13504)  
**代码**: [https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning)  
**领域**: LLM 推理  
**关键词**: 记忆与推理分离, 特殊token, 可解释推理, 知识遗忘, CoT改进  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/disentangle_memory_reasoning/](https://papernotes.org/ACL2025/llm_nlp/disentangle_memory_reasoning/)  

## 一句话总结
提出将 LLM 的推理过程显式分解为"记忆回忆"和"逻辑推理"两个步骤——引入 `<memory>` 和 `<reason>` 两个可学习特殊 token 标记每步是知识回忆还是逻辑推理，用双 LLM 框架生成训练数据后 LoRA 微调，在 StrategyQA/CommonsenseQA/TruthfulQA 上提升性能并增强可解释性，8B 模型在 TruthfulQA 上超越 GPT-4o。

## 研究背景与动机
**领域现状**：LLM 的推理管道是一个不透明过程——知识检索和推理步骤混杂在一起。CoT 等方法将复杂问题分解为多步，但每步是在"回忆知识"还是"做逻辑推理"并不清晰。

**现有痛点**：(a) **知识遗忘**——在多步推理中相关知识在中间步骤被"忘记"，导致最终推理链断裂；(b) **幻觉**——模型在需要回忆知识的步骤中编造信息；(c) **不可解释**——无法判断错误来自"知识不足"还是"推理错误"，难以定向改进。

**核心矛盾**：复杂任务需要记忆和推理的精密交织，但现有 LLM 将两者混为一谈——导致效率低且不可控。

**本文目标** 让 LLM 在推理过程中显式区分哪些步骤是知识回忆、哪些步骤是逻辑推理。

**切入角度**：引入两个特殊可学习 token 作为"控制信号"——`<memory>` 引导模型进入知识检索模式，`<reason>` 引导模型进入逻辑推理模式。通过训练让模型学会在哪些步骤需要先回忆知识再推理。

**核心 idea**：用特殊 token 将推理链的每一步标记为"记忆"或"推理"，实现两者的显式分离。

## 方法详解

### 整体框架
两阶段方法：(1) **数据生成**——用推理 LLM（GPT-4o）生成带 `<memory>`/`<reason>` 标注的 CoT 步骤，用知识 LLM（GPT-4o）为标记为 `<memory>` 的步骤提供准确的事实知识；(2) **模型训练**——用生成的标注数据以 LoRA 微调目标 LLM，让它学会自主在推理中使用这两个 token。

### 关键设计

1. **双 LLM 数据生成框架**:

    - 功能：生成高质量的记忆-推理分离的训练数据
    - 核心思路：
        - **推理 LLM**：对每个问题生成 CoT 推理步骤，并标记每步是 `<memory>`（需要事实知识）还是 `<reason>`（需要逻辑推理）。然后将 `<memory>` 步骤中的知识需求转化为知识问题
        - **知识 LLM**：回答这些知识问题，提供准确的事实知识
        - 将知识 LLM 的回答替代回推理链中的 `<memory>` 步骤
    - 设计动机：推理和知识分别由不同 LLM 负责确保了两者的质量——推理 LLM 擅长分步规划，知识 LLM 擅长准确回忆

2. **可学习的控制 token**:

    - 功能：在推理过程中自动切换记忆和推理模式
    - 核心思路：`<memory>` 和 `<reason>` 是词汇表外的可训练 token，在 LoRA 微调中学习。训练后模型能自主生成这些 token 并切换模式
    - 设计动机：比提示工程更可靠——学到的 token 嵌入编码了"何时该回忆/何时该推理"的决策模式

3. **错误诊断能力**:

    - 功能：通过 token 标记识别错误来源
    - 核心思路：如果 `<memory>` 步骤中回忆的知识错误→知识不足问题；如果 `<reason>` 步骤中推理错误→推理能力问题。可以针对性改进
    - 关键发现：大多数错误来自推理步骤而非知识缺乏——"LLM 知道得比它推理得好"

### 损失函数 / 训练策略
- 标准自回归语言建模损失 + LoRA 微调
- `<memory>` 和 `<reason>` 的嵌入与其他参数一起学习
- 训练数据由 GPT-4o 生成，目标模型为 LLaMA-3.1-8B 和 Qwen2.5-7B

## 实验关键数据

### 主实验

| 模型×方法 | StrategyQA | CommonsenseQA | TruthfulQA |
|----------|-----------|--------------|-----------|
| LLaMA-3.1-8B (Zero-shot) | 72.2% | 71.6% | 62.3% |
| LLaMA-3.1-8B + CoT | 74.5% | 73.8% | 80.1% |
| LLaMA-3.1-8B + Planning Token | 76.7% | - | - |
| **LLaMA-3.1-8B + 本文** | **78.0%** | **74.5%** | **86.6%** |
| GPT-4o + CoT | 80.2% | 79.1% | 85.4% |

### 消融/关键发现

| 发现 | 说明 |
|------|------|
| 在 TruthfulQA 上超越 GPT-4o | 8B 模型 86.6% vs GPT-4o 85.4%——知识准确性提升 |
| 与 GPT-4o 平均差距仅 1.9% | 8B 微调模型接近闭源最强模型 |
| 错误分析：>70% 错误来自推理 | LLM"知道得比推理得好"——推理是瓶颈 |
| vs Planning Token 提升 1.2-1.3% | 记忆/推理分离比单一 planning token 更有效 |
| Qwen2.5-7B 也有效 | 方法通用，不限于特定架构 |

### 关键发现
- **"大多数错误来自推理而非知识"**——这是通过记忆/推理分离才能揭示的洞察
- TruthfulQA 上超越 GPT-4o——强制分离让模型更忠实地从记忆中回忆知识而非编造
- 方法在三个不同类型（策略推理/常识/真实性）的基准上一致有效
- 可解释性增强——用户可以看到每步是在"回忆什么"还是"推理什么"

## 亮点与洞察
- **"记忆和推理的显式分离"**是简洁但深刻的创新——一个概念性的改变带来了可观的性能和可解释性提升。
- **双 LLM 数据生成框架**巧妙——让擅长规划的模型规划推理步骤，让擅长事实的模型提供事实，分工合作。
- **"错误来自推理而非知识"**的诊断有重大启示——说明改进 LLM 应聚焦推理能力而非仅扩大训练数据中的知识量。
- 可学习特殊 token 作为"模式切换开关"的设计可迁移到其他需要多模式推理的场景（如分析 vs 创作、精确 vs 粗略）。
- 在 TruthfulQA 上 8B 模型超越 GPT-4o 说明了结构化推理的巨大潜力。

## 局限与展望
- 训练数据生成依赖 GPT-4o——如果 GPT-4o 的记忆/推理标注不准确会传播到目标模型
- 仅在选择题 QA 数据集上验证——开放式生成场景效果未知
- LoRA 微调的泛化性需要更多验证——在完全新的任务上是否还能正确使用两个 token
- 未探索多次记忆-推理交替的最优模式——复杂任务可能需要更多迭代

## 相关工作与启发
- **vs CoT/ToT**: CoT 不区分记忆和推理——所有步骤一视同仁；本文显式分离两者
- **vs Planning Tokens (Wang et al. 2024)**: Planning token 提供结构但不区分知识与推理；本文的双 token 提供更精细的结构
- **vs RAG**: RAG 从外部检索知识；本文从模型内部"检索"——激活内在知识
- **vs DPT-Agent**: DPT-Agent 分离快/慢系统；本文分离记忆/推理——不同的认知功能分解

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 记忆-推理显式分离是简洁深刻的创新，错误诊断能力是独特贡献
- 实验充分度: ⭐⭐⭐⭐ 三个基准+多模型+消融+错误分析，但仅选择题任务
- 写作质量: ⭐⭐⭐⭐ 概念清晰，框架图直观
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 推理的理解和改进有根本性贡献

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Revisiting Compositional Generalization Capability of Large Language Models Considering Instruction Following Ability](compositional_generalization_instruction.md)
- [\[ACL 2025\] The Role of Deductive and Inductive Reasoning in Large Language Models](the_role_of_deductive_and_inductive_reasoning_in_large_language_models.md)
- [\[ACL 2025\] Investigating Context-Faithfulness in Large Language Models: The Roles of Memory Strength and Evidence Style](investigating_context-faithfulness_in_large_language_models_the_roles_of_memory_.md)
- [\[ACL 2025\] Self-Training Elicits Concise Reasoning in Large Language Models](self-training_elicits_concise_reasoning_in_large_language_models.md)
- [\[ACL 2025\] ExpliCa: Evaluating Explicit Causal Reasoning in Large Language Models](explica_evaluating_explicit_causal_reasoning_in_large_language_models.md)

</div>

<!-- RELATED:END -->
