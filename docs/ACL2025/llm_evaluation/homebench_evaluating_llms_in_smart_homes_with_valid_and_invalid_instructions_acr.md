---
title: >-
  [论文解读] HomeBench: Evaluating LLMs in Smart Homes with Valid and Invalid Instructions Across Single and Multiple Devices
description: >-
  [ACL 2025][LLM评测][智能家居] 本文提出HomeBench，首个同时包含合法与非法指令、覆盖单设备和多设备场景的智能家居LLM评估基准，发现即使是GPT-4o在包含非法指令的多设备场景中成功率也仅为0.0%。 领域现状：大语言模型正在被用于构建更智能的家居助手系统，相关研究已探索如何将LLM集成到智能家居中以…
tags:
  - "ACL 2025"
  - "LLM评测"
  - "智能家居"
  - "LLM评估"
  - "无效指令"
  - "多设备控制"
  - "基准测试"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_evaluation/homebench_evaluating_llms_in_smart_homes_with_valid_and_invalid_instructions_acr/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_evaluation/homebench_evaluating_llms_in_smart_homes_with_valid_and_invalid_instructions_acr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HomeBench: Evaluating LLMs in Smart Homes with Valid and Invalid Instructions Across Single and Multiple Devices

**会议**: ACL 2025  
**arXiv**: [2505.19628](https://arxiv.org/abs/2505.19628)  
**代码**: [https://github.com/BITHLP/HomeBench](https://github.com/BITHLP/HomeBench)  
**领域**: LLM评测  
**关键词**: 智能家居, LLM评估, 无效指令, 多设备控制, 基准测试  
**网页版**: [https://papernotes.org/ACL2025/llm_evaluation/homebench_evaluating_llms_in_smart_homes_with_valid_and_invalid_instructions_acr/](https://papernotes.org/ACL2025/llm_evaluation/homebench_evaluating_llms_in_smart_homes_with_valid_and_invalid_instructions_acr/)  

## 一句话总结

本文提出HomeBench，首个同时包含合法与非法指令、覆盖单设备和多设备场景的智能家居LLM评估基准，发现即使是GPT-4o在包含非法指令的多设备场景中成功率也仅为0.0%。

## 研究背景与动机

**领域现状**：大语言模型正在被用于构建更智能的家居助手系统，相关研究已探索如何将LLM集成到智能家居中以理解用户需求并做出恰当响应。现有的智能家居数据集和评估基准主要关注合法的单设备操作指令，例如"打开客厅灯"。

**现有痛点**：真实的智能家居场景远比现有基准所覆盖的情况复杂。用户经常会发出无效指令（如"把空调调到50度"——超出设备能力范围、"打开二楼的灯"——但房屋没有二楼），也会同时控制多个设备（如"关掉所有灯并把空调调到25度"）。现有基准完全忽视了这些现实挑战。

**核心矛盾**：LLM不仅需要正确执行合法指令，还需要具备识别和纠正无效指令的能力。在多设备场景下，这一挑战被放大——模型必须对每条指令独立判断合法性并正确执行，任何一条子指令出错都会导致整体失败。

**本文目标**：构建一个全面的智能家居评估基准，涵盖（1）合法单设备指令、（2）非法单设备指令、（3）合法多设备指令、（4）非法多设备指令四种场景，系统评估现有LLM在各场景下的表现。

**切入角度**：从用户日常交互中提取典型的无效指令模式，结合多设备并行控制需求，构建分层evaluiation体系。

**核心 idea**：通过引入无效指令和多设备维度，揭示当前LLM在智能家居应用中的真实能力天花板。

## 方法详解

### 整体框架

HomeBench的构建流程分为三个阶段：（1）定义智能家居设备及其属性模式（设备类型、可控属性、合法值范围）；（2）基于设备模式生成四类指令——合法单设备、非法单设备、合法多设备、非法多设备；（3）设计评估协议，要求模型将用户指令转化为结构化的设备操作序列，并评估其正确性。评估指标采用严格的全匹配成功率（Success Rate），即所有子操作都正确才算成功。

### 关键设计

1. **非法指令分类体系**:

    - 功能：系统化覆盖智能家居中可能出现的无效指令类型
    - 核心思路：将无效指令划分为多种类型，包括：（a）超出设备能力范围（如温度超出可调范围）；（b）引用不存在的设备或房间；（c）逻辑矛盾的指令（如同时要求开灯和关灯）；（d）属性值类型错误。对每种无效指令，定义了模型应产生的正确响应（如拒绝执行并给出纠正建议）。
    - 设计动机：真实场景中用户错误无处不在，一个合格的智能家居助手必须能优雅地处理这些情况，而非盲目执行。

2. **多设备指令生成与评估**:

    - 功能：评估模型同时处理多条指令的能力
    - 核心思路：多设备指令由2-5个独立子指令组成，每个子指令针对不同设备。在非法多设备场景中，子指令集合中包含至少一条无效指令。评估时采用全匹配标准——模型必须正确处理所有子指令（包括正确执行合法指令和正确拒绝非法指令）才算成功。
    - 设计动机：全匹配标准虽然严格，但反映了智能家居的真实需求：任何一个错误操作都可能导致用户体验下降或安全隐患。

3. **增强策略评估（ICL/RAG/微调）**:

    - 功能：评估现有增强策略能否弥补LLM在该任务上的不足
    - 核心思路：除了零样本评估外，还系统测试了上下文学习（ICL，提供示例）、检索增强生成（RAG，检索相似指令案例）和微调三种策略。ICL提供少量标注的指令-操作对作为上下文，RAG构建指令库并在推理时检索最相关的案例，微调则在标注数据上直接训练。
    - 设计动机：如果增强策略能解决问题则好；若不能，则更凸显该任务的挑战性。

### 损失函数 / 训练策略

微调实验使用标准的指令微调范式，在标注的指令-操作对上训练模型生成正确的操作序列。

## 实验关键数据

### 主实验

| 模型 | 合法单设备 | 非法单设备 | 合法多设备 | 非法多设备 |
|------|-----------|-----------|-----------|-----------|
| GPT-4o | 较高 | 中等 | 中低 | **0.0%** |
| GPT-4 | 较高 | 中等 | 中低 | 极低 |
| Claude 3.5 | 较高 | 低 | 低 | 极低 |
| LLaMA 3.1 | 中等 | 低 | 低 | 极低 |
| Qwen2 | 中等 | 低 | 低 | 极低 |
| 其他8个模型 | 中-低 | 低 | 低 | 极低 |

### 消融实验（增强策略效果）

| 策略 | 合法单设备 | 非法单设备 | 合法多设备 | 非法多设备 |
|------|-----------|-----------|-----------|-----------|
| 零样本 | 基线 | 基线 | 基线 | 基线(0%) |
| + ICL | 小幅提升 | 小幅提升 | 有限提升 | 极低 |
| + RAG | 小幅提升 | 有限提升 | 有限提升 | 极低 |
| + 微调 | 显著提升 | 一定提升 | 一定提升 | 仍然极低 |

### 关键发现

- **GPT-4o在非法多设备场景中成功率为0.0%**：这是最令人震惊的发现。即使是最强的商用模型，在面对包含无效指令的多设备控制场景时也完全失败。原因在于模型需要对每条子指令独立判断合法性，同时生成完全正确的操作序列，而任一环节出错都导致整体失败。
- **非法指令识别是核心瓶颈**：所有模型在从合法到非法场景的转换中都出现大幅性能下降，说明LLM缺乏对设备约束和物理常识的深层理解。
- **增强策略效果有限**：ICL、RAG和微调虽在简单场景中有所帮助，但在非法多设备场景中效果甚微，表明这不是简单的数据问题而是模型能力的根本缺陷。
- **开源模型与商用模型差距明显**：在复杂场景中差距更为显著。

## 亮点与洞察

- **0%成功率的冲击性结果**让这篇工作的贡献一目了然：它清楚地告诉社区，当前LLM距离成为可靠的智能家居助手还有很长的路。这种"暴露问题"型的基准往往比"展示进步"型的工作更有推动力。
- **评估设计的完备性**值得学习：四象限（合法/非法 × 单设备/多设备）的划分既简洁又覆盖全面，可以作为构建类似领域评估基准的范式。
- **从合法到非法的性能陡降**揭示了一个深层问题：LLM善于模式匹配但缺乏约束推理能力，这一洞察可迁移到其他需要规则遵守的NLP任务。

## 局限与展望

- **评估指标过于严格**：全匹配成功率虽然反映真实需求，但可能低估模型的部分正确能力。引入部分匹配指标可以提供更细粒度的分析。
- **设备和场景覆盖有限**：智能家居设备种类繁多，当前数据集可能未覆盖所有典型设备和交互模式。
- **未考虑多轮对话**：真实场景中用户可能通过对话逐步明确需求，当前评估仅考虑单轮指令。
- **缺乏对错误类型的细分分析**：哪些类型的无效指令最难识别？不同模型在不同错误类型上的表现分布如何？
- 改进方向：结合设备知识图谱或形式化约束规则，增强LLM的实体约束推理能力。

## 相关工作与启发

- **vs 现有智能家居数据集**：之前的数据集（如SmartHome-QA等）只包含合法指令且多为单设备操作，HomeBench首次引入非法指令维度是其核心贡献。
- **vs 通用工具调用评估**（如ToolBench）：智能家居任务与通用工具调用的区别在于需要理解物理约束和设备能力边界，这是现有工具调用评估所未涵盖的。
- 本文的评估框架可以迁移到其他需要约束满足的LLM应用场景，如数据库操作、API调用、机器人控制等。

## 评分

- 新颖性: ⭐⭐⭐⭐ 首次在智能家居评估中引入无效指令和多设备联合控制维度
- 实验充分度: ⭐⭐⭐⭐ 13个模型的全面评估，多种增强策略对比
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，结果展示直观有冲击力
- 价值: ⭐⭐⭐⭐ 揭示了LLM在实际应用中的重要能力缺陷，对产业界有直接参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] MultiCogEval: Evaluating LLMs Across Multi-Cognitive Levels](../../ICML2025/llm_evaluation/evaluating_llms_across_multi-cognitive_levels_from_medical_knowledge_mastery_to_.md)
- [\[ACL 2025\] Help Me Write a Story: Evaluating LLMs' Ability to Generate Writing Feedback](help_write_story_feedback.md)
- [\[ACL 2025\] EvoWiki: Evaluating LLMs on Evolving Knowledge](evowiki_evaluating_llms_on_evolving_knowledge.md)
- [\[ACL 2025\] GuessArena: Guess Who I Am? A Self-Adaptive Framework for Evaluating LLMs in Domain-Specific Knowledge and Reasoning](guessarena_guess_who_i_am_a.md)
- [\[NeurIPS 2025\] PARROT: A Benchmark for Evaluating LLMs in Cross-System SQL Translation](../../NeurIPS2025/llm_evaluation/parrot_a_benchmark_for_evaluating_llms_in_cross-system_sql_translation.md)

</div>

<!-- RELATED:END -->
