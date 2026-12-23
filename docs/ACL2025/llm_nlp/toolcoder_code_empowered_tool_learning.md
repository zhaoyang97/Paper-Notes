---
title: >-
  [论文解读] ToolCoder: A Systematic Code-Empowered Tool Learning Framework for Large Language Models
description: >-
  [ACL 2025][LLM 其他][工具学习] 提出 ToolCoder 框架，将工具学习重新定义为代码生成任务，借鉴软件工程原则（需求分析→模块化设计→实现执行→错误调试→代码复用）让 LLM 通过生成和执行 Python 代码来完成多步工具调用，在 RestBench 和 API-Bank 上全面超越 ReAct、CodeAct 等基线方法。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "工具学习"
  - "代码生成"
  - "软件工程"
  - "函数调用"
  - "错误反思"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/toolcoder_code_empowered_tool_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/toolcoder_code_empowered_tool_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ToolCoder: A Systematic Code-Empowered Tool Learning Framework for Large Language Models

**会议**: ACL 2025  
**arXiv**: [2502.11404](https://arxiv.org/abs/2502.11404)  
**代码**: 有（论文中提到，具体链接见原文）  
**领域**: LLM/NLP  
**关键词**: 工具学习, 代码生成, 软件工程, 函数调用, 错误反思  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/toolcoder_code_empowered_tool_learning/](https://papernotes.org/ACL2025/llm_nlp/toolcoder_code_empowered_tool_learning/)  

## 一句话总结
提出 ToolCoder 框架，将工具学习重新定义为代码生成任务，借鉴软件工程原则（需求分析→模块化设计→实现执行→错误调试→代码复用）让 LLM 通过生成和执行 Python 代码来完成多步工具调用，在 RestBench 和 API-Bank 上全面超越 ReAct、CodeAct 等基线方法。

## 研究背景与动机

**领域现状**：LLM 工具学习主流范式是"计划-执行-观察"循环（如 ReAct），LLM 用自然语言逐步推理，每步选一个工具调用执行并观察结果。代码方法（如 CodeAct）开始出现，让 LLM 生成代码片段作为动作。

**现有痛点**：(a) **规划薄弱**：依赖手工 prompt 和自然语言推理做多步规划，复杂任务容易出错；(b) **错误诊断不精确**：执行失败时无法定位具体错误原因，缺乏针对性纠正；(c) **缺乏经验复用**：每个查询从零开始，不能利用之前成功执行的经验，重复解决类似子问题。

**核心矛盾**：自然语言推理擅长灵活表达但缺乏结构化约束，代码擅长结构化执行但需要精确的规划。如何结合两者优势？

**本文目标** 设计一个系统化框架，利用 LLM 的代码生成能力和软件工程方法论来全面提升工具学习的规划、执行、纠错和复用能力。

**切入角度**：将完整的软件开发流程映射到工具学习——需求分析对应意图理解、模块化设计对应任务分解、代码实现对应工具调用、调试对应错误反思、代码仓库对应经验复用。

**核心 idea**：把工具学习当作软件开发来做——查询变函数签名、子任务变代码注释、工具调用变函数实现、Python traceback 变错误诊断。

## 方法详解

### 整体框架
输入：自然语言查询 $q$ + 工具集 $\mathcal{T}$（含文档 $\mathcal{D}$）。输出：执行结果 $r$ 作为最终回答。流程四阶段：任务到代码转换 → 子任务规划与工具选择 → 代码实现与执行 → 错误反思与修正。另有可复用函数仓库 $\mathcal{F}$ 贯穿全程。

### 关键设计

1. **任务到代码转换（Task-to-Code Transformation）**:

    - 功能：将自然语言查询转换为结构化的 Python 函数脚手架 $c$，包含函数名、参数列表、docstring 和主函数调用
    - 核心思路：类比软件工程的需求分析阶段。例如查询"给我 Sofia Coppola 导演了多少电影"，生成 `def get_directed_movie_count(director_name: str) -> int:` 及完整的 docstring，函数体留空
    - 设计动机：结构化脚手架为后续规划提供明确的输入输出规范，激活 LLM 的代码推理能力。实验表明去掉脚手架后正确路径率显著下降

2. **子任务规划与工具选择（Subtask Planning & Tool Selection）**:

    - 功能：将脚手架分解为模块化子任务序列，为每个子任务选择合适的工具，生成伪代码
    - 核心思路：规划模块分析脚手架并生成子任务序列 $\{s_1, ..., s_m\}$，以代码注释形式嵌入。工具选择模块参考工具文档，将子任务映射到具体 API 调用，生成包含工具调用序列和数据流的伪代码 $c_p$
    - 设计动机：代码注释天然适合表达结构化的任务分解，数据流通过变量赋值自然串联。比自然语言规划更精确，减少歧义

3. **实现与执行 + 可复用函数仓库**:

    - 功能：为伪代码中的每个子函数占位符生成可执行实现，执行后将成功的子函数存入仓库 $\mathcal{F}$
    - 核心思路：代码生成模块参考选中的工具文档 $\mathcal{T}_s$ 和已有的复用仓库 $\mathcal{F}$，为每个子函数生成 Python 实现。执行成功后提取子函数加入仓库；未来遇到类似子任务时直接复用
    - 设计动机：(a) 代码复用避免重复解决相同子问题，提升效率；(b) 经过执行验证的代码片段比从零生成更可靠；(c) 随着推理进行，仓库逐渐丰富，形成正反馈循环

4. **错误反思（Error Reflection）**:

    - 功能：利用 Python traceback 信息精确定位错误并迭代修复，包括规划重构和代码审查两种策略
    - 核心思路：**规划重构**——检测到不存在的工具时，与可用工具集交叉验证，引导 LLM 选择替代工具。**代码审查**——执行失败时，Python 详细的异常回溯精确指出错误行和原因，LLM 据此修改代码并重新执行，最多迭代 3 次
    - 设计动机：Python 的 traceback 机制天然提供精确的错误诊断信息，远优于自然语言的模糊描述。这是代码方法相比文本方法的核心优势之一

### 损失函数 / 训练策略
ToolCoder 是纯 prompting 框架，无需训练。主要使用 GPT-4o-mini 实现，也在 Qwen2.5 系列模型上测试了泛化性。

## 实验关键数据

### 主实验
在 RestBench（TMDB + Spotify）和 API-Bank（Level 1/2）上评测。

| 方法 | TMDB Success↑ | TMDB Acc↑ | TMDB Path↑ | Spotify Success↑ | API-Bank L2↑ |
|------|---------------|-----------|------------|-------------------|-------------|
| ReAct | 76.0 | 48.0 | 50.0 | 68.42 | 56.30 |
| CodeAct | 80.0 | 56.0 | 67.0 | 71.93 | 54.07 |
| **ToolCoder** | **85.0** | **78.0** | **83.0** | **87.72** | **62.41** |

### 消融实验

| 配置 | TMDB Success↑ | TMDB Acc↑ | TMDB Path↑ | 说明 |
|------|---------------|-----------|------------|------|
| ToolCoder 完整 | 85.0 | 78.0 | 83.0 | 完整框架 |
| w/o 可复用仓库 | 83.0 | 71.0 | 78.0 | 去复用后 Acc -7%, Path -5% |
| w/o 错误反思 | 75.0 | 65.0 | 77.0 | 去反思后 Success -10%, Acc -13% |
| w/o 代码脚手架 | - | - | 显著下降 | 规划能力严重受损 |

### 关键发现
- **代码方法全面优于文本方法**：ToolCoder 在所有指标上领先，代码的结构化优势在复杂多步任务中尤为明显
- **错误反思贡献最大**：去掉后 success rate 下降 10 个百分点，说明 Python traceback 提供的精确错误信息对纠错极其关键
- **代码脚手架激活推理能力**：去掉 Python 函数脚手架后规划路径正确率显著下降，证明结构化代码模板帮助 LLM 更好地理解任务意图
- **复用仓库累积效应明显**：随着推理样本增多，累积成功率稳步提升（TMDB 趋近 90%），说明经验复用的正反馈循环有效
- **代码 LLM 获益更大**：Qwen2.5-Coder 比基础 Qwen2.5 提升更大，说明代码预训练与 ToolCoder 框架高度互补

## 亮点与洞察
- **软件工程方法论的系统映射**：将完整的软件开发生命周期（需求分析→设计→实现→测试→维护）映射到工具学习的每个环节，不是简单的"用代码代替文本"，而是一套系统化的方法论。这种思维可迁移到任何需要结构化推理的 Agent 任务
- **Python traceback 作为错误诊断信号**：利用编程语言自带的错误机制进行精确调试，比让 LLM 用自然语言"反思"更可靠、更具体。这个 trick 在所有代码生成 Agent 中都适用
- **可复用函数仓库的累积学习**：类似于程序员的代码片段库，随使用积累经验逐步变强，是工具学习中"持续改进"的简洁实现

## 局限与展望
- **依赖 LLM 代码生成质量**：如果基座模型代码能力弱，整个框架可能表现不佳（但在 Qwen2.5-14B 上仍有效）
- **仅适用于可编程的工具调用**：对于需要人类判断或不可编程化的工具交互场景，代码化方法可能不适用
- **可复用仓库的维护**：随着仓库增长，可能出现冗余或过时的函数片段，缺乏清理/更新机制
- **评测场景有限**：RestBench 和 API-Bank 规模较小，工具数量有限，在大规模工具集（数千个 API）上的表现有待验证

## 相关工作与启发
- **vs ReAct**：ReAct 用自然语言交替推理和行动，规划能力受限。ToolCoder 用代码结构化规划，精确度更高
- **vs CodeAct**：CodeAct 也生成代码作为动作，但是单次生成没有迭代修正，且不积累经验。ToolCoder 加入了错误反思和代码复用，更系统化
- **vs ATC**：ATC 用黑盒探测方法辅助工具链构建，ToolCoder 通过代码脚手架和模块化设计更透明、更可控

## 评分
- 新颖性: ⭐⭐⭐⭐ 将软件工程方法论系统映射到工具学习是有新意的，但代码化工具使用的大方向并非首创
- 实验充分度: ⭐⭐⭐⭐ 多基准、多模型、消融全面，但数据集规模偏小
- 写作质量: ⭐⭐⭐⭐ 框架描述清晰，软件工程类比恰当，图表丰富
- 价值: ⭐⭐⭐⭐ 提供了工具学习代码化的完整框架，各组件设计合理且可复用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] To Code or not to Code? Adaptive Tool Integration for Math Language Models via Expectation-Maximization](to_code_or_not_to_code_adaptive_tool_integration_for_math_language_models_via_ex.md)
- [\[ACL 2025\] WarriorCoder: Learning from Expert Battles to Augment Code Large Language Models](warriorcoder_learning_from_expert_battles_to_augment_code_large_language_models.md)
- [\[ACL 2025\] Divide-Then-Aggregate: An Efficient Tool Learning Method via Parallel Tool Invocation](dta_llama_parallel_tool_invocation.md)
- [\[ACL 2025\] ToolSpectrum: Towards Personalized Tool Utilization for Large Language Models](toolspectrum_towards_personalized_tool_utilization_for_large_language_models.md)
- [\[ACL 2025\] Interactive and Expressive Code-Augmented Planning with Large Language Models](interactive_and_expressive_code-augmented_planning_with_large_language_models.md)

</div>

<!-- RELATED:END -->
