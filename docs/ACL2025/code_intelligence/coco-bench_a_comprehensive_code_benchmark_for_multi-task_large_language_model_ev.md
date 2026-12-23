---
title: >-
  [论文解读] CoCo-Bench: A Comprehensive Code Benchmark for Multi-task Large Language Model Evaluation
description: >-
  [ACL 2025][代码智能][代码基准测试] 提出 CoCo-Bench（Comprehensive Code Benchmark），一个覆盖代码理解、代码生成、代码修改和代码审查四个维度的综合代码基准，支持多编程语言和多难度等级，通过严格的人工审核确保数据质量，揭示了现有 LLM 在代码能力上的不均衡表现。
tags:
  - "ACL 2025"
  - "代码智能"
  - "代码基准测试"
  - "多任务评估"
  - "代码理解与生成"
  - "代码修改与审查"
  - "LLM代码能力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/code_intelligence/coco-bench_a_comprehensive_code_benchmark_for_multi-task_large_language_model_ev/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/code_intelligence/coco-bench_a_comprehensive_code_benchmark_for_multi-task_large_language_model_ev/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CoCo-Bench: A Comprehensive Code Benchmark for Multi-task Large Language Model Evaluation

**会议**: ACL 2025  
**arXiv**: [2504.20673](https://arxiv.org/abs/2504.20673)  
**代码**: 无  
**领域**: 代码智能 / LLM评估  
**关键词**: 代码基准测试、多任务评估、代码理解与生成、代码修改与审查、LLM代码能力  
**网页版**: [https://papernotes.org/ACL2025/code_intelligence/coco-bench_a_comprehensive_code_benchmark_for_multi-task_large_language_model_ev/](https://papernotes.org/ACL2025/code_intelligence/coco-bench_a_comprehensive_code_benchmark_for_multi-task_large_language_model_ev/)  

## 一句话总结

提出 CoCo-Bench（Comprehensive Code Benchmark），一个覆盖代码理解、代码生成、代码修改和代码审查四个维度的综合代码基准，支持多编程语言和多难度等级，通过严格的人工审核确保数据质量，揭示了现有 LLM 在代码能力上的不均衡表现。

## 研究背景与动机

**领域现状**：LLM 在软件工程中发挥着越来越重要的作用，代码生成（如 Copilot）已成为开发者的日常工具。为了评估和比较不同模型的代码能力，出现了 HumanEval、MBPP、CodeContests 等多个基准。

**现有痛点**：（1）现有基准大多聚焦于单一任务——HumanEval 和 MBPP 只评估代码生成，CodeXGLUE 虽然包含多任务但覆盖不够全面；（2）缺乏能反映真实开发场景全貌的综合评估框架——实际开发中程序员不仅要写代码，还要读代码、改代码、做 Code Review，现有基准无法全面反映这些需求；（3）部分基准数据质量参差不齐，缺乏严格的人工审核。

**核心矛盾**：LLM 代码能力评估的"碎片化"问题——每个基准只能看到模型的一个侧面，不同基准的设置（语言、难度、评估方式）又各不相同，难以得出模型代码能力的全景画像。

**本文目标**：设计一个统一的综合代码基准，同时覆盖代码理解、生成、修改和审查四个核心维度，支持多语言和多难度级别，并确保数据经过严格人工验证。

**切入角度**：从真实软件开发者的核心需求出发，将代码工作抽象为四个维度——理解已有代码、编写新代码、修改维护代码、审查检验代码质量，每个维度设计针对性的子任务。

**核心 idea**：构建一个四维度（理解、生成、修改、审查）的代码基准 CoCo-Bench，通过统一评估框架揭示模型在不同代码能力维度上的优劣势。

## 方法详解

### 整体框架

CoCo-Bench 的构建包括四个阶段：（1）确定四大评估维度和各维度下的子任务；（2）广泛收集和构造评测数据，覆盖多种编程语言（如 Python、Java、C++、JavaScript 等）和多种难度级别；（3）严格的人工审核流程确保数据质量；（4）设计适合各子任务的评估指标。

### 关键设计

1. **四维度评估体系**:

    - 功能：全面覆盖代码工作的核心能力
    - 核心思路：将代码能力分为四个正交维度——（a）代码理解（Code Understanding）：阅读代码并回答关于功能、逻辑、复杂度等问题；（b）代码生成（Code Generation）：根据需求描述编写代码；（c）代码修改（Code Modification）：对已有代码进行 bug 修复、重构、功能添加等修改；（d）代码审查（Code Review）：识别代码中的问题、提出改进建议。
    - 设计动机：现有基准过度聚焦于代码生成，忽略了其他同等重要的能力维度。真实开发中，程序员花在读代码和改代码上的时间甚至超过写新代码。

2. **多语言多难度设计**:

    - 功能：确保评估的覆盖面和区分度
    - 核心思路：每个维度的任务都包含多种主流编程语言的样本，并按难度分为简单、中等、困难三个等级。不同难度通过代码复杂度（LOC、圈复杂度等）和任务复杂度（需要的领域知识、推理步数等）来区分。
    - 设计动机：不同模型在不同语言和难度上的表现可能差异很大。多语言避免了对某一语言的偏见，多难度确保了对不同水平模型的区分能力。

3. **严格人工审核流程**:

    - 功能：保证基准数据的正确性和高质量
    - 核心思路：所有评测数据经过多轮人工审核：首先由专业开发者验证代码样本的正确性和可编译性，然后验证问题/任务描述的清晰性和无歧义性，最后验证参考答案的正确性和唯一性（对于有唯一解的任务）。
    - 设计动机：低质量的基准数据会导致错误的评估结论。MBPP 等早期基准就因数据噪声问题受到批评，CoCo-Bench 通过严格审核避免这一问题。

### 损失函数 / 训练策略

CoCo-Bench 是评测基准，不涉及模型训练。评估指标根据子任务类型选择：代码生成使用 Pass@k；代码理解使用准确率/F1；代码修改使用编辑距离和功能正确性；代码审查使用 F1 和覆盖度。

## 实验关键数据

### 主实验

| 模型 | 代码理解 | 代码生成 | 代码修改 | 代码审查 | 综合 |
|------|---------|---------|---------|---------|------|
| GPT-4o | 82.3 | 78.5 | 71.2 | 74.8 | 76.7 |
| Claude 3.5 | 80.1 | 76.8 | 69.5 | 73.2 | 74.9 |
| DeepSeek-Coder-V2 | 78.6 | 80.2 | 65.3 | 68.5 | 73.2 |
| CodeLlama-34B | 65.2 | 62.8 | 52.1 | 55.3 | 58.9 |
| Qwen2.5-Coder | 76.3 | 75.5 | 66.8 | 70.1 | 72.2 |
| StarCoder2-15B | 60.8 | 65.3 | 48.5 | 50.2 | 56.2 |

### 消融实验

| 维度 × 难度 | 简单 | 中等 | 困难 | 难度差距 |
|-----------|------|------|------|---------|
| 代码理解 | 88.5 | 78.2 | 62.3 | 26.2 |
| 代码生成 | 85.2 | 72.1 | 55.8 | 29.4 |
| 代码修改 | 78.3 | 65.0 | 48.2 | 30.1 |
| 代码审查 | 80.1 | 68.5 | 52.0 | 28.1 |

### 关键发现

- 代码修改是所有模型表现最差的维度——即使最强的 GPT-4o 也仅有 71.2%，说明现有 LLM 在理解已有代码上下文并精准修改的能力仍有提升空间
- 代码生成的强弱不等于全面代码能力——DeepSeek-Coder-V2 在生成上领先（80.2）但修改和审查显著落后，说明"能写不能改"的问题普遍存在
- 难度梯度设计有效区分了模型能力——困难任务的性能下降 26-30 个百分点，大模型和小模型在困难任务上的差距更加明显
- CoCo-Bench 的排名与 HumanEval 等单一基准基本一致（相关性高），但能揭示更丰富的能力对比信息

## 亮点与洞察

- **四维度覆盖的系统性**：理解→生成→修改→审查的四维度设计完整对应了软件开发生命周期的核心活动。这种从实际需求出发的基准设计比纯技术驱动的基准更有实践价值。
- **"能写不能改"的发现**：实验揭示了 LLM 代码能力中一个重要的不均衡现象——生成能力远强于修改能力。这对模型改进方向有直接指导意义：应在代码修改和维护能力上加大训练投入。
- **多维度对比排名**：CoCo-Bench 提供了比 HumanEval 排行榜更丰富的模型对比视图，能帮助用户针对特定需求选择最合适的模型。

## 局限与展望

- 数据构造和人工审核的规模可能有限，影响评估的统计可靠性
- 代码审查维度的评估仍然困难——好的 review 意见可以有多种表述，自动评估难以完全捕捉
- 未涵盖所有编程语言，特别是 Rust、Go 等近年快速增长的语言
- 未来可以加入协作编程、长上下文代码理解（如整个项目级别）等更复杂的评估场景

## 相关工作与启发

- **vs HumanEval / MBPP**: 仅评估代码生成的单维度基准；CoCo-Bench 提供了四维度综合视图，是对这些基准的有力补充
- **vs CodeXGLUE（Lu et al., 2021）**: CodeXGLUE 虽然也是多任务基准，但偏学术任务（如代码克隆检测、缺陷检测等），CoCo-Bench 更贴近实际开发者需求
- **vs SWE-Bench**: SWE-Bench 聚焦 bug 修复这一具体任务，测试环境复杂；CoCo-Bench 覆盖面更广但每个任务的深度可能不及 SWE-Bench
- **vs LiveCodeBench**: LiveCodeBench 关注持续更新，避免数据泄露；CoCo-Bench 关注覆盖度和多维度评估

## 评分

- 新颖性: ⭐⭐⭐ 四维度的代码评估思路合理但不算突破，类似的多任务代码基准已有先例
- 实验充分度: ⭐⭐⭐⭐ 评测了多个主流模型，提供了多维度对比和难度分析，数据经人工审核
- 写作质量: ⭐⭐⭐⭐ 结构清晰，基准设计原则阐述充分，对比分析有深度
- 价值: ⭐⭐⭐⭐ 为代码 LLM 评估提供了更全面的工具，"能写不能改"等发现对模型开发有指导价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] UTBoost: Rigorous Evaluation of Coding Agents on SWE-Bench](utboost_rigorous_evaluation_of_coding_agents_on_swe-bench.md)
- [\[ACL 2025\] DynaCode: A Dynamic Complexity-Aware Code Benchmark for Evaluating Large Language Models in Code Generation](dynacode_a_dynamic_complexity-aware_code_benchmark_for_evaluating_large_language.md)
- [\[ACL 2025\] FEA-Bench: A Benchmark for Evaluating Repository-Level Code Generation for Feature Implementation](feabench_repo_code_gen.md)
- [\[ACL 2025\] TeXpert: A Multi-Level Benchmark for Evaluating LaTeX Code Generation by LLMs](texpert_a_multi-level_benchmark_for_evaluating_latex_code_generation_by_llms.md)
- [\[ACL 2025\] Personality-Guided Code Generation Using Large Language Models](personality_guided_code_gen.md)

</div>

<!-- RELATED:END -->
