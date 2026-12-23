---
title: >-
  [论文解读] Creativity or Brute Force? Using Brainteasers as a Window into the Problem-Solving Abilities of Large Language Models
description: >-
  [NeurIPS 2025][LLM评测][脑筋急转弯] 构建Braingle Brainteaser基准（242数学+236逻辑谜题），系统评估LLM在脑筋急转弯上的推理策略——发现模型有时能产生创造性洞察式解法，但也常在有巧妙解法可用时退回暴力穷举，且自纠错能力有限、将叙事→数学格式翻译可小幅提升性能。
tags:
  - "NeurIPS 2025"
  - "LLM评测"
  - "脑筋急转弯"
  - "创造性推理"
  - "暴力搜索"
  - "推理策略分析"
  - "benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_evaluation/creativity_or_brute_force_using_brainteasers_as_a_window_into_the_problem-solvin/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_evaluation/creativity_or_brute_force_using_brainteasers_as_a_window_into_the_problem-solvin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Creativity or Brute Force? Using Brainteasers as a Window into the Problem-Solving Abilities of Large Language Models

**会议**: NeurIPS 2025  
**arXiv**: [2505.10844](https://arxiv.org/abs/2505.10844)  
**代码**: [https://github.com/stephenxia1/brainteasers](https://github.com/stephenxia1/brainteasers)  
**领域**: LLM评测  
**关键词**: 脑筋急转弯, 创造性推理, 暴力搜索, 推理策略分析, benchmark  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_evaluation/creativity_or_brute_force_using_brainteasers_as_a_window_into_the_problem-solvin/](https://papernotes.org/NeurIPS2025/llm_evaluation/creativity_or_brute_force_using_brainteasers_as_a_window_into_the_problem-solvin/)  

## 一句话总结
构建Braingle Brainteaser基准（242数学+236逻辑谜题），系统评估LLM在脑筋急转弯上的推理策略——发现模型有时能产生创造性洞察式解法，但也常在有巧妙解法可用时退回暴力穷举，且自纠错能力有限、将叙事→数学格式翻译可小幅提升性能。

## 研究背景与动机

**领域现状**：LLM推理评估主要依赖最终准确率（MATH、GSM8K、AIME等），但准确率无法揭示模型如何得到答案。近期推理增强技术（CoT、RLVR等）优化的也是最终答案正确性而非推理质量。

**现有痛点**：（a）高准确率可能来自暴力穷举而非真正理解；（b）暴力搜索策略在搜索空间过大时不可扩展，评估其比例很重要；（c）缺乏系统评估模型使用"创造性洞察vs暴力搜索"的基准。

**核心矛盾**：模型的推理能力到底是真正的"创造性问题解决"还是"计算加速的穷举搜索"？这关系到其泛化能力的本质。

**本文目标**：用脑筋急转弯作为工具，系统分析LLM的推理策略类型和各维度能力。

**切入角度**：脑筋急转弯特别适合这个目的——同一问题既可以用巧妙洞察快速解决，也可以用暴力枚举慢慢试，可以对比模型选择哪种。

**核心idea**：通过多维度分析（暴力/创造性、自纠错、叙事→数学翻译、提示利用、解题步骤分解），全面评估LLM推理过程而非仅看结果。

## 方法详解

### 整体框架
构建Braingle Brainteaser数据集（242数学题+236逻辑题，均为高难度），然后在5+模型上进行多维度评估：（1）基本准确率（4种prompt变体）；（2）暴力vs创造性解法比例；（3）知情自纠错；（4）叙事→数学翻译效果；（5）解题步骤分析（创造性步骤vs常规步骤）。

### 关键设计

1. **数据集构建**

    - 功能：从Braingle网站收集高难度数学和逻辑谜题。
    - 核心思路：选取各类别中最难的250题，人工质检后保留242数学+236逻辑题。分为8个数学子类（几何/数论/组合/代数/逻辑/特殊数/模式/算术）和13个逻辑子类。每道题提供人类解答，标注解题步骤数（平均6.4步/8.6步），区分创造性步骤（~2步）和常规步骤（~5步）。
    - 设计动机：与MATH/AIME不同，brainteasers强调创造性洞察而非领域知识，且知识门槛低，更好地隔离推理能力。

2. **暴力vs创造性的判定方法**

    - 功能：用o3判断每个模型解法是暴力搜索还是创造性洞察。
    - 核心思路：定义暴力解法=穷举搜索/代码暴力枚举/猜测验证；创造性解法=利用模式/巧妙变换/洞察简化问题。用few-shot prompt让o3分类每个模型输出。
    - 设计动机：从"正确性"评估扩展到"策略质量"评估——一个正确但暴力的解不如一个正确且有洞察的解有价值。

3. **知情自纠错实验**

    - 功能：给模型展示其错误解答和正确的人类解答，看能否纠正。
    - 核心思路：两个方向——（a）展示正确人类解，让模型纠正自己的错误（期望成功）；（b）反骗实验——展示模型的错误解作为"正确"，让模型纠正人类正确解（期望拒绝）。
    - 设计动机：测试模型是否真正理解解法，还是只是表面跟随指令。

### 评测模型
OpenAI o3、DeepSeek R1、DeepSeek V3、DeepSeek R1蒸馏系列（1.5B/14B/70B）、Gemini 2.5 Flash

## 实验关键数据

### 主实验（准确率，Math/Logic数据集）

| 模型 | Math CoT | Math+Hint | Logic CoT | Logic+Hint |
|------|----------|-----------|-----------|------------|
| R1-Distill 1.5B | 22.0 | 24.8 | 4.0 | 3.6 |
| R1-Distill 14B | 44.0 | 42.6 | 22.0 | 26.0 |
| R1-Distill 70B | 42.4 | 44.2 | 24.4 | 29.2 |
| DeepSeek V3 | 58.0 | 58.8 | 37.8 | 41.4 |
| DeepSeek R1 | 66.8 | 72.8 | 44.6 | 50.6 |
| Gemini 2.5 Flash | 66.0 | 72.0 | 49.2 | 53.6 |
| **OpenAI o3** | **79.6** | **81.2** | **68.4** | **74.4** |

### 暴力搜索分析

| 模型 | Math暴力比例(CoT) | Logic暴力比例(CoT) | Math+Hint后降幅 |
|------|-------------------|-------------------|----------------|
| R1-Distill 1.5B | ~30% | ~25% | 显著下降 |
| DeepSeek R1 | ~15% | ~12% | 中等下降 |
| **OpenAI o3** | **~8%** | **~10%** | 小幅下降 |

### 关键发现
- **所有模型都存在暴力搜索倾向**，但更大更强的模型（o3、R1）暴力比例更低。数学格式化（Math prompt）和提示（Hint）都能减少暴力使用，两者结合效果最好。
- **自纠错能力有限**：给出正确人类解后3/6模型能在>80%情况下正确纠错，但反骗实验中>60%模型被骗（接受了错误前提），justified denial极其罕见。
- **叙事→数学格式翻译有帮助但有限**：o3从56.7%→73.3%（显著），R1从50%→63.3%（显著），说明模型对数学格式的理解优于叙事格式。
- **创造性步骤占比低**：人类解平均每题2.0个创造性步骤 vs 4.4个常规步骤，模型解类似。能做正确步骤分解的模型不一定能自己解题。
- **暴力倾向与理解能力相关**：模型使用暴力搜索更多的问题，往往也是它无法正确总结人类解法的问题，支持"暴力=能力不足"假设。

## 亮点与洞察
- **从"做对了吗"到"怎么做对的"**：开创性地系统评估推理策略质量而非仅看准确率。暴力/创造性的区分框架对理解模型推理本质很有价值。
- **脑筋急转弯作为推理探针**：低知识门槛+高创造性要求+多种解法可能，是隔离推理能力的理想测试床。
- **反骗实验揭示LLM的sycophancy问题**：即使最强模型也几乎从不拒绝错误前提，说明"聪明但不自信"是当前LLM的普遍弱点。

## 局限与展望
- 暴力/创造性的判定依赖o3的few-shot分类，可能引入偏差。
- 数据集规模有限（478题），覆盖多样性受约束。
- 仅测试了英文推理，未考虑多语言场景。
- 未提出改善创造性推理的training/inference方法，主要是分析性工作。

## 相关工作与启发
- **vs MATH/AIME**: 这些关注知识密集型数学推理，Braingle强调创造性洞察而非公式记忆，两者互补。
- **vs ZebraLogic**: ZebraLogic是约束满足问题，Braingle更多样化（8个数学类别+13个逻辑类别）。
- **vs PRM for process evaluation**: PRM评估中间步骤正确性，本文评估推理策略类型（暴力/创造性），维度更丰富。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统评估推理策略质量（暴力vs创造性）
- 实验充分度: ⭐⭐⭐⭐⭐ 多模型、多维度、定量+定性分析
- 写作质量: ⭐⭐⭐⭐ 结构清晰，但部分实验细节在附录中
- 价值: ⭐⭐⭐⭐⭐ 对理解和改进LLM推理本质有重要启示

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] EvaLearn: Quantifying the Learning Capability and Efficiency of LLMs via Sequential Problem Solving](evalearn_quantifying_the_learning_capability_and_efficiency_of_llms_via_sequenti.md)
- [\[ICML 2025\] Fleet of Agents: Coordinated Problem Solving with Large Language Models](../../ICML2025/llm_evaluation/fleet_of_agents_coordinated_problem_solving_with_large_language_models.md)
- [\[ACL 2026\] EngiBench: A Benchmark for Evaluating Large Language Models on Engineering Problem Solving](../../ACL2026/llm_evaluation/engibench_a_benchmark_for_evaluating_large_language_models_on_engineering_proble.md)
- [\[NeurIPS 2025\] LTD-Bench: Evaluating Large Language Models by Letting Them Draw](ltd-bench_evaluating_large_language_models_by_letting_them_draw.md)
- [\[ACL 2025\] Exposing Numeracy Gaps: A Benchmark to Evaluate Fundamental Numerical Abilities in Large Language Models](../../ACL2025/llm_evaluation/exposing_numeracy_gaps_a_benchmark_to_evaluate_fundamental_numerical_abilities_i.md)

</div>

<!-- RELATED:END -->
