---
title: >-
  [论文解读] Self-Evaluating LLMs for Multi-Step Tasks: Stepwise Confidence Estimation for Failure Detection
description: >-
  [NeurIPS 2025][LLM推理][多语言基准] PolyMath构建的18语言、4难度级、500问题数学推理基准揭露：(1)推理性能跨语言差异达10分，(2)推理模型输入-输出语言一致性低且可能影响性能，(3)思考长度在语言间显著不一致，为多语言推理研究提供新视角。 核心矛盾 核心矛盾：领域现状：多语言基准滞后：虽…
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "多语言基准"
  - "难度分级"
  - "推理转移"
  - "语言一致性"
  - "思考长度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/self-evaluating_llms_for_multi-step_tasks_stepwise_confidence_estimation_for_fai/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/self-evaluating_llms_for_multi-step_tasks_stepwise_confidence_estimation_for_fai/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Self-Evaluating LLMs for Multi-Step Tasks: Stepwise Confidence Estimation for Failure Detection

**会议**: NeurIPS 2025  
**arXiv**: [2511.07364](https://arxiv.org/abs/2511.07364)  
**代码**: [GitHub](https://github.com/QwenLM/PolyMath)  
**领域**: 多语言LLM, 数学推理, 基准评估  
**关键词**: 多语言基准, 难度分级, 推理转移, 语言一致性, 思考长度  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/self-evaluating_llms_for_multi-step_tasks_stepwise_confidence_estimation_for_fai/](https://papernotes.org/NeurIPS2025/llm_reasoning/self-evaluating_llms_for_multi-step_tasks_stepwise_confidence_estimation_for_fai/)  

## 一句话总结
PolyMath构建的18语言、4难度级、500问题数学推理基准揭露：(1)推理性能跨语言差异达10分，(2)推理模型输入-输出语言一致性低且可能影响性能，(3)思考长度在语言间显著不一致，为多语言推理研究提供新视角。

## 研究背景与动机

### 核心矛盾

**核心矛盾**：**领域现状**：多语言基准滞后**：虽有MGSM/XSVAMP等多语言数据集，但难度过简(K-12级)，无法评估推理模型真实能力

**"语言为思想工具"假说缺证**：当前几乎所有challenging数学基准仅英文，多语言推理与英文思维关系未明

**数据污染风险**：SOTA模型可能见过英文基准，多语言版本缺乏数据隔离保障

**关键gap**：语言选择(思考/输出语言)是否影响推理性能？不同语言需多少思考?

## 方法详解

### 整体框架
**两维难度分级** 规模化构建：
- **思考深度**(IQ维)：K-12→高中→奥林匹克→前沿
- **知识广度**(覆盖维)：⭐到⭐⭐⭐⭐分级

### 关键设计
**1. 难度分级体系** - 基于认知复杂性而非题源

| 难度级 | 思考深度 | 知识广度 | 题型 | 例 |
|:---:|:---:|:---:|:---|:---|
| Low ⭐ | ⭐ | ⭐ | K-12数学、MWP | 基础代数、概率 |
| Medium ⭐⭐ | ⭐⭐ | ⭐⭐ | 高考/大学练习题、初选赛 | AMC、竞赛初赛 |
| High ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | 含初筛赛题、关键思维 | AIME、CNMO |
| Top ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐→∞ | IMO短名单、前沿数学 | IMO/Putnam、HLE |

**2. 多语言包含与翻译质量**：
- **18语言覆盖**：>75%全球一语使用者，包括高资源(英文、中文、西班牙文)与低资源(孟加拉文、乌尔都文等)
- **人工翻译**：拒绝LLM自动翻译，由母语专家逐题校对，确保逻辑与术语精准

**3. 难度加权准确度指标**：
$$\text{Difficulty-Weighted Accuracy} = \frac{1}{N}\sum_{i=1}^N\frac{\text{acc}_i}{w_i}$$
其中$w_i∈\{1,1.5,2.5,4\}$按难度，防止简单题dominate。

## 实验关键数据

### SOTA模型多语言性能 - 难度加权准确度


### 主实验

| 模型 | 英文 | 中文 | 西班牙文 | 孟加拉文 | 日文 | 平均跨语 | 最高-最低差 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Qwen3-235B-A22B-Think** | 58.2 | 57.3 | 52.1 | 44.8 | 51.6 | **54.6** | 13.4 |
| **Gemini-2.5-pro** | 56.1 | 51.2 | 50.4 | 42.1 | 48.3 | **52.2** | 14.0 |
| **o1-preview** | 62.5 | 55.8 | 49.2 | 38.6 | 46.9 | **50.6** | 23.9 |
| GPT-4o | 55.3 | 48.1 | 47.2 | 35.4 | 42.1 | 45.6 | 20.0 |

### 各难度级准确度


### 消融实验

| 难度 | 低(⭐) | 中(⭐⭐) | 高(⭐⭐⭐) | 顶(⭐⭐⭐⭐) |
|:---:|:---:|:---:|:---:|:---:|
| Qwen3-Think | 72% | 61% | 41% | **~40%** |
| Gemini-2.5 | 68% | 58% | 38% | **~40%** |
| o1-preview | 75% | 62% | 44% | **~44%** |

### 语言一致性分析 - 输入-输出语言匹配度

| 模型类型 | 强制输入语言 | 强制思考语言 | 自然输出语言偏差 |
|:---:|:---:|:---:|:---|
| 非推理模型(指令调优) | 95%遵循 | - | 高保真 |
| **推理模型** | **仅字面遵循** | **强偏英文** | **30-50%翻转** |
| Qwen-QwQ | 68%(中输入) | 英文优先 | 答案56%用英文 |
| o1-preview | 52%(中输入) | 英文优先 | 答案71%用英文 |

### 关键发现
1. **跨语言性能悬崖**：最大差异23.9分(o1英文vs孟加拉)，说明非等向能力，低资源语言吃亏
2. **思考长度异质**：非推理模型语言间相差<2%，推理模型差异20%+，英文均偏长(25%-50%)
3. **语言强制双刃**：强制英文思考→准确度提升(中文case +5-8%)，但框架一致性降；强制目标语言→性能下滑，揭示"英文优先"本质
4. **高难集中风险**：顶难度~40%，人类数学家也不能百分百，但gap(SOTA vs 人均)提示仍有空间

## 亮点与洞察
1. **基准设计创新**：双维度分级(思考×知识)比单一学阶更符合认知复杂性，难度刻度更精细
2. **多语言深度分析**：超越性能对比，探掘语言-思维互作机制，发现推理模型英文偏坏现象
3. **数据质量承诺**：人工校对避免LLM翻译偏误，18语言专家把关是industry-leading
4. **实际启示**：语言控制可能改善多语言推理，为微调前沿模型提供新方向

## 局限与展望
1. 样本规模(500题)相对小，跨语言细分析(如语言族群)可调研空间有限
2. 前沿基准(HLE)样本少(仅25题)，难度顶端覆盖度不均
3. 未探索代码-混合语言、符号密集型(纯数学)等边界情况的影响

## 相关工作
- 多语言NLP基准(MGSM、P-MMeval)与语言间迁移
- 大规模推理模型(o1/DeepSeek-R1)的多语言适应
- 推理长度与性能的scaling law

## 评分
⭐⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Diagnosing Multi-step Reasoning Failures in Black-box LLMs via Stepwise Confidence Attribution](../../ICML2026/llm_reasoning/diagnosing_multi-step_reasoning_failures_in_black-box_llms_via_stepwise_confiden.md)
- [\[NeurIPS 2025\] KTAE: A Model-Free Algorithm to Key-Tokens Advantage Estimation in Mathematical Reasoning](ktae_a_model-free_algorithm_to_key-tokens_advantage_estimation_in_mathematical_r.md)
- [\[NeurIPS 2025\] PolyMath: Evaluating Mathematical Reasoning in Multilingual Contexts](polymath_evaluating_mathematical_reasoning_in_multilingual_contexts.md)
- [\[NeurIPS 2025\] Reasoning Models Better Express Their Confidence](reasoning_models_better_express_their_confidence.md)
- [\[NeurIPS 2025\] CoRe: Benchmarking LLMs' Code Reasoning Capabilities through Static Analysis Tasks](core_benchmarking_llms_code_reasoning_capabilities_through_static_analysis_tasks.md)

</div>

<!-- RELATED:END -->
