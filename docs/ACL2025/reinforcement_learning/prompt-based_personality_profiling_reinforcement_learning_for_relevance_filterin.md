---
title: >-
  [论文解读] Prompt-based Personality Profiling: Reinforcement Learning for Relevance Filtering
description: >-
  [ACL 2025][强化学习][personality profiling] 提出RL-Profiler方法，用强化学习训练一个帖子相关性过滤器（SelNet），从用户Profile的大量帖子中筛选出与人格特征相关的少量帖子，再交给LLM零样本预测人格，在大幅减少上下文长度的同时保持接近使用全部帖子的预测效果。
tags:
  - "ACL 2025"
  - "强化学习"
  - "personality profiling"
  - "reinforcement-learning"
  - "relevance filtering"
  - "提示学习"
  - "Big Five"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/reinforcement_learning/prompt-based_personality_profiling_reinforcement_learning_for_relevance_filterin/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/reinforcement_learning/prompt-based_personality_profiling_reinforcement_learning_for_relevance_filterin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Prompt-based Personality Profiling: Reinforcement Learning for Relevance Filtering

**会议**: ACL 2025  
**arXiv**: [2409.04122](https://arxiv.org/abs/2409.04122)  
**代码**: [GitHub](https://github.com/bluzukk/rl-profiler)  
**领域**: 作者画像/人格预测  
**关键词**: personality profiling, reinforcement-learning, relevance filtering, LLM prompting, Big Five  
**网页版**: [https://papernotes.org/ACL2025/reinforcement_learning/prompt-based_personality_profiling_reinforcement_learning_for_relevance_filterin/](https://papernotes.org/ACL2025/reinforcement_learning/prompt-based_personality_profiling_reinforcement_learning_for_relevance_filterin/)  

## 一句话总结
提出RL-Profiler方法，用强化学习训练一个帖子相关性过滤器（SelNet），从用户Profile的大量帖子中筛选出与人格特征相关的少量帖子，再交给LLM零样本预测人格，在大幅减少上下文长度的同时保持接近使用全部帖子的预测效果。

## 研究背景与动机
**领域现状**: 作者画像（Author Profiling）旨在从用户发布的内容中推断其特征（年龄、性别、人格等），通常用监督学习方法，但深度学习方法在该任务上表现不佳。

**现有痛点**: 一个用户Profile可能包含数百条帖子，远超Transformer的输入长度限制；即使能处理，全量输入也导致API调用成本高昂且存在"大海捞针"问题——不是所有帖子都与特定人格维度相关，无关帖子反而引入噪声。

**核心矛盾**: 需要筛选相关帖子但缺乏帖子级别的相关性标注数据；RAG等检索方法是通用的ad-hoc检索，不针对特定任务优化。

**本文目标**: 在无帖子级相关性标注的情况下，学习一个任务相关的帖子过滤器来提升人格预测效率和准确性。

**切入角度**: 用RL训练过滤器，以LLM零样本预测的正确性作为奖励信号。

**核心 idea**: 用强化学习让模型学会"选帖子"，使少量精选帖子的LLM预测结果比用全部帖子更好或相当。

## 方法详解

### 整体框架
RL-Profiler由两个组件构成：
- **SelNet（Selection Network）**: 基于BERT的RL agent，对每条帖子做select/reject二分类决策
- **CNet（Classification Network）**: 基于Llama-2-13B-Chat的零样本分类器，用被选中的帖子+预设prompt预测人格

### 关键设计
1. **SelNet — RL Agent**: 使用bert-base-uncased + 二分类头，策略π(a|s,θ)输出每条帖子的select/reject概率。训练时按概率采样动作（探索），推理时按概率排序取top-N（利用），确保始终选出固定数量帖子。
2. **奖励函数设计**: R(y,ŷ,C) = -2 + sign(|C|)(3 - 2|y-ŷ|) - λ|C|。三种情况：预测正确得+1-λ|C|，预测错误得-1-λ|C|，未选任何帖子得-2。λ惩罚选择过多帖子，鼓励用最少帖子做正确预测。
3. **NPMI预训练**: 用归一化逐点互信息（NPMI）计算词与标签的关联度，为每个Profile中的帖子计算相关性分数，取top-M条标注为"相关"用于RL agent的监督预训练，提升训练稳定性。
4. **CNet Prompt设计**: 为Big Five五个维度分别设计prompt，包含系统指令（单词回答）、特质描述（来自BFI-44量表）、被选帖子、预测指令。

### 损失函数 / 训练策略
- 策略优化使用REINFORCE算法：θ ← θ + α Σ(R-b) ln∇_θ π(a_t|s_t,θ)
- baseline b = 最近10步的移动平均奖励
- NPMI预训练2个epoch，RL训练最多200个epoch
- λ=0.05，学习率10⁻⁶，使用AdamW优化器
- 在top-N ∈ {5,10,20,30,50}上做验证选最优

## 实验关键数据

### 主实验 — PAN-AP-2015数据集（macro-F1 / weighted-F1）

| 系统 | Openness | Consc. | Extrav. | Agree. | Neurot. |
|------|----------|--------|---------|--------|---------|
| Baseline-R (全部帖子) | 49.8/98.9 | 47.9/88.0 | 82.5/96.7 | 59.8/88.2 | 66.8/73.6 |
| Baseline-B (全部帖子) | 56.5/99.0 | 58.8/88.8 | 76.9/93.6 | 66.2/88.2 | 67.8/73.6 |
| ALL+CNet (全部帖子) | 49.8/98.9 | 47.0/70.5 | 48.4/92.1 | 52.5/75.8 | 42.7/57.0 |
| **RL-Profiler** | 47.7/94.6 | 44.6/63.9 | **57.0/92.3** | 43.1/70.8 | 39.3/47.0 |
| RND+CNet (随机选择) | 49.6/98.5 | 33.4/45.7 | 48.3/91.8 | 41.8/58.1 | 38.8/46.1 |

### 消融实验 — 各变体比较
- RL-Profiler vs ALL+CNet: 平均仅低1.8pp macro-F1，但帖子数从92.9降至~10条
- RL-Profiler vs RND+CNet: 平均高3.9pp macro-F1，且RL只用5条帖子 vs 随机用50条
- PMI+CNet和PT+CNet（仅统计/预训练）均不如完整RL训练

### 关键发现
- 用RL筛选仅~5条帖子，预测性能接近使用全部~93条帖子，推理时间降低76%（1.65s→0.38s）
- 在平衡数据增广实验中，RL过滤显著提升了预测准确率（说明相关性过滤在类平衡时更有优势）
- 纯统计方法（NPMI直接选择）不如RL训练的agent，说明RL确实学到了超越词频统计的选择策略
- 数据标签严重偏斜（如Openness: 119 high vs 1 low）限制了零样本方法的表现

## 亮点与洞察
- **问题定义巧妙**: 将"用哪些帖子做预测"建模为RL的选择问题，自然地利用了profile级标签作为弱监督
- **实用性强**: 推理时仅需对少量帖子调用LLM，大幅降低API成本和延迟
- **无需帖子级标注**: 通过RL奖励机制绕过了帖子级相关性标注的需求
- **可推广**: 方法不依赖特定任务，理论上可扩展到其他需从大量文本中筛选信息的场景

## 局限与展望
- 在原始数据上（标签极度偏斜）效果提升有限，零样本方法本身在极端偏斜场景下表现受限
- 与监督学习baseline（Ridge/BERT）相比macro-F1仍有15-19pp差距
- 固定使用Llama-2-13B作为CNet，未探索更强的LLM（如GPT-4）是否能进一步提升天花板
- 仅在英语Twitter数据上验证，跨语言/跨平台泛化能力未知
- Big Five各维度表现差异大，尤其对Neuroticism效果相对弱

## 相关工作与启发
- 与RAG方法的区别：RAG是通用检索，本方法是针对特定下游任务优化的过滤器
- 利用BFI-44量表项作为prompt中的特质描述，将心理学领域知识与NLP方法优雅结合
- 启发：在长文本/多文档输入场景中，先"筛"后"推"的两阶段Pipeline可能是处理context长度限制的通用范式

## 评分
⭐⭐⭐ (3.5/5)
- **新颖性**: ⭐⭐⭐⭐ — RL用于帖子相关性过滤的思路新颖，奖励函数设计合理
- **实验充分度**: ⭐⭐⭐ — 消融和对比较充分，但数据集单一且标签偏斜严重影响了结果说服力
- **写作质量**: ⭐⭐⭐⭐ — 方法描述清晰，实验分析有条理
- **价值**: ⭐⭐⭐ — 方法有实用价值，但受限于数据质量，实际提升幅度有限

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Prompt Tuning Decision Transformers with Structured and Scalable Bandits](../../NeurIPS2025/reinforcement_learning/prompt_tuning_decision_transformers_with_structured_and_scalable_bandits.md)
- [\[NeurIPS 2025\] Knowledge-based Visual Question Answer with Multimodal Processing, Retrieval and Filtering](../../NeurIPS2025/reinforcement_learning/knowledge-based_visual_question_answer_with_multimodal_processing_retrieval_and_.md)
- [\[ACL 2025\] Learning to Generate Structured Output with Schema Reinforcement Learning](learning_to_generate_structured_output_with_schema_reinforcement_learning.md)
- [\[AAAI 2026\] MARS: Multi-Agent Adaptive Reasoning with Socratic Guidance for Automated Prompt Optimization](../../AAAI2026/reinforcement_learning/mars_multi-agent_adaptive_reasoning_with_socratic_guidance_f.md)
- [\[ACL 2025\] TreeRL: LLM Reinforcement Learning with On-Policy Tree Search](treerl_tree_search_rl.md)

</div>

<!-- RELATED:END -->
