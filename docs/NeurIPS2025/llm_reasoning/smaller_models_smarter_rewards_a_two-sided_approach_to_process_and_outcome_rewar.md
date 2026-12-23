---
title: >-
  [论文解读] Smaller Models, Smarter Rewards: A Two-Sided Approach to Process and Outcome Rewards
description: >-
  [NeurIPS 2025 (Workshop: Foundations of Reasoning in Language Models)][LLM推理][奖励模型] 将 Phi-4 系列小模型（3.8B/14B）的最后一层替换为回归头并微调，使其同时具备 ORM（结果奖励）和 PRM（过程奖励）能力，在代码生成任务上通过选择最优 rollout 实现 20%+ 的 pass@k 提升。
tags:
  - "NeurIPS 2025 (Workshop: Foundations of Reasoning in Language Models)"
  - "LLM推理"
  - "奖励模型"
  - "过程奖励"
  - "结果奖励"
  - "代码生成"
  - "小模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/smaller_models_smarter_rewards_a_two-sided_approach_to_process_and_outcome_rewar/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/smaller_models_smarter_rewards_a_two-sided_approach_to_process_and_outcome_rewar/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Smaller Models, Smarter Rewards: A Two-Sided Approach to Process and Outcome Rewards

**会议**: NeurIPS 2025 (Workshop: Foundations of Reasoning in Language Models)  
**arXiv**: [2510.23083](https://arxiv.org/abs/2510.23083)  
**代码**: 无  
**领域**: LLM推理  
**关键词**: 奖励模型, 过程奖励, 结果奖励, 代码生成, 小模型  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/smaller_models_smarter_rewards_a_two-sided_approach_to_process_and_outcome_rewar/](https://papernotes.org/NeurIPS2025/llm_reasoning/smaller_models_smarter_rewards_a_two-sided_approach_to_process_and_outcome_rewar/)  

## 一句话总结
将 Phi-4 系列小模型（3.8B/14B）的最后一层替换为回归头并微调，使其同时具备 ORM（结果奖励）和 PRM（过程奖励）能力，在代码生成任务上通过选择最优 rollout 实现 20%+ 的 pass@k 提升。

## 研究背景与动机

**领域现状**：推理模型（o1、R1）通过长链 CoT 提升推理能力，训练过程依赖奖励模型来区分好的和坏的推理轨迹。奖励模型分两类：ORM（只看最终结果打分）和 PRM（对中间步骤逐步打分）。

**现有痛点**：ORM 信号稀疏、信度分配延迟——只在最后给一个分数，无法指导中间步骤的搜索；PRM 需要昂贵的中间步骤标注（通常需人工）。此外，现有奖励模型通常基于大模型（数百亿参数），部署成本高。

**核心矛盾**：能否用小模型（<15B）同时实现 ORM 和 PRM 的功能？即一个模型既能评判完整 rollout 的正确性，又能在生成过程中估计中间状态的成功概率？

**本文目标**：验证 Phi-4 家族的小 LM 能否通过简单的架构改造（回归头替换 + SFT）成为有效的奖励模型，且能同时服务于 ORM 和 PRM 两种角色。

**切入角度**：用 forking tokens 策略构建训练数据——在生成过程中找到概率最低的"分叉点"token，从这些位置分支生成多条 rollout，用测试用例判断正误，以此获得 token 级别的状态价值标签。

**核心 idea**：用 Phi-4 的解码器架构 + 回归头 + sigmoid，在代码生成的分叉点数据上训练，让小模型学会估计每个 token 位置的成功概率。

## 方法详解

### 整体框架

输入是一个编程问题和（部分）生成的代码，输出是每个 token 位置的成功概率估计 $v_i = \mathbb{E}[J(\mathcal{G}(s_1, ..., s_i))]$，即从当前前缀继续采样能得到正确答案的概率。模型既可以对完整 rollout 打分（ORM），也可以对生成过程中的中间状态打分（PRM）。

### 关键设计

1. **Forking Tokens 数据构造**:

    - 功能：从 APPS 编程数据集生成带标签的训练数据
    - 核心思路：用 Phi-4-mini 为每个问题生成一条主 rollout，找到概率最低的 6 个 token 位置（"forking tokens"），在每个位置分支生成 6 条新 rollout，共 36 条/问题。用测试用例执行判断正误
    - 设计动机：低概率 token 是推理的关键决策点——要么是真正有多种可行路径的歧义点，要么是模型犯错的位置。从这里分支能产生多样化的正误样本，比随机独立采样更有信息量

2. **Value Head 架构**:

    - 功能：将预训练 LM 改造为逐 token 的价值估计器
    - 核心思路：去掉原始分类头（next-token prediction），替换为单输出的线性回归层 + sigmoid，用 BCE loss 训练。只微调最后 12 层 + 回归头
    - 设计动机：decoder-only 架构天然具备因果约束——每个位置的预测只基于之前的 token，恰好满足状态价值估计的需求

3. **平衡数据集策略**:

    - 功能：对每个问题分别做过采样，使正误 rollout 数量平衡
    - 核心思路：原始数据中每个问题的正误比例不同（与问题难度相关），不平衡可能让模型学到"问题难度"这个 shortcut 而非真正判断代码质量
    - 设计动机：防止模型仅通过问题描述的浅层特征（长度、复杂度等）预测正误，迫使其真正关注推理/代码内容

### 训练策略
- 模型：Phi-4-mini (3.8B) 和 Phi-4 (14B)
- 仅训练 2 个 epoch，学习率 $1 \times 10^{-4}$，BCE loss
- 训练集 3984 个问题（约 11 万条 rollout），测试集 465 个问题

## 实验关键数据

### 主实验（ORM 能力 — 选择最优 rollout）

| 指标 | Baseline | 3.8B 最佳 | 14B 最佳 | 提升 |
|------|----------|-----------|----------|------|
| Pass@1 (best 1 of 3) | 45% | 52% | **55%** | +22.2% |
| Pass@3 (best 3 of 10) | 65% | 73% | **78%** | +20.0% |

### 分类准确率对比

| 配置 | 3.8B balanced | 14B balanced | 14B imbalanced |
|------|---------------|--------------|----------------|
| 整体准确率（balanced test） | 55.3% | **65.8%** | 60.5% |
| 预测正确→真正确 | 58.5% | **67.3%** | 60.1% |
| 预测错误→真错误 | 53.9% | **64.5%** | 60.9% |

### 关键发现
- **模型规模很关键**：14B 在所有指标上大幅领先 3.8B，说明奖励建模对模型容量有较高要求
- **平衡训练有帮助**：balanced 训练在 balanced 测试集上明显更好（65.8% vs 60.5%），但在 rollout 排序任务上差距缩小
- **PRM 能力**：模型需要看到约 50% 的代码 token 后才开始优于随机猜测，说明它能检测代码中的错误但可能无法判断推理步骤的质量
- **信心随生成进展**：在正确 rollout 上，模型的成功概率估计随 token 增加而逐步上升，与 ground truth 趋势一致

## 亮点与洞察
- **极简架构改造**：只需替换最后一层 + 微调最后 12 层，就能把通用 LM 变成 ORM+PRM 双用奖励模型，训练仅需 2 个 epoch
- **Forking tokens 数据构造**：利用模型自身的 token 概率找到关键决策点来构建分支数据，比随机采样更高效
- **小模型可用**：14B 的 Phi-4 就能做到有意义的奖励建模，为低成本部署奖励模型提供了证据

## 局限与展望
- **数据规模受限**：每个问题 36 条 rollout 仍然稀疏，ground truth 状态价值是近似的；更大 branching factor 的效果未探索
- **Cold start 问题**：当前方法需要从一条主 rollout 分支，如果模型对某问题完全无法生成正确解，该问题就被排除
- **仅在 APPS 上评估**：没有在数学推理等其他任务上验证，泛化性未知
- **PRM 能力有限**：需要 50% token 才有效，对早期引导（如 tree search 中的早期剪枝）作用有限
- **分布偏移问题**：训练时用 base policy 的 rollout，但实际 post-training 后策略会变化，value 估计可能不准

## 相关工作与启发
- **vs OVM (Yu et al.)**: OVM 也用 decoder-based 价值模型，但在数学任务上评估且用句子级粒度；本文用 token 级粒度在代码任务上，并深入分析了 PRM 能力
- **vs Lightman et al.**: 他们发现 PRM 优于 ORM，但其 ORM 不评估中间步骤；本文的 value head 方法天然具备中间步骤评估能力
- **vs PRIME**: PRIME 用 LLM-as-judge（隐式奖励模型）绕过 PRM 标注成本；本文通过 forking tokens + 测试用例自动获取标签，但仅限于可执行代码

## 评分
- 新颖性: ⭐⭐⭐⭐ 架构设计（value head）不算新，但 forking tokens 数据构造和同时作为 ORM+PRM 的视角有一定新意
- 实验充分度: ⭐⭐⭐⭐ 分析详尽（balanced/imbalanced、ORM/PRM、per-percentile），但仅一个数据集、两个模型规模，缺乏与其他奖励模型方法的直接对比
- 写作质量: ⭐⭐⭐⭐⭐ 论文思路清晰，符号定义规范，研究问题（RQ1/RQ2）组织合理
- 价值: ⭐⭐⭐⭐ Workshop paper，验证了小模型做奖励模型的可行性，但整体贡献偏实验性，深度和广度有限

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Process Reward Models Meet Planning: Generating Precise and Scalable Datasets for Step-Level Rewards](../../ACL2026/llm_reasoning/process_reward_models_meet_planning_generating_precise_and_scalable_datasets_for.md)
- [\[ICML 2026\] Verifying Meta-Awareness via Predictive Rewards in Reasoning Models](../../ICML2026/llm_reasoning/verifying_meta-awareness_via_predictive_rewards_in_reasoning_models.md)
- [\[ACL 2026\] HISR: Hindsight Information Modulated Segmental Process Rewards for Multi-turn Agentic Reinforcement Learning](../../ACL2026/llm_reasoning/hisr_hindsight_information_modulated_segmental_process_rewards_for_multi-turn_ag.md)
- [\[ICML 2026\] Prioritize the Process, Not Just the Outcome: Rewarding Latent Thought Trajectories Improves Reasoning in Looped Language Models](../../ICML2026/llm_reasoning/prioritize_the_process_not_just_the_outcome_rewarding_latent_thought_trajectorie.md)
- [\[ICLR 2026\] Overthinking Reduction with Decoupled Rewards and Curriculum Data Scheduling](../../ICLR2026/llm_reasoning/overthinking_reduction_with_decoupled_rewards_and_curriculum_data_scheduling.md)

</div>

<!-- RELATED:END -->
