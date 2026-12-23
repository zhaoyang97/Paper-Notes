---
title: >-
  [论文解读] SCALE: Selective Resource Allocation for Overcoming Performance Bottlenecks in Mathematical Test-time Scaling
description: >-
  [AAAI 2026][LLM推理][测试时计算] 基于认知科学的双过程理论，提出SCALE框架将数学问题分解为子问题后按难度分配不同计算资源（System 1快速计算 vs System 2深度推理），在AIME25上将Qwen3-32B从57.50%提升至71.25%，同时比InftyThink节省33-53%的token。
tags:
  - "AAAI 2026"
  - "LLM推理"
  - "测试时计算"
  - "双过程理论"
  - "数学推理"
  - "资源分配"
  - "子问题分解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_reasoning/scale_selective_resource_allocation_for_overcoming_performance_bottlenecks_in_ma/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_reasoning/scale_selective_resource_allocation_for_overcoming_performance_bottlenecks_in_ma/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SCALE: Selective Resource Allocation for Overcoming Performance Bottlenecks in Mathematical Test-time Scaling

**会议**: AAAI 2026  
**arXiv**: [2512.00466](https://arxiv.org/abs/2512.00466)  
**代码**: [https://github.com/XiaoYang66/DualThinking](https://github.com/XiaoYang66/DualThinking)  
**领域**: LLM推理  
**关键词**: 测试时计算, 双过程理论, 数学推理, 资源分配, 子问题分解  
**网页版**: [https://papernotes.org/AAAI2026/llm_reasoning/scale_selective_resource_allocation_for_overcoming_performance_bottlenecks_in_ma/](https://papernotes.org/AAAI2026/llm_reasoning/scale_selective_resource_allocation_for_overcoming_performance_bottlenecks_in_ma/)  

## 一句话总结
基于认知科学的双过程理论，提出SCALE框架将数学问题分解为子问题后按难度分配不同计算资源（System 1快速计算 vs System 2深度推理），在AIME25上将Qwen3-32B从57.50%提升至71.25%，同时比InftyThink节省33-53%的token。

## 研究背景与动机

**领域现状**：测试时计算scaling（如多次采样投票、长CoT推理）已成为提升LLM数学推理的有效手段，但现有方法对所有子问题均匀分配计算资源。

**现有痛点**：均匀分配导致简单运算（如√16=4）浪费大量token做深度推理，而困难的代数推导却得不到足够的计算预算。这种"一视同仁"的策略是测试时scaling的根本瓶颈。

**核心矛盾**：增加总token预算收益递减，因为边际计算大部分浪费在简单步骤上。

**切入角度**：借鉴认知科学的双过程理论——人类用System 1处理简单直觉判断，用System 2处理需要深思的复杂问题。

**核心 idea**：细粒度子问题级的计算资源分配——简单问题快速答、困难问题深度想。

## 方法详解

### 整体框架
数学问题 → 问题分解为有序子问题 → 每个子问题评估难度 $d_i \in [0,1]$ → 根据阈值τ分配模式（System 1/2）→ 带上下文传播的顺序执行 → 汇总答案。

### 关键设计

1. **问题分解**:

    - 功能：将数学问题拆分为有明确逻辑依赖的子问题序列
    - 核心思路：生成多个分解方案，用LLM评比（正确性、清晰度、完整性、相关性）选最优

2. **难度评估**:

    - 功能：为每个子问题计算难度分数
    - 核心思路：$d_i \in [0,1]$，考虑计算复杂度、数学深度、推理步数、解的不确定性。使用累积上下文（原问题+所有前置解法）评估

3. **自适应模式选择**:

    - $d_i \leq \tau$：System 1——快速直接计算
    - $d_i > \tau$：System 2——逐步CoT深度推理
    - 最优τ=0.2，约75%子问题分配给System 2

4. **上下文传播**:

    - 功能：顺序执行子问题，后续子问题看到所有前置解法
    - 核心思路：$\mathbb{P}(\text{Answer}|P) = \prod_i P(\mathcal{S}(s_i) | C_i, s_i)$

### 损失函数 / 训练策略
- 推理框架无需训练，直接用现有推理模型
- 可用SCALE生成的推理轨迹作为合成数据微调非推理模型

## 实验关键数据

### 主实验

| 模型 | 基准 | SCALE | CoT基线 | 提升 | Token量 |
|------|------|-------|---------|------|---------|
| Qwen3-32B | AIME24 | **82.92%** | 73.33% | +9.59pp | 25,581 |
| Qwen3-32B | AIME25 | **71.25%** | 57.50% | +13.75pp | 26,643 |
| QwQ | AIME24 | **79.40%** | 75.00% | +4.40pp | 29,812 |
| QwQ | AIME25 | **70.21%** | 63.33% | +6.88pp | 33,965 |

微调非推理模型效果：Llama3.3-70B在AIME24上从24.58%→**63.51%** (+38.93pp)。

### 消融实验（τ敏感性，Qwen3-32B）

| τ值 | AIME24 | AIME25 | Hard% | 说明 |
|-----|--------|--------|-------|------|
| 0.2 | **78.75%** | **63.75%** | 75.6% | 最优：大部分子问题用System 2 |
| 0.4 | 73.33% | 55.66% | 51.7% | 下降明显 |
| 0.7 | 50.00% | 39.17% | 17.7% | 大部分用System 1，严重退化 |

### 关键发现
- **Token效率显著**：比InftyThink节省33-53%token同时精度更高
- **τ=0.2最优**：说明大部分数学推理子步骤确实需要深度思考，只有小部分可以快速跳过
- **合成数据有效**：用SCALE轨迹微调非推理模型提升巨大（+38.93pp），证明SCALE生成的推理过程质量高

## 亮点与洞察
- **双过程理论的实用化**：将认知科学概念通过子问题难度评估和模式切换落地为实际算法
- **Token效率与准确率的win-win**：不是简单的"用更多token换准确率"，而是"用更少token达到更高准确率"

## 局限与展望
- 问题分解和难度评估都依赖LLM自身能力，分解错误会级联传播
- 仅在数学竞赛题上验证，泛化到其他推理任务（如代码、逻辑）待确认
- τ需要根据任务和模型手动调节

## 相关工作与启发
- **vs Majority Voting**: MV是无差别地多次采样，SCALE是有策略地分配计算资源，2-3×更高效
- **vs InftyThink等长推理方法**: 这些方法增加总推理长度，SCALE在子问题粒度上精细分配

## 评分
- 新颖性: ⭐⭐⭐⭐ 双过程理论→子问题级资源分配的思路新颖且有理论基础
- 实验充分度: ⭐⭐⭐⭐⭐ AIME/AMC基准+多模型+消融+scaling分析+合成数据迁移
- 写作质量: ⭐⭐⭐⭐ 动机清晰，数据详实
- 价值: ⭐⭐⭐⭐⭐ 对测试时计算scaling有实用指导，代码和数据均开源

## 补充说明
- 该工作的方法论和实验设计对相关领域有参考价值
- 后续工作可在更多场景和更大规模上验证方法的泛化性和可扩展性
- 与近期相关工作的结合（如与 RL/MCTS/多模态方法的交叉）有潜在研究价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Linguistic Generalizability of Test-Time Scaling in Mathematical Reasoning](../../ACL2025/llm_reasoning/mclm_multilingual_test_time_scaling.md)
- [\[ACL 2025\] Is That Your Final Answer? Test-Time Scaling Improves Selective Question Answering](../../ACL2025/llm_reasoning/test_time_scaling_selective_qa.md)
- [\[ICLR 2026\] Best-of-∞: Asymptotic Performance of Test-Time LLM Ensembling](../../ICLR2026/llm_reasoning/best-of-infinity_asymptotic_performance_of_test-time_llm_ensembling.md)
- [\[ACL 2026\] Scaling Test-Time Compute to Achieve IOI Gold Medal with Open-Weight Models](../../ACL2026/llm_reasoning/scaling_test-time_compute_to_achieve_ioi_gold_medal_with_open-weight_models.md)
- [\[ACL 2026\] Parallel Test-Time Scaling for Latent Reasoning Models](../../ACL2026/llm_reasoning/parallel_test-time_scaling_for_latent_reasoning_models.md)

</div>

<!-- RELATED:END -->
