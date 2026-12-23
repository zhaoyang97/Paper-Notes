---
title: >-
  [论文解读] Segment Policy Optimization: Effective Segment-Level Credit Assignment in RL for Large Language Models
description: >-
  [NeurIPS 2025][LLM推理][信用分配] 提出SPO框架，采用段级（而非令牌级或轨迹级）的advantage估计，通过新颖的蒙特卡洛方法和树形采样，在短CoT和长CoT场景下分别超越PPO和GRPO 6-12和7-11个百分点。 PPO的局限： Token级advantage需要不稳定的critic模型…
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "信用分配"
  - "段级advantages"
  - "蒙特卡洛估计"
  - "树形采样"
  - "PPO改进"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/segment_policy_optimization_effective_segment-level_credit_assignment_in_rl_for_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/segment_policy_optimization_effective_segment-level_credit_assignment_in_rl_for_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Segment Policy Optimization: Effective Segment-Level Credit Assignment in RL for Large Language Models

**会议**: NeurIPS 2025  
**arXiv**: [2505.23564](https://arxiv.org/abs/2505.23564)  
**代码**: [GitHub](https://github.com/AIFrameResearch/SPO)  
**领域**: LLM推理  
**关键词**: 信用分配, 段级advantages, 蒙特卡洛估计, 树形采样, PPO改进  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/segment_policy_optimization_effective_segment-level_credit_assignment_in_rl_for_/](https://papernotes.org/NeurIPS2025/llm_reasoning/segment_policy_optimization_effective_segment-level_credit_assignment_in_rl_for_/)  

## 一句话总结
提出SPO框架，采用段级（而非令牌级或轨迹级）的advantage估计，通过新颖的蒙特卡洛方法和树形采样，在短CoT和长CoT场景下分别超越PPO和GRPO 6-12和7-11个百分点。

## 研究背景与动机
**PPO的局限**: Token级advantage需要不稳定的critic模型，估计不准确

**GRPO的局限**: 轨迹级advantage过粗糙，所有token共享一个reward（缺乏细粒度反馈）

**信用分配挑战**: 长序列的稀疏、延迟奖励难以精确分配

**研究机会**: 在token和轨迹之间找到平衡，利用MC估计避免critic

## 方法详解

### 整体框架
SPO采用三层架构，每层支持多种实现：

1. **灵活的段划分**
2. **段级advantage估计**
3. **基于段advantage的策略优化**

### 关键设计

**SPO-Chain (短CoT场景)**:

1. **自适应cutpoint划分**: 

    - 识别低概率token（p_θ(y_t|s_t) < ρ）作为cutpoint
    - 优化问题：min ∑_k |U_θ ∩ [t_k, t_{k+1})|^2
    - 解：各段包含相同数目的cutpoint

2. **链式MC advantage估计**:

    - 在每个段边界采样N条轨迹
    - V̂(s_{t_k}) = (1/N)∑_j R(x, [y_<t_k, τ_{t_k}^(j)])
    - Â_k^seg = V̂(s_{t_{k+1}}) - V̂(s_{t_k})

3. **概率掩码优化**:

    - 只在低概率token处分配advantage（M_t = 1 if π(y_t) < ρ）
    - 保证Z = ∑ M_t作为归一化

**SPO-Tree (长CoT场景)**:

1. **固定令牌计数划分**: 每K个令牌为一个段

2. **树形MC advantage估计**:

    - 构造树形结构，公共前缀共享
    - 叶子节点：v = R(x, hist)
    - 内部节点：v = (1/|Ch|)∑ v(child)
    - Advantage：相对于siblings的标准化差异

3. **样本高效**: 

    - 树形结构实现多层次采样复用
    - 每个节点可作为训练样本
    - 显著降低采样成本

## 实验关键数据

### SPO-Chain在GSM8K上的性能

| 方法 | 准确度 | 相对改进 | 关键指标 |
|-----|--------|---------|---------|
| RestEM | 45.2% | - | baseline |
| DPO | 47.8% | +2.6% | 基础DPO |
| PPO | 45.7% | baseline | token级 |
| GRPO | 44.6% | -1.1% | 轨迹级 |
| VinePPO | 50.2% | +4.5% | 前作 |
| **SPO-Chain** | **56.7%** | **+11.0%** | **最佳** |

### SPO-Tree在MATH500上的性能 (表1)

| 上下文 | Base | GRPO | SPO-Tree | 改进 |
|-------|------|------|----------|------|
| **2K** | 56.6% | 62.0% | **73.6%** | **+11.6%** |
| **4K** | 74.0% | 75.2% | **82.8%** | **+7.6%** |
| **32K** | 83.8% | 84.0% | **84.8%** | +0.8% |

### 与竞争方法对比 (表1下)

| 方法 | MATH500-2K | MATH500-4K | AIME24-2K | AIME24-4K |
|-----|-----------|-----------|----------|----------|
| Base (DeepSeek-1.5B) | 56.6% | 74.0% | 6.7% | 16.7% |
| GRPO | 62.0% | 75.2% | 3.3% | 20.0% |
| **SPO-Tree** | **73.6%** | **82.8%** | **10.0%** | **20.0%** |
| DeepScaleR* | 53.8% | 74.4% | 0% | 16.7% |
| STILL-3* | 66.2% | 79.4% | 6.7% | 13.3% |

### 段划分粒度影响 (图4a)

| Interval | 墙钟时间准确度 | 最终准确度 | 最优性 |
|---------|-----------|--------|--------|
| interval=2 | 54.8% | **55.9%** | 精细但低效 |
| interval=5 | **55.6%** | 55.7% | **最优** |
| interval=100 | 45.2% | 42.1% | 过粗 |

### 树结构对比 (图5b)

| 树结构 | GSM8K准确度 | 收敛速度 | 内存 |
|-------|-----------|--------|------|
| 4-4-4 | 55.0% | 快 | 低 |
| **6-6-6** | **56.7%** | 中 | **平衡** |
| 8-8-8 | 56.5% | 慢 | 高 |

## 亮点与洞察
1. **信用分配的黄金分割**: 段级既细于轨迹，又粗于token，平衡了准确性和稳定性
2. **无批评者MC估计**: 基于蒙特卡洛避免critic模型的不稳定，利用稀疏奖励方差有界（≤0.25）
3. **树形采样创新**: 多层次结构实现样本复用，大幅提升效率
4. **显著性能提升**: +11% GSM8K, +11.6% MATH500(@2K)，是当前最强结果

## 局限性
1. **超参敏感**: 段数K、MC采样数N、概率阈值ρ都需调优
2. **长序列限制**: 当前在最多4K上下文评估，32K上改进缩小
3. **任务局限**: 主要在数学任务评估，代码生成等领域未测试
4. **计算成本**: 树形构造和MC采样仍有成本，绝对推理时间未详细分析

## 相关工作
- **信用分配**: GAE、TD-lambda、Critic模型
- **RL for LLM**: PPO、GRPO、VinePPO
- **蒙特卡洛方法**: MC树搜索、AlphaGo
- **推理模型**: DeepSeek-R1、o1、OpenAI-o1

## 评分
⭐⭐⭐⭐⭐

---

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning](stop_summation_minform_credit_assignment_is_all_process_rewa.md)
- [\[NeurIPS 2025\] RealMath: A Continuous Benchmark for Evaluating Language Models on Research-Level Mathematics](realmath_a_continuous_benchmark_for_evaluating_language_models_on_research-level.md)
- [\[ICLR 2026\] Segment-Level Attribution for Selective Learning of Long Reasoning Traces](../../ICLR2026/llm_reasoning/segment-level_attribution_for_selective_learning_of_long_reasoning_traces.md)
- [\[NeurIPS 2025\] DisCO: Reinforcing Large Reasoning Models with Discriminative Constrained Optimization](disco_reinforcing_large_reasoning_models_with_discriminative_constrained_optimiz.md)
- [\[NeurIPS 2025\] ProofSketch: Efficient Verified Reasoning for Large Language Models](proofsketch_efficient_verified_reasoning_for_large_language_models.md)

</div>

<!-- RELATED:END -->
