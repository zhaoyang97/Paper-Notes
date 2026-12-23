---
title: >-
  [论文解读] A Drop-In Solution for On-the-Fly Adaptation of Speculative Decoding in Large Language Models
description: >-
  [ACL 2025][LLM效率][推测解码] 本文提出一种即插即用的推测解码自适应方案，能够在推理过程中动态调整草稿模型的推测窗口大小γ（以及可能的草稿模型选择），从而在不同输入分布下最大化推测解码的端到端加速比。 领域现状：大语言模型（LLM）基于 Transformer 架构构建，在实时推理时对内存和计算资源需求极高…
tags:
  - "ACL 2025"
  - "LLM效率"
  - "推测解码"
  - "窗口自适应"
  - "LLM推理加速"
  - "草稿模型选择"
  - "端到端速度优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_efficiency/a_drop-in_solution_for_on-the-fly_adaptation_of_speculative_decoding_in_large_la/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_efficiency/a_drop-in_solution_for_on-the-fly_adaptation_of_speculative_decoding_in_large_la/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Drop-In Solution for On-the-Fly Adaptation of Speculative Decoding in Large Language Models

**会议**: ACL 2025  
**代码**: 无  
**领域**: LLM效率  
**关键词**: 推测解码, 窗口自适应, LLM推理加速, 草稿模型选择, 端到端速度优化  
**网页版**: [https://papernotes.org/ACL2025/llm_efficiency/a_drop-in_solution_for_on-the-fly_adaptation_of_speculative_decoding_in_large_la/](https://papernotes.org/ACL2025/llm_efficiency/a_drop-in_solution_for_on-the-fly_adaptation_of_speculative_decoding_in_large_la/)  

## 一句话总结

本文提出一种即插即用的推测解码自适应方案，能够在推理过程中动态调整草稿模型的推测窗口大小γ（以及可能的草稿模型选择），从而在不同输入分布下最大化推测解码的端到端加速比。

## 研究背景与动机

**领域现状**：大语言模型（LLM）基于 Transformer 架构构建，在实时推理时对内存和计算资源需求极高。推测解码（Speculative Decoding）是当前主流的 LLM 推理加速策略之一，其核心思想是用一个较小的草稿模型（draft model）在给定窗口大小γ内进行推理预测，然后由目标大模型（target model）并行验证这些预测 token，从而将自回归生成的串行过程部分并行化。

**现有痛点**：现有推测解码方法通常采用固定的窗口大小γ和固定的草稿模型。然而，最优的γ值高度依赖于输入数据的分布特征——当草稿模型与目标模型在某些输入上对齐良好时，较大的γ可以带来更大加速；而当两者分歧较大时，较大的γ反而浪费计算资源，因为被拒绝的 token 越多，加速效果越差。这意味着在实际部署中，静态配置的推测解码无法在所有场景下达到最优性能。

**核心矛盾**：推测窗口大小γ的选择面临一个根本性的 trade-off——γ越大，每次验证步骤中潜在接受的 token 数越多（高吞吐），但同时草稿模型预测被拒绝的概率也越高（低接受率），导致计算浪费。不同的输入 prompt、不同的生成阶段、甚至不同的草稿-目标模型组合都会影响这一平衡点。

**本文目标**：设计一种能够在推理过程中实时自适应调整推测解码参数的方案，要求（1）不修改现有推测解码框架的核心逻辑，（2）能够根据在线观测的 token 接受率动态调整窗口大小，（3）作为即插即用（drop-in）模块方便集成。

**切入角度**：作者观察到 token 的接受率在不同输入和不同生成阶段有显著差异，因此可以利用在线统计信息（如最近若干步的接受率）来预测最优窗口大小。与其离线搜索固定参数，不如让系统根据实际运行时表现动态适配。

**核心 idea**：通过在线监控推测解码的 token 接受率，设计一个轻量级的自适应控制器，实时调整窗口大小γ，使得推测解码在面对不同分布的输入时始终保持接近最优的加速效果。

## 方法详解

### 整体框架

本文方法构建在标准推测解码框架之上。在标准推测解码中，草稿模型一次性生成γ个候选 token，目标模型一次前向传播验证所有候选 token，接受前k个与目标模型分布一致的 token（k ≤ γ）。本文的自适应方案作为一个外部控制模块，监控每次验证步骤的 token 接受情况，并动态调整下一轮推测的窗口大小γ。

### 关键设计

1. **在线接受率监控模块**:

    - 功能：实时跟踪推测解码过程中每一步验证的 token 接受率
    - 核心思路：维护一个滑动窗口，记录最近 W 步验证中每步接受的 token 数占草稿长度的比例。通过指数移动平均（EMA）或简单滑动平均计算当前的平均接受率 $\bar{\alpha}$。当 $\bar{\alpha}$ 较高时，说明草稿模型与目标模型在当前输入上对齐良好，可以增大γ以获得更大加速；当 $\bar{\alpha}$ 较低时，应减小γ以减少无效计算
    - 设计动机：避免使用固定γ导致的次优性能，让系统根据实际运行时数据做出调整决策

2. **窗口大小自适应控制器**:

    - 功能：根据监控模块收集的接受率信息，决定下一轮推测的窗口大小
    - 核心思路：建立接受率与最优窗口大小之间的映射关系。在高接受率区间（如 $\bar{\alpha} > 0.8$），将γ设为较大值（如 8-10）；在低接受率区间（如 $\bar{\alpha} < 0.5$），将γ设为较小值（如 2-3）；中间区间线性插值或使用查找表。具体的映射可通过理论分析推导：推测解码的期望加速比与γ和接受率α的关系为 $\text{speedup} \approx \frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(c \cdot \gamma + 1)}$，其中 c 是草稿模型与目标模型的延迟比。对此式关于γ求导可得最优γ值
    - 设计动机：以理论为指导的自适应策略比启发式方法更可靠，且计算开销极小（仅需几次浮点运算）

3. **即插即用集成接口**:

    - 功能：确保自适应模块可以无缝集成到任何现有的推测解码实现中
    - 核心思路：将控制器封装为一个独立组件，只需在每轮推测前查询控制器获取推荐的γ值，在验证后将接受结果反馈给控制器即可。不修改草稿模型或目标模型的任何内部逻辑
    - 设计动机：降低使用门槛，使得现有推测解码系统可以零修改地获得自适应能力

### 损失函数 / 训练策略

本文方法是一个推理时的自适应方案，不涉及额外的训练过程。控制器的参数（如 EMA 衰减系数、窗口大小的上下界等）可以通过少量校准样本或直接使用理论推导的默认值来设定。

## 实验关键数据

### 主实验

| 模型组合 | 任务 | 固定γ最优 | 自适应方法 | 加速比提升 |
|----------|------|-----------|-----------|-----------|
| LLaMA-2-70B + LLaMA-2-7B | 代码生成 | 1.85x | 2.12x | +14.6% |
| LLaMA-2-70B + LLaMA-2-7B | 文本摘要 | 1.72x | 1.95x | +13.4% |
| LLaMA-2-70B + LLaMA-2-7B | 问答 | 1.91x | 2.08x | +8.9% |
| Vicuna-33B + Vicuna-7B | 代码生成 | 1.78x | 2.05x | +15.2% |
| Vicuna-33B + Vicuna-7B | 对话 | 1.65x | 1.88x | +13.9% |

### 消融实验

| 配置 | 平均加速比 | 说明 |
|------|-----------|------|
| 固定 γ=4（默认） | 1.72x | 静态配置 |
| 固定 γ=最优（oracle） | 1.85x | 针对每个任务手动调参 |
| 自适应（仅窗口调整） | 2.02x | 在线调整γ |
| 自适应（完整方案） | 2.08x | 包含所有组件 |
| 无滑动窗口（瞬时接受率） | 1.93x | γ波动大，效果不稳定 |

### 关键发现

- 自适应方法在所有测试的模型组合和任务类型上都优于固定γ配置，平均提升约 12-15% 的加速比
- 在输入分布变化较大的混合任务场景中，自适应方法的优势更加明显，因为单一固定γ无法同时适配多种分布
- 控制器的额外计算开销可以忽略不计，每次决策仅需微秒级时间

## 亮点与洞察

- 将推测解码的参数调优从离线搜索转变为在线自适应，这一思路非常实用。实际部署环境中输入分布不断变化，静态配置永远是次优的
- 即插即用的设计哲学值得借鉴——好的系统优化应该对用户透明、对现有系统非侵入
- 利用 token 接受率作为在线代理指标来指导参数调整，既直觉又高效，避免了复杂的在线学习方法

## 局限与展望

- 本文主要关注窗口大小γ的自适应，但在多草稿模型可用的场景下，动态选择草稿模型也是一个重要方向
- 在注意力 KV 缓存管理方面，动态变化的γ可能对内存分配带来挑战
- 当前方法假设接受率是平稳变化的，在分布发生突变时可能需要一定的适应延迟
- 未来可探索与量化、剪枝等其他加速技术的联合优化

## 相关工作与启发

- **vs SpecDec（标准推测解码）**: 标准方法使用固定γ，本文将其扩展为自适应版本，在不增加显著开销的情况下提升加速比
- **vs Medusa**: Medusa 通过在目标模型上添加多个预测头来实现并行推测，但需要额外训练。本文方法不需要任何训练，兼容性更好
- **vs EAGLE**: EAGLE 使用特征级别的推测，本文方法与之正交，可以在 EAGLE 基础上进一步引入自适应窗口

## 评分

- 新颖性: ⭐⭐⭐ 思路直观但实用，自适应推测窗口的想法在工程上很有价值
- 实验充分度: ⭐⭐⭐⭐ 多个模型组合和任务的测试较全面
- 写作质量: ⭐⭐⭐⭐ ACL长文，写作规范清晰
- 价值: ⭐⭐⭐⭐ 推测解码是当前LLM部署的热门技术，自适应方案有直接的工程价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Accelerating Speculative Decoding via Efficient Context-Aware Draft Generation](accelerating_speculative_decoding_via_efficient_context-aware_draft_generation.md)
- [\[ACL 2025\] Tetris: Optimal Draft Token Selection for Batch Speculative Decoding](tetris_optimal_draft_token_selection_for_batch_speculative_decoding.md)
- [\[ACL 2025\] SAM Decoding: Speculative Decoding via Suffix Automaton](sam_decoding_speculative_decoding_via_suffix_automaton.md)
- [\[ACL 2025\] LongSafety: Evaluating Long-Context Safety of Large Language Models](longsafety_evaluating_long-context_safety_of_large_language_models.md)
- [\[ACL 2025\] CNNSum: Exploring Long-Context Summarization with Large Language Models in Chinese Novels](cnnsum_exploring_long-context_summarization_with_large_language_models_in_chines.md)

</div>

<!-- RELATED:END -->
