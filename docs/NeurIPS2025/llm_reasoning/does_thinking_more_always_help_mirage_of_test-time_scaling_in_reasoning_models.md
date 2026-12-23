---
title: >-
  [论文解读] Does Thinking More Always Help? Mirage of Test-Time Scaling in Reasoning Models
description: >-
  [NeurIPS 2025][LLM推理][测试时扩展] 通过系统实验揭示 LRM 测试时扩展（反复 "Wait" 提示延长推理）的性能呈先升后降的非单调趋势，用概率模型证明这种"提升"只是方差增大导致的海市蜃楼而非真正推理能力提升，并提出 parallel thinking 策略在相同 token 预算下准确率提升最高 22%。
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "测试时扩展"
  - "过度思考"
  - "并行推理"
  - "方差分析"
  - "Best-of-N"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/does_thinking_more_always_help_mirage_of_test-time_scaling_in_reasoning_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/does_thinking_more_always_help_mirage_of_test-time_scaling_in_reasoning_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Does Thinking More Always Help? Mirage of Test-Time Scaling in Reasoning Models

**会议**: NeurIPS 2025  
**arXiv**: [2506.04210](https://arxiv.org/abs/2506.04210)  
**代码**: 无  
**领域**: LLM推理  
**关键词**: 测试时扩展, 过度思考, 并行推理, 方差分析, Best-of-N  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/does_thinking_more_always_help_mirage_of_test-time_scaling_in_reasoning_models/](https://papernotes.org/NeurIPS2025/llm_reasoning/does_thinking_more_always_help_mirage_of_test-time_scaling_in_reasoning_models/)  

## 一句话总结

通过系统实验揭示 LRM 测试时扩展（反复 "Wait" 提示延长推理）的性能呈先升后降的非单调趋势，用概率模型证明这种"提升"只是方差增大导致的海市蜃楼而非真正推理能力提升，并提出 parallel thinking 策略在相同 token 预算下准确率提升最高 22%。

## 研究背景与动机

**领域现状**：大型推理模型（如 DeepSeek-R1、OpenAI o1）通过 RL 训练获得了强大的链式思维推理能力。近期研究（Muennighoff et al., 2025）发现在推理时通过追加 "Wait"、"Think more" 等提示来延长思考过程可以提升准确率，由此形成了"更多思考 = 更好推理"的普遍认知。

**现有痛点**：先前工作只展示了测试时扩展的收益部分，忽略了一个关键现象——当思考延长到一定程度后，性能开始下降。例如 GSM8K 上准确率从 87.3% 骤降至 70.3%（思考 token 从 1100 增至 15980）。这种非单调行为在多个模型和数据集上一致出现。

**核心矛盾**：延长思考到底是真的增强了推理能力，还是只是一种"错觉"？如果答案的方差随思考时间增加，那准确率的初始提升可能只是统计噪声的结果，而非推理质量的提升。

**本文目标** (a) 解释为什么延长思考的性能呈非单调趋势；(b) 在固定推理预算下提出更有效的测试时扩展策略。

**切入角度**：用一维高斯分布的概率框架建模——当采样分布方差增大时，与奖励分布的重叠先增后减，完美解释了观察到的非单调现象。然后通过测量模型输出的熵来实证验证方差确实随思考延长而增大。

**核心 idea**：测试时延长思考不是在改善推理，而是在增大输出方差——初始收益是海市蜃楼；相同预算下并行采样多条推理路径 + 多数投票是更优策略。

## 方法详解

### 整体框架

本文整体是"分析 + 方案"两部分。分析部分：设计两种测试时预算控制策略（Wait & Think More / Exact Thinking Tokens），在 3 个模型 × 3 个数据集上实验，揭示非单调趋势。然后用概率框架给出理论解释，并用熵测量实证验证。方案部分：提出 parallel thinking——将预算分配给 N 条并行推理路径，通过多数投票选答案。

### 关键设计

1. **两种测试时预算控制策略（TTBC）**

    - 功能：系统控制推理模型的思考长度，观察性能变化
    - 核心思路：
        - TTBC 1 (Wait & Think More)：每当模型尝试生成 `</think>` 结束思考时，压制它并追加 "Wait"，迫使模型继续推理。不限定 token 数，只控制 "Wait" 追加次数
        - TTBC 2 (Exact Thinking Tokens)：强制精确控制思考 token 数为 $t_{\text{exact}}$，在 [256, 512, 1024, 2048, 4096, 8192, 16384] 间变化
    - 设计动机：两种互补的控制方式确保发现的非单调趋势不是控制策略的产物

2. **概率框架——海市蜃楼效应的理论解释**

    - 功能：用简单的一维高斯模型解释为什么增大方差导致期望奖励先升后降
    - 核心思路：假设策略 $\pi(y|x) = \mathcal{N}(\mu_\pi, \sigma_\pi^2)$，奖励 $r(x,y) = \mathcal{N}(\mu_r, \sigma_r^2)$，期望奖励可以解析计算为 $\frac{1}{\sqrt{2\pi(\sigma_r^2 + \sigma_\pi^2)}} \cdot \exp\left(-\frac{(\mu_r - \mu_\pi)^2}{2(\sigma_r^2 + \sigma_\pi^2)}\right)$。增大 $\sigma_\pi^2$ 时存在两种对抗力：Coverage effect（方差小时增大方差使采样覆盖更多奖励峰值附近区域）vs Dilution effect（方差过大时概率质量分散到远离奖励峰值的区域）
    - 设计动机：需要解释为什么非单调趋势不意味着"适度延长推理是有益的"——初始收益来自随机性增大而非推理质量提升

3. **方差与熵的实证验证**

    - 功能：实际测量模型在不同思考长度下输出分布的熵
    - 核心思路：在每次追加 "Wait" 后，从模型采样多个答案，计算答案分布的熵 $\mathbb{E}[-\log \pi(y|z_{1:i}, x)]$。实验显示：GSM8K 上熵从 0.23（标准推理，385 token）增长到 2.79（6136 token），增幅 12 倍
    - 设计动机：验证理论预测——延长思考确实在增大输出方差，而非改善推理
    - 额外验证：将相同推理步骤重复拼接（而非继续推理），发现熵不增加——证明是"过度思考"而非简单的上下文长度增大导致方差增大

4. **Parallel Thinking（并行思考）**

    - 功能：在固定推理 token 预算 $B$ 下，生成 $N$ 条独立推理路径，通过多数投票选答案
    - 核心思路：生成 $N$ 条独立路径 $z^{(i)} \sim \pi(\cdot|x)$，满足 $\sum_{i=1}^N |z^{(i)}| \leq B$。每条路径生成答案 $y^{(i)}$，选择出现次数最多的答案 $y^{\text{best}} = \arg\max_y \sum_i \mathbb{I}[y^{(i)} = y]$
    - 设计动机：避免单条推理路径的方差爆炸。多条独立路径保持各自方差稳定，多数投票又能利用一致性筛选高质量答案。本质上是 Best-of-N 采样的推理版本
    - 与之前方法的区别：不需要额外的奖励模型或验证器，直接用自一致性（self-consistency）作为筛选标准

### 损失函数 / 训练策略

本文不涉及训练——纯粹是测试时策略。Parallel thinking 是一种推理时的资源分配方案。

## 实验关键数据

### 主实验

| 模型 | 数据集 | 标准思考 Acc | Wait 最佳 Acc | Wait 最差 Acc | Parallel Acc (16K) |
|------|--------|-------------|--------------|--------------|-------------------|
| Qwen-1.5B | GSM8K | 82.2% | 87.3% | 70.3% | 92.3% |
| Qwen-1.5B | MATH500 | 83.2% | ~84% | 78.3% | ~87% |
| Qwen-1.5B | AIME | ~23% | ~27% | ~17% | ~37% |
| Qwen-7B | GSM8K | ~93% | ~94% | ~89% | ~96% |
| Llama-8B | GSM8K | ~85% | ~87% | ~78% | ~93% |

### 16K 固定预算对比

| 策略 | GSM8K (1.5B) | MATH500 (1.5B) | AIME (1.5B) |
|------|-------------|----------------|-------------|
| Wait & Think More | ~70% | ~78% | ~17% |
| Exact Thinking | ~45% | ~55% | ~10% |
| Parallel Thinking | ~92% | ~87% | ~37% |
| 提升(vs Wait) | **+22%** | **+9%** | **+20%** |

### 关键发现

- **非单调趋势在所有设置下一致出现**：3 个模型 × 3 个数据集 × 2 种预算控制策略，无一例外
- **熵增长是指数级的**：GSM8K 上标准思考熵 0.23 → 延长后 2.79（12x），直接实证了方差爆炸
- **重复相同推理不增加熵**：证明是"过度思考"的内容多样性而非简单的上下文长度导致方差增大
- **Parallel thinking 在所有场景下优于 sequential**：在固定 16K 预算下比 Wait 策略高出 22%（GSM8K），且随预算增加单调提升
- **模型越小，overthinking 越严重**：1.5B 模型的性能下降幅度远大于 7B/8B

## 亮点与洞察

- **概率框架简洁但有力**：用一维高斯就解释了复杂的非单调现象，是理论与实验结合的典范。这个 Coverage vs Dilution 的对抗框架可以迁移到任何涉及"更多尝试是否一定更好"的问题（如搜索深度、采样温度选择等）
- **"海市蜃楼"这个概念定义得很好**：之前大家只看到 "Wait 提升准确率" 就下结论说延长思考有效，但本文指出这种提升来自方差增大覆盖了更多答案空间，而非推理能力增强。这是一个重要的认知纠偏
- **Parallel thinking 极其简单但有效**：不需要任何训练、不需要额外模型，只是把预算切分给多条独立推理路径 + 投票，就获得了巨大提升。实用价值很高
- **重复拼接实验是很聪明的控制实验**：优雅地区分了"上下文长度"和"过度思考"两个混淆因素

## 局限与展望

- 仅在中等规模模型（1.5B-8B）上实验，32B/70B 模型的行为可能不同（大模型可能有更强的自我修正能力）
- 理论分析基于一维高斯假设，真实的 LLM 输出分布远非高斯
- Parallel thinking 的投票策略非常简单（多数投票），使用更复杂的聚合策略（如加权投票、验证器辅助选择）可能进一步提升
- 未分析不同难度题目的最优并行路径数量——简单题可能 2 条路径就够，难题可能需要更多
- 在非数学任务（代码生成、逻辑推理、创意任务）上的适用性未验证

## 相关工作与启发

- **vs SBT（Self-Braking Tuning）**: SBT 通过训练让模型学会自主停止，而本文从不同角度论证了"延长思考的收益是幻觉"，两者结论互补。SBT 是训练时方案，parallel thinking 是推理时方案，可组合使用
- **vs L1（Length-Controlled Policy Optimization）**: L1 通过 RL 训练控制推理长度，本文不需要训练，直接在推理时通过并行采样解决问题
- **vs Best-of-N**: 本文的 parallel thinking 本质上是 Best-of-N 的自一致性版本（用多数投票代替奖励模型评分），避免了对额外 RM 的依赖

## 评分

- 新颖性: ⭐⭐⭐⭐ "测试时扩展是海市蜃楼"这个洞察非常有价值，概率解释精炼
- 实验充分度: ⭐⭐⭐⭐ 3模型×3数据集×多种控制策略，覆盖全面；但缺少大模型验证
- 写作质量: ⭐⭐⭐⭐⭐ 叙事线非常清晰，从现象到解释到方案层层推进
- 价值: ⭐⭐⭐⭐ 对推理模型社区的认知有重要纠偏作用，parallel thinking 实用且简单

## 核心问题

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Towards Thinking-Optimal Scaling of Test-Time Compute for LLM Reasoning](towards_thinking-optimal_scaling_of_test-time_compute_for_llm_reasoning.md)
- [\[NeurIPS 2025\] Provable Scaling Laws for the Test-Time Compute of Large Language Models](provable_scaling_laws_for_the_testtime_compute_of_large_lang.md)
- [\[NeurIPS 2025\] Atom of Thoughts for Markov LLM Test-Time Scaling](atom_of_thoughts_for_markov_llm_testtime_scaling.md)
- [\[NeurIPS 2025\] LIMOPro: Reasoning Refinement for Efficient and Effective Test-time Scaling](limopro_reasoning_refinement_for_efficient_and_effective_test-time_scaling.md)
- [\[NeurIPS 2025\] The Virtues of Brevity: Avoid Overthinking in Parallel Test-Time Reasoning](the_virtues_of_brevity_avoid_overthinking_in_parallel_test-time_reasoning.md)

</div>

<!-- RELATED:END -->
