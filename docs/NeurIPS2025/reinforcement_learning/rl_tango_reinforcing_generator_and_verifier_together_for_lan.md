---
title: >-
  [论文解读] RL Tango: Reinforcing Generator and Verifier Together for Language Reasoning
description: >-
  [NeurIPS 2025][强化学习][生成器-验证器协同训练] Tango 提出一种交替 RL 训练生成器和验证器的框架——验证器是生成式过程级 LLM（用自然语言逐步评判），仅用结果级正确性奖励训练（无需步骤标注），通过与生成器的共进化相互增强——在 7B/8B 级别模型上达到SOTA，AIME 2025 准确率相对 vanilla GRPO 提升 100%。
tags:
  - "NeurIPS 2025"
  - "强化学习"
  - "生成器-验证器协同训练"
  - "过程奖励"
  - "共进化"
  - "生成式验证器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/reinforcement_learning/rl_tango_reinforcing_generator_and_verifier_together_for_lan/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/reinforcement_learning/rl_tango_reinforcing_generator_and_verifier_together_for_lan/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RL Tango: Reinforcing Generator and Verifier Together for Language Reasoning

**会议**: NeurIPS 2025  
**arXiv**: [2505.15034](https://arxiv.org/abs/2505.15034)  
**代码**: [github.com/kaiwenzha/rl-tango](https://github.com/kaiwenzha/rl-tango)  
**领域**: 强化学习  
**关键词**: 生成器-验证器协同训练, 过程奖励, 强化学习, 共进化, 生成式验证器  
**网页版**: [https://papernotes.org/NeurIPS2025/reinforcement_learning/rl_tango_reinforcing_generator_and_verifier_together_for_lan/](https://papernotes.org/NeurIPS2025/reinforcement_learning/rl_tango_reinforcing_generator_and_verifier_together_for_lan/)  

## 一句话总结
Tango 提出一种交替 RL 训练生成器和验证器的框架——验证器是生成式过程级 LLM（用自然语言逐步评判），仅用结果级正确性奖励训练（无需步骤标注），通过与生成器的共进化相互增强——在 7B/8B 级别模型上达到SOTA，AIME 2025 准确率相对 vanilla GRPO 提升 100%。

## 研究背景与动机

**领域现状**：LLM 推理的 RL 后训练范式中，生成器作为策略，验证器（奖励模型）提供反馈。但现有方法的验证器通常是固定的（规则或冻结预训练模型），或通过 SFT 判别式训练。

**现有痛点**：(1) 固定验证器容易被 reward hacking——生成器分布偏移后奖励失准；(2) SFT 训练的判别式 PRM 产生确定性奖励，脆弱且泛化差；(3) PRIME 虽然联合训练但其 PRM 仍是 logit-based + SFT 训练，未根本解决上述问题。

**核心矛盾**：有效的共进化需要生成器和验证器都足够强——如果验证器太弱或静态，它会限制生成器的提升上限。

**本文目标** 如何让生成器和验证器真正共同进化、相互增强？

**切入角度**：(1) 验证器也用 RL 训练（而非 SFT），获得更强推理能力；(2) 验证器是生成式的（输出自然语言评判而非隐式 logit），引入随机性抵抗 reward hacking；(3) 交替训练实现共进化。

**核心 idea**：用 RL 训练一个生成式过程级验证器，与生成器交替共进化——验证器越来越准 → 生成器推理越来越好 → 生成器输出更多样 → 验证器学到更强泛化。

## 方法详解

### 整体框架
交替训练：每 $N_g=3$ 步训练生成器、$N_v=1$ 步训练验证器。生成器接收outcome-level + step-level两级优势信号，验证器仅接收outcome-level正确性奖励。验证器先预热 40 步学习格式。

### 关键设计

1. **生成式过程级验证器**:

    - 功能：以自然语言逐步评判生成器的推理过程
    - 核心思路：给定问题 $\mathbf{x}$ 和生成器解答 $\mathbf{o}^g$，验证器生成评判 $\mathbf{o}^v$，包含 $K$ 个 step-level 判断 $y_{\text{step},k} \in \{-1, 1\}$ 和最终判断 $y_{\text{final}} \in \{0, 1\}$
    - 设计动机：(1) 生成式（vs 判别式）引入采样随机性，减少 reward hacking；(2) 自然语言推理式评判（vs logit 分数）让验证器能做深层推理；(3) 输出文本可解释

2. **两级优势融合**:

    - 功能：生成器同时利用 outcome-level 和 step-level 优势
    - 核心思路：分别计算两级优势然后加权融合 $\hat{A}_{g,t}^i = (1-\alpha)\hat{A}_{g,\text{out},t}^i + \alpha\hat{A}_{g,\text{step},t}^i$，步骤级优势用**后续步骤奖励的累积**作为 token-level advantage
    - 设计动机：独立归一化再融合（而非先合并奖励再归一化）——避免尺度不匹配导致的训练不稳定。$\alpha$ 用指数衰减：早期强调步骤级探索，后期转向 outcome 稳定收敛

3. **类别感知重加权（验证器训练）**:

    - 功能：解决验证器训练初期的类别不平衡
    - 核心思路：生成器早期大多数回答错误 → 验证器主要见到负样本 → 容易崩溃为总是预测"错误"。通过类别感知缩放因子 $s^+, s^-$（与正/负样本数的平方根成反比）加权优势，放大少数类信号
    - 设计动机：使用 EMA 平滑更新平衡系数，确保训练全程稳定

### 损失函数 / 训练策略
生成器：标准 GRPO/RLOO/REINFORCE++ + 两级优势。验证器：GRPO + 类别感知重加权 + outcome-level 正确性奖励 + 格式奖励。基座模型：Qwen2.5-Math-7B（生成器）+ Qwen2.5-7B（验证器）。

## 实验关键数据

### 主实验

**Tango vs Vanilla RL（GRPO, 200步）**

| 方法 | MATH500 | AIME24 | AIME25 | AMC23 | 数学平均 | OOD平均 |
|------|---------|--------|--------|-------|---------|--------|
| SFT only | 66.6 | 3.3 | 3.3 | 27.5 | 25.8 | 52.8 |
| GRPO | 74.6 | 13.3 | 10.0 | 50.0 | 37.0 | 57.6 |
| **GRPO + Tango** | **81.4** | **20.0** | **20.0** | **65.0** | **46.1** | **61.1** |

**SOTA 对比（7B/8B 级别）**

| 模型 | AIME24 | AIME25 | AMC23 | 数学平均 |
|------|--------|--------|-------|---------|
| PRIME-7B | 26.7 | 13.3 | 60.0 | 44.8 |
| rStar-Math-7B | 26.7 | - | 47.5 | - |
| **Tango-Qwen-7B** | **26.7** | **23.3** | **70.0** | **49.5** |

### 消融实验

| 配置 | 生成器准确率 | 验证器 step F1 | 说明 |
|------|-----------|-------------|------|
| Tango（完整） | **最高** | **持续改善** | 共进化 |
| 固定生成器 | - | 先升后平台 | 停滞于静态分布 |
| 固定验证器 | 前20步停滞 | 不变 | 错误反馈阻碍早期学习 |

### 关键发现
- **AIME 2025 上翻倍**：GRPO + Tango (20.0%) vs vanilla GRPO (10.0%)——在最难的竞赛数学上提升最大
- **训练效率提升 3.3×**：Tango 在 60 步达到 vanilla GRPO 200 步的水平
- **验证器 ProcessBench SOTA**：在 OlympiadBench 和 Omni-MATH 最难子集上超越 72B 模型（从 7B base 训练）
- **无需步骤标注**：验证器仅用 outcome 级奖励训练，但逐渐学会准确的 step-level 判断
- **跨模型泛化**：在 Llama-3.1-8B 上同样有效

## 亮点与洞察
- **验证器用 RL 训练而非 SFT 是范式创新**：这对应着 "SFT memorizes, RL generalizes" 的洞察——RL 训练的验证器泛化更好、推理更强
- **共进化的正反馈循环设计巧妙**：生成器产生更多样输出 → 验证器学到更鲁棒的判断 → 验证器给出更准确奖励 → 生成器推理更强
- **类别感知重加权解决实际训练崩溃问题**：这是一个在实践中非常重要的工程发现

## 局限与展望
- 验证器需要额外的训练计算（约 1/3 的训练步骤用于验证器）
- 验证器预热阶段（40步）需要仔细调参
- $\alpha$ 的衰减调度对结果有较大影响
- 目前验证器无法单独用于 Best-of-N 推理时缩放（论文未评估此场景）

## 相关工作与启发
- **vs PRIME**: PRIME 也联合训练但验证器用 SFT + logit-based，Tango 用 RL + 生成式。Tango 在所有 benchmark 上一致超越 PRIME
- **vs GenPRM / Think-PRM**: 这些是 SFT 训练的生成式 PRM，Tango 首次用 RL 训练生成式 PRM 并与生成器共进化
- **vs vanilla GRPO/RLOO**: Tango 在三种 RL 算法上都带来 25%+ 的数学推理提升和 7%+ 的 OOD 提升

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次用 RL 训练生成式过程验证器并与生成器共进化，设计完整且合理
- 实验充分度: ⭐⭐⭐⭐⭐ 5 数学 + 4 OOD + ProcessBench + 3 种 RL 算法 + 消融 + Llama 验证
- 写作质量: ⭐⭐⭐⭐ 方法清晰，Figure 1 一图说清核心
- 价值: ⭐⭐⭐⭐⭐ 7B 级 SOTA，开源代码，对 RL + 验证器联合训练方向有重要推动

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] NoisyRollout: Reinforcing Visual Reasoning with Data Augmentation](noisyrollout_reinforcing_visual_reasoning_with_data_augmenta.md)
- [\[NeurIPS 2025\] Reinforcing the Diffusion Chain of Lateral Thought with Diffusion Language Models](reinforcing_the_diffusion_chain_of_lateral_thought_with_diffusion_language_model.md)
- [\[NeurIPS 2025\] When Less Language is More: Language-Reasoning Disentanglement Makes LLMs Better Multilingual Reasoners](when_less_language_is_more_language-reasoning_disentanglement_makes_llms_better_.md)
- [\[NeurIPS 2025\] Incentivizing Reasoning for Advanced Instruction-Following of Large Language Models](incentivizing_reasoning_for_advanced_instruction-following_of_large_language_mod.md)
- [\[NeurIPS 2025\] MRO: Enhancing Reasoning in Diffusion Language Models via Multi-Reward Optimization](mro_enhancing_reasoning_in_diffusion_language_models_via_multi-reward_optimizati.md)

</div>

<!-- RELATED:END -->
