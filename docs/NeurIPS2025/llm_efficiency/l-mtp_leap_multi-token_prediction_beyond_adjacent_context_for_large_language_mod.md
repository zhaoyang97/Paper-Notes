---
title: >-
  [论文解读] L-MTP: Leap Multi-Token Prediction Beyond Adjacent Context for Large Language Models
description: >-
  [NeurIPS 2025][LLM效率][跳跃预测] L-MTP 在多token预测（MTP）基础上引入跳跃机制，预测非相邻位置的token（如位置1,3,5,7而非1,2,3,4），通过"后向查找"解码策略复用先前预测填补空隙，在3B-12B模型上实现22%推理加速的同时保持或提升任务性能。 - NTP 的瓶颈： 标准…
tags:
  - "NeurIPS 2025"
  - "LLM效率"
  - "跳跃预测"
  - "推理效率"
  - "推测解码"
  - "多头预测"
  - "树注意力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_efficiency/l-mtp_leap_multi-token_prediction_beyond_adjacent_context_for_large_language_mod/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_efficiency/l-mtp_leap_multi-token_prediction_beyond_adjacent_context_for_large_language_mod/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# L-MTP: Leap Multi-Token Prediction Beyond Adjacent Context for Large Language Models

**会议**: NeurIPS 2025  
**arXiv**: [2505.17505](https://arxiv.org/abs/2505.17505)  
**代码**: [https://github.com/Xiaohao-Liu/L-MTP](https://github.com/Xiaohao-Liu/L-MTP)  
**领域**: LLM 推理加速, 多token预测  
**关键词**: 跳跃预测, 推理效率, 推测解码, 多头预测, 树注意力  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_efficiency/l-mtp_leap_multi-token_prediction_beyond_adjacent_context_for_large_language_mod/](https://papernotes.org/NeurIPS2025/llm_efficiency/l-mtp_leap_multi-token_prediction_beyond_adjacent_context_for_large_language_mod/)  

## 一句话总结

L-MTP 在多token预测（MTP）基础上引入跳跃机制，预测非相邻位置的token（如位置1,3,5,7而非1,2,3,4），通过"后向查找"解码策略复用先前预测填补空隙，在3B-12B模型上实现22%推理加速的同时保持或提升任务性能。

## 研究背景与动机

- **NTP 的瓶颈**: 标准 next-token prediction 逐token自回归生成，推理效率低下，且模型被限制在短视的相邻上下文中，容易忽略"困难决策"
- **MTP 的局限**: 多token预测通过多个输出头并行预测相邻的 n 个token（如位置 t+1 到 t+n），拓宽了训练信号并加速推理，但预测范围仍局限于相邻位置
- **人类思维启发**: 人类推理很少严格按序进行，常跳过中间环节高效完成推理（fuzzy-trace theory），这启发了跳跃式token预测
- **高效推理趋势**: 近期研究（Rho、TokenSkip等）表明许多中间推理步骤可压缩或抽象化而不损失正确性，L-MTP通过改变预测模式而非显式建模token重要性来实现类似效果

## 方法详解

### 核心思想

L-MTP 保留 MTP 的多头并行架构，但重新分配每个头的预测目标：引入跳跃间隔参数 k，使 n 个头预测位置 [t+1, t+k+1, t+2k+1, ..., t+k(n-1)+1]，而非 MTP 的 [t+1, t+2, ..., t+n]。例如 k=2、n=4 时，预测位置 [t+1, t+3, t+5, t+7]，覆盖范围从 n=4 扩展到 k(n-1)+1=7。

### 两阶段训练

**阶段一：头预热（Head Warm-up）**
- 冻结 LLM backbone 和原始输出头，仅训练新增的预测头
- 使用自蒸馏数据（将问题输入未修改的 LLM，收集输出）
- 新头按跳跃模式分配监督信号：第 i 个头预测位置 t+k(i-1)+1
- 学习率 1e-3，训练 5 个 epoch，cosine 调度器，warmup ratio 0.1

**阶段二：全模型调优（Full Model Tuning）**
- 解冻所有组件，使用 LoRA（rank=32, alpha=16）微调
- 损失函数由两部分组成：原始 NTP 损失 + β 加权的跳跃头损失
- 学习率 1e-5，训练 3 个 epoch
- 默认超参数：k=2, n=4

### 后向查找解码（Looking Backward）

L-MTP 每次前向只能预测不完整序列（跳跃位置），但间隙token已被**先前步骤**预测过：
- 给定 x≤t 预测 {x_{t+1}, x_{t+3}, x_{t+5}, x_{t+7}}
- 给定 x≤t-1 已预测 {x_t, x_{t+2}, x_{t+4}, x_{t+6}}
- 因此交织两组预测即可获得完整连续序列 x_{t+1} 到 x_{t+7}
- 关键优势：无需额外推理，直接从缓存中检索先前预测结果

用公式表达：对 i ∈ {1,...,k(n-1)+1}，token x_{t+i} 的预测条件为 x≤t-(i-1) mod k，通过 mod k 在不同步骤的预测之间切换。

### 树注意力集成

L-MTP 与推测解码（speculative decoding）无缝兼容：
- 构建层次化树结构，第 i 层为第 i 个头的候选token
- 树注意力掩码限制每个隐状态只关注其祖先节点
- 后向解码策略提供连续序列供验证
- 可直接嫁接到 Medusa 等已有方法上

## 理论分析

### 衰减性（Attenuation）
多token预测中，预测第 i 个未来token的边际概率随预测距离增加而递减：p(x_{t+1}|x≤t) > p(x_{t+2}|x≤t) > ... > p(x_{t+n}|x≤t)。这是LLM预测能力的固有特性。

### 一致性（Consistency）
预测 x_{t+i} 的期望边际概率在不同输入上是稳定的，服从可预测的衰减函数 f(i)。

### 加速定理（Theorem 3）
设衰减系数为 γ，概率衰减函数 f(i) = exp[-γ·(i-1)]。当 γn² ≤ C（即 γ = O(1/n²)）时，L-MTP 的期望接受长度严格大于标准 MTP。直觉理解：衰减越小（模型预测远处token的能力越强），L-MTP 的加速优势越大。

## 实验结果

### 主实验（6个模型 × 8个数据集）

| 模型 | 规模 | NTP Avg. | MTP Avg. | L-MTP Avg. |
|------|------|----------|----------|------------|
| Llama 3.2 | 3B | 25.52 | 25.46 | **26.68** |
| Llama 3.1 | 8B | 36.40 | 35.87 | **36.80** |
| Qwen 2.5 | 3B | 53.43 | 52.79 | **53.75** |
| Qwen 2.5 | 7B | 63.86 | 63.34 | **64.16** |
| Gemma 3 | 4B | 37.41 | 36.59 | 37.01 |
| Gemma 3 | 12B | 46.87 | 45.17 | **49.58** |

L-MTP 在绝大多数设置下优于 MTP，在 Gemma 3 12B 上提升尤为显著（+4.41 vs MTP）。

### 推理加速

- L-MTP 相比 MTP 实现约 22% 额外加速（相同头数下）
- 嫁接到 Medusa 上效果更佳：Vicuna 7B 上 MTP 1.83× → L-MTP 2.32×，Vicuna 13B 上 MTP 2.24× → L-MTP 2.43×
- 在 GSM8K 上加速优势最明显

### 预测精度验证
- 各位置预测精度实验验证了衰减性和一致性假设
- 模型规模越大，"近视"（myopia）现象越严重——大模型在远处位置精度下降更快，说明 NTP 预训练固有的局限性
- 训练数据量增加可提升各头预测精度，但增长非线性

## 亮点与洞察

1. **概念简洁有力**: 仅修改预测头的目标位置（从相邻到跳跃），无需改架构，无需额外计算
2. **后向查找解码**: 巧妙复用先前步骤的预测结果填补跳跃空隙，零额外推理开销
3. **即插即用**: 可直接替换现有 MTP 模型的解码策略获得 22% 加速，无需重新训练
4. **理论-实验闭环**: Theorem 3 的衰减条件在实验中得到精确验证
5. **多系列多规模验证**: 覆盖 Llama、Qwen、Gemma 三个系列，3B-12B 规模

## 局限性

- 部分设置下 NTP 微调本身导致性能下降，L-MTP 虽然优于 MTP 但无法完全弥补，与训练数据质量相关
- 理论证明基于指数衰减假设 f(i) = exp[-γ·(i-1)]，真实分布可能更复杂
- 仅验证 3B-12B 规模，未在更大模型（70B+）或从头预训练场景下验证
- k 和 n 的选择目前是固定的，论文在结论中提到未来可根据局部熵自适应调整

## 相关工作

- **MTP 奠基**: Qi et al. (ProphetNet) 提出 n-step-ahead 预测；Gloeckle et al. 用额外预测头预训练大幅提升代码任务性能
- **工业部署**: DeepSeek-V2 和 MiMo 采用 MTP 提升训练效率和规划能力
- **推测解码**: Medusa 添加 FFN 头做自推测解码；EAGLE 用特征级推测；SpecInfer 和 SpecTr 用树结构并行验证
- **本文定位**: 首个将跳跃策略引入 MTP 的工作，同时兼顾训练信号拓宽和推理加速

## 评分
⭐⭐⭐⭐ (4/5)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Efficient Training-Free Multi-Token Prediction via Embedding-Space Probing](../../ICML2026/llm_efficiency/efficient_training-free_multi-token_prediction_via_embedding-space_probing.md)
- [\[ACL 2025\] LongSafety: Evaluating Long-Context Safety of Large Language Models](../../ACL2025/llm_efficiency/longsafety_evaluating_long-context_safety_of_large_language_models.md)
- [\[ACL 2025\] LongReward: Improving Long-context Large Language Models with AI Feedback](../../ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback.md)
- [\[ACL 2025\] A Drop-In Solution for On-the-Fly Adaptation of Speculative Decoding in Large Language Models](../../ACL2025/llm_efficiency/a_drop-in_solution_for_on-the-fly_adaptation_of_speculative_decoding_in_large_la.md)
- [\[ACL 2025\] CNNSum: Exploring Long-Context Summarization with Large Language Models in Chinese Novels](../../ACL2025/llm_efficiency/cnnsum_exploring_long-context_summarization_with_large_language_models_in_chines.md)

</div>

<!-- RELATED:END -->
