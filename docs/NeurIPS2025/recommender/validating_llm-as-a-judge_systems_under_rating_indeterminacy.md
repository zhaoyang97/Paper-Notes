---
title: >-
  [论文解读] Validating LLM-as-a-Judge Systems under Rating Indeterminacy
description: >-
  [NeurIPS 2025][推荐系统][LLM-as-a-Judge] 提出在评分不确定性 (rating indeterminacy) 条件下验证 LLM-as-a-Judge 系统的框架，通过 "response set" 多标签评分方案替代强制选择评分，使选出的 judge 系统性能提升高达 31%。
tags:
  - "NeurIPS 2025"
  - "推荐系统"
  - "LLM-as-a-Judge"
  - "评分不确定性"
  - "验证框架"
  - "多标签评估"
  - "强制选择偏差"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/recommender/validating_llm-as-a-judge_systems_under_rating_indeterminacy/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/recommender/validating_llm-as-a-judge_systems_under_rating_indeterminacy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Validating LLM-as-a-Judge Systems under Rating Indeterminacy

**会议**: NeurIPS 2025  
**arXiv**: [2503.05965](https://arxiv.org/abs/2503.05965)  
**代码**: 无  
**领域**: LLM评估 / 推荐系统  
**关键词**: LLM-as-a-Judge, 评分不确定性, 验证框架, 多标签评估, 强制选择偏差  
**网页版**: [https://papernotes.org/NeurIPS2025/recommender/validating_llm-as-a-judge_systems_under_rating_indeterminacy/](https://papernotes.org/NeurIPS2025/recommender/validating_llm-as-a-judge_systems_under_rating_indeterminacy/)  

## 一句话总结

提出在评分不确定性 (rating indeterminacy) 条件下验证 LLM-as-a-Judge 系统的框架，通过 "response set" 多标签评分方案替代强制选择评分，使选出的 judge 系统性能提升高达 31%。

## 研究背景与动机

LLM-as-a-judge 范式已成为评估生成式 AI 输出的主流方法，但验证此类系统存在根本性问题：

**评分不确定性 (Rating Indeterminacy)**: 对于很多评估条目，评分标准允许多种合理解释，人类评分者和 LLM 可能对同一条目给出不同但都"正确"的评分

**强制选择偏差**: 现有方法要求评分者只选一个评分（forced-choice），掩盖了评分的内在不确定性

**验证失真**: 人类和 LLM 在处理不确定性时的方式不同，导致基于强制选择评分的验证严重偏倚

## 方法详解

### 整体框架

1. 分析强制选择评分在评分不确定性下的失败模式
2. 提出 "response set" 多标签评分方案
3. 建立不同评分方案与验证指标之间的理论联系
4. 在 11 个真实任务和 9 个商业 LLM 上进行实验验证

### 关键设计

1. **评分不确定性的形式化**:

    - 定义"合理评分集" (plausible rating set): 对于条目 $x$，可能有多个合理评分 $R(x) \subseteq \{1,...,K\}$
    - 当 $|R(x)| > 1$ 时，存在评分不确定性
    - 强制选择要求 $|R(x)| = 1$，与现实不符

2. **Response Set 评分方案**:

    - 评分者标注所有合理评分，而非仅选一个
    - 例如：某条回答可能"3分和4分都合理"，则标注 $\{3, 4\}$
    - 保留了评分的不确定性信息

3. **验证指标修正**:

    - 传统指标（如 agreement rate）在不确定性下有偏
    - 提出修正的 human-judge agreement 指标
    - 理论证明：response set 方案下的验证是无偏的

4. **Judge 系统选择**:

    - 传统方法选 agreement 最高的 judge → 选出次优系统
    - 本文方法在 response set 下重新评估 → 选出真正最优系统

### 损失函数 / 训练策略

不涉及模型训练。核心是验证和评估方法论的改进。

## 实验关键数据

### 主实验（11 个评分任务 × 9 个 LLM）

| 验证方案 | 选出的 Judge 在真实排名 (中位数) | 与最优 Judge 的性能差距 (%) | 选中最优 Judge 的比例 |
|---------|--------------------------|----------------------|-------------------|
| 强制选择 + 多数投票 | 5th / 9 | -31% | 11% |
| 强制选择 + 加权聚合 | 4th / 9 | -25% | 18% |
| **Response set (本文)** | **1st / 9** | **0%** | **72%** |

### 不同 LLM 作为 Judge 的对比

| LLM Judge | 强制选择 Agreement ↑ | Response Set Agreement ↑ | 排名变化 |
|-----------|--------------------|-----------------------|---------|
| GPT-4o | 0.72 | 0.81 | 3→1 |
| Claude-3.5 | 0.75 | 0.78 | 1→2 |
| GPT-4 | 0.71 | 0.77 | 4→3 |
| Gemini-1.5 | 0.73 | 0.74 | 2→4 |
| GPT-3.5 | 0.65 | 0.68 | 5→5 |
| Llama-3-70B | 0.62 | 0.66 | 6→6 |
| Mixtral-8x7B | 0.58 | 0.63 | 7→7 |
| Llama-3-8B | 0.52 | 0.55 | 8→8 |
| Phi-3 | 0.48 | 0.51 | 9→9 |

### 评分不确定性分布

| 任务类别 | 高不确定性条目比例 (%) | 强制选择偏差 (%) | 本文方法纠正率 (%) |
|---------|---------------------|---------------|-----------------|
| 安全性评估 | 42.5 | 28.3 | 85.2 |
| 创意写作 | 55.8 | 35.1 | 82.5 |
| 事实准确性 | 18.2 | 12.5 | 91.8 |
| 对话质量 | 48.3 | 31.2 | 83.8 |
| 代码质量 | 25.5 | 15.8 | 89.5 |

### 关键发现

1. 强制选择评分使 judge 选择偏差高达 31%，这个问题被严重低估
2. 不确定性高的任务（如创意写作、安全性评估）偏差最严重
3. 排名前列的 LLM 重新排序显著（GPT-4o 从第3升到第1），说明现有评估结论可能不可靠
4. response set 评分的额外标注成本可控（约增加 20% 时间）

## 亮点与洞察

- **揭示了被忽视的根本问题**: 评分不确定性对 LLM-as-a-judge 验证的影响此前几乎无人系统研究
- **实用建议**: 提供了具体的评分方案改进建议，可直接应用
- **大规模实验**: 15,075 个 benchmarking 实验，结论有统计可信度
- **排名变化引人深思**: 现有 LLM 排行榜的结论可能需要重新审视

## 局限与展望

1. response set 标注需要更仔细的评分者训练和更高成本
2. 目前仅考虑序数评分，非序数评估（如开放式反馈）的处理尚未涉及
3. 仅用英语评估任务，多语言场景可能有不同的不确定性模式
4. 理论框架假设 response set 完整，实际中评分者可能遗漏合理评分

## 相关工作与启发

- **Zheng et al. (2024)**: MT-Bench，LLM-as-a-Judge 的开创工作
- **Annotation disagreement**: NLP 领域对标注不一致问题的研究
- **Calibration**: LLM 置信度校准的相关工作
- **Inter-annotator agreement**: 传统 NLP 评估中的 κ 系数等

## 评分

| 维度 | 分数 (1-5) |
|------|-----------|
| 创新性 | 4 |
| 理论深度 | 4 |
| 实验充分性 | 5 |
| 写作质量 | 5 |
| 实用价值 | 5 |
| 总体推荐 | 4.5 |

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] CoVE: Compressed Vocabulary Expansion Makes Better LLM-based Recommender Systems](../../ACL2025/recommender/cove_compressed_vocabulary_expansion_makes_better_llm-based_recommender_systems.md)
- [\[ICLR 2026\] Token-Efficient Item Representation via Images for LLM Recommender Systems](../../ICLR2026/recommender/token-efficient_item_representation_via_images_for_llm_recommender_systems.md)
- [\[AAAI 2026\] RecToM: A Benchmark for Evaluating Machine Theory of Mind in LLM-based Conversational Recommender Systems](../../AAAI2026/recommender/rectom_a_benchmark_for_evaluating_machine_theory_of_mind_in_llm-based_conversati.md)
- [\[NeurIPS 2025\] FACE: A General Framework for Mapping Collaborative Filtering Embeddings into LLM Tokens](face_a_general_framework_for_mapping_collaborative_filtering_embeddings_into_llm.md)
- [\[NeurIPS 2025\] The More You Automate, the Less You See: Hidden Pitfalls of AI Scientist Systems](the_more_you_automate_the_less_you_see_hidden_pitfalls_of_ai_scientist_systems.md)

</div>

<!-- RELATED:END -->
