---
title: >-
  [论文解读] CodeReviewQA: The Code Review Comprehension Assessment for Large Language Models
description: >-
  [ACL 2025][代码智能][代码审查] 提出 CodeReviewQA 基准，将代码审查理解分解为变更类型识别、变更定位和方案识别三个推理步骤，通过多选题探测提供细粒度反馈并缓解数据污染风险，在 72 个 LLM 上系统评估代码审查理解能力。 领域现状：LLM 在代码生成上表现出色，但在真实软件工程协作任务如代码审查中…
tags:
  - "ACL 2025"
  - "代码智能"
  - "代码审查"
  - "自动代码修正"
  - "多选题探测"
  - "数据污染"
  - "LLM评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/code_intelligence/codereviewqa_the_code_review_comprehension_assessment_for_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/code_intelligence/codereviewqa_the_code_review_comprehension_assessment_for_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CodeReviewQA: The Code Review Comprehension Assessment for Large Language Models

**会议**: ACL 2025  
**arXiv**: [2503.16167](https://arxiv.org/abs/2503.16167)  
**代码**: [https://huggingface.co/datasets/Tomo-Melb/CodeReviewQA](https://huggingface.co/datasets/Tomo-Melb/CodeReviewQA)  
**领域**: 代码智能  
**关键词**: 代码审查, benchmark, 多选题探测, 数据污染, 推理分解  
**网页版**: [https://papernotes.org/ACL2025/code_intelligence/codereviewqa_the_code_review_comprehension_assessment_for_large_language_models/](https://papernotes.org/ACL2025/code_intelligence/codereviewqa_the_code_review_comprehension_assessment_for_large_language_models/)  

## 一句话总结

提出 CodeReviewQA 基准，将代码审查理解分解为变更类型识别、变更定位和方案识别三个推理步骤，通过多选题探测提供细粒度反馈并缓解数据污染风险，在 72 个 LLM 上系统评估代码审查理解能力。

## 研究背景与动机

1. **领域现状**：LLM 在代码生成上表现出色，但在真实软件工程协作任务（如代码审查）上能力有限。代码审查评论通常隐晦、模糊、口语化，要求模型同时理解代码和人的意图。自动代码修正（ACR）是这一领域的核心任务。
2. **现有痛点**：(a) 现有评估依赖精确匹配和 BLEU 等文本匹配指标，只能捕捉表面相似度无法揭示模型在中间推理步骤上的具体弱点；(b) 评估基准使用流行 GitHub 项目面临严重的训练数据污染风险；(c) 现有基准通过大规模自动挖掘构建包含大量噪声样本。
3. **核心矛盾**：ACR 是一个需要多步推理的过程（理解意图到定位代码到生成修正），但现有评估只看最终输出无法诊断具体失败环节。
4. **本文目标** 构建提供中间推理反馈、缓解数据污染、人工验证高质量的代码审查理解评估基准。
5. **切入角度**：将 ACR 分解为三个 MCQA 探测任务，每个测试一个特定推理步骤。MCQA 格式天然抗数据污染。
6. **核心 idea**：用多选题探测替代端到端生成评估，将代码审查理解分解为可独立测量的推理步骤获得细粒度的模型诊断信息。

## 方法详解

### 整体框架

将 ACR 任务 P(H_post | H_pre, R_nl) 分解为三个序贯推理步骤，每步设计为 MCQA 探测：CTR（变更类型识别）、CL（变更定位）、SI（方案识别）。

### 关键设计

1. **变更类型识别（CTR）**：三分类 MCQA 给定 H_pre 和 R_nl 判断代码审查要求的变更类型（add/delete/modify）。干扰项为其他两个变更类型。做法/动机：作为最基础的意图理解步骤，CTR 正确与否决定后续推理方向。
2. **变更定位（CL）**：指代消解任务给定评论中的自然语言描述定位 H_pre 中需要变更的精确代码行。难度变体：Easy 版低 Jaccard 相似度选项易区分；Hard 版高 Jaccard 相似度选项仅微小差异。做法/动机：代码审查评论通常不直接指定行号需要跨模态指代消解。
3. **方案识别（SI）**：意图提取加方案选择识别正确的代码修正 H_post_plus。干扰项通过代理 LLM 的高温度采样生成：找到最高 surprisal 的代码元素 mask 后回填生成多样化但错误的修正。难度变体同样分 Easy 和 Hard。做法/动机：如果模型能生成正确修正至少应该能识别它。
4. **不变性测试**：对每道题的所有答案选项排列组合（N! 种）都测试只有全部排列都答对才计为正确。做法/动机：随机猜对全部排列的概率仅为 (1/N)^{N!} 极大降低偶然猜对的影响。

### 损失函数 / 训练策略

不涉及训练。评估采用不变性准确率：需要在答案选项的所有排列组合上都选择正确答案。ACR 任务使用精确匹配率。

## 实验关键数据

### 主实验

| 模型 | ACR(%) | CTR(%) | CL-E(%) | CL-H(%) | SI-E(%) | SI-H(%) |
|------|--------|--------|---------|---------|---------|---------|
| Qwen2.5-Coder-3B | 30.3 | 77.7 | 1.8 | 1.8 | 12.2 | 8.0 |
| Qwen2.5-Coder-7B | 41.0 | 78.6 | 13.8 | 10.7 | 67.6 | 55.2 |
| phi-4 | 37.1 | 76.6 | 50.9 | 44.8 | 84.4 | 77.5 |
| gemma-2-27b-it | 46.4 | 74.0 | 70.1 | 58.7 | 76.2 | 65.7 |
| Llama-3.1-70B | 50.3 | 68.4 | 74.7 | 69.0 | 84.2 | 76.7 |
| Qwen2.5-72B | 48.7 | 79.8 | 64.2 | 58.3 | 97.1 | 90.9 |

### 消融实验

| 发现 | 详情 |
|------|------|
| ACR vs MCQA 不一致 | Qwen2.5-72B ACR 低于 Llama 2% 但 CTR 和 SI 高 10%+ |
| 规模效应递减 | >16B 后 ACR 仅提升 3.7% |
| 小模型 CL 困难 | 3B 以下模型 CL 接近 0% |
| 难度变体有效 | CL-H 一致低于 CL-E SI-H 低于 SI-E |

### 关键发现

- ACR 结果与 MCQA 探测结果常不一致：模型可能通过表面模式匹配在 ACR 上得分但中间推理理解有根本缺陷
- CTR 相对最容易 3B 以下模型已可达约78% 但 CL 和 SI 的规模需求大得多
- CL 是小模型最大瓶颈：定位变更行号需要精确的跨模态指代消解能力
- SI 上的表现差异最大：phi-4 只有 37.1% ACR 但 SI-E 达 84.4% 说明理解但生成不了
- 数据质量至关重要：从 9,367 个样本中仅保留 900 个（13% 留存率）

## 亮点与洞察

- 将端到端生成任务分解为多个可独立测量的推理步骤为模型诊断提供了新范式
- MCQA 格式的反数据污染能力是一个被低估但重要的优势
- 不变性测试（所有答案排列都需正确）是严格且公平的评估标准
- 揭示了一个重要现象：理解不等于生成模型可能能识别正确方案但无法自主生成
- 13% 的数据留存率敲响了代码审查数据集质量问题的警钟

## 局限与展望

- 仅 900 个样本规模较小可能不够覆盖所有代码审查场景
- 干扰项由 Codestral-22B 生成可能对使用类似架构的模型有偏
- 仅评估开源模型（72B以下）未包含 GPT-4 Claude 等闭源模型
- CTR 的三分类过于粗粒度可细化为更多变更类型
- 未考虑多轮代码审查对话的上下文依赖

## 相关工作与启发

- 与 T5CR 和 CodeReviewer 等先前 ACR 基准相比首次引入中间推理探测和抗数据污染机制
- 与 SWE-bench 解决不同粒度问题：CodeReviewQA 关注单个代码审查评论的理解
- Robinson and Wingate (2023) 的 MCSB 分析为答案提取方法提供了理论基础
- 对未来代码评估工作的启示：需要更多分解为中间步骤的评估设计

## 关键术语

- **ACR（Automated Code Refinement）**：根据代码审查评论自动修正源代码的任务
- **不变性测试（Invariant Test）**：对 N! 种答案排列全部正确才算通过，随机猜对概率为 (1/N)^{N!}
- **Surprisal-based Masking**：用高 surprisal 代码元素生成干扰项确保干扰项像模型可能的错误

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ — 首创性地将代码审查理解分解为可测量的推理步骤
- 实验充分度: ⭐⭐⭐⭐⭐ — 72 个模型完全人工验证多难度变体
- 写作质量: ⭐⭐⭐⭐ — 结构清晰形式化完整
- 价值: ⭐⭐⭐⭐⭐ — 为代码理解评估提供了新基准和新方法论

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] CodeIF: Benchmarking the Instruction-Following Capabilities of Large Language Models for Code Generation](codeif_benchmarking_the_instruction-following_capabilities_of_large_language_mod.md)
- [\[ACL 2025\] Personality-Guided Code Generation Using Large Language Models](personality_guided_code_gen.md)
- [\[ACL 2025\] DynaCode: A Dynamic Complexity-Aware Code Benchmark for Evaluating Large Language Models in Code Generation](dynacode_a_dynamic_complexity-aware_code_benchmark_for_evaluating_large_language.md)
- [\[ACL 2025\] GALLa: Graph Aligned Large Language Models for Improved Source Code Understanding](galla_graph_aligned_large_language_models.md)
- [\[ACL 2025\] Tree-of-Evolution: Tree-Structured Instruction Evolution for Code Generation in Large Language Models](tree_of_evolution_code_gen.md)

</div>

<!-- RELATED:END -->
