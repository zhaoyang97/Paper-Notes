---
title: >-
  [论文解读] LLMs can Perform Multi-Dimensional Analytic Writing Assessments
description: >-
  [ACL 2025][LLM 其他][自动写作评估] 利用 L2 研究生文献综述语料库，系统评估了 LLM 在多维分析写作评估（评分+评论）上的能力，并提出可解释的反馈质量评估框架 ProEval。 多维分析评估成本高：人工对作文按多个维度同时打分并撰写评论，认知负荷大、耗时且昂贵，导致 L2 写作领域此类高质量标注语料极度…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "自动写作评估"
  - "多维分析评分"
  - "反馈评论生成"
  - "L2学术写作"
  - "LLM-as-judge"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/llm_writing_assessment/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/llm_writing_assessment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLMs can Perform Multi-Dimensional Analytic Writing Assessments

**会议**: ACL 2025  
**arXiv**: [2502.11368](https://arxiv.org/abs/2502.11368)  
**代码**: [GitHub](https://github.com/jaaack-wang/multi-dimensional-analytic-writing-assessments)  
**领域**: LLM/NLP  
**关键词**: 自动写作评估, 多维分析评分, 反馈评论生成, L2学术写作, LLM-as-judge  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/llm_writing_assessment/](https://papernotes.org/ACL2025/llm_nlp/llm_writing_assessment/)  

## 一句话总结

利用 L2 研究生文献综述语料库，系统评估了 LLM 在多维分析写作评估（评分+评论）上的能力，并提出可解释的反馈质量评估框架 ProEval。

## 研究背景与动机

**多维分析评估成本高**：人工对作文按多个维度同时打分并撰写评论，认知负荷大、耗时且昂贵，导致 L2 写作领域此类高质量标注语料极度匮乏。

**LLM 用于写作评估方兴未艾**：已有研究探索 LLM 做整体评分或单维评论，但**联合执行多维评分+评论**的能力尚未被系统研究。

**现有评估方法局限**：评论质量通常依赖人工 Likert 打分，成本高、不可复现、难以规模化。

**缺乏合适的评测语料**：公开可用的同时包含多维评分和评论的 L2 写作语料几乎不存在。

**研究问题**：LLM 能否提供"reasonably good"的多维分析评估？不同交互模式和提示条件如何影响质量？

**实际价值**：若 LLM 评估可靠，可大幅降低 L2 学术写作教学中的反馈成本，惠及学习者与教师。

## 方法详解

### 整体框架

研究流程分三部分：(1) 构建包含人工多维评估的 L2 写作语料库；(2) 在多种条件下提示 LLM 执行相同评估任务；(3) 提出 ProEval 框架自动评估反馈评论质量。

### 语料库构建

- **规模**：141 篇文献综述，51 名 L2 研究生撰写，平均 1321 词（去引用后 930 词），涵盖 5 个人文社科主题。
- **评估体系**：每篇由 2-3 位独立专家按 9 个分析维度（C1-C9）各打 10 分制评分并撰写评论。C1 材料选择、C2 引用整合、C3 关键要素质量、C4 结构逻辑、C5 内容清晰度、C6 连贯性、C7 衔接词使用、C8 语法句法、C9 学术词汇。
- **无数据污染**：语料创建于 ChatGPT 发布前，从未公开，适合 LLM 评测。

### ProEval 反馈评论质量评估框架

三步管线式评估：

1. **问题提取 (Problem Extraction)**：用 GPT-4o 从评论中提取所发现的写作问题及上下文信息（解释/建议/纠正）。
2. **问题分类 (Problem Classification)**：沿三个维度刻画每个问题——是否指向文章具体位置、是否包含改进建议、是否提供可直接应用的具体修正。
3. **纠正相关性检查 (Correction Relevance Check)**：用 GPT-4-Turbo 验证指出的问题是否真实存在、是否与评估标准相关、纠正是否正确。

框架验证：两名标注者独立标注 200+ 样本，Cohen's Kappa 普遍较高，LLM 在问题提取上 F1=0.92，分类准确率≥87%。

### LLM 评估实验设计

- **模型**：GPT-4o、Gemini-1.5-flash、Llama-3 70B-Instruct。
- **三种交互模式**：IM1（9 题一次性提问）、IM2（多轮对话逐题提问）、IM3（9 个独立 prompt 分别提问）。
- **默认提示设置**：系统提示含 L2 背景和评估指南、输入含参考文献、先评分后评论、temperature=0。
- **可靠性测试**：改变模型版本、系统提示简化、去除参考文献、评论优先、temperature=1 等单因素对照。

## 实验结果

### 表1：评分一致性（Figure 3 热力图）

| 对比 | QWK 范围 | AAR1 范围 |
|------|----------|-----------|
| 人-人 | 较高 | 较高 |
| LLM-LLM | 最高 | 最高 |
| 人-LLM (最佳) | 0.59-0.88 (AAR1) | 多数>0.5 |

**发现**：(a) 人更像人、LLM 更像 LLM 的评分模式；(b) LLM 评分通常与人类差距 ≤1 分；(c) IM3 下人-LLM 一致性最高；(d) C1/C2/C8/C9 等技术性/客观性维度一致性更好，C7（衔接词）最差。

### 表2：反馈评论统计（Table 2）

| 评估者 | 评论率 | 平均长度 | 问题识别率 | 平均问题数 |
|--------|--------|----------|------------|------------|
| Human B | 0.24 | 104±85 | 0.97 | 3.8±3.5 |
| Human C | 1.00 | 62±85 | 0.56 | 1.3±1.8 |
| GPT-4o IM1 | 1.00 | 65±14 | 1.00 | 2.1±0.9 |
| GPT-4o IM3 | 1.00 | 381±65 | 1.00 | 6.1±2.0 |
| Gemini IM3 | 1.00 | 571±182 | 1.00 | 8.2±3.3 |

**发现**：(a) LLM 始终提供评论并识别问题，人类则有遗漏；(b) IM2/IM3 产生的评论远比 IM1 长且具体；(c) IM3 下 LLM 比人类在主观维度(C3-C6)提供更多具体修正；(d) 评分-评论呈预期的负相关，验证评估有效性。

### 可靠性测试（Table 4）

改变模型版本/提示条件后，AAR1 均≥0.81（多数>0.9），BERTScore≥0.67，说明 LLM 评估具有较好的稳定性和鲁棒性。

## 亮点

- **ProEval 框架**设计巧妙：将主观评论质量评估分解为可验证的子任务管线，兼具可解释性、可扩展性、可复现性，优于直接 Likert 打分。
- **全面的实验设计**：3 种交互模式 × 多种消融条件 × 3 个 LLM，覆盖评分和评论两个维度。
- **语料库贡献**：首个公开的同时包含多维评分和评论的 L2 学术写作语料库，无数据污染。
- **实用性强**：IM3 模式下 LLM 在主观维度也能给出具体修正建议，弥补人类评估者在此类维度上评论不足的问题。

## 局限性

- **领域限制**：仅覆盖英语文献综述，未验证其他体裁（技术报告、创意写作）或其他语言。
- **间接评估**：评论质量评估是间接的（通过问题提取而非直接人工判断），缺乏大规模人工验证。
- **ProEval 假设限制**：未考虑礼貌性、逻辑连贯性等影响评论感知质量的因素。
- **消融实验有限**：每次仅改变一个条件，未探索多因素交互效应。
- **模型时效**：仅测试了 GPT-4o、Gemini-1.5-flash、Llama-3 70B，未涵盖更新模型。

## 相关工作

- **传统 AWE/AES 系统**：从 1960s 至今，主要关注整体评分(holistic scoring)，使用 DNN 进行评分（Taghipour & Ng 2016）和句级纠错（Nagata 2019）。
- **LLM 用于 AWE**：整体评分（Mizumoto & Eguchi 2023; Yancey et al. 2023）、多维评分（Yavuz et al. 2024; Banno et al. 2024）、反馈生成（Han et al. 2024; Behzad et al. 2024）。Stahl et al. (2024) 是仅有的联合评分+评论研究但仅做 holistic。
- **L2 写作语料库**：TOEFL11（已评分无评论）、CLC-FCE（错误标注）、LEAF（个性化反馈）——均无多维评分+评论联合标注。

## 评分

- **新颖性**: ⭐⭐⭐ — 任务定义（多维联合评分+评论）有创新，ProEval 框架设计新颖，但核心仍是 LLM prompting 评测
- **有效性**: ⭐⭐⭐⭐ — 实验覆盖全面，消融充分，ProEval 通过人工标注和 LLM-as-judge 双重验证
- **价值**: ⭐⭐⭐⭐ — 语料库和框架对 L2 教育和自动评估研究有直接实用价值
- **清晰度**: ⭐⭐⭐⭐ — 论文结构清晰，图表信息密度高，方法描述详尽

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Do LLMs Give Psychometrically Plausible Responses in Educational Assessments?](do_llms_give_psychometrically_plausible_responses_in_educational_assessments.md)
- [\[ACL 2025\] Masking in Multi-hop QA: How LMs Perform with Context Permutation](masking_in_multi-hop_qa_an_analysis_of_how_language_models_perform_with_context_.md)
- [\[ACL 2025\] Do Large Language Models Perform Latent Multi-Hop Reasoning without Exploiting Shortcuts?](do_large_language_models_perform_latent_multi-hop_reasoning_without_exploiting_s.md)
- [\[ACL 2025\] Can LLMs Interpret and Leverage Structured Linguistic Representations? A Case Study with AMRs](can_llms_interpret_and_leverage_structured_linguistic_representations_a_case_stu.md)
- [\[ACL 2025\] LLMs Can Be Easily Confused by Instructional Distractions](llms_can_be_easily_confused_by_instructional_distractions.md)

</div>

<!-- RELATED:END -->
