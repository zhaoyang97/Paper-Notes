---
title: >-
  [论文解读] People who frequently use ChatGPT for writing tasks are accurate and robust detectors of AI-generated text
description: >-
  [ACL 2025][AIGC检测][AI文本检测] 通过 1,740 条标注实验发现，经常使用 LLM 进行写作任务的人类标注者可以极高精度（5人投票仅错 1/300）检测 AI 生成文本，即使面对改写和人性化逃逸策略也显著优于大多数自动检测器。 领域现状：AI 生成文本泛滥，自动检测器（Binoculars、Fast-D…
tags:
  - "ACL 2025"
  - "AIGC检测"
  - "AI文本检测"
  - "人类检测者"
  - "LLM写作"
  - "人机对比"
  - "鲁棒性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/aigc_detection/chatgpt_user_ai_text_detection/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/aigc_detection/chatgpt_user_ai_text_detection/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# People who frequently use ChatGPT for writing tasks are accurate and robust detectors of AI-generated text

**会议**: ACL 2025  
**arXiv**: [2501.15654](https://arxiv.org/abs/2501.15654)  
**代码**: [https://github.com/jenna-russell/human_detectors](https://github.com/jenna-russell/human_detectors)  
**领域**: AI 安全  
**关键词**: AI文本检测, 人类检测者, LLM写作, 人机对比, 鲁棒性  
**网页版**: [https://papernotes.org/ACL2025/aigc_detection/chatgpt_user_ai_text_detection/](https://papernotes.org/ACL2025/aigc_detection/chatgpt_user_ai_text_detection/)  

## 一句话总结
通过 1,740 条标注实验发现，经常使用 LLM 进行写作任务的人类标注者可以极高精度（5人投票仅错 1/300）检测 AI 生成文本，即使面对改写和人性化逃逸策略也显著优于大多数自动检测器。

## 研究背景与动机
**领域现状**：AI 生成文本泛滥，自动检测器（Binoculars、Fast-DetectGPT、GPTZero 等）是主要对策，但面临检测率低、对逃逸攻击不鲁棒、缺乏可解释性的问题。

**现有痛点**：先前关于人类检测 AI 文本的研究主要在 ChatGPT 之前进行，使用的模型能力远弱于当前 LLM（GPT-4o、o1-Pro）。研究普遍认为人类表现接近随机猜测。

**核心矛盾**：自动检测器尽管在简单场景下有效，但面对改写（paraphrasing）和人性化（humanization）策略时 TPR 骤降（Binoculars 从 100% 降至 6.7%），而这些逃逸策略在实际恶意使用中很常见。

**本文要解决**：人类能否可靠检测现代 LLM 生成的文本？如果可以，什么样的人最擅长？他们依赖什么线索？

**切入角度**：假设频繁使用 LLM 进行写作任务的人（编辑/文案/创意写作）因为日常接触大量 AI 文本，已经内化了 AI 写作的模式，天然就是好的检测者。

**核心idea**：人类"专家检测者"（高频 LLM 写作用户）无需任何训练就能近乎完美地检测 AI 文本，其关注的线索（词汇、结构、原创性）可以编纂成指南用于增强自动检测。

## 方法详解

### 整体框架
5 个实验递进设计：(1) GPT-4o 无逃逸，(2) Claude-3.5-Sonnet，(3) GPT-4o+改写，(4) o1-Pro，(5) o1-Pro+人性化。每个实验 60 篇文章（30 人写 + 30 AI 生成），标注者对每篇文章提供二分类标签、置信度、高亮线索和段落级解释。

### 关键设计

1. **配对文章设计**:

    - 功能：为每篇人类文章生成对应的 AI 文章，仅作者身份不同
    - 核心思路：给 LLM 提供人类文章的标题、副标题、目标长度和出版来源作为 prompt，生成内容可比的 AI 文章。这构成最小对（minimal pairs），排除了话题和长度的干扰
    - 设计动机：控制变量法——使检测任务聚焦于"写作风格差异"而非"内容差异"

2. **专家 vs 非专家发现**:

    - 功能：验证 LLM 使用经验与检测能力的关系
    - 核心思路：在实验 1 中招募了不同背景的 9 名标注者，发现很少使用 LLM 的人 TPR=56.7%（接近随机），而日常用 LLM 编辑文本的人 TPR=92.7%。后续实验聚焦 5 名"专家"标注者
    - 设计动机：非专家不但检测差，还过度自信（平均置信度 4.03/5），存在 Dunning-Kruger 效应

3. **人类检测指南编纂与 LLM 模拟**:

    - 功能：从专家解释中提取检测线索，编纂成指南，尝试让 LLM 模拟人类检测
    - 核心思路：对所有专家的自由文本解释进行定性分析，提取三大类线索：(1) AI 词汇（vibrant, crucial, significantly 等），(2) 程式化结构（乐观模糊的结论），(3) 原创性（是否有创意或引人入胜）。将这些线索编纂为 guidebook 后提供给 GPT-4o/o1 做 prompt-based 检测
    - 设计动机：探索能否自动化复制人类专家的判断过程，降低人工检测成本

## 实验关键数据

### 主实验
5 名专家多数投票 vs 自动检测器的 TPR%（FPR%）：

| 方法 | GPT-4o | Claude | GPT-4o改写 | o1-Pro | o1-Pro人性化 | 总体 |
|------|--------|--------|-----------|--------|-------------|------|
| **专家投票** | **100 (0)** | **100 (0)** | **100 (0)** | **96.7 (0)** | **100 (0)** | **99.3 (0)** |
| Pangram | 100 (0) | 100 (3.3) | 100 (0) | 100 (0) | 90.0 (6.7) | 98.0 (2) |
| GPTZero | 100 (0) | 96.7 (0) | 100 (0) | 76.7 (0) | 46.7 (3.3) | 85.3 (0.7) |
| Fast-DetectGPT | 100 (0) | 96.7 (3.3) | 56.7 (3.3) | 86.7 (0) | 23.3 (3.3) | 80.0 (7.2) |
| Binoculars | 100 (0) | 93.3 (0) | 60.0 (6.7) | 73.3 (0) | 6.7 (0) | 66.7 (1.3) |

### 消融实验（Prompt-based 检测，GPT-4o 作为检测器）

| 配置 | GPT-4o | o1-Pro | o1-Pro人性化 |
|------|--------|--------|-------------|
| Zero-shot | 100 (10) | 56.7 (3.3) | 6.7 (3.3) |
| Zero-shot + Guide | 100 (10) | 80.0 (6.7) | 3.3 (3.3) |
| Zero-shot + CoT + Guide | 100 (10) | 86.7 (6.7) | 3.3 (3.3) |

### 关键发现
- **专家标注者整体只错了 1/300 篇**：多数投票 TPR=99.3%，FPR=0%，是所有方法中最好的
- **自动检测器在人性化文本上崩溃**：Binoculars 对 o1-Pro 人性化文本的 TPR 仅 6.7%，RADAR 为 0%，而专家投票保持 100%
- **非专家和随机猜测差不多**：TPR=56.7%, FPR=51.7%，且过度自信（置信度 4.03/5）
- **AI 词汇是最常用线索**：专家解释中提到最多的线索是特定的 "AI词汇"（testament, crucial, vibrant），其次是程式化文章结构和缺乏原创性
- LLM 模拟人类检测器的效果有限——加入检测指南后 prompt-based 方法在简单场景下达到 100%，但对人性化文本仍仅 3.3%

## 亮点与洞察
- **颠覆了"人类检测AI文本近乎随机"的共识**：关键在于找对了人——日常用 LLM 写作的专业用户是天然的"专家检测者"，无需任何训练
- **解释性是人类检测的核心优势**：段落级的判断解释不仅帮助理解检测过程，也反过来提升了标注质量（迫使标注者仔细阅读全文）
- **对逃逸策略的鲁棒性差异悬殊**：改写和人性化几乎瓦解了大部分自动检测器，但对人类专家几乎无效。这表明人类捕捉的是更深层的模式（如叙事结构、原创性），而非简单的统计特征

## 局限与展望
- 仅测试英文非虚构文章（<1K 词），无法推广到学术论文、社交媒体、其他语言等场景
- 样本量有限（300 篇文章，5 名专家），人群级别的结论需更大规模验证
- 专家标注成本高（每人 ~$865 for 5 轮），规模化应用困难
- 未探索专家能力随 LLM 进化而退化的可能性——未来 LLM 生成质量进一步提升后，专家是否仍然有效是未知的

## 相关工作与启发
- **vs Binoculars/Fast-DetectGPT**：这些统计方法在简单场景下有效，但对逃逸策略脆弱。人类专家的鲁棒性来自对语义级别模式的感知
- **vs Pangram（商业检测器）**：唯一与人类专家匹配的自动方法，在 o1-Pro 人性化场景下 TPR=96.7% vs 专家的 100%
- **vs 先前人类检测研究 (Ippolito 2020, Clark 2021)**：先前结论人类接近随机是因为受试者群体不对——频繁使用 LLM 的人在 ChatGPT 时代是一个新的群体

## 评分
- 新颖性: ⭐⭐⭐⭐ 发现"LLM重度用户是最佳检测者"这个反直觉结论很有价值
- 实验充分度: ⭐⭐⭐⭐ 5 个递进实验设计精巧，多种基线对比，有定性分析，但样本量偏小
- 写作质量: ⭐⭐⭐⭐⭐ 论述逻辑清晰，图表设计出色，实验细节充分
- 价值: ⭐⭐⭐⭐ 对高风险场景的 AI 文本检测策略有直接指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Who Writes What: Unveiling the Impact of Author Roles on AI-generated Text Detection](who_writes_what_ai_detection.md)
- [\[AAAI 2026\] BAID: A Benchmark for Bias Assessment of AI Detectors](../../AAAI2026/aigc_detection/baid_a_benchmark_for_bias_assessment_of_ai_detectors.md)
- [\[ACL 2025\] Cognitive Framework for Detecting AI-Generated Fiction](cognitive_framework_for_detecting_ai-generated_fiction.md)
- [\[ACL 2026\] MASH: Evading Black-Box AI-Generated Text Detectors via Style Humanization](../../ACL2026/aigc_detection/mash_evading_black-box_ai-generated_text_detectors_via_style_humanization.md)
- [\[ACL 2025\] An Empirical Study on Detecting AI-Generated Text in Financial Reports](an_empirical_study_on_detecting_ai-generated_text_in_financial_reports.md)

</div>

<!-- RELATED:END -->
