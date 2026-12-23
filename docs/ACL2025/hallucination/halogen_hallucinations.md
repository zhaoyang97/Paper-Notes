---
title: >-
  [论文解读] HALoGEN: Fantastic LLM Hallucinations and Where to Find Them
description: >-
  [ACL 2025 (Outstanding Paper)][幻觉检测][幻觉基准] 提出 HALoGEN——覆盖 9 个领域（含编程、科学引用、摘要等）的 10,923 条 prompt 的大规模幻觉评测框架，配套原子级自动验证器，在 14 个 LLM 的约 150,000 条生成上系统性评估幻觉，发现即使最佳模型也可能有高达 86% 的原子事实存在幻觉，并提出 Type A/B/C 三类错误分类法。
tags:
  - "ACL 2025 (Outstanding Paper)"
  - "幻觉检测"
  - "幻觉基准"
  - "原子事实验证"
  - "错误分类学"
  - "自动验证器"
  - "多领域评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/hallucination/halogen_hallucinations/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/hallucination/halogen_hallucinations/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# HALoGEN: Fantastic LLM Hallucinations and Where to Find Them

**会议**: ACL 2025 (Outstanding Paper)  
**代码**: [有](https://github.com/google/halogen)  
**领域**: 幻觉检测  
**关键词**: 幻觉基准, 原子事实验证, 错误分类学, 自动验证器, 多领域评估  
**网页版**: [https://papernotes.org/ACL2025/hallucination/halogen_hallucinations/](https://papernotes.org/ACL2025/hallucination/halogen_hallucinations/)  

## 一句话总结

提出 HALoGEN——覆盖 9 个领域（含编程、科学引用、摘要等）的 10,923 条 prompt 的大规模幻觉评测框架，配套原子级自动验证器，在 14 个 LLM 的约 150,000 条生成上系统性评估幻觉，发现即使最佳模型也可能有高达 86% 的原子事实存在幻觉，并提出 Type A/B/C 三类错误分类法。

## 研究背景与动机

**领域现状**: LLM 虽然能生成流畅高质量文本，但频繁产生与世界知识或输入上下文不一致的幻觉（hallucination）。这一问题严重影响了 LLM 在医疗、法律、新闻等高风险领域的可靠性。

**现有痛点**: 现有幻觉评测方法存在三大问题：(a) 依赖人工逐条验证，成本高时间长；(b) 大多仅覆盖少数领域（如摘要生成），缺乏跨领域的系统性评估；(c) 缺少对幻觉根因的分类分析。

**核心矛盾**: 幻觉问题普遍存在但缺少标准化、可规模化的评测方案——人工评测不可扩展，而简单的自动指标（如 BLEU/ROUGE）无法捕获事实性错误。

**本文目标**: 构建一个大规模、多领域、自动化的幻觉评测框架，并提供有意义的幻觉分类来辅助理解根因。

**切入角度**: 将 LLM 输出分解为最小可验证的原子事实单元（atomic units），逐一对照高质量知识源自动验证，覆盖 9 个不同应用领域。

**核心 idea**: 大规模原子级幻觉检测 + 三类错误分类法，揭示 LLM 幻觉的广泛性和深层原因。

## 方法详解

### 整体框架

HALoGEN 由两大核心组成：(1) 涵盖 9 个领域的 10,923 条生成式 prompt 集合——包括编程（代码生成）、科学引用（文献检索）、文本摘要、知识问答、实体属性、传记生成、地理事实、医学术语、多语言翻译。(2) 每个领域配套高精度自动验证器——将 LLM 生成分解为原子单元，逐一对照可信知识源验证。

### 关键设计

1. **原子分解 + 知识源验证 (Atomic Decomposition & Verification)**: 不评估整体生成质量，而是将输出解构为最小的可验证事实单元——如一个具体数字、一个实体关系、一段代码输出。每个原子事实独立与权威知识源（如 Wikipedia、PubMed、代码执行结果等）比对验证。这种方法比整体评分更精细，能发现"部分正确但包含关键错误"的生成。
2. **9 领域差异化验证策略**: 每个领域使用领域特定的验证管道——编程领域通过执行验证，科学引用通过文献数据库核实，摘要通过源文档对齐，地理事实通过知识库查询等。验证器经人工抽样校准，确保高精度。
3. **三类错误分类法 (Error Taxonomy)**:

    - Type A（错误回忆，Faulty Recall）：训练数据中包含正确信息，但模型回忆/生成时出错——反映模型能力问题
    - Type B（错误知识，Faulty Knowledge）：训练数据本身包含错误或过时信息——反映数据质量问题
    - Type C（虚构，Fabrication）：模型生成完全无事实依据的内容——反映模型的"创造性"失控
4. **大规模系统性评估**: 在 14 个 LLM（包括 GPT-4、Claude、LLaMA、Gemini 等）上生成约 150,000 条回复，跨 9 个领域全面评测。

### 损失函数 / 训练策略

本文为评测框架，不涉及模型训练。自动验证器基于规则和已有工具构建（文献检索 API、代码执行器、知识库查询等），不需要额外训练神经网络验证器。

## 实验关键数据

### 主实验

14 个 LLM 在不同领域的幻觉率（原子级）：

| 评估维度 | 发现 |
|---------|------|
| 最佳模型最坏领域 | 即使最强模型，在某些领域仍有高达 86% 的原子事实存在幻觉 |
| 科学引用 | 引用生成是幻觉最严重的领域之一——大量虚构不存在的论文 |
| 编程任务 | 代码功能正确性可通过执行直接验证，幻觉率相对可控 |
| 传记生成 | 关于公众人物的事实性错误普遍——日期、职位、成就等频繁出错 |
| 模型间对比 | 更大/更新的模型整体幻觉率更低，但无模型在所有领域都表现最优 |

### 消融实验

验证器精度评估：

| 验证维度 | 结果 |
|---------|------|
| 自动验证 vs 人工评估 | 自动验证器在多个领域与人工评估有高度一致性（高精度） |
| 原子分解质量 | 分解粒度对最终幻觉率统计有直接影响——过粗会漏检，过细会过度计数 |
| 知识源覆盖 | 知识源的完整性和时效性直接影响验证准确性 |

### 关键发现

- **幻觉无处不在**: 所有 14 个模型在所有 9 个领域都存在不同程度的幻觉，没有"无幻觉"模型
- **领域差异巨大**: 同一模型在不同领域的幻觉率可以从低于 10% 到高于 80%
- **Type C（虚构）在科学引用中最严重**: 模型会生成看似合理但完全虚构的论文标题、作者、期刊
- **模型规模与幻觉**: 更大模型整体幻觉更少，但改善幅度因领域而异
- **原子级评估更敏感**: 传统的整体评分可能遗漏隐藏在流畅文本中的事实错误

## 亮点与洞察

- **规模前所未有**: 10,923 prompt × 14 模型 ≈ 150K 生成，是迄今最大规模的幻觉系统性研究
- **三类错误分类学**实用价值高——区分"模型能力问题"（Type A）、"数据质量问题"（Type B）和"纯粹虚构"（Type C），可针对性改进
- **原子级验证**发现了许多被整体评分遗漏的隐蔽错误——一段流畅的传记可能 80% 正确但关键日期全错
- **Outstanding Paper 级别工作**: 为幻觉研究提供了基础设施级别的贡献
- **跨领域分析揭示了幻觉的领域特异性**: 不能简单地用一个指标概括模型的幻觉水平

## 局限与展望

- 自动验证器精度虽高但非 100%，在某些主观领域（如开放创作、观点表达）难以定义"幻觉"
- 知识源本身可能过时或不完整，导致将正确事实标记为幻觉（假阳性）
- Type A/B/C 三类分类在实践中边界可能模糊——某些错误难以归因于模型问题还是数据问题
- 当前版本主要覆盖英语，多语言幻觉评测有待扩展
- 原子分解过程的一致性可能因领域不同而有差异
- 缺少对幻觉缓解方法（如 RAG、对齐训练）的效果评估

## 相关工作与启发

- 与 FActScore（传记领域原子事实评分）相比，HALoGEN 将原子级评估推广到 9 个领域
- 与 TruthfulQA（选择题幻觉测试）互补——HALoGEN 评估开放式生成而非选择题
- 对 RAG 研究有直接启发——揭示了幻觉的领域分布，可指导检索知识源的选择
- 三类错误分类对模型对齐训练有指导意义——不同类型的幻觉需要不同的缓解策略

## 评分

- 新颖性: ⭐⭐⭐⭐ 原子分解 + 三类错误分类是新贡献，但幻觉评测方向已有较多工作
- 实验充分度: ⭐⭐⭐⭐⭐ 规模空前——14 模型 × 9 领域 × 150K 生成，覆盖极为全面
- 写作质量: ⭐⭐⭐⭐ 结构清晰，分类明确，ACL Outstanding Paper 认可
- 价值: ⭐⭐⭐⭐⭐ 为幻觉研究提供了基础性评测工具和参考基准

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Hallucination Begins Where Saliency Drops](../../ICLR2026/hallucination/hallucination_begins_where_saliency_drops.md)
- [\[CVPR 2026\] Tell Model Where to Look: Mitigating Hallucinations in MLLMs by Vision-Guided Attention](../../CVPR2026/hallucination/tell_model_where_to_look_mitigating_hallucinations_in_mllms_by_vision-guided_att.md)
- [\[ACL 2025\] HalluLens: LLM Hallucination Benchmark](hallulens_llm_hallucination_benchmark.md)
- [\[ACL 2025\] Correcting Hallucinations in News Summaries: Exploration of Self-Correcting LLM Methods with External Knowledge](correcting_hallucinations_in_news_summaries_exploration_of_self-correcting_llm_m.md)
- [\[NeurIPS 2025\] SECA: Semantically Equivalent and Coherent Attacks for Eliciting LLM Hallucinations](../../NeurIPS2025/hallucination/seca_semantically_equivalent_and_coherent_attacks_for_eliciting_llm_hallucinatio.md)

</div>

<!-- RELATED:END -->
