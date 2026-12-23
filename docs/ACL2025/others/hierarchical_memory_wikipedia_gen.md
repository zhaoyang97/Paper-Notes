---
title: >-
  [论文解读] Hierarchical Memory Organization for Wikipedia Generation
description: >-
  [ACL 2025][维基百科生成] 提出 Memory Organization-based Generation（MOG）框架，从网页文档中提取细粒度记忆单元（factoid），通过递归聚类-摘要算法组织为层次化 Wikipedia 大纲结构，使每个章节都有直接的记忆支撑，在 FreshWiki 和 WikiStart 数据集上信息量、引用率和可验证性全面超越 RAG 和 STORM 基线。
tags:
  - "ACL 2025"
  - "维基百科生成"
  - "层次化记忆"
  - "RAG"
  - "大纲生成"
  - "引用可追溯"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/hierarchical_memory_wikipedia_gen/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/hierarchical_memory_wikipedia_gen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hierarchical Memory Organization for Wikipedia Generation

**会议**: ACL 2025  
**arXiv**: [2506.23393](https://arxiv.org/abs/2506.23393)  
**代码**: [https://github.com/eugeneyujunhao/mog](https://github.com/eugeneyujunhao/mog)  
**领域**: 其他  
**关键词**: 维基百科生成, 层次化记忆, RAG, 大纲生成, 引用可追溯  
**网页版**: [https://papernotes.org/ACL2025/others/hierarchical_memory_wikipedia_gen/](https://papernotes.org/ACL2025/others/hierarchical_memory_wikipedia_gen/)  

## 一句话总结
提出 Memory Organization-based Generation（MOG）框架，从网页文档中提取细粒度记忆单元（factoid），通过递归聚类-摘要算法组织为层次化 Wikipedia 大纲结构，使每个章节都有直接的记忆支撑，在 FreshWiki 和 WikiStart 数据集上信息量、引用率和可验证性全面超越 RAG 和 STORM 基线。

## 研究背景与动机
**领域现状**：自动生成 Wikipedia 文章需要从多个网络来源检索、整合并结构化信息。STORM 等方法通过多轮对话收集信息，然后从对话历史生成大纲；RAG 方法直接用文档块作为上下文。

**现有痛点**：(a) 大纲与记忆（检索到的文档）之间存在**错位**——生成的大纲可能包含记忆中无证据支持的章节（引发幻觉），或遗漏记忆中有价值的信息（降低全面性）；(b) 用整个文档块作为记忆单元太粗粒度，包含不相关细节，利用率低（RAG 仅 ~30% 被引用）。

**核心矛盾**：大纲生成和信息检索是分离的——先生成大纲再检索信息，导致大纲可能"无中生有"或"遗漏重要内容"。

**本文目标** 如何让大纲结构直接从记忆内容中涌现，而非独立生成后再匹配。

**切入角度**：将记忆单元视为"原子事实"，通过聚类和摘要递归构建层次结构——大纲就是记忆的组织形式，两者天然对齐。

**核心 idea**：大纲不是先验生成的，而是从记忆单元的层次化组织中自底向上涌现的。

## 方法详解

### 整体框架
三阶段流水线：(1) **记忆构造**——子主题探索+文档检索+factoid提取，构建细粒度记忆单元集合；(2) **记忆组织**——递归聚类+摘要+标题生成，将记忆单元组织为层次化大纲；(3) **文章生成**——按章节逐段生成+引用模块关联记忆单元到源文档。

### 关键设计

1. **细粒度记忆单元**:

    - 功能：从检索到的网页文档中提取独立的原子事实（factoid）作为记忆单元
    - 核心思路：定义五种记忆操作——[save]、[recall]、[extract]、[cluster]、[summarize]。[extract] 用 LLM 从文档中提取与主题相关的独立事实
    - 设计动机：整个文档块包含大量无关信息且存在指代歧义；原子事实更精确，利用率达 75%+（vs RAG 的 30%）

2. **递归层次化组织算法**:

    - 功能：将记忆单元自底向上组织为 Wikipedia 风格的层次大纲
    - 核心思路：
        - 对当前层的记忆单元进行 K-Means 聚类
        - 对每个聚类进行摘要
        - 用摘要集合提示 LLM 生成章节标题
        - 每个记忆单元按语义相似度分配到最近的章节 $l^* = \arg\max_{l'} \text{sim}(m, l')$
        - 对信息量大的章节递归执行上述过程，生成子章节
    - 设计动机：自底向上构建确保每个章节都有记忆单元支撑，避免"无证据章节"；递归深度根据信息量动态调整

3. **子主题探索器（Subtopic Explorer）**:

    - 功能：扩展搜索范围，覆盖主题的多个方面
    - 核心思路：初始检索后，对收集到的记忆单元进行摘要，从摘要中发现子主题，对子主题进行二次检索
    - 设计动机：单次搜索覆盖面有限，子主题探索将有效网页数提升 3 倍

4. **后置引用模块**:

    - 功能：为每个生成句子关联源记忆单元，实现可追溯引用
    - 核心思路：用 NLTK 分句后，用 LLM 匹配每句话与最相关的记忆单元，记忆单元保留源文档链接
    - 设计动机：细粒度记忆单元的优势——引用指向精确的事实而非长文档，验证更容易

### 损失函数 / 训练策略
- 无训练——纯提示工程框架，使用 GPT-4o 做大纲/生成，GPT-4o-mini 做其他任务
- 微调了 all-miniLM-L6-v2 作为向量数据库编码器，用 Wikipedia 章节标题-句子对训练

## 实验关键数据

### 主实验

| 数据集 | 方法 | 词数 | 实体数 | 引用召回(↑) | 引用精确(↑) | 引用率(↑) |
|--------|------|------|--------|-----------|-----------|----------|
| FreshWiki | RAG | 1712 | 96.00 | 67.72 | 66.50 | 86.09 |
| FreshWiki | STORM | 1647 | 73.66 | 58.10 | 67.06 | 72.81 |
| FreshWiki | **MOG** | **2049** | **131.40** | **82.14** | **76.57** | **95.91** |
| WikiStart | RAG | 1271 | 58.97 | 54.70 | 46.80 | 76.80 |
| WikiStart | STORM | 965 | 39.47 | 47.75 | 47.40 | 85.66 |
| WikiStart | **MOG** | **1451** | **105.83** | **77.23** | **68.64** | **95.89** |

### 消融实验

| 配置 | 章节数 | 词数 | 实体数 | 有效网页数 |
|------|--------|------|--------|----------|
| MOG 完整 | 21.46 | 2046 | 141 | 54.0 |
| w/o 子主题探索 | 9.78 | 1042 | 84 | 18.3 |
| w/o 记忆组织 | 8.18 | 1360 | 105 | 55.3 |

### 关键发现
- MOG 生成的文章实体数比 RAG 高 37%，引用召回高 14.4pp——更全面且更可验证
- 记忆利用率是核心优势——MOG 75%+ vs RAG ~30%，细粒度记忆单元避免了信息浪费
- 在低资源场景（WikiStart）下 MOG 更鲁棒——引用召回仅下降 2.93%，而 RAG/STORM 下降 ~10%
- 子主题探索器将有效网页数提升 3 倍，实体数提升 40%
- LLM 评估指标（Organization/Interest/Focus）上 MOG 与基线持平或略优，证明信息量提升不以质量为代价

## 亮点与洞察
- **"大纲从记忆中涌现"**是核心洞察——不是先规划再找证据，而是先收集证据再从中构建规划。这避免了大纲-记忆错位这一根本问题。
- **75%+ 的记忆利用率**极高——传统 RAG 检索的文档大部分被浪费，而 MOG 的细粒度提取确保了几乎每个记忆单元都有用。
- **递归组织算法**自然适应信息量——信息丰富的章节自动生成更多子章节，信息稀少的保持简洁。
- 后置引用+细粒度记忆使验证成本极低——用户可直接跳转到精确的源事实而非长文档。

## 局限与展望
- 多源信息冲突时缺乏鲁棒的事实核查机制
- factoid 作为记忆单元可能丢失时序/叙事上下文
- 依赖 GPT-4o，成本较高
- 仅在英语 Wikipedia 上验证，多语言能力未知
- K-Means 聚类的 K 值选择影响大纲质量，需要更自适应的方法

## 相关工作与启发
- **vs STORM**: STORM 从对话历史构建大纲，与实际记忆可能不对齐；MOG 直接从记忆构建，天然对齐
- **vs RAG**: RAG 用整个文档块，粗粒度且利用率低；MOG 的 factoid 级记忆更精确高效
- **vs Sauper & Barzilay (2009)**: 早期方法用模板大纲，不灵活；MOG 的递归组织可适应任意主题
- 该框架可应用于其他长篇结构化文本生成（如调研报告、技术文档）

## 评分
- 新颖性: ⭐⭐⭐⭐ "大纲从记忆涌现"的范式转换有价值，递归组织算法设计优雅
- 实验充分度: ⭐⭐⭐⭐ 两个数据集+消融+利用率分析+LLM评估，全面
- 写作质量: ⭐⭐⭐⭐ 结构清晰，图示直观，记忆操作定义规范
- 价值: ⭐⭐⭐⭐⭐ 对自动化知识库生成有重要实用价值，MOG 框架通用性强

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Detecting Sockpuppetry on Wikipedia Using Meta-Learning](detecting_sockpuppetry_on_wikipedia_using_meta-learning.md)
- [\[ACL 2025\] If Attention Serves as a Cognitive Model of Human Memory Retrieval, What is the Plausible Memory Representation?](if_attention_serves_as_a_cognitive_model_of_human_memory_retrieval_what_is_the_p.md)
- [\[ACL 2025\] Hierarchical Bracketing Encodings for Dependency Parsing as Tagging](hierarchical_bracketing_dep_parsing.md)
- [\[AAAI 2026\] LeanRAG: Knowledge-Graph-Based Generation with Semantic Aggregation and Hierarchical Retrieval](../../AAAI2026/others/leanrag_knowledge-graph-based_generation_with_semantic_aggregation_and_hierarchi.md)
- [\[ACL 2025\] Evaluating the Evaluation of Diversity in Commonsense Generation](evaluating_the_evaluation_of_diversity_in_commonsense_generation.md)

</div>

<!-- RELATED:END -->
