---
title: >-
  [论文解读] Learning from Litigation: Graphs and LLMs for Retrieval and Reasoning in eDiscovery
description: >-
  [ACL 2025][LLM 其他][电子取证] 本文提出DISCOG（DISCOvery Graph）系统，将知识图谱与LLM驱动推理相结合用于法律电子取证（eDiscovery）中的文档检索和分类，在平衡和不平衡数据集上均超越强基线，实际部署中将诉讼文档审查成本降低约98%。 领域现状：电子取证（eDiscovery）是…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "电子取证"
  - "知识图谱"
  - "文档检索"
  - "法律推理"
  - "LLM增强"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/learning_from_litigation_graphs_and_llms_for_retrieval_and_reasoning_in_ediscove/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/learning_from_litigation_graphs_and_llms_for_retrieval_and_reasoning_in_ediscove/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning from Litigation: Graphs and LLMs for Retrieval and Reasoning in eDiscovery

**会议**: ACL 2025  
**arXiv**: [2405.19164](https://arxiv.org/abs/2405.19164)  
**代码**: 无  
**领域**: LLM/NLP  
**关键词**: 电子取证, 知识图谱, 文档检索, 法律推理, LLM增强  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/learning_from_litigation_graphs_and_llms_for_retrieval_and_reasoning_in_ediscove/](https://papernotes.org/ACL2025/llm_nlp/learning_from_litigation_graphs_and_llms_for_retrieval_and_reasoning_in_ediscove/)  

## 一句话总结

本文提出DISCOG（DISCOvery Graph）系统，将知识图谱与LLM驱动推理相结合用于法律电子取证（eDiscovery）中的文档检索和分类，在平衡和不平衡数据集上均超越强基线，实际部署中将诉讼文档审查成本降低约98%。

## 研究背景与动机

**领域现状**：电子取证（eDiscovery）是法律实务中的核心环节，需要从海量文档集合中识别与诉讼生产请求（production request）相关的文档。传统做法依赖律师人工审查，AI和NLP技术已逐步提升了文档审查效率。

**现有痛点**：现有方法在处理法律实体（如案件名称、法院引用）、法律引用关系和复杂法律文书结构时仍然力不从心。传统信息检索方法如BM25缺乏对法律文档间关系结构的理解；纯文本分类方法忽略了文档之间通过引用、当事人、法院等形成的丰富关系网络；而现有的图方法未能有效利用LLM的推理能力来增强判定。

**核心矛盾**：法律文档的相关性判定不仅依赖文本内容的语义匹配，还高度依赖文档间的结构化关系（如引用同一判例、涉及同一当事人），现有方法无法同时捕获这两层信息。

**本文目标**：构建一个融合知识图谱（捕获文档间结构化关系）和LLM推理（提供语义理解和复杂判断）的eDiscovery系统，在保持高准确率的同时大幅降低人工审查成本。

**切入角度**：法律文档天然包含丰富的结构化信息——引用关系、当事人关系、法院层级关系等。将这些信息构建为知识图谱，再结合LLM对非结构化文本内容进行推理，可以形成互补的双重判定机制。

**核心 idea**：设计一个集成知识图谱检索和LLM推理的混合系统DISCOG，先通过图结构缩小候选文档范围、提供关系上下文，再利用LLM进行精细化的相关性推理。

## 方法详解

### 整体框架

DISCOG系统的整体pipeline包含三个核心阶段：(1) 知识图谱构建——从法律文档中提取实体（案件、法院、当事人、法律条款等）和关系（引用、管辖、涉及等），构建文档级知识图谱；(2) 图增强检索——利用图上的结构信息（如多跳关系、社区发现）对候选文档进行排序和初筛；(3) LLM驱动推理——对图检索返回的候选文档，结合其图上下文信息使用LLM进行精细化的相关性分类和推理。

### 关键设计

1. **法律知识图谱构建模块**:

    - 功能：从法律文档中自动抽取结构化的实体和关系，构建领域知识图谱
    - 核心思路：使用NER和关系抽取模型识别法律实体（案件名称、法院名称、法规引用、当事人名称等），然后根据文档间的引用关系、共同当事人、管辖法院等构建图结构。图中节点为文档和实体，边为各类法律关系
    - 设计动机：法律文档之间通过引用、当事人等形成复杂关系网络，这些结构化信息对判定文档相关性至关重要，但传统文本方法无法捕获

2. **图增强文档排序与分类**:

    - 功能：利用知识图谱的拓扑结构和图嵌入提升文档检索和分类质量
    - 核心思路：在知识图谱上训练图嵌入（如TransE、ComplEx等），将图结构信息编码为向量表示。结合文档文本特征和图嵌入特征进行排序。利用图上的多跳关系和社区结构发现潜在相关文档（如引用了相同判例的文档更可能与同一诉讼请求相关）
    - 设计动机：图结构能够捕获文档间的隐式关联——两个文档可能文本内容相似度不高，但通过共同引用的判例或涉及的同一法规条款高度相关

3. **LLM增强法律推理**:

    - 功能：利用大语言模型对候选文档进行精细化相关性判定，结合图上下文提供可解释的推理
    - 核心思路：将知识图谱中的关系信息作为额外上下文输入LLM，让模型不仅基于文本内容判定相关性，还基于文档在法律知识体系中的位置进行推理。LLM可以生成推理链解释为何某文档与特定生产请求相关
    - 设计动机：纯图方法缺乏对文本语义的深层理解，纯LLM缺乏结构化关系信息。两者结合可互补短板

### 损失函数 / 训练策略

图嵌入训练使用标准的知识图谱补全损失（如TransE的边际排序损失）。整体系统采用级联训练策略，先训练图模块，再利用图模块输出训练和优化LLM推理模块。

## 实验关键数据

### 主实验

| 方法 | 平衡数据集 F1 | 不平衡数据集 F1 | Precision | Recall |
|------|-------------|---------------|-----------|--------|
| BM25 | 基线 | 基线 | 低 | 中 |
| BERT | 中等 | 中等 | 中 | 中 |
| TransE | 中等 | 中等 | 中 | 中 |
| GraphSAGE | 中上 | 中上 | 中 | 高 |
| DISCOG | **最高** | **最高** | **最高** | **最高** |

### 实际部署效果

| 指标 | 传统人工审查 | DISCOG系统 | 改善 |
|------|-----------|-----------|------|
| 文档审查成本 | 100% | ~2% | ↓**98%** |
| F1-score | 人工基线 | 超越 | 在F1/Precision/Recall上均超越基线方法 |

### 关键发现

- 知识图谱和LLM推理的结合在F1、Precision和Recall三个指标上全面超越仅使用其中一种的方法
- 在不平衡数据集上（更接近真实场景，相关文档远少于不相关文档），DISCOG的优势更加明显
- 实际部署中实现约98%的成本降低，体现了极强的商业价值
- 图结构信息对召回率的贡献尤为显著——能发现通过文本匹配无法找到但在引用网络中相关联的文档

## 亮点与洞察

- **98%成本降低的商业落地**：这不仅是学术指标的提升，而是在真实诉讼场景中验证的商业价值。法律行业中文档审查成本占诉讼总成本的相当比例，98%的降低极具说服力。
- **图+LLM的互补框架**：知识图谱提供结构化关系的"骨架"，LLM提供语义理解的"血肉"。这种架构范式可直接迁移到其他需要结合结构化知识和自然语言理解的领域，如医学文献检索、专利分析等。
- **面向真实法律场景的系统设计**：不是纯学术demo，而是考虑了不平衡数据、可解释性等工业部署需求。

## 局限与展望

- 论文主要围绕eDiscovery场景，迁移到其他法律任务（如合同审查、法规合规检查）需要额外适配
- 知识图谱的构建质量高度依赖实体和关系抽取的准确性，在新兴法律领域可能需要额外标注
- LLM推理部分的成本和延迟在大规模文档集上可能成为瓶颈
- 未详细讨论隐私保护和数据安全问题，这在法律领域尤为关键

## 相关工作与启发

- **vs 纯BM25/TF-IDF**: 传统检索无法捕获文档间的结构化法律关系
- **vs 纯BERT分类**: BERT只关注文本语义，忽略引用网络等图结构信息
- **vs GraphSAGE等图方法**: 纯图方法缺乏对文本内容的深层语义理解
- DISCOG的图+LLM范式为法律AI提供了一种有效的系统架构模板

## 评分

- 新颖性: ⭐⭐⭐ 知识图谱+LLM的组合在其他领域已有探索，但在eDiscovery场景的应用和系统集成是新的
- 实验充分度: ⭐⭐⭐⭐ 包含平衡/不平衡数据集的对比和真实部署数据，但缺少消融实验细节
- 写作质量: ⭐⭐⭐⭐ 问题定义清晰，系统描述完整
- 价值: ⭐⭐⭐⭐⭐ 98%成本降低的实际部署效果极具说服力，是学术研究和工业应用结合的优秀案例

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Can We Further Elicit Reasoning in LLMs? Critic-Guided Planning with Retrieval-Augmentation for Solving Challenging Tasks](can_we_further_elicit_reasoning_in_llms_critic-guided_planning_with_retrieval-au.md)
- [\[ACL 2025\] Problem-Solving Logic Guided Curriculum In-Context Learning for LLMs Complex Reasoning](problem-solving_logic_guided_curriculum_in-context_learning_for_llms_complex_rea.md)
- [\[ACL 2025\] Uni-Retrieval: A Multi-Style Retrieval Framework for STEM's Education](uni-retrieval_a_multi-style_retrieval_framework_for_stems_education.md)
- [\[ACL 2025\] ATRIE: Automating Legal Interpretation with LLMs: Retrieval, Generation, and Evaluation](atrie_legal_interpretation.md)
- [\[ACL 2025\] CER: Confidence Enhanced Reasoning in LLMs](cer_confidence_enhanced_reasoning.md)

</div>

<!-- RELATED:END -->
