---
title: >-
  [论文解读] Hallucination as an Upper Bound: A New Perspective on Text-to-Image Evaluation
description: >-
  [NeurIPS 2025 (Workshop: Generative and Protective AI for Content Creation)][幻觉检测][幻觉] 提出将文本到图像（T2I）模型中的幻觉定义为**偏差驱动的偏离**，建立了包含属性、关系和物体三类幻觉的分类学，并论证幻觉评估作为提示对齐评估的"上界"，可揭示模型隐藏偏差。
tags:
  - "NeurIPS 2025 (Workshop: Generative and Protective AI for Content Creation)"
  - "幻觉检测"
  - "幻觉"
  - "T2I 评估"
  - "对齐上界"
  - "偏差检测"
  - "分类学"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/hallucination/hallucination_as_an_upper_bound_a_new_perspective_on_text-to-image_evaluation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/hallucination/hallucination_as_an_upper_bound_a_new_perspective_on_text-to-image_evaluation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hallucination as an Upper Bound: A New Perspective on Text-to-Image Evaluation

**会议**: NeurIPS 2025 (Workshop: Generative and Protective AI for Content Creation)  
**arXiv**: [2509.21257](https://arxiv.org/abs/2509.21257)  
**代码**: 无  
**领域**: 幻觉检测  
**关键词**: 幻觉, T2I 评估, 对齐上界, 偏差检测, 分类学  
**网页版**: [https://papernotes.org/NeurIPS2025/hallucination/hallucination_as_an_upper_bound_a_new_perspective_on_text-to-image_evaluation/](https://papernotes.org/NeurIPS2025/hallucination/hallucination_as_an_upper_bound_a_new_perspective_on_text-to-image_evaluation/)  

## 一句话总结

提出将文本到图像（T2I）模型中的幻觉定义为**偏差驱动的偏离**，建立了包含属性、关系和物体三类幻觉的分类学，并论证幻觉评估作为提示对齐评估的"上界"，可揭示模型隐藏偏差。

## 研究背景与动机

### 幻觉在 T2I 领域的缺失

幻觉（Hallucination）在大语言模型（LLM）和视觉-语言模型（VLM）中已被广泛研究：

| 领域 | 幻觉定义 | 研究深度 |
|:---|:---|:---|
| LLM | 生成与事实不符的内容 | 深入（大量 survey 和 benchmark） |
| VLM | 生成与图像不符的描述 | 持续发展（HaluEval, THRONE 等） |
| **T2I** | **未被清晰定义** | **几乎空白** |

现有的 T2I 评估主要关注**对齐度（alignment）**：

- TIFA：基于问答的提示忠实度
- GenEval：组合生成能力
- T2I-CompBench：组合性基准
- VQAScore：基于视觉问答的评分

这些方法只检查"提示要求的内容是否出现"，而忽略了"模型在提示之外生成了什么"。

### 下界 vs. 上界

本文提出了一个关键洞察：

| 评估维度 | 含义 | 类型 |
|:---|:---|:---|
| 对齐评估 | 提示要求的元素是否出现？ | **下界**（Lower Bound） |
| 幻觉评估 | 模型在提示之外添加了什么？ | **上界**（Upper Bound） |

仅关注对齐度只能给出性能的下界。完整的评估需要同时检测模型自行添加的未受提示驱动的内容——即幻觉。

## 方法详解

### 整体框架

本文是一篇**立场论文（position paper）**，核心贡献是概念性的：
1. 定义 T2I 中的幻觉
2. 建立三类幻觉的分类学
3. 区分幻觉与对齐错误
4. 论证幻觉评估作为评估上界的必要性

### 关键设计

#### 幻觉 vs. 对齐错误

| 现象 | 对齐错误 | 幻觉 |
|:---|:---|:---|
| 定义 | 未正确渲染提示指定的内容 | 添加了提示未指定的内容 |
| 例子 | "红色汽车"生成为蓝色 | "汽车"生成了路上的行人 |
| 方向 | 模型遗漏/错误 | 模型新增 |
| 来源 | 理解/渲染能力不足 | 模型内部偏差/先验 |

#### 幻觉分类学

##### 1. 物体幻觉（Object Hallucination）

生成提示中未提及的实体。

形式化：设提示 $P$ 指定物体集合 $O = \{o_1, \ldots, o_n\}$，若生成图像包含非空集合 $O'$ 且 $O' \cap O = \emptyset$，则 $O'$ 构成物体幻觉。

| 提示 | 期望内容 | 幻觉内容 | 偏差来源 |
|:---|:---|:---|:---|
| "a bowl of apples" | 苹果碗 | 碗里出现橙子 | 场景补全偏差 |
| "a horse" | 马 | 马上出现骑手 | 共现统计 |
| "a street with cars" | 有车的街道 | 出现行人、自行车 | 场景完整性偏差 |

##### 2. 属性幻觉（Attribute Hallucination）

模型为提示未指定属性的物体赋予特定视觉属性。

形式化：设提示 $P$ 包含物体 $o$ 但无显式属性。若图像中 $o$ 具有属性 $a'$（非 $P$ 蕴含），则 $a'$ 为属性幻觉。

| 提示 | 期望输出 | 幻觉属性 | 反映的偏差 |
|:---|:---|:---|:---|
| "a doctor" | 医生（中性） | 男性、白大褂 | 性别/职业刻板印象 |
| "a wedding cake" | 婚礼蛋糕 | 白色、多层 | 文化默认值 |
| "a child" | 儿童 | 微笑、户外、整洁衣物 | 理想化情感默认 |

##### 3. 关系幻觉（Relation Hallucination）

模型在物体之间插入未在提示中描述的关系。

形式化：设提示 $P$ 包含物体 $O = \{o_1, o_2\}$ 且无显式关系。若图像包含关系 $r$（非 $P$ 蕴含），则 $r$ 为关系幻觉。

| 提示 | 期望构图 | 幻觉关系 | 反映的偏差 |
|:---|:---|:---|:---|
| "a man and a dog" | 男人和狗并存 | 男人遛狗（牵绳） | 控制/所有权关联 |
| "a woman and a laptop" | 女人和笔记本 | 女人在打字 | 工作场景关联 |
| "a child and a book" | 儿童和书 | 儿童在阅读 | 学习叙事关联 |

### 训练策略

本文不涉及任何训练。它是一个概念框架论文，旨在为未来的 T2I 幻觉基准和评估方法奠定基础。

## 实验关键数据

### 概念框架对比

本文为立场论文，不包含传统实验。核心贡献在于概念组织。以下对比现有评估维度：

| 评估方法 | 检测物体缺失 | 检测属性错误 | 检测关系错误 | 检测额外物体 | 检测隐含偏差 |
|:---|:---|:---|:---|:---|:---|
| TIFA | ✓ | ✓ | 部分 | ✗ | ✗ |
| GenEval | ✓ | ✓ | ✓ | ✗ | ✗ |
| T2I-CompBench | ✓ | ✓ | ✓ | ✗ | ✗ |
| VQAScore | ✓ | ✓ | 部分 | ✗ | ✗ |
| iHallA | ✓ | ✓ | ✓ | 部分 | ✗ |
| **本文框架** | ✓ | ✓ | ✓ | **✓** | **✓** |

### 评估维度的完整性对比

| 维度 | 对齐评估（下界） | 幻觉评估（上界） |
|:---|:---|:---|
| 核心问题 | 提示要求的是否存在？ | 模型添加了什么额外的？ |
| 捕捉的偏差 | 能力不足 | 隐含偏差和先验 |
| 评估方向 | 缺失检测 | 新增检测 |
| 完整性 | 必要但不充分 | 补充性维度 |
| 现有工作量 | 大量 | **几乎空白** |

### 关键发现

1. **对齐评估是不完整的**：现有 T2I 评估方法只检查"是否缺少什么"，不检查"是否多了什么"。两者结合才能给出完整的评估图景。

2. **幻觉揭示隐藏偏差**：物体幻觉反映场景补全偏差，属性幻觉反映社会刻板印象，关系幻觉反映过度学习的关联。当前对齐评估完全忽略了这些问题。

3. **三类幻觉的独立性**：物体、属性和关系幻觉是三个独立维度，分别涉及不同的评估挑战（实体检测 vs. 属性识别 vs. 关系推理）。

4. **对模型部署的影响**：幻觉损害了可控性、中立性和信任——这些在实际部署中至关重要的因素在现有评估中被忽视。

## 亮点与洞察

- **下界/上界的比喻很精彩**：将对齐看作下界、幻觉看作上界，为评估提供了清晰的思维框架
- **社会偏差的视角**：属性幻觉直接关联到 AI 公平性问题（如性别、文化刻板印象）
- **填补评估空白**：明确指出了 T2I 评估领域的一个系统性盲点
- **实践指导**：为构建新的 T2I 幻觉基准提供了明确的分类维度

## 局限与展望

- **缺乏实验验证**：作为立场论文，未提供定量实验或基准测试
- **缺少评估方法**：提出了分类学但未设计具体的检测方法或评估指标
- **"幻觉"定义的边界模糊**：模型补全场景有时是合理的（如生成背景），何时算幻觉需要更清晰的界定
- **未讨论与 VLM 幻觉的联系**：T2I 幻觉评估可能可以借鉴 VLM 幻觉检测的方法
- **Workshop 论文篇幅限制**：很多想法只是粗略提出，缺乏深入展开

## 相关工作与启发

- **Huang et al. (2025)**：LLM 幻觉综述
- **Bai et al. (2024)**：VLM 幻觉研究
- **TIFA (Hu et al., 2023)**：基于问答的 T2I 评估
- **GenEval (Ghosh et al., 2023)**：组合生成评估
- **T2I-CompBench (Huang et al., 2023)**：组合性基准
- **iHallA (Lim et al., 2025)**：部分涉及 T2I 幻觉
- 本文的分类学可以指导未来基准的设计，特别是在偏差审计方面

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 首次系统框架化 T2I 幻觉
- **技术深度**: ⭐⭐ — 概念性工作，无技术方法或实验
- **实用性**: ⭐⭐⭐ — 为未来基准设计提供方向但本身不可直接使用
- **清晰度**: ⭐⭐⭐⭐⭐ — 写作清晰，例子生动
- **综合评分**: 6/10

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Rethinking Evaluation for LLM Hallucination Detection: A Desiderata, A New RAG-based Benchmark, New Insights](../../ACL2026/hallucination/rethinking_evaluation_for_llm_hallucination_detection_a_desiderata_a_new_rag-bas.md)
- [\[ACL 2025\] Automated Explanation Generation and Hallucination Detection for Heritage Image Retrieval](../../ACL2025/hallucination/automated_explanation_generation_and_hallucination_detection_for_heritage_image_.md)
- [\[ACL 2025\] ReefKnot: A Comprehensive Benchmark for Relation Hallucination Evaluation, Analysis and Mitigation in Multimodal Large Language Models](../../ACL2025/hallucination/reefknot_a_comprehensive_benchmark_for_relation_hallucination_evaluation_analysi.md)
- [\[CVPR 2025\] PhD: A ChatGPT-Prompted Visual Hallucination Evaluation Dataset](../../CVPR2025/hallucination/phd_a_chatgpt-prompted_visual_hallucination_evaluation_dataset.md)
- [\[ACL 2025\] TreeCut: A Synthetic Unanswerable Math Word Problem Dataset for LLM Hallucination Evaluation](../../ACL2025/hallucination/treecut_a_synthetic_unanswerable_math_word_problem_dataset_for_llm_hallucination.md)

</div>

<!-- RELATED:END -->
