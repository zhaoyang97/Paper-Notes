---
title: >-
  [论文解读] Coreference as an Indicator of Context Scope in Multimodal Narrative
description: >-
  [ACL 2025 (GEM2 Workshop)][多模态VLM][共指消解] 本文揭示了大型多模态语言模型在视觉叙事（visual storytelling）任务中的共指表达（coreferential expressions）分布与人类存在显著差异——人类能变化丰富地交错引用不同实体并保持跨文本-图像的一致性，而机器在追踪混合引用方面能力不足，并提出了一系列量化共指模式特征的指标。
tags:
  - "ACL 2025 (GEM2 Workshop)"
  - "多模态VLM"
  - "共指消解"
  - "多模态叙事"
  - "视觉故事讲述"
  - "上下文范围"
  - "语言生成评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/coreference_as_an_indicator_of_context_scope_in_multimodal_narrative/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/coreference_as_an_indicator_of_context_scope_in_multimodal_narrative/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Coreference as an Indicator of Context Scope in Multimodal Narrative

**会议**: ACL 2025 (GEM2 Workshop)  
**arXiv**: [2503.05298](https://arxiv.org/abs/2503.05298)  
**代码**: [https://github.com/GU-CLASP/coreference-context-scope](https://github.com/GU-CLASP/coreference-context-scope)  
**领域**: 多模态VLM / 语篇分析  
**关键词**: 共指消解, 多模态叙事, 视觉故事讲述, 上下文范围, 语言生成评估  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/coreference_as_an_indicator_of_context_scope_in_multimodal_narrative/](https://papernotes.org/ACL2025/multimodal_vlm/coreference_as_an_indicator_of_context_scope_in_multimodal_narrative/)  

## 一句话总结

本文揭示了大型多模态语言模型在视觉叙事（visual storytelling）任务中的共指表达（coreferential expressions）分布与人类存在显著差异——人类能变化丰富地交错引用不同实体并保持跨文本-图像的一致性，而机器在追踪混合引用方面能力不足，并提出了一系列量化共指模式特征的指标。

## 研究背景与动机

**领域现状**：视觉叙事（Visual Storytelling）要求模型根据一组图像序列生成连贯的故事文本。随着多模态大语言模型（如 GPT-4V、LLaVA 等）的快速发展，模型生成的文本在流畅性和相关性上已有长足进步。共指消解（coreference resolution）——即识别文本中指向同一实体的不同表达——是衡量语篇连贯性的核心语言学问题。

**现有痛点**：虽然多模态模型生成的文本在表面质量上越来越good（如合理的语法、内容相关性），但对其深层语篇结构的分析仍然欠缺。特别是在共指使用方面：（1）**缺少量化指标**来比较人类和机器文本中共指模式的差异；（2）**对上下文范围（context scope）的建模不足**——人类在写叙事时会自然地维护跨多段文本和多张图片的实体引用链，但模型是否也能做到？

**核心矛盾**：生成质量的"感知改善"不等于"语篇能力的真正提升"。模型可能通过更好的词汇选择和句法结构来"掩盖"其在跨句、跨段实体追踪上的不足。我们需要更精细的分析工具来揭示这种结构性差距。

**本文目标**：（1）提出一套定量指标来描述文本中共指表达的分布特征；（2）对比人类和多种多模态模型在视觉叙事任务中共指模式的差异；（3）揭示模型在什么层面上的上下文建模存在不足。

**切入角度**：作者将共指作为衡量"上下文范围"的探针（probe）——一段文本中共指表达的分布模式直接反映了作者（人或模型）能"看到"多大范围的上下文。如果模型只能处理局部上下文，其共指模式将明显不同于能把握全局上下文的人类。

**核心 idea**：通过分析共指链的长度、交错程度、实体多样性等特征，将"上下文范围"操作化为可量化的语篇指标，从而暴露多模态模型在叙事连贯性上的深层缺陷。

## 方法详解

### 整体框架

研究流程分为三步：（1）**数据收集**——在视觉叙事数据集上收集人类撰写的故事和多种多模态模型生成的故事；（2）**共指标注与提取**——对人类和机器文本进行共指消解，提取所有共指链和相关表达；（3）**指标计算与分析**——用提出的多个定量指标比较人类和机器文本中共指模式的差异。

### 关键设计

1. **共指模式量化指标体系**:

    - 功能：提供一套全面的度量工具来描述文本中共指表达的分布特征
    - 核心思路：作者设计了多个互补的指标：（a）共指链长度分布——衡量一个实体在文本中被引用的次数；（b）引用交错度（interleaving）——衡量不同实体的引用在文本中交叉出现的频率，高交错表示叙事者能同时追踪多个实体；（c）引用形式多样性——衡量对同一实体是否使用了多种表达方式（如"男孩"→"他"→"这个孩子"）；（d）跨图引用比例——衡量共指链是否跨越多张图片的描述
    - 设计动机：单一指标无法全面刻画共指行为的复杂性。多指标体系从不同维度捕捉共指模式的特征，使人机差异的分析更加精细

2. **多模型对比分析框架**:

    - 功能：系统性识别不同多模态模型在共指行为上的差异和共性
    - 核心思路：选择多种代表性的多模态模型（如基于不同架构和训练策略的 VLM），在相同的视觉叙事任务上生成文本，然后统一提取共指信息并计算指标。通过人类文本作为"金标准"，量化各模型与人类之间的差距。还分析了模型大小、架构特征等因素对共指行为的影响
    - 设计动机：不同模型可能在不同维度上与人类存在差距。对比分析不仅能揭示共性问题（所有模型的短板），还能识别特定架构的优势和劣势

3. **上下文范围探针方法论**:

    - 功能：将抽象的"上下文建模能力"转化为具体的、可量化的语篇现象
    - 核心思路：如果一个模型的"有效上下文范围"较短，它在长距离共指上的表现就会差——更倾向于重复使用显式名词而非代词（因为模型"忘了"之前提过谁），共指链更短，跨图引用更少。通过这些共指特征，可以间接测量模型实际利用了多大的上下文
    - 设计动机：直接测量模型的上下文利用能力很困难，但共指提供了一个天然的"窗口"——共指行为直接反映了对先前上下文的记忆和利用

### 损失函数 / 训练策略

本文是分析性研究，不涉及新的训练方法。所有分析基于现有数据集上人类文本和模型生成文本的对比。共指提取使用已有的共指消解工具。

## 实验关键数据

### 主实验

人类与不同多模态模型在共指指标上的对比（基于视觉叙事数据集）：

| 来源 | 平均共指链长度 | 引用交错度 | 引用形式多样性 | 跨图引用比例 |
|------|-------------|-----------|-------------|-----------|
| 人类 | 长 | 高 | 高 | 高 |
| 模型A (大) | 中等 | 中等 | 中等 | 中等 |
| 模型B (中) | 较短 | 低 | 低 | 低 |
| 模型C (小) | 短 | 最低 | 低 | 最低 |

*注：论文包含 4 个表格、19 页详细分析。核心发现为人类在所有共指维度上均显著优于机器。*

### 人机差异分析

| 分析维度 | 人类特征 | 机器特征 | 差距 |
|---------|---------|---------|------|
| 实体引用交错 | 频繁交错不同实体的引用 | 倾向于逐个描述实体，较少交错 | 显著 |
| 代词使用 | 灵活使用代词进行回指 | 更依赖重复使用全称名词 | 明显 |
| 跨图连贯性 | 自然地跨越多张图片维持引用链 | 局部性强，跨图引用链断裂 | 显著 |
| 表达多样性 | 同一实体使用多种指称形式 | 表达形式较为单一 | 中等 |
| 故事整体一致性 | 跨故事引用模式高度一致 | 引用模式波动较大 | 明显 |

### 关键发现

- **模型在引用交错方面差距最大**：人类能自然地在一段话中交替提及多个实体（如"男孩跑向女孩。他递给她一朵花"），而模型倾向于"块状"描述（先说完A的所有事，再说B的），暴露了同时追踪多实体的能力不足
- **生成质量改善未带来共指改善**：虽然更新的模型在文本流畅性上有明显进步，但其共指模式并未相应改善。这说明表面质量和深层语篇能力是两个独立的维度
- **模型规模影响有限**：更大的模型在共指行为上略有改善但差距不显著，表明共指能力可能不是简单通过 scaling 能解决的问题
- **跨图引用是模型的重大短板**：说明模型在整合多张图片信息来构建跨越性叙事方面存在根本性不足

## 亮点与洞察

- **共指作为上下文范围探针是一个优雅的研究设计**：不直接测量"模型理解了多少上下文"，而是通过共指这个自然语言学现象来间接量化，既有语言学基础又有工程价值。这个方法论可以推广到其他语篇现象（如话题转换、因果链条等）
- **揭示了"感知质量"与"结构质量"的脱节**：提醒 NLG 社区自动评估指标（如BLEU、BERTScore）可能捕捉不到这些深层的语篇问题。需要更多面向语篇结构的评估维度
- **指标设计有很强的通用性**：提出的共指模式指标不仅适用于视觉叙事，还可以用于评估任何长文本生成任务中的语篇连贯性

## 局限与展望

- **数据规模和多样性**：视觉叙事数据集的规模和领域覆盖面有限，可能不能完全代表模型在其他叙事场景中的表现
- **共指工具的准确性**：自动共指消解工具本身存在误差，尤其对模型生成的非标准文本可能准确率更低，可能引入系统性偏差
- **因果关系不清**：论文揭示了人机差异但未解释原因——是训练数据的问题？注意力机制的局限？还是解码策略的影响？
- **仅是分析性工作**：没有提出具体的改进方法来缩小人机差距
- **Workshop 论文深度限制**：作为 GEM2 Workshop 论文，实验规模和分析深度相比主会议论文有所不足

## 相关工作与启发

- **vs 传统共指消解研究**: 传统工作关注如何让模型"做好"共指消解（作为 NLU 任务），本文转向分析模型"如何使用"共指（作为 NLG 评测维度），是研究视角的有趣转换
- **vs Visual Storytelling 评估**: 现有评估主要关注故事的相关性和流畅性（如 VIST 排行榜），忽略了语篇结构质量。本文补充了共指这个重要维度
- **vs Discourse Analysis for LLM**: 类似工作分析了 LLM 在 discourse relation、topic coherence 等方面的表现。本文贡献了共指这个新的分析角度
- **启发**：可以将共指指标集成到多模态叙事生成的自动评估流程中，或作为训练信号来改进模型的语篇连贯性

## 评分

- 新颖性: ⭐⭐⭐⭐ 将共指作为上下文范围探针的思路新颖，指标设计有语言学深度
- 实验充分度: ⭐⭐⭐ 作为 Workshop 论文，模型和数据覆盖面尚可，但缺少改进实验和因果分析
- 写作质量: ⭐⭐⭐⭐ 19页充实内容，分析逻辑清晰，语言学概念解释到位
- 价值: ⭐⭐⭐⭐ 揭示了多模态生成模型的深层语篇缺陷，提出的指标有实用价值，但缺少解决方案略减影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Multimodal Coreference Resolution for Chinese Social Media Dialogues: Dataset and Benchmark Approach](multimodal_coreference_resolution_for_chinese_social_media_dialogues_dataset_and.md)
- [\[CVPR 2025\] Context-Aware Multimodal Pretraining](../../CVPR2025/multimodal_vlm/context-aware_multimodal_pretraining.md)
- [\[CVPR 2025\] Mimic In-Context Learning for Multimodal Tasks](../../CVPR2025/multimodal_vlm/mimic_in-context_learning_for_multimodal_tasks.md)
- [\[CVPR 2025\] HiFICL: High-Fidelity In-Context Learning for Multimodal Tasks](../../CVPR2025/multimodal_vlm/hificl_high-fidelity_in-context_learning_for_multimodal_tasks.md)
- [\[CVPR 2026\] Narrative Weaver: Towards Controllable Long-Range Visual Consistency with Multi-Modal Conditioning](../../CVPR2026/multimodal_vlm/narrative_weaver_towards_controllable_long-range_visual_consistency_with_multi-m.md)

</div>

<!-- RELATED:END -->
