---
title: >-
  [论文解读] Self-Foveate: Enhancing Diversity and Difficulty of Synthesized Instructions from Unsupervised Text via Multi-Level Foveation
description: >-
  [ACL 2025][LLM 其他][指令合成] 提出 Self-Foveate 方法，受人类视觉注视机制启发，通过"微观-散射-宏观"三级注视策略，从无监督文本中系统性提取多粒度信息，合成具有更高多样性和难度的指令数据，用于 LLM 的指令微调。 LLM 指令微调需要大量高质量 SFT 数据，但人工标注成本高昂…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "指令合成"
  - "无监督文本"
  - "多粒度信息提取"
  - "数据多样性"
  - "数据难度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/self-foveate_enhancing_diversity_and_difficulty_of_synthesized_instructions_from/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/self-foveate_enhancing_diversity_and_difficulty_of_synthesized_instructions_from/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Self-Foveate: Enhancing Diversity and Difficulty of Synthesized Instructions from Unsupervised Text via Multi-Level Foveation

**会议**: ACL 2025  
**arXiv**: [2507.23440](https://arxiv.org/abs/2507.23440)  
**代码**: [有](https://github.com/Mubuky/Self-Foveate)  
**领域**: 其他  
**关键词**: 指令合成, 无监督文本, 多粒度信息提取, 数据多样性, 数据难度  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/self-foveate_enhancing_diversity_and_difficulty_of_synthesized_instructions_from/](https://papernotes.org/ACL2025/llm_nlp/self-foveate_enhancing_diversity_and_difficulty_of_synthesized_instructions_from/)  

## 一句话总结

提出 Self-Foveate 方法，受人类视觉注视机制启发，通过"微观-散射-宏观"三级注视策略，从无监督文本中系统性提取多粒度信息，合成具有更高多样性和难度的指令数据，用于 LLM 的指令微调。

## 研究背景与动机

LLM 指令微调需要大量高质量 SFT 数据，但人工标注成本高昂。从无监督文本合成指令数据是一种有前景的范式，因为大量无监督文本语料随处可获。然而现有自动合成方法存在两个关键不足：

**多样性不足**：合成的指令在结构和主题上往往呈现重复模式。例如 Self-QA 通过单步生成获取指令，产出的指令结构单调、类型单一

**难度不足**：缺乏控制指令复杂度的机制，合成结果多为简单问题，无法深入挖掘文本中实体间的复杂关系

核心洞察：无监督文本天然包含丰富的多粒度信息——从实体属性、跨区域隐含关系到整体修辞手法——但现有方法未能系统性地利用这些信息。

人类视觉系统的多层次处理（中央凹的细节捕捉 → 眼跳的跨区域整合 → 外周视野的全局感知）为多粒度文本理解提供了类比。

## 方法详解

### 整体框架

Self-Foveate 将无监督文本作为输入，通过三级注视机制提取不同粒度的信息，并配合三种合成范式生成指令数据：

$$\mathcal{D}_{\text{gen}} = \mathcal{F}(\mathcal{D}) = \bigcup_{d_i \in \mathcal{D}} \bigcup_{\mathcal{F}_j \in \mathcal{F}} \mathcal{F}_j(d_i)$$

### 关键设计

1. **Micro-foveate Level（微观注视层）**：提取细粒度注视元素 → 反向合成

    - 功能：从文本中提取所有实体及其属性（称为"注视元素"），关注次要实体和细粒度属性
    - 核心思路：先用 LLM 提取尽可能多的注视元素，再用嵌入余弦相似度过滤，保留与全文语义相关的元素
    - 反向合成：将每个注视元素视为潜在答案，引导 LLM 反向生成对应的问题指令
    - 设计动机：LLM 直接合成指令时倾向于关注显著表层内容，忽略次要实体和细粒度属性

2. **Scatter-foveate Level（散射注视层）**：提取注视元素并组合为注视组 → 直接合成

    - 功能：从文本中广泛提取注视元素，随机组合成注视组
    - 核心思路：将文本中分散的信息点组合在一起，迫使 LLM 发掘它们之间的隐含语义关联（因果链、比较关系、时间依赖等）
    - 直接合成：将注视组中每个元素作为指令的不可或缺组成部分，引导 LLM 合成需要跨实体推理的指令
    - 设计动机：无监督文本中散布着实体间的隐含关系，单步生成难以捕捉

3. **Macro-foveate Level（宏观注视层）**：识别修辞/修辞手法文本段 → 转录合成

    - 功能：识别文本中使用隐喻、夸张、反问、引用等修辞手法的段落（注视片段）
    - 核心思路：将这些含有深层交际意图的陈述性段落转换为疑问句或祈使句形式
    - 设计动机：修辞手法的深层含义超越字面内容，但 LLM 在缺乏明确引导时容易忽略

4. **Re-synthesis Module（再合成模块）**：处理初次合成中无法回答的指令

    - 单样本参考合成：每次处理一个失败指令，随机选取成功样本作为参考
    - 高创造力超参配置：调整 temperature、top-p 等参数，增加合成指令的变化
    - 迭代多轮进行，逐步替换无法回答的指令

### 损失函数 / 训练策略

合成的指令数据用于下游模型的标准 SFT 训练，使用 GPT-4o mini 或 DeepSeek-V3 作为教师 LLM 进行指令合成。

## 实验关键数据

### 多样性分析

| 数据集 | 方法 | SelfBLEU 多样性 ↑ | 嵌入多样性 ↑ |
|--------|------|-------------------|-------------|
| SQuAD | Self-QA | 0.593 | 0.838 |
| | Self-Foveate | **0.665** | **0.851** |
| HotpotQA | Self-QA | 0.463 | 0.823 |
| | Self-Foveate | **0.607** | **0.835** |
| FilmWiki | Self-QA | 0.406 | 0.687 |
| | Self-Foveate | **0.563** | **0.706** |

### 难度对比（Head-to-Head Win Rate）

| 数据集 | 对手 | Self-Foveate 胜率 |
|--------|------|-------------------|
| SQuAD | Self-QA | 70.64% |
| SQuAD | Wiki2023 | 80.83% |
| SQuAD | Bonito | 99.96% |
| HotpotQA | Self-QA | 89.52% |
| FilmWiki | Self-QA | 85.12% |

### 下游任务效果（Llama-3.1-8B + GPT-4o mini 合成）

| 方法 | SQuAD Recall | HotpotQA Recall | FilmWiki Recall |
|------|-------------|-----------------|-----------------|
| None | 0.309 | 0.244 | 0.212 |
| Self-QA | 0.367 | 0.372 | 0.328 |
| Self-Foveate | **0.484** | **0.507** | **0.512** |

### 消融实验

| 设置 | Recall | LLM Acc. |
|------|--------|----------|
| 完整 Self-Foveate | **0.484** | **0.490** |
| w/o Micro-Foveate | 0.283 | 0.277 |
| w/o Scatter-Foveate | 0.274 | 0.260 |
| w/o Macro-Foveate | 0.468 | 0.479 |

### 关键发现

1. Self-Foveate 在多样性和难度指标上全面超越所有基线，甚至接近或超过人工构建测试题的多样性水平
2. 三级注视机制均不可或缺，Scatter-foveate 和 Micro-foveate 移除后性能下降最为显著
3. 随着合成指令规模增加，Self-Foveate 与基线方法的差距持续扩大
4. 不同教师 LLM (GPT-4o mini vs DeepSeek-V3) 的结论一致

## 亮点与洞察

1. **生物启发设计**：从人类视觉注视机制到文本多粒度理解的类比非常自然且有效
2. **系统性设计**：三级注视 + 三种合成范式的组合实现了对文本信息的全方位挖掘
3. **反向合成的创新**：先有答案再生成问题的思路，有效避免了 LLM 忽略细粒度信息的问题
4. **实用价值高**：方法无需人工标注，可直接应用于任何无监督文本语料

## 局限与展望

1. 依赖教师 LLM（GPT-4o mini / DeepSeek-V3）进行指令合成，合成质量受限于教师能力
2. 注视元素的过滤使用简单的嵌入相似度，可能遗漏语义相关但表述差异大的信息
3. 未在对话、代码生成等更多下游任务类型上评估
4. Re-synthesis 模块的超参配置需要额外调优

## 相关工作与启发

- Self-QA：单步无监督文本 → 指令合成的代表性工作，Self-Foveate 在此基础上引入多粒度信息提取
- Bonito：利用预训练的专用 7B 模型合成指令，不依赖教师 LLM API 但灵活性受限
- Wiki2023：另一种基于无监督文本的 QA 对提取方法
- Self-Instruct：基于种子示例的指令引导合成，与本文的无监督文本范式互补

## 评分

- **新颖性**: ⭐⭐⭐⭐ 多层次注视机制的设计新颖且直觉化，三种合成范式的组合具有原创性
- **实验充分度**: ⭐⭐⭐⭐ 三个数据集、三个基座模型、多样性/难度/下游任务三维度评估、完整消融
- **写作质量**: ⭐⭐⭐⭐ 图文并茂，方法描述清晰，类比恰当
- **价值**: ⭐⭐⭐⭐ 为无监督指令合成提供了系统性的多粒度信息利用框架

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Enhancing the Comprehensibility of Text Explanations via Unsupervised Concept Discovery](enhancing_the_comprehensibility_of_text_explanations_via_unsupervised_concept_di.md)
- [\[ACL 2025\] MExGen: Multi-Level Explanations for Generative Language Models](mexgen_multi_level_explanations.md)
- [\[ACL 2025\] Enhancing Character-Level Understanding in LLMs through Token Internal Structure Learning](character_level_understanding.md)
- [\[ACL 2025\] Just a Scratch: Enhancing LLM Capabilities for Self-Harm Detection through Intent Refinement](just_a_scratch_enhancing_llm_capabilities_for_self-harm_detection_through_intent.md)
- [\[ACL 2025\] Diversity-oriented Data Augmentation with Large Language Models](diversity_data_augmentation.md)

</div>

<!-- RELATED:END -->
