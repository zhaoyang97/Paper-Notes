---
title: >-
  [论文解读] Chinese Grammatical Error Correction With Pre-trained Models and Linguistic Clues
description: >-
  [ACL 2025][预训练][中文语法纠错] 本文提出一种融合预训练语言模型和多层级语言学线索（拼音、字形、句法依存）的中文语法纠错方法，通过显式注入语言学先验知识提升纠错模型对中文特有错误类型的识别和修正能力。 领域现状：语法纠错（Grammatical Error Correction, GEC）是NLP的经典任务…
tags:
  - "ACL 2025"
  - "预训练"
  - "中文语法纠错"
  - "预训练模型"
  - "语言学线索"
  - "GEC"
  - "多粒度特征"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_pretraining/chinese_grammatical_error_correction_with_pre-trained_models_and_linguistic_clue/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_pretraining/chinese_grammatical_error_correction_with_pre-trained_models_and_linguistic_clue/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Chinese Grammatical Error Correction With Pre-trained Models and Linguistic Clues

**会议**: ACL 2025  
**领域**: LLM预训练  
**关键词**: 中文语法纠错, 预训练模型, 语言学线索, GEC, 多粒度特征  
**网页版**: [https://papernotes.org/ACL2025/llm_pretraining/chinese_grammatical_error_correction_with_pre-trained_models_and_linguistic_clue/](https://papernotes.org/ACL2025/llm_pretraining/chinese_grammatical_error_correction_with_pre-trained_models_and_linguistic_clue/)  

## 一句话总结
本文提出一种融合预训练语言模型和多层级语言学线索（拼音、字形、句法依存）的中文语法纠错方法，通过显式注入语言学先验知识提升纠错模型对中文特有错误类型的识别和修正能力。

## 研究背景与动机

**领域现状**：语法纠错（Grammatical Error Correction, GEC）是NLP的经典任务，近年来基于预训练模型（如BERT、BART、T5）的方法成为主流。英文GEC已有较成熟的方案，但中文GEC面临独特的挑战：中文没有明确的单词边界，语法错误类型与英文差异大（如缺少冠词、介词错误在中文中不存在），且中文特有的拼音和字形信息是重要的纠错线索。

**现有痛点**：当前中文GEC方法主要有两类：（1）基于Seq2Seq的生成方法——直接将错误句子翻译为正确句子，但往往忽略了中文特有的语言学信息（拼音近似、字形相似导致的错别字）；（2）基于编辑的方法——预测每个位置的编辑操作（替换、插入、删除），但难以处理需要全局语义理解的错误（如语序错误、缺少/多余成分）。两类方法都没有充分利用中文语言学的多层级线索。

**核心矛盾**：中文错误类型多样（拼写错误、语法错误、语义搭配错误），需要不同层级的语言学知识来处理，但预训练模型的隐式表示难以覆盖所有这些层级。

**本文目标**：设计一个能同时利用预训练模型的语义理解能力和中文特有语言学线索的GEC框架，实现对多种中文错误类型的统一处理。

**切入角度**：中文中大量的错别字源于拼音相似（音近字）或字形相似（形近字），这些信息对纠错至关重要但不在文本表面。通过显式建模这些线索，可以弥补预训练模型的不足。

**核心 idea**：在预训练Seq2Seq模型的基础上，引入拼音编码器、字形编码器和句法依存解析器三个辅助模块，提供多层级的语言学线索来增强纠错。

## 方法详解

### 整体框架
模型以预训练的中文BART/T5作为骨干网络，输入为含错误的句子，输出为修正后的句子。在编码器端，除了标准的token嵌入外，还融入拼音嵌入、字形嵌入和句法特征三种辅助信息。解码器端使用受限解码策略确保输出的流畅性。

### 关键设计

1. **拼音感知编码器（Pinyin-Aware Encoder）**:

    - 功能：捕捉中文音近字关系，帮助模型识别基于发音相似性的拼写错误
    - 核心思路：将输入文本中的每个汉字转换为拼音序列（包括声母、韵母、声调），使用专门的拼音嵌入层将拼音编码为向量。拼音向量与token嵌入通过门控融合机制（gated fusion）结合：$h_{fused} = g \odot h_{token} + (1-g) \odot h_{pinyin}$，其中门控参数 $g$ 由输入自适应决定。这样当模型遇到拼音相同但字不同的情况时，可以通过拼音线索识别潜在的音近错误
    - 设计动机：约40%的中文拼写错误属于音近字错误，传统text-only模型无法利用这一关键信息

2. **字形特征编码器（Glyph Feature Encoder）**:

    - 功能：捕捉中文形近字关系，帮助模型识别基于视觉相似性的拼写错误
    - 核心思路：将每个汉字渲染为图像，使用轻量级CNN（如ResNet-18的前几层）提取字形特征向量。字形特征同样通过门控机制与token嵌入融合。对于形近字（如"己"与"已"、"戊"与"戌"），字形特征具有高度相似性，模型可以据此识别潜在的形近错误
    - 设计动机：约30%的中文拼写错误属于形近字错误，字形信息提供了文本表面无法获取的视觉相似性线索

3. **句法增强解码器（Syntax-Enhanced Decoder）**:

    - 功能：利用句法依存关系帮助模型处理语法结构层面的错误（如语序、成分缺失）
    - 核心思路：对输入句子运行依存句法解析器，得到依存树结构。将依存关系编码为额外的注意力偏置，在解码器的交叉注意力中引导模型关注语法上相关的位置。具体地，如果词 $i$ 和词 $j$ 存在依存关系，则在注意力 score 上添加正偏置
    - 设计动机：语法错误（如"把"字句错误、"被"字句错误）需要全局的句法理解，单纯的序列建模难以捕捉这些长距离的语法约束

### 损失函数 / 训练策略
主损失为标准的序列到序列交叉熵损失。额外引入拼音预测辅助损失（预测输出句子中每个字的拼音）和错误检测辅助损失（二分类预测每个输入位置是否含有错误），两个辅助损失促进编码器学习更好的表示。

## 实验关键数据

### 主实验

| 方法 | SIGHAN15 P↑ | SIGHAN15 R↑ | SIGHAN15 F1↑ | MuCGEC F1↑ | NLPCC F1↑ |
|------|-------------|-------------|--------------|-----------|-----------|
| BART-Chinese | 73.2 | 67.8 | 70.4 | 42.1 | 38.5 |
| GECToR-Chinese | 71.5 | 70.2 | 70.8 | 40.3 | 37.2 |
| SCOPE | 75.8 | 69.3 | 72.4 | 43.8 | 40.1 |
| MaskGEC | 74.6 | 71.5 | 73.0 | 44.2 | 41.3 |
| **本文方法** | **78.3** | **73.6** | **75.9** | **47.5** | **44.2** |

### 消融实验

| 配置 | SIGHAN15 F1↑ | MuCGEC F1↑ | 说明 |
|------|--------------|-----------|------|
| 完整模型 | 75.9 | 47.5 | 全部组件 |
| w/o 拼音编码器 | 73.1 | 44.8 | 拼音贡献+2.8 |
| w/o 字形编码器 | 74.2 | 45.6 | 字形贡献+1.7 |
| w/o 句法增强 | 74.8 | 46.1 | 句法贡献+1.1 |
| w/o 辅助损失 | 75.0 | 46.3 | 辅助损失贡献+0.9 |
| 拼音+字形（无句法） | 75.2 | 46.8 | 三者互补 |

### 关键发现
- 拼音编码器贡献最大（+2.8 F1），验证了音近字错误在中文GEC中的高频率和拼音引入的必要性
- 字形编码器贡献次之（+1.7 F1），形近字纠正能力的提升来源于CNN提取的视觉特征
- 句法增强在更复杂的数据集（MuCGEC、NLPCC含更多语法错误）上贡献相对更大
- 三种线索互补性强，同时使用三者的效果优于任意两者组合
- 在纯拼写错误子集上，拼音+字形的提升尤为显著（+4.5 F1），但在纯语法错误子集上优势减弱

## 亮点与洞察
- 多层级语言学线索的融合策略设计合理，门控机制让模型自主决定在何时依赖何种线索
- 将汉字渲染为图像再提取特征的思路很有创意，巧妙地将字形相似性转化为嵌入空间中的向量相似性
- 辅助损失的设计（拼音预测+错误检测）作为正则化手段有效提升了编码器表示质量

## 局限与展望
- 字形CNN的训练需要额外的参数和计算资源，在资源受限场景下可能不适用
- 句法解析器本身可能在含错误的句子上表现不佳，造成错误传播
- 当前方法假设输入句子有明确的错误类型，对于流畅但语义不当的句子处理能力有限
- 可以考虑引入LLM进行后处理或重排序，结合编辑模型和生成模型的优势

## 相关工作与启发
- **vs SCOPE (Li et al., 2022)**: SCOPE使用拼音信息进行拼写纠错，本文扩展到字形和句法，覆盖更多错误类型
- **vs Linguistic Rules-Based (Wang et al., 2022)**: 基于语言学规则生成训练语料，本文直接将语言学线索编码进模型
- **vs GECToR (Omelianchuk et al., 2020)**: GECToR是基于编辑的经典方法，本文的Seq2Seq方法在中文GEC上表现更好

## 评分
- 新颖性: ⭐⭐⭐⭐ 多层级线索融合的思路有新意，拼音+字形+句法的组合在GEC中较新
- 实验充分度: ⭐⭐⭐⭐ 多数据集评估，消融详细
- 写作质量: ⭐⭐⭐⭐ 方法动机清晰，中文语言学特点分析到位
- 价值: ⭐⭐⭐⭐ 对中文NLP有直接实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] LEANCODE: Understanding Models Better for Code Simplification of Pre-trained Large Language Models](leancode_understanding_models_better_for_code_simplification_of_pre-trained_larg.md)
- [\[ACL 2025\] Between Circuits and Chomsky: Pre-pretraining on Formal Languages Imparts Linguistic Biases](between_circuits_chomsky.md)
- [\[ICCV 2025\] Dataset Ownership Verification for Pre-trained Masked Models](../../ICCV2025/llm_pretraining/dataset_ownership_verification_for_pre-trained_masked_models.md)
- [\[ACL 2025\] Towards Effective and Efficient Continual Pre-training of Large Language Models](towards_effective_and_efficient_continual_pre-training_of_large_language_models.md)
- [\[ACL 2025\] AsyncLM: Efficient and Adaptive Async Pre-training of Language Models](asynclm_efficient_and_adaptive_async_pre-training_of_language_models.md)

</div>

<!-- RELATED:END -->
