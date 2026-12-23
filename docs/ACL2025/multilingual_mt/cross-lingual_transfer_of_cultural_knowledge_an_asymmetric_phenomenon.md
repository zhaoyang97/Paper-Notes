---
title: >-
  [论文解读] Cross-Lingual Transfer of Cultural Knowledge: An Asymmetric Phenomenon
description: >-
  [ACL 2025][多语言/翻译][跨语言迁移] 通过构建可解释的实验框架，研究 LLM 语言适应过程中文化知识的跨语言迁移现象，发现高资源语言（中文、韩语）与英语之间存在双向迁移，而低资源语言（藏语、蒙古语）则呈现不对称迁移——知识主要从低资源语言流向英语，反向流动有限，并提出频率假说加以解释。
tags:
  - "ACL 2025"
  - "多语言/翻译"
  - "跨语言迁移"
  - "文化知识"
  - "低资源语言"
  - "语言适应"
  - "频率假说"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_cultural_knowledge_an_asymmetric_phenomenon/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_cultural_knowledge_an_asymmetric_phenomenon/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Cross-Lingual Transfer of Cultural Knowledge: An Asymmetric Phenomenon

**会议**: ACL 2025  
**arXiv**: [2506.01675](https://arxiv.org/abs/2506.01675)  
**代码**: [GitHub](https://github.com/luciusssss/cross-lingual-culture)  
**领域**: 多语言翻译  
**关键词**: 跨语言迁移, 文化知识, 低资源语言, 语言适应, 频率假说  
**网页版**: [https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_cultural_knowledge_an_asymmetric_phenomenon/](https://papernotes.org/ACL2025/multilingual_mt/cross-lingual_transfer_of_cultural_knowledge_an_asymmetric_phenomenon/)  

## 一句话总结

通过构建可解释的实验框架，研究 LLM 语言适应过程中文化知识的跨语言迁移现象，发现高资源语言（中文、韩语）与英语之间存在双向迁移，而低资源语言（藏语、蒙古语）则呈现不对称迁移——知识主要从低资源语言流向英语，反向流动有限，并提出频率假说加以解释。

## 研究背景与动机

大语言模型在处理全球文化多样性方面面临挑战，现有研究主要评估 LLM 是否具备非英语社区的文化知识，但对文化知识获取机制尤其是多语言环境下的机制了解甚少。本文聚焦以下核心问题：

**跨语言迁移的不透明性**：LLM 的训练数据和流程不透明，难以进行可解释的实验，无法追踪知识迁移的来源和影响因素

**因素混淆问题**：当一种语言的文化知识问答表现提升时，很难区分这是语言能力提升还是跨语言知识迁移的结果

**低资源语言的文化代表性不足**：现有文化评估很少关注使用低资源语言的社区（如藏族、蒙古族），其文化知识在 LLM 中的表征更为欠缺

作者指出，理解跨语言文化知识迁移的动态机制，对于构建文化感知型模型——尤其是服务低资源语言社区——具有重要意义。

## 方法详解

### 整体框架

提出三步骤研究框架：英语预训练 → 受控继续预训练 → 双语评估。框架的三个核心特性：

1. **训练数据透明化**：从头训练模型，使用经过过滤的英语 Wikipedia 数据
2. **迁移效应解耦**：设计两种继续预训练设置，区分跨语言迁移和语言能力提升
3. **双语并行评估**：使用双语平行探测问题分析双向迁移

### 关键设计

#### 1. 透明化预训练

- **功能**：从头训练一个 0.5B 参数的模型，而非使用闭源LLM
- **核心思路**：使用过滤掉所有非拉丁字符的英语 Wikipedia（5B tokens）预训练，确保可以清晰观察知识迁移过程和追踪学到的知识的语料来源
- **设计动机**：如果使用预训练好的大模型，训练数据不透明，无法知道文化知识从何而来
- 模型架构采用 Qwen-2.5-0.5B

#### 2. 迁移效应解耦的继续预训练

- **功能**：设计两种继续预训练设置，一种促进跨语言迁移，一种最小化迁移
- **核心思路**：
    - **有桥梁设置（with bridges）**：在继续预训练数据中加入平行句对，每对平行句拼接后与其他单语数据混合
    - **无桥梁设置（without bridges）**：使用相同数据，但刻意阻止平行句对共现——将每对中的两个句子拆分为独立文档后混入训练数据
- **设计动机**：两种设置的性能差距可以作为跨语言迁移效应的估计。选择非拉丁文字的语言（韩语、中文、藏语、蒙古语）以最大化与英语的隔离
- 继续预训练 1500 步，batch size 0.5M tokens

#### 3. 双语平行评估

- **功能**：用英语和非英语版本的文化探测问题分别评估模型
- **核心思路**：
    - 非英语问题测试：有/无桥梁设置的性能差即为"英语→非英语"迁移量
    - 英语问题测试：有/无桥梁设置的性能差即为"非英语→英语"迁移量
- 评估采用完形填空格式（cloze-style），适合能力有限的从头训练小模型
- 韩国文化问题来自 CLIcK 数据集，中国少数民族文化问题来自《中国少数民族》一书，由 GPT-4o 生成后母语者验证翻译

### 频率假说

- **假说内容**：在训练语料中出现频率更高的文化知识更容易跨语言迁移
- **验证方法**：
    - 对每个文化探测问题，从语料中检索最相关的 50 个文档
    - 用 Llama-3.1-70B 判断检索到的文档是否包含该问题中的文化知识
    - 引入"文化密度"（cultural density）指标：知识出现次数 / 语料总文档数

## 实验关键数据

### 主实验：跨语言迁移方向

| 文化社区 | 关联语言 | 英语→非英语迁移 | 非英语→英语迁移 |
|---------|---------|---------------|---------------|
| 韩国人 | 韩语（高资源） | 显著 ✓ | 显著 ✓ |
| 汉族 | 中文（高资源） | 显著 ✓ | 显著 ✓ |
| 藏族 | 藏语（低资源） | 不明显 ✗ | 显著 ✓ |
| 蒙古族 | 蒙古语（低资源） | 不明显 ✗ | 显著 ✓ |

**关键发现**：高资源语言呈双向迁移，低资源语言呈不对称迁移（主要从非英语→英语方向）。

### 消融实验：文化密度分析

| 文化社区 | 英语语料密度 | 非英语语料密度 |
|---------|------------|-------------|
| 韩国人 | 2.86e-7 | 5.21e-7 |
| 汉族 | 2.97e-7 | 2.84e-7 |
| 藏族 | 1.49e-7 | **9.19e-6** |
| 蒙古族 | 1.55e-7 | **3.72e-6** |

低资源语言的文化密度在非英语语料中高出英语语料一个数量级，解释了不对称迁移现象。

### 实例级分析

| 迁移方向 | 成功迁移的知识在目标语料中的平均出现次数 | 总体平均出现次数 |
|---------|--------------------------------------|--------------|
| 英语→非英语 | 9.0（英语语料） | 4.2 |
| 非英语→英语 | 4.7（非英语语料） | 2.2 |

成功迁移的知识在源语言语料中出现频率显著高于平均水平，进一步支持频率假说。

### 关键发现

1. **不对称迁移普遍存在**：低资源语言的文化知识容易迁移到英语，但英语中的文化知识难以反向迁移到低资源语言
2. **频率是关键因素**：在语料中出现频率更高的文化知识更容易发生跨语言迁移
3. **跨语言桥梁的作用差异化**：对高资源语言，平行句对在两个方向上都有效；对低资源语言，主要在非英语→英语方向有效
4. **桥梁设置可补偿遗忘**：对大多数语言，有桥梁设置下英语版问题的表现持续提升，说明跨语言迁移可以弥补继续预训练造成的英语能力遗忘

## 亮点与洞察

- **可解释的实验设计**：从头训练模型+透明数据+受控设置，提供了研究知识迁移的"干净"实验环境，方法论价值突出
- **首次系统研究文化知识的跨语言迁移机制**：填补了"LLM 如何获取文化知识"这一重要空白
- **频率假说简洁而有解释力**：将跨语言迁移与单语知识获取中的频率效应联系起来，形成统一解释
- **关注真正的低资源文化**：选择藏族和蒙古族作为研究对象，这些社区在现有 NLP 文化研究中从未被考虑

## 局限与展望

1. **模型规模限制**：仅使用 0.5B 模型（16种设置的计算成本妥协），结论是否适用于更大模型有待验证
2. **文化覆盖范围有限**：实验设计要求非印欧语系+非拉丁文字的语言，大大缩小了可选范围；同时问题收集和验证需要大量人工
3. **检索系统不完美**：文化密度分析依赖检索系统，可能存在不准确性
4. **仅4种文化/语言**：样本量较小，统计显著性有限
5. **未探讨改善不对称迁移的方法**：仅分析现象和原因，未提出如何改善低资源语言文化知识迁移的方案

## 相关工作与启发

- 与 Kandpal et al. (2023) 关于"LLM 难以学习长尾知识"的发现一脉相承
- 频率假说可推广到其他类型的知识（不仅限于文化知识）
- 为未来提升 LLM 文化意识提供了新视角：增加低资源语言数据中文化知识的曝光频率
- 对多语言模型的继续预训练策略设计有重要参考价值

## 评分

- **新颖性**: ⭐⭐⭐⭐ (首次系统研究文化知识跨语言迁移机制，实验设计巧妙)
- **实验充分度**: ⭐⭐⭐⭐ (受控实验+频率分析+实例级验证，证据链完整)
- **写作质量**: ⭐⭐⭐⭐⭐ (问题定义清晰，框架描述精确，逻辑严密)
- **价值**: ⭐⭐⭐⭐ (对理解LLM文化知识获取有重要启示，对低资源语言研究意义重大)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Middle-Layer Representation Alignment for Cross-Lingual Transfer in Fine-Tuned LLMs](mid_layer_crosslingual_alignment.md)
- [\[ACL 2025\] Dictionaries to the Rescue: Cross-Lingual Vocabulary Transfer for Low-Resource Languages Using Bilingual Dictionaries](dictionaries_to_the_rescue_cross-lingual_vocabulary_transfer_for_low-resource_la.md)
- [\[ACL 2025\] Semantic Aware Linear Transfer by Recycling Pre-trained Language Models for Cross-Lingual Transfer](semantic_aware_linear_transfer_by_recycling_pre-trained_language_models_for_cros.md)
- [\[ACL 2025\] Language Fusion for Parameter-Efficient Cross-lingual Transfer (FLARE)](flare_crosslingual_lora.md)
- [\[ACL 2025\] Cross-Lingual Optimization for Language Transfer in Large Language Models](cross-lingual_optimization_for_language_transfer_in_large_language_models.md)

</div>

<!-- RELATED:END -->
