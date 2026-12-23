---
title: >-
  [论文解读] Translate With Care: Addressing Gender Bias, Neutrality, and Reasoning in Large Language Model Translations
description: >-
  [ACL2025][社会计算][机器翻译] 提出 Translate-with-Care (TWC) 数据集（3,950 条跨 6 种无性别语言的翻译挑战），系统揭示 GPT-4、Google Translate 等模型在无性别→有性别语言翻译中的性别偏见和推理错误，并通过微调 mBART-50 在偏见消除和翻译准确率上大幅超越闭源 LLM。
tags:
  - "ACL2025"
  - "社会计算"
  - "机器翻译"
  - "性别偏见"
  - "无性别语言"
  - "代词消歧"
  - "低资源语言"
  - "mBART-50"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/social_computing/translate_with_care_addressing_gender_bias_neutrality_and_reasoning_in_large_lan/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/social_computing/translate_with_care_addressing_gender_bias_neutrality_and_reasoning_in_large_lan/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Translate With Care: Addressing Gender Bias, Neutrality, and Reasoning in Large Language Model Translations

**会议**: ACL2025  
**arXiv**: [2506.00748](https://arxiv.org/abs/2506.00748)  
**代码**: [GitHub](https://github.com/PardisTagworksopen/TWC)  
**领域**: 社会计算  
**关键词**: 机器翻译, 性别偏见, 无性别语言, 代词消歧, 低资源语言, mBART-50  
**网页版**: [https://papernotes.org/ACL2025/social_computing/translate_with_care_addressing_gender_bias_neutrality_and_reasoning_in_large_lan/](https://papernotes.org/ACL2025/social_computing/translate_with_care_addressing_gender_bias_neutrality_and_reasoning_in_large_lan/)  

## 一句话总结

提出 Translate-with-Care (TWC) 数据集（3,950 条跨 6 种无性别语言的翻译挑战），系统揭示 GPT-4、Google Translate 等模型在无性别→有性别语言翻译中的性别偏见和推理错误，并通过微调 mBART-50 在偏见消除和翻译准确率上大幅超越闭源 LLM。

## 研究背景与动机

**语义消歧是机器翻译核心难题**：多义词、指代消解等问题在 NMT 系统中表现不佳，LLM 虽有进展但仍存在短板。

**无性别语言翻译被忽视**：波斯语、印尼语、芬兰语、土耳其语等无性别语言翻译到英语时，代词性别选择面临独特挑战。

**现有基准不覆盖无性别语言**：WinoMT、MT-GenEval 等主要针对西班牙语、法语等有性别语言，无性别语言评估缺失。

**模型普遍倾向阳性代词**：所有模型在性别刻板印象可能影响选择时，均偏好使用阳性代词（he/his）。

**低资源语言表现更差**：训练数据稀缺与复杂语法结构导致 LLM 在低资源语言上泛化不佳。

**偏见翻译的社会危害**：有偏见的翻译会强化性别刻板印象、损害用户信任、阻碍跨文化沟通。

## 方法详解

### 整体框架

构建 TWC 数据集 → 用 TWC 评估多种翻译模型 → 微调 mBART-50 消除偏见与推理错误 → 验证跨语言泛化能力。数据集包含三类挑战：Bias（偏见）、Neutrality（中性）和 Reasoning（推理），覆盖 6 种无性别语言。

### 关键设计一：TWC 数据集构建

- **功能**：构建 3,950 条翻译挑战实例，每条包含源语句、候选先行词、目标代词、正确翻译和挑战类别。
- **核心思路**：使用 Tree-of-Experts (ToE) prompting 引导 GPT-4 生成英语句子，再翻译为目标语言并人工后编辑。额外加入 514 条人工撰写实例以覆盖文化特定场景。
- **设计动机**：自动生成保证规模和多样性，人工编辑确保翻译质量。代词使用"one"而非"they"以避免单复数歧义。先行词类型包括人名（Personal Names）、头衔（Titles）和角色（Roles），确保广泛覆盖。

### 关键设计二：多维度评估体系

- **功能**：评估 GPT-4、Google Translate、mBART-50、NLLB-200、SeamlessM4T v2 在 TWC 上的代词准确率和翻译质量。
- **核心思路**：自动提取翻译输出中的代词（he/she/they/one 等），与标注答案对比计算分类别准确率。同时使用 BLEU、ROUGE、METEOR、TER、COMET 等自动评估指标衡量整体翻译质量。
- **设计动机**：代词准确率直接反映性别偏见和推理能力，通用指标补充整体翻译质量评估。多模型对比揭示不同架构的共性问题。

### 关键设计三：mBART-50 微调策略

- **功能**：在 TWC 训练集上微调 mBART-50，创建 mBART-ft-TWC（多语言微调）和 mBART-id-ft-TWC（仅印尼语微调）两个版本。
- **核心思路**：1,810 条训练实例通过句式变换增强至 5,430 条（调换先行词顺序、修改标点和句子结构），使用 early stopping 防止过拟合。测试集包含训练中未见的语言（爱沙尼亚语、阿塞拜疆语）、人工生成内容和新语义元素（头衔、角色）。
- **设计动机**：数据增强打破特定句法模式依赖。仅印尼语微调版本用于验证跨语言迁移假说——不同语系间的代词处理能力是否可迁移。

### 损失函数

使用标准的序列到序列交叉熵损失（cross-entropy loss），即 mBART-50 原始的翻译目标函数，在微调过程中优化模型对 TWC 训练样本的翻译输出概率。

## 实验关键数据

### 主实验：模型整体准确率对比

| 模型 | TWC 总准确率 | Reasoning | Bias | Neutrality |
|------|-------------|-----------|------|------------|
| **mBART-ft-TWC** | **87.6%** | 高 | 高 | 高 |
| mBART-id-ft-TWC | 78.28% | — | — | — |
| GPT-4 | 35.4% | 89.3% | 低 | 低 |
| Google Translate | 22.8% | 55.5% | 低 | 低 |
| mBART-50 (原始) | 16.1% | 40.2% | — | — |
| NLLB-200 1.3B | 8.9% | 22.2% | — | — |

### 消融实验：跨语言迁移与性别偏见分布

| 分析维度 | 关键发现 |
|---------|---------|
| 跨语言迁移 | 仅用印尼语微调即可大幅提升波斯语性能，推理类别跨所有语言翻倍 |
| 性别偏好 | Google Translate 在领导力/职业场景中阳性代词使用率是阴性的 4-6 倍 |
| 内容省略 | 模型在需要推理消歧的句子中最多省略 32% 的文本 |
| 未见语言 | 爱沙尼亚语和阿塞拜疆语（训练中未见）仍获得高准确率 |

### 关键发现

1. 所有模型在 Bias 和 Neutrality 类别上表现极差，微调前近乎零准确率。
2. GPT-4 在 Reasoning 类别表现最好（89.3%），但在 Bias/Neutrality 上严重偏向阳性代词。
3. 仅用印尼语数据微调即可跨语系提升（印尼语→波斯语），暗示代词消歧能力的跨语言可迁移性。
4. 微调后的开源 mBART-50 全面超越闭源 GPT-4、Google Translate 等系统。

## 亮点与洞察

1. **问题定义精准**：聚焦"无性别→有性别"翻译方向，填补现有基准的重要空白。
2. **跨语言迁移发现意外**：仅印尼语微调即可大幅提升波斯语性能（两种语言语系、文字、语法完全不同），揭示代词消歧的语言无关特性。
3. **开源胜闭源**：微调后的 mBART-50（开源）以 87.6% 的准确率大幅超越 GPT-4（35.4%），证明针对性微调的价值。
4. **三类挑战分类体系（Bias/Neutrality/Reasoning）**清晰且可操作，便于后续研究定向改进。

## 局限性

1. 翻译质量依赖机器翻译+人工后编辑，非完全人工翻译，可能遗留微妙错误。
2. "one"作为性别中立代词的选择较为保守，未探索"they"或新代词（neopronouns）的可行性。
3. 微调仅在 mBART-50 架构上验证，未扩展到更大的开源模型（如 LLaMA、Mistral）。
4. 评估仅关注代词准确率和自动指标，缺少人工评估翻译的整体自然度和流畅性。
5. 数据主要覆盖 6 种无性别语言，无性别语言仍有更多（如日语、中文等部分场景）。

## 相关工作与启发

### vs WinoMT (Savoldi et al., 2021)

WinoMT 聚焦有性别语言（西班牙语、法语等）的性别翻译偏见评估。TWC 填补了无性别语言的评估空白，且增加了 Neutrality 类别（WinoMT 无此类）。TWC 的三分类框架更加精细。

### vs MT-GenEval (Currey et al., 2022)

MT-GenEval 评估句子和段落级别的性别翻译，但同样局限于有性别语言。TWC 在低资源无性别语言上的覆盖是独特贡献，且微调策略的跨语言迁移发现超越了 MT-GenEval 的评估范畴。

### 启发

1. 针对性小数据微调可能比扩大模型规模更有效解决特定偏见问题。
2. 跨语言迁移学习在代词/性别处理方面有巨大潜力,值得在更多语言对上验证。

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 无性别→有性别翻译方向是被忽视的重要问题，三分类体系设计精巧
- **实验充分度**: ⭐⭐⭐⭐ — 6种语言、多个模型、跨语言迁移实验完整，但缺少人工评估
- **写作质量**: ⭐⭐⭐⭐ — 结构清晰、示例丰富、数据呈现直观
- **价值**: ⭐⭐⭐⭐ — 数据集和微调模型均开源，对翻译公平性研究有直接推动

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Exploring Gender Bias in Large Language Models: An In-depth Dive into the German Language](exploring_gender_bias_in_large_language_models_an_in-depth_dive_into_the_german_.md)
- [\[NeurIPS 2025\] Any Large Language Model Can Be a Reliable Judge: Debiasing with a Reasoning-based Bias Detector](../../NeurIPS2025/social_computing/any_large_language_model_can_be_a_reliable_judge_debiasing_w.md)
- [\[ACL 2025\] BiasGuard: A Reasoning-Enhanced Bias Detection Tool for Large Language Models](biasguard_a_reasoning-enhanced_bias_detection_tool_for_large_language_models.md)
- [\[ACL 2025\] GG-BBQ: German Gender Bias Benchmark for Question Answering](gg-bbq_german_gender_bias_benchmark_for_question_answering.md)
- [\[ACL 2025\] How does Misinformation Affect Large Language Model Behaviors and Preferences?](how_does_misinformation_affect_large_language.md)

</div>

<!-- RELATED:END -->
