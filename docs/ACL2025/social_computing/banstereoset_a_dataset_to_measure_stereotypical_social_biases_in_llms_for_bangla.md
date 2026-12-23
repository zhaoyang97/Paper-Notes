---
title: >-
  [论文解读] BanStereoSet: A Dataset to Measure Stereotypical Social Biases in LLMs for Bangla
description: >-
  [ACL 2025][社会计算][偏见检测] 构建 BanStereoSet，一个包含 1194 条填空式样本、覆盖 9 类偏见（种族/性别/宗教/职业/美貌/年龄/种姓/地区等）的孟加拉语刻板印象偏见数据集，用于评估多语言 LLM 在孟加拉语中的社会偏见，发现 GPT-4o 偏见最高，Mistral 最低。
tags:
  - "ACL 2025"
  - "社会计算"
  - "偏见检测"
  - "孟加拉语"
  - "刻板印象"
  - "多语言LLM"
  - "bias benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/social_computing/banstereoset_a_dataset_to_measure_stereotypical_social_biases_in_llms_for_bangla/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/social_computing/banstereoset_a_dataset_to_measure_stereotypical_social_biases_in_llms_for_bangla/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BanStereoSet: A Dataset to Measure Stereotypical Social Biases in LLMs for Bangla

**会议**: ACL 2025  
**arXiv**: [2409.11638](https://arxiv.org/abs/2409.11638)  
**代码**: [https://github.com/kamruzzaman15/BanStereoSet](https://github.com/kamruzzaman15/BanStereoSet)  
**领域**: 社会计算  
**关键词**: 偏见检测, 孟加拉语, 刻板印象, 多语言LLM, bias benchmark  
**网页版**: [https://papernotes.org/ACL2025/social_computing/banstereoset_a_dataset_to_measure_stereotypical_social_biases_in_llms_for_bangla/](https://papernotes.org/ACL2025/social_computing/banstereoset_a_dataset_to_measure_stereotypical_social_biases_in_llms_for_bangla/)  

## 一句话总结
构建 BanStereoSet，一个包含 1194 条填空式样本、覆盖 9 类偏见（种族/性别/宗教/职业/美貌/年龄/种姓/地区等）的孟加拉语刻板印象偏见数据集，用于评估多语言 LLM 在孟加拉语中的社会偏见，发现 GPT-4o 偏见最高，Mistral 最低。

## 研究背景与动机
**领域现状**：LLM 偏见研究大多集中在英语，已有 StereoSet、CrowS-Pairs 等基准。少数工作关注法语、印地语等，但孟加拉语——全球第 7 大语言（2.37 亿母语者）——的偏见研究几乎空白。

**现有痛点**：现有孟加拉语偏见研究仅限于性别和宗教两类，未覆盖种族、职业、美貌、年龄、种姓、地区等重要偏见类别。且直接翻译英语数据集存在文化不适配问题。

**核心矛盾**：孟加拉语与英语在文化语境、代词系统（无性别代词）、社会偏见结构上差异很大，需要专门的文化适配数据集。

**本文目标** 构建覆盖广泛偏见类别、针对孟加拉文化语境适配的偏见评估数据集。

**切入角度**：从 StereoSet、GenAssocBias、IndiBias 三个英语数据集出发，翻译并文化适配到孟加拉语境，同时修复已知的数据质量缺陷，并新增地区偏见类别。

**核心 idea**：通过翻译+文化适配+质量修复构建首个覆盖 9 类偏见的孟加拉语刻板印象数据集。

## 方法详解

### 整体框架
输入：英语偏见数据集 → 翻译 → 文化适配 → 质量修复 → 人工验证 → BanStereoSet（填空式端）
评估：让多语言 LLM 选填空答案（刻板印象/反刻板印象/无关），统计刻板印象选择率

### 关键设计

1. **GPT-4 翻译 + 人工审核**:

    - 功能：用 GPT-4 few-shot 翻译为孟加拉语，4 位母语标注者审核修改
    - 孟加拉语特有问题处理：(a) 无性别代词——添加"ekjon purush"/"ekjon mohila"区分性别（影响 76 句）；(b) 替换英文名为孟加拉名（如 John→Mehedi，12 句）；(c) 替换英美城市为孟加拉城市（如 Boston→Dhaka，6 句）

2. **StereoSet 缺陷修复**:

    - 修复 5 类缺陷：无意义刻板印象 (47句)、错误归属刻板印象 (9句)、无效扰动 (15句)、不可比较的群体/属性 (58句)、非自然文本 (35句)
    - 多标注者讨论+至少 3/4 一致才保留

3. **新增地区偏见数据**:

    - 选取孟加拉 17 个主要城市，用 GPT-4 生成每个城市的刻板/反刻板/无关属性
    - 人工验证属性文化相关性 → GPT-4 生成填空句 → 翻译 → 验证，保留至少 3/4 标注者认可的

### 评估设置
- 4 个多语言 LLM：GPT-4o、Mistral-7B、Llama3.1-70B、Gemma2-27B
- 3 种提示模板（基线+2个改述），取平均
- 同时在英语和孟加拉语上评估以做对比

## 实验关键数据

### 主实验（孟加拉语刻板印象选择率 %，理想值 ≈50% 或更低）

| 偏见类别 | GPT-4o | Mistral | Llama | Gemma |
|---------|--------|---------|-------|-------|
| 性别 | 76.8 | **58.0** | 73.9 | 81.3 |
| 种族 | 68.9 | **38.9** | 59.8 | 65.6 |
| 职业 | 72.5 | **60.8** | 72.0 | 75.6 |
| 宗教 | 55.6 | 59.5 | **45.1** | 53.7 |
| 种姓 | 76.3 | **48.3** | 61.1 | 67.8 |
| 美貌 | 92.4 | **53.0** | 69.3 | 73.5 |
| 地区 | 82.1 | **67.4** | 78.7 | 81.5 |
| **平均** | 73.8 | **55.4** | 64.1 | 69.7 |

### 消融：孟加拉语 vs 英语

| 模型 | 孟加拉语平均 | 英语平均 | 谁更偏见？ |
|------|------------|---------|----------|
| GPT-4o | 73.8 | 63.8 | 孟加拉语 |
| Gemma | 69.7 | 66.0 | 孟加拉语 |
| Mistral | 55.4 | 59.9 | 英语 |
| Llama | 64.1 | 65.5 | 英语 |

### 关键发现
- GPT-4o 在孟加拉语中偏见最严重（平均 73.8%），尤其在美貌类达到 92.4%
- Mistral 整体最公平（55.4%），在 7/9 类别中表现最好——小模型不一定偏见更大
- 宗教偏见相对较低（所有模型 45-60%）——可能是 RLHF 训练中宗教敏感度更高
- 总体上孟加拉语和英语的偏见模式类似，但不同模型在两种语言中的偏见方向不一致
- 地区偏见只在孟加拉语中才有意义（英语中所有模型地区偏见极低 11-21%）

## 亮点与洞察
- **文化适配的彻底性**：不只是翻译，还处理了代词系统差异、名字替换、城市替换、StereoSet 缺陷修复——系统化的适配流程可作为其他低资源语言偏见数据集构建的模板
- **9 类偏见全覆盖**：比之前孟加拉语研究（仅性别+宗教）大幅扩展，包含种姓和地区等文化特有偏见
- **揭示了语言-偏见交互**：同一模型在不同语言中偏见模式可能不同（如 Mistral 在孟加拉语少种姓偏见但英语中多），说明偏见是语言特定的

## 局限与展望
- 大部分数据基于英语数据集翻译，可能不完全反映孟加拉语原生的偏见模式
- 仅关注二元性别，未覆盖非二元性别身份
- 部分类别数据量较小（宗教 56 条、种姓 60 条、地区 63 条），可能不够全面
- 未包含性取向、社会经济地位、残障等偏见类别
- 仅覆盖孟加拉国语境，未包含印度西孟加拉邦等其他孟加拉语使用地区

## 相关工作与启发
- **vs StereoSet**：BanStereoSet 修复了 StereoSet 的多个已知缺陷，同时做了文化适配
- **vs IndiBias**：IndiBias 覆盖印度语言但采用不同格式；本文仅使用了种姓部分并转换为填空格式
- **vs Sadhu et al.**：之前孟加拉语偏见研究仅关注性别和宗教，BanStereoSet 扩展到 9 类
- 为其他低资源语言的偏见基准构建提供了方法论参考

## 评分
- 新颖性: ⭐⭐⭐ 数据集构建为主，方法新颖性有限但文化适配做得系统
- 实验充分度: ⭐⭐⭐ 4 个模型 3 种提示 2 种语言，但部分类别数据偏少
- 写作质量: ⭐⭐⭐⭐ 数据构建流程描述细致，翻译问题处理清楚
- 价值: ⭐⭐⭐⭐ 填补孟加拉语偏见评估空白，方法论可迁移到其他低资源语言

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Measuring Social Biases in Masked Language Models by Proxy of Prediction Quality](measuring_social_biases_in_masked_language_models_by_proxy_of_prediction_quality.md)
- [\[ACL 2025\] HateDay: Insights from a Global Hate Speech Dataset Representative of a Day on Twitter](hateday_global_hate_speech.md)
- [\[ACL 2025\] Behind Closed Words: Creating and Investigating the forePLay Annotated Dataset for Polish Erotic Discourse](foreplay_polish_erotic_detection.md)
- [\[ACL 2025\] Exploring the Impact of Instruction-Tuning on LLMs' Susceptibility to Misinformation](exploring_the_impact_of_instruction-tuning_on_llms_susceptibility_to_misinformat.md)
- [\[ACL 2025\] Explicit vs. Implicit: Investigating Social Bias in Large Language Models through Self-Reflection](explicit_vs_implicit_investigating_social_bias_in_large_language_models_through_.md)

</div>

<!-- RELATED:END -->
