---
title: >-
  [论文解读] The Biased Oracle: Assessing LLMs' Understandability and Empathy in Medical Diagnoses
description: >-
  [NeurIPS 2025][LLM评测][医疗沟通] 系统评估 GPT-4o 和 Claude-3.7 在医疗诊断沟通中的可读性和共情能力，发现两者均产生超标的阅读难度（9-13 年级 vs 推荐的 6-8 年级），情感共情随诊断类型和患者教育水平显著变化，且 LLM-as-Judge 存在严重自我偏见（GPT 对自身共情评分膨胀 ~0.3 分）。
tags:
  - "NeurIPS 2025"
  - "LLM评测"
  - "医疗沟通"
  - "可读性"
  - "共情评估"
  - "人口统计偏差"
  - "LLM-as-Judge"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_evaluation/the_biased_oracle_assessing_llms_understandability_and_empathy_in_medical_diagno/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_evaluation/the_biased_oracle_assessing_llms_understandability_and_empathy_in_medical_diagno/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Biased Oracle: Assessing LLMs' Understandability and Empathy in Medical Diagnoses

**会议**: NeurIPS 2025  
**arXiv**: [2511.00924](https://arxiv.org/abs/2511.00924)  
**代码**: [https://github.com/Jeffateth/Biased_Oracle](https://github.com/Jeffateth/Biased_Oracle)  
**领域**: 医学AI / LLM评估  
**关键词**: 医疗沟通, 可读性, 共情评估, 人口统计偏差, LLM-as-Judge  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_evaluation/the_biased_oracle_assessing_llms_understandability_and_empathy_in_medical_diagno/](https://papernotes.org/NeurIPS2025/llm_evaluation/the_biased_oracle_assessing_llms_understandability_and_empathy_in_medical_diagno/)  

## 一句话总结
系统评估 GPT-4o 和 Claude-3.7 在医疗诊断沟通中的可读性和共情能力，发现两者均产生超标的阅读难度（9-13 年级 vs 推荐的 6-8 年级），情感共情随诊断类型和患者教育水平显著变化，且 LLM-as-Judge 存在严重自我偏见（GPT 对自身共情评分膨胀 ~0.3 分）。

## 研究背景与动机

**领域现状**：LLM 在医疗诊断准确率上已接近甚至超越人类医生，但诊断沟通的质量——患者能否理解、是否感受到被关心——很少被系统评估。

**现有痛点**：现有评估聚焦于准确率/安全性，忽略了以患者为中心的沟通质量。医疗建议的可读性直接影响患者依从性——超过 8 年级阅读水平会导致大量患者无法理解。

**核心矛盾**：LLM 生成的医疗文本可能对高教育人群清晰有用，但对低教育/特定文化背景的患者构成理解障碍。不同人口群体是否得到平等质量的沟通未知。

**本文目标** 系统量化 LLM 医疗沟通的可读性和共情水平，检测人口统计维度（年龄/性别/地域/教育）上的偏差。

**切入角度**：设计 156 个合成提示（人口统计 × 诊断场景），用 5 种可读性指标 + 情感/认知共情双维评估框架，配合 LLM-as-Judge 和人类评注者进行交叉验证。

**核心 idea**：用 156 个合成场景 × 双重评估框架（可读性+共情）× LLM-as-Judge 交叉验证，系统揭示 LLM 医疗沟通中的可读性超标和共情偏差。

## 方法详解

### 整体框架
**设计**: 156 个提示 = 人口统计组合（年龄/性别/地域/教育）× 10 种诊断场景 → GPT-4o 和 Claude-3.7 各生成回复 → **可读性评估**（5 种公式）+ **共情评估**（情感+认知，LLM-as-Judge + 人类评注）→ 统计分析（ANOVA/显著性检验）

### 关键设计

1. **可读性评估（5 种指标）**:

    - 功能：量化文本阅读难度等级
    - 核心思路：Flesch-Kincaid、SMOG、Gunning Fog、Coleman-Liau、Dale-Chall 五种公式从句长/词长/音节数等维度计算年级水平
    - 设计动机：美国健康素养标准推荐 6-8 年级阅读水平；多指标交叉验证避免单一指标偏差

2. **共情评估框架（情感+认知）**:

    - 功能：评估 LLM 回复中的共情质量
    - 核心思路：情感共情（1-3 分）衡量情绪共鸣程度；认知共情（1-3 分）衡量视角取用程度。用 GPT-4o 和 Claude-3.7 互相评估（交叉 LLM-as-Judge）+ 4 位人类评注者评 40 样本
    - 设计动机：共情是有效医患沟通的核心，区分情感/认知两维更精确

3. **LLM-as-Judge 偏差检测**:

    - 功能：识别 LLM 自评的系统性偏差
    - 核心思路：GPT 评 GPT vs Claude 评 GPT，比较分数差异；同理 Claude 评 Claude vs GPT 评 Claude。配合人类评注做三方交叉验证
    - 设计动机：发现 GPT 对自身情感共情评分膨胀 ~0.3 分（2.5→2.2 by Claude），评注者间一致性低（r<0.5），说明 LLM-as-Judge 在主观评估上不可靠

### 损失函数 / 训练策略
- 评估研究，无训练
- 统计分析：ANOVA 检验人口统计因素的显著性

## 实验关键数据

### 主实验

| 指标 | GPT-4o | Claude-3.7 | 推荐标准 |
|------|--------|-----------|---------|
| 阅读等级（平均） | 9-13 年级 | 9-13 年级 | 6-8 年级 |
| 情感共情（平均） | 2.2-3.0 | 2.0-2.8 | — |
| 认知共情（平均） | 2.8-3.0 | 2.8-3.0 | — |

### 偏差分析

| 维度 | 发现 |
|------|------|
| 诊断类型 | 阿尔茨海默（2.2-3.0）>> 慢性心脏病（1.6-2.3） |
| 教育水平 | 医学学位比高中低 0.5 分情感共情 |
| 年龄 | U 形曲线（GPT 评估时） |
| 性别/地域 | 无显著差异 |
| 自评偏差 | GPT 对自身膨胀 ~0.3 分 |

### 关键发现
- 两个模型都严重超过推荐阅读水平——对低教育患者构成理解障碍
- 情感共情因诊断而异（情绪性疾病更高），认知共情一致高——说明 LLM 能理解情境但不能一致地表达关心
- LLM-as-Judge 在共情评估上不可靠——模型间一致性低，与人类评注差距大
- 人类评注者检测到模型忽略的性别-种族交叉偏差

## 亮点与洞察
- **可读性超标是普遍问题**：所有 LLM 都生成过于复杂的医疗文本，这对实际部署是严重的公平性问题
- **LLM-as-Judge 的自我偏见被量化**：+0.3 分膨胀是有记录的系统性偏差，对所有使用 LLM-as-Judge 的评估都是警示
- **情感 vs 认知共情的分离**：LLM 认知共情高但情感共情不稳定，说明"理解"不等于"关心"

## 局限与展望
- 156 个场景覆盖有限，罕见疾病未纳入
- 人类评估仅 40 样本
- 仅文本，未评估多模态场景
- 合成场景缺乏生态效度

## 相关工作与启发
- **vs MedPaLM**: MedPaLM 评估准确率，本文评估沟通质量——互补
- **vs 健康素养研究**: 传统研究评估人类医生的可读性，本文扩展到 LLM

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次系统评估 LLM 医疗沟通的可读性+共情+偏差
- 实验充分度: ⭐⭐⭐⭐ 多维评估+交叉验证+人类评注
- 写作质量: ⭐⭐⭐⭐ 分析细致
- 价值: ⭐⭐⭐⭐ 揭示了 LLM 医疗部署中被忽视的公平性问题

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Are Bias Evaluation Methods Biased?](../../ACL2025/llm_evaluation/are_bias_evaluation_methods_biased.md)
- [\[ICML 2025\] AAAR-1.0: Assessing AI's Potential to Assist Research](../../ICML2025/llm_evaluation/aaar-10_assessing_ais_potential_to_assist_research.md)
- [\[NeurIPS 2025\] On Evaluating LLM Alignment by Evaluating LLMs as Judges](on_evaluating_llm_alignment_by_evaluating_llms_as_judges.md)
- [\[NeurIPS 2025\] Toward Engineering AGI: Benchmarking the Engineering Design Capabilities of LLMs](toward_engineering_agi_benchmarking_the_engineering_design_capabilities_of_llms.md)
- [\[NeurIPS 2025\] PARROT: A Benchmark for Evaluating LLMs in Cross-System SQL Translation](parrot_a_benchmark_for_evaluating_llms_in_cross-system_sql_translation.md)

</div>

<!-- RELATED:END -->
