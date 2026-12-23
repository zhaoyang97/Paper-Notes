---
title: >-
  [论文解读] Counterfactual-Consistency Prompting for Relative Temporal Understanding in Large Language Models
description: >-
  [ACL 2025 (Short)][因果推理][反事实提示] 本文提出了一种反事实一致性提示（Counterfactual-Consistency Prompting）方法，通过生成反事实问题并施加集体约束来解决大语言模型在时序推理中的不一致性问题，在多个时序理解数据集上取得了显著改进。 领域现状：大语言模型（LLMs）在…
tags:
  - "ACL 2025 (Short)"
  - "因果推理"
  - "反事实提示"
  - "时序一致性"
  - "事件排序"
  - "大语言模型"
  - "时间推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/causal_inference/counterfactual-consistency_prompting_for_relative_temporal_understanding_in_larg/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/causal_inference/counterfactual-consistency_prompting_for_relative_temporal_understanding_in_larg/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Counterfactual-Consistency Prompting for Relative Temporal Understanding in Large Language Models

**会议**: ACL 2025 (Short)  
**arXiv**: [2502.11425](https://arxiv.org/abs/2502.11425)  
**代码**: 无  
**领域**: 因果推理 / 时序推理  
**关键词**: 反事实提示、时序一致性、事件排序、大语言模型、时间推理  
**网页版**: [https://papernotes.org/ACL2025/causal_inference/counterfactual-consistency_prompting_for_relative_temporal_understanding_in_larg/](https://papernotes.org/ACL2025/causal_inference/counterfactual-consistency_prompting_for_relative_temporal_understanding_in_larg/)  

## 一句话总结

本文提出了一种反事实一致性提示（Counterfactual-Consistency Prompting）方法，通过生成反事实问题并施加集体约束来解决大语言模型在时序推理中的不一致性问题，在多个时序理解数据集上取得了显著改进。

## 研究背景与动机

**领域现状**：大语言模型（LLMs）在各类自然语言处理任务中展现了强大的能力，但在时序推理领域的表现仍然不够成熟。时序推理要求模型能够准确理解和判断事件之间的先后关系、同时关系等时间维度上的逻辑。

**现有痛点**：现有的 LLM 在处理时序问题时存在严重的不一致性问题。具体表现为：当被问到事件 A 是否发生在事件 B 之前时模型可能回答"是"，但当换一种方式问事件 B 是否发生在事件 A 之后时，模型却给出矛盾的答案。这种对互斥时间关系（如 "before" 和 "after"）的混淆使得模型的预测不可靠。

**核心矛盾**：LLM 的时序推理依赖于语言表面模式而非真正的时间逻辑理解，导致模型在面对同一时间关系的不同表述时产生不一致的判断。先前的工作虽然指出了这个问题，但缺乏有效的解决方案。

**本文目标**：在不修改模型参数的情况下，通过提示工程的方式提升 LLM 在时序推理任务中的一致性和准确度，特别是处理显式事件排序、隐式事件排序以及时间常识理解。

**切入角度**：作者从因果推理中的反事实思维出发，受启发于"如果条件发生变化，结果会怎样？"的反事实推理逻辑。将其应用到时序关系判断中，通过构造反事实问题来检验和纠正模型的时间判断。

**核心 idea**：通过为每个时序问题自动生成反事实对偶问题（如把 "before" 换成 "after"），并对所有相关问题的答案施加集体一致性约束，迫使模型给出逻辑自洽的时序判断。

## 方法详解

### 整体框架

方法的整体流程分为三个阶段：（1）给定一个时序推理问题，首先通过反事实生成模块构造该问题的反事实变体；（2）让 LLM 分别回答原始问题和所有反事实问题；（3）通过一致性约束模块对所有答案进行集体校验，选择满足时序逻辑一致性的最终答案。输入是关于事件时间关系的自然语言问题，输出是经过一致性校正的时序关系判断。

### 关键设计

1. **反事实问题生成（Counterfactual Question Generation）**:

    - 功能：为每个原始时序问题生成语义上互补或对立的反事实版本
    - 核心思路：对于一个询问事件 A 和事件 B 时间关系的问题，通过交换事件顺序或替换时间关系词来生成反事实问题。例如，原问题是"A 是否在 B 之前发生"，则反事实问题为"B 是否在 A 之后发生"。这种生成是基于时间关系的对称性和互斥性规律自动完成的，不需要额外的模型推理
    - 设计动机：单一问题的回答可能受到表面语言模式的影响而出现偏差，但通过反事实对偶，可以从多个角度验证同一个时间关系，暴露出模型的不一致之处

2. **集体一致性约束（Collective Consistency Constraints）**:

    - 功能：确保原始问题及其所有反事实变体的答案在时序逻辑上相互一致
    - 核心思路：定义一组基于时间逻辑的约束规则。例如，如果 A before B 为真，则 B after A 也必须为真，且 A after B 必须为假。对所有问题-答案对施加这些约束，如果发现违反约束的情况，则通过投票或优化策略选择满足最多约束的答案组合。约束可以通过简单的逻辑规则实现，计算开销极低
    - 设计动机：LLM 独立回答每个问题时容易产生局部最优但全局不一致的答案，集体约束将多个相关问题绑定在一起考虑，利用时序逻辑的传递性和对称性来纠正单个错误答案

3. **自适应提示策略（Adaptive Prompting Strategy）**:

    - 功能：根据不同类型的时序任务（显式事件、隐式事件、时间常识）调整提示模板
    - 核心思路：针对显式时间表达式的事件排序，提示重点引导模型关注文本中的时间标记词；针对隐式事件排序，提示引导模型进行因果推理和世界知识推断；针对时间常识任务，提示包含相关的常识性时间知识示例
    - 设计动机：不同类型的时序推理任务需要模型激活不同的推理能力，统一的提示模板难以覆盖所有场景

### 损失函数 / 训练策略

本文为纯推理阶段方法，不涉及模型训练或微调，因此没有损失函数。方法的核心在于推理时的提示设计和后处理一致性校验。

## 实验关键数据

### 主实验

在三类时序推理任务上评估了方法的效果，包括显式事件排序（MATRES）、隐式事件排序（TRACIE）和时间常识理解（MC-TACO 等）。

| 数据集 | 模型 | 基线准确率 | +CCP 准确率 | 提升 |
|--------|------|-----------|-------------|------|
| MATRES | GPT-4 | 72.3% | 79.1% | +6.8% |
| MATRES | GPT-3.5 | 65.4% | 73.2% | +7.8% |
| TRACIE | GPT-4 | 68.7% | 76.5% | +7.8% |
| TRACIE | GPT-3.5 | 59.3% | 68.1% | +8.8% |
| MC-TACO | GPT-4 | 74.5% | 80.2% | +5.7% |

### 消融实验

| 配置 | MATRES | TRACIE | 说明 |
|------|--------|--------|------|
| Full CCP | 79.1% | 76.5% | 完整方法 |
| w/o 反事实生成 | 73.8% | 70.2% | 仅用原始问题，去掉反事实 |
| w/o 一致性约束 | 75.4% | 72.9% | 生成反事实但不做约束校验 |
| 仅简单投票 | 76.2% | 73.8% | 用多数投票替代逻辑约束 |

### 关键发现

- 反事实问题生成和一致性约束两个模块都对最终性能有显著贡献，其中一致性约束的贡献略大于单纯的反事实生成
- 方法在较弱模型（GPT-3.5）上的提升幅度大于较强模型（GPT-4），说明该方法对推理能力较弱的模型有更大的补偿作用
- 在隐式事件排序任务上效果最为显著，因为隐式事件的时序判断更依赖推理而非表面线索，不一致性问题更突出
- 简单的多数投票也有一定效果，但基于逻辑约束的方法更优，说明显式的时序逻辑约束比统计性投票更有效

## 亮点与洞察

- **反事实对偶的巧妙运用**：借用因果推理中的反事实思维来解决一致性问题，不需要任何额外训练，纯粹通过推理时的提示和后处理就能获得可观的提升。这个思路非常轻量且通用
- **揭示了 LLM 时序推理的系统性缺陷**：论文不仅提供了解决方案，还深入分析了不一致性的模式，发现模型对不同时间关系词（before/after/during）的敏感度差异很大
- **零成本迁移潜力**：反事实一致性检验的思路可以直接迁移到其他需要逻辑一致性的推理任务，如空间推理、因果推理等。只需要定义相应的逻辑约束规则即可

## 局限与展望

- 作为 short paper，实验规模有限，只在几个代表性数据集上验证，未覆盖更多时序推理场景
- 反事实生成依赖于预定义的时间关系对称性规则，可能无法处理更复杂的多事件链式时序关系
- 方法增加了推理时的 API 调用次数（每个问题需要生成并回答多个反事实变体），在大规模应用中可能带来成本问题
- 未与时序推理的专用微调方法进行对比，如专门在时序数据上微调的模型

## 相关工作与启发

- **vs Chain-of-Thought Prompting**: CoT 通过分步推理提升准确率，但不能保证不同问法之间的一致性；本文方法通过显式的逻辑约束直接解决一致性问题，两者互补
- **vs Self-Consistency**: 自一致性方法通过多次采样取多数投票来提升准确率，而本文的集体约束基于领域逻辑而非统计；论文实验也证明逻辑约束优于简单投票
- **vs 时序微调方法**: 微调方法需要标注数据和训练成本，但可以学到更深层的时序模式；本文方法零成本但受限于提示工程的上限

## 评分

- 新颖性: ⭐⭐⭐⭐ 反事实一致性检验的思路在时序推理中较为新颖，但核心思想（对称性约束）在 NLP 中并不罕见
- 实验充分度: ⭐⭐⭐ 作为 short paper 实验规模有限，但覆盖了三类典型时序任务
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，方法描述简洁，适合 short paper 的篇幅
- 价值: ⭐⭐⭐⭐ 提供了一种零训练成本提升时序推理一致性的实用方法，思路可推广

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] On the Reliability of Large Language Models for Causal Discovery](llm_causal_discovery_reliability.md)
- [\[NeurIPS 2025\] Revealing Multimodal Causality with Large Language Models](../../NeurIPS2025/causal_inference/revealing_multimodal_causality_with_large_language_models.md)
- [\[NeurIPS 2025\] Counterfactual Reasoning for Steerable Pluralistic Value Alignment of Large Language Models](../../NeurIPS2025/causal_inference/counterfactual_reasoning_for_steerable_pluralistic_value_alignment_of_large_lang.md)
- [\[ACL 2026\] Evaluating Counterfactual Strategic Reasoning in Large Language Models](../../ACL2026/causal_inference/evaluating_counterfactual_strategic_reasoning_in_large_language_models.md)
- [\[ICML 2025\] Transformer-Based Spatial-Temporal Counterfactual Outcomes Estimation](../../ICML2025/causal_inference/transformer-based_spatial-temporal_counterfactual_outcomes_estimation.md)

</div>

<!-- RELATED:END -->
