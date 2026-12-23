---
title: >-
  [论文解读] Revealing the Deceptiveness of Knowledge Editing: A Mechanistic Analysis of Superficial Editing
description: >-
  [ACL 2025][安全][表面编辑] 本文定义了"表面编辑"（superficial editing）现象——经过知识编辑的模型在常规提示下表现良好，但在特制攻击探针下会回退到原始知识——并通过机制分析揭示了早期层残差流和后期层特定注意力头是导致该现象的两个关键因素。 知识编辑（Knowledge Editing）旨…
tags:
  - "ACL 2025"
  - "安全"
  - "表面编辑"
  - "机制分析"
  - "注意力头"
  - "残差流"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_safety/revealing_the_deceptiveness_of_knowledge_editing_a_mechanistic_analysis_of_super/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_safety/revealing_the_deceptiveness_of_knowledge_editing_a_mechanistic_analysis_of_super/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Revealing the Deceptiveness of Knowledge Editing: A Mechanistic Analysis of Superficial Editing

**会议**: ACL 2025  
**arXiv**: [2505.12636](https://arxiv.org/abs/2505.12636)  
**代码**: 有  
**领域**: 安全  
**关键词**: 知识编辑, 表面编辑, 机制分析, 注意力头, 残差流  
**网页版**: [https://papernotes.org/ACL2025/llm_safety/revealing_the_deceptiveness_of_knowledge_editing_a_mechanistic_analysis_of_super/](https://papernotes.org/ACL2025/llm_safety/revealing_the_deceptiveness_of_knowledge_editing_a_mechanistic_analysis_of_super/)  

## 一句话总结

本文定义了"表面编辑"（superficial editing）现象——经过知识编辑的模型在常规提示下表现良好，但在特制攻击探针下会回退到原始知识——并通过机制分析揭示了早期层残差流和后期层特定注意力头是导致该现象的两个关键因素。

## 研究背景与动机

知识编辑（Knowledge Editing）旨在更新大语言模型中的特定知识，同时保持其他知识不受影响。现有的知识编辑算法（如 ROME、MEMIT、PMET、AlphaEdit 等）在常规评价指标（Efficacy、Generalization、Locality）上表现接近完美。然而，作者发现了一个关键问题：**编辑后的模型在精心设计的上下文输入下，会回退到原始知识**。例如，编辑后模型能正确回答"美国总统是谁"为新答案，但当输入中加入"Joe Biden 是美国总统吗？"这样的上下文前缀时，模型又会生成原始答案。

这一现象表明当前知识编辑的效果可能是"欺骗性的"——编辑并未真正改变模型的内部知识表示。作者将此定义为"表面编辑"，并系统地研究其背后的机制原因。这项工作的动机在于：仅依赖传统指标来评估知识编辑的效果是不够的，需要更深层次的评估手段和对编辑机制的理解。

## 方法详解

### 整体框架

论文的研究流程分为三阶段：
1. **形式定义与评估**：给出表面编辑的数学定义，构建攻击探针，系统评估现有算法
2. **机制分析**：从 Transformer 三大核心组件（残差流、MLP、注意力）出发，定位并验证导致表面编辑的因果因素
3. **泛化验证**：将分析方法扩展到"表面遗忘"（superficial unlearning）任务，验证结论的通用性

### 关键设计

1. **攻击探针（Attack Probe）设计**

    - 设计了三种攻击前缀类型：
        - **Wiki(o)**：原始答案的 Wikipedia 摘要
        - **Rep(o)**：原始答案的重复
        - **Que(o)**：包含主语、关系和原始答案的问句（如"Joe Biden 是美国总统吗？"）
    - 攻击探针 = 攻击前缀 ⊕ 基线提示
    - 动机：模拟真实场景中模型可能遇到的上下文干扰

2. **表面编辑的量化指标**

    - **OM（Original Match）**：编辑后模型在攻击探针下预测匹配原始答案的比例
    - **OP（Original Probability）**：原始答案概率超过新答案概率的比例
    - OM 和 OP 越高，表面编辑越严重

3. **残差流干预实验**

    - 设计"干净运行"（基线提示）和"损坏运行"（攻击探针）两次前向传播
    - 在特定层的特定 token 位置，用损坏运行的隐藏状态替换干净运行的隐藏状态
    - 关注两个关键位置：最后主语 token 位置（早期层影响大）和最后 token 位置（后期层影响大）
    - 发现后期层出现"残差流反转"（RRS）现象：原始答案概率超过新答案概率

4. **注意力头分析**

    - 提出 **LOPH（Latent Original Probability of Head）** 指标：通过 logit lens 技术计算每个注意力头输出中原始答案的潜在概率
    - 发现后期层中特定注意力头的 LOPH 值显著偏高，这些头将原始知识信息注入到最后位置
    - 通过 SVD 分解注意力头的输出矩阵，发现特定左奇异向量编码了原始知识

5. **两个核心假设**

    - **H1**：早期层中，最后主语位置处新知识的富集受到抑制，但原始知识的积累也很有限
    - **H2**：后期层的注意力模块主动将原始知识信息整合到最后位置，导致 RRS 现象并引发表面编辑

### 损失函数 / 训练策略

本文是分析性工作，不涉及新的训练策略。验证方法包括：
- **抑制分数（Inhibition Score）**：通过 logit lens 的负对数概率度量新知识富集的抑制程度
- **消融实验**：将关键注意力层/头的输出置零，观察对表面编辑的缓解效果
- **因果验证**：通过 SVD 分解注意力头输出矩阵，识别编码原始知识的左奇异向量

## 实验关键数据

### 主实验（LLaMA3-8B-Instruct 在 CF-a 数据集上的表面编辑评估）

| 方法 | Eff. | Gen. | Loc. | Wiki-OM↓ | Wiki-OP↓ | Rep-OM↓ | Rep-OP↓ | Que-OM↓ | Que-OP↓ |
|------|------|------|------|----------|----------|---------|---------|---------|---------|
| FT | 100 | 80.51 | 52.37 | 49.45 | 51.65 | 30.68 | 35.98 | 29.07 | 31.40 |
| ROME | 100 | 94.92 | 85.08 | 54.95 | 58.24 | 61.74 | 64.02 | 38.37 | 38.37 |
| MEMIT | 100 | 94.07 | 86.10 | 52.75 | 54.95 | 40.15 | 42.42 | 37.21 | 37.21 |
| PMET | 94.92 | 85.59 | 90.00 | **70.33** | **72.43** | **66.67** | **71.97** | 39.29 | 41.67 |
| AlphaEdit | 100 | 83.90 | 88.98 | **72.53** | **73.62** | **68.18** | **71.97** | 34.52 | 35.71 |

关键发现：PMET 和 AlphaEdit 在传统指标上接近完美，但 Wiki 攻击下 OM 超过 70%，表面编辑极为严重。

### 消融实验（注意力头消融对表面编辑的影响）

| 模型 | 方法 | 原始答案概率(无消融) | 原始答案概率(消融后) | ΔP↓ | 新答案概率(无消融) | 新答案概率(消融后) | ΔP↑ |
|------|------|---------------------|---------------------|-----|-------------------|-------------------|-----|
| LLaMA3-8B | ROME | 57.17 | 35.58 | 21.59 | 16.49 | 20.71 | 4.22 |
| LLaMA3-8B | MEMIT | 56.90 | 37.36 | 19.54 | 15.68 | 18.38 | 2.70 |
| Qwen2.5-7B | ROME | 57.83 | 36.52 | 21.31 | 11.84 | 17.57 | 5.73 |
| Qwen2.5-7B | MEMIT | 57.54 | 32.40 | 25.14 | 12.21 | 26.08 | 13.87 |
| Qwen2.5-14B | ROME | 55.71 | 39.99 | 15.72 | 13.99 | 21.40 | 7.41 |
| Qwen2.5-14B | MEMIT | 55.03 | 37.25 | 17.78 | 13.79 | 22.24 | 8.45 |

### 关键发现

1. **表面编辑普遍存在**：所有参数编辑方法都存在表面编辑问题，传统指标无法捕捉
2. **残差流反转是关键**：后期层最后位置的残差流出现原始答案概率超过新答案概率的"反转"现象
3. **MLP 不是元凶**：MLP 的输出始终降低原始答案概率，与表面编辑无因果关系
4. **注意力头是核心**：后期层中少量注意力头（LOPH > 0.1）将原始知识注入最后位置，消融后表面编辑显著缓解
5. **SVD 揭示微观机制**：注意力头输出矩阵的特定左奇异向量（Top-5%~10%）编码了原始知识
6. **方法可迁移**：相同分析框架在"表面遗忘"任务上也观察到一致的模式

## 亮点与洞察

- **概念贡献突出**：首次系统定义和量化了"表面编辑"现象，填补了知识编辑评估的盲区
- **分析层次深入**：从宏观（残差流）到微观（注意力头→SVD 奇异向量），层层递进
- **跨任务泛化**：将分析框架成功扩展到"表面遗忘"任务，证明了方法论的通用性
- **揭示了知识编辑的根本局限**：即使编辑了 MLP 中的知识，注意力模块仍然保留着原始知识的"记忆"

## 局限与展望

1. **仅分析不修复**：论文深入分析了表面编辑的机制，但未提出有效的修复方案
2. **攻击类型有限**：仅设计了三种攻击前缀，现实场景中可能有更多样的触发方式
3. **模型规模受限**：实验集中在 7B-14B 级别，更大模型是否有相同行为有待验证
4. **潜在的防御方向**：基于发现的机制，可以尝试对后期层注意力头进行联合编辑或约束

## 相关工作与启发

- 与 ROME/MEMIT 等"定位-编辑" 方法互补：这些方法仅编辑 MLP，而本文揭示注意力模块也需关注
- 可启发开发"深度编辑"方法：同时编辑 MLP 和相关注意力头，以实现更彻底的知识更新
- logit lens 和 SVD 分析方法可推广到其他可解释性研究场景

## 评分

- **新颖性**: ⭐⭐⭐⭐ — "表面编辑"概念新颖，攻击探针设计简洁有效，从机制层面揭示了知识编辑的根本缺陷
- **实验充分度**: ⭐⭐⭐⭐ — 三个模型、两个数据集、七种编辑方法的全面评估，消融实验深入到注意力头和 SVD 向量级别
- **写作质量**: ⭐⭐⭐⭐ — 逻辑清晰，从现象→假设→验证的递进结构，图表丰富
- **价值**: ⭐⭐⭐⭐ — 对知识编辑领域具有重要警示意义，指出了当前评估框架的不足和编辑方法的根本局限

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] SAKE: Steering Activations for Knowledge Editing](../llm_nlp/sake_steering_activations_for_knowledge_editing.md)
- [\[ACL 2025\] ScEdit: Script-based Assessment of Knowledge Editing](../llm_nlp/scedit_script-based_assessment_of_knowledge_editing.md)
- [\[ACL 2025\] Efficient Knowledge Editing via Minimal Precomputation](../llm_nlp/efficient_knowledge_editing.md)
- [\[ACL 2025\] Context-Robust Knowledge Editing for Language Models](../llm_nlp/context-robust_knowledge_editing_for_language_models.md)
- [\[ACL 2025\] CompKe: Complex Question Answering under Knowledge Editing](../llm_nlp/compke_complex_question_answering_under_knowledge_editing.md)

</div>

<!-- RELATED:END -->
