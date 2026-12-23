---
title: >-
  [论文解读] Exploring Explanations Improves the Robustness of In-Context Learning
description: >-
  [ACL 2025][LLM 其他][上下文学习] 提出 X²-ICL 框架，通过在上下文学习的示例中为所有可能的标签（而非仅观测标签）生成解释推理路径，系统性地探索隐变量推理空间，从而显著提升 ICL 在分布外（OOD）数据上的鲁棒性——在 5 个 LLM 上的 8 个 OOD 数据集中，X²-ICL 在 6-8 个上超越 ICL 和 X-ICL。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "上下文学习"
  - "OOD鲁棒性"
  - "解释探索"
  - "隐变量模型"
  - "自然语言理解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/exploring_explanations_improves_the_robustness_of_in-context_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/exploring_explanations_improves_the_robustness_of_in-context_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Exploring Explanations Improves the Robustness of In-Context Learning

**会议**: ACL 2025  
**arXiv**: [2506.02378](https://arxiv.org/abs/2506.02378)  
**代码**: [https://github.com/CyberAgentAILab/x2-icl](https://github.com/CyberAgentAILab/x2-icl)  
**领域**: LLM/NLP  
**关键词**: 上下文学习, OOD鲁棒性, 解释探索, 隐变量模型, 自然语言理解  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/exploring_explanations_improves_the_robustness_of_in-context_learning/](https://papernotes.org/ACL2025/llm_nlp/exploring_explanations_improves_the_robustness_of_in-context_learning/)  

## 一句话总结

提出 X²-ICL 框架，通过在上下文学习的示例中为所有可能的标签（而非仅观测标签）生成解释推理路径，系统性地探索隐变量推理空间，从而显著提升 ICL 在分布外（OOD）数据上的鲁棒性——在 5 个 LLM 上的 8 个 OOD 数据集中，X²-ICL 在 6-8 个上超越 ICL 和 X-ICL。

## 研究背景与动机

**ICL 的 OOD 鲁棒性问题**：上下文学习（ICL）虽然高效，但在分布外数据上表现下降严重——当测试分布与示例分布产生对抗性偏移时，性能会明显退化。

**X-ICL 的局限**：已有的带解释的 ICL（X-ICL）通过为示例的正确标签生成解释来引导推理，但它只探索了"正确标签"对应的单一推理路径，隐变量空间被严重约束。

**隐变量建模视角**：从统计学隐变量模型的角度看，标签背后的推理（explanation）是隐变量，X-ICL 仅关注观测标签的隐变量，忽略了未实现标签的推理可能性。

**OOD 场景下的推理不可靠性**：在 OOD 数据中，从示例中学到的推理模式不总是可靠的，模型需要从多个角度分析输入才能做出准确预测。

**可扩展的解释生成**：X-ICL 的一个优势是解释由 LLM 生成（而非人工标注），这种可扩展性为探索更丰富的推理空间提供了可能。

**Bayes 最优分类器的理论动机**：从分类理论出发，最优决策需要对所有可能标签的后验概率进行比较，这就要求考虑所有标签对应的推理路径。

## 方法详解

### 整体框架

X²-ICL 的核心思路：对于每个示例 (x, y)，不仅生成正确标签 y 的解释，还为所有其他可能标签 ℓ ∈ Y 生成解释。推理时，LLM 先为测试输入生成所有标签的解释，然后选择具有最有效推理支撑的标签作为预测。

### 关键设计 1：全标签解释生成（预处理阶段）

对于每个示例 (xᵢ, yᵢ)，使用 meta-prompt S_m 为每个可能标签 ℓ = 1,...,L 生成解释 rᵢ,ℓ：

$$r_{i,\ell} \sim \tilde{p}(r_\ell | y_i = \ell, x_i)$$

最终每个示例被增强为 (xᵢ, **r**ᵢ, yᵢ)，其中 **r**ᵢ = (rᵢ,₁, ..., rᵢ,L)。meta-prompt 只需每个标签一个解释示例，人工标注成本极低。

### 关键设计 2：隐变量空间的系统探索

从隐变量模型角度：
- **ICL**：直接建模 p̂(y|x)，无隐变量
- **X-ICL**：建模 p̂(y|r_y, x)，仅探索观测标签的推理路径 r_y
- **X²-ICL**：建模 p̂(y|**r**, x)，探索所有标签的推理路径集合 **r** = (r₁,...,r_L)

X²-ICL 保持了隐变量空间的完整维度，避免了 X-ICL 将隐空间绑定到已实现值的约束。

### 关键设计 3：推理阶段

给定测试输入 x'：
1. LLM 生成所有标签的推理路径 **r'** = (r'₁,...,r'_L) ~ p̂(**r**|x')
2. 对每个标签 y' 计算 p̂(y'|**r'**, x')
3. 选择最高概率的标签：δ^{X²-ICL}(x') = argmax_{y'} p̂(y'|**r'**, x')

### 关键设计 4：与 Bayes 最优分类器的理论联系

论文通过分类理论框架证明，X²-ICL 更接近 Bayes 最优分类器 δ*(x) = argmax_y p(y|x)，因为它通过探索完整的隐变量空间来更精确地近似条件分布 p(y|x)。

### 损失函数

使用 0-1 分类损失进行评估，以误分类概率 Pr{y ≠ δ(x)} 作为衡量标准。X²-ICL 不涉及训练或参数更新，所有优化通过推理时的推理路径探索完成。

## 实验关键数据

### 主实验：GPT-4o 上的 OOD 准确率（8-shot ICL）

| 数据集 | ICL | X-ICL | X²-ICL | 类型 |
|--------|-----|-------|--------|------|
| SNLI (ID) | **90.95** | 90.00 | 90.25 | 同分布 |
| HANS | 88.05 | 86.35 | **88.85** | OOD |
| NAN | 75.97 | 78.29 | **78.78** | OOD |
| PISP | 77.90 | 81.40 | **83.76** | OOD |
| ST | 78.25 | 81.50 | **82.35** | OOD |
| ANLI-R1 | 70.67 | 75.58 | **77.40** | OOD |
| ANLI-R2 | 61.05 | 63.87 | **67.61** | OOD |
| ANLI-R3 | 61.58 | 65.07 | **67.70** | OOD |
| QQP (ID) | **83.65** | 82.75 | 78.85 | 同分布 |
| PAWS | 65.15 | 63.80 | **70.85** | OOD |

### 多模型一致性验证

| 模型 | X²-ICL 优于 ICL+X-ICL 的 OOD 数据集数 |
|------|----------------------------------------|
| GPT-4o | 8/8 |
| Gemini-1.5-Pro | 6/8 |
| Gemini-2.0-Flash | 7/8 |
| Phi-4-14B | 6/8 |
| DeepSeek-R1-8B | 7/8 |

### 与检索式 ICL 的对比（GPT-4o）

| 方法 | HANS | PISP | ANLI-R1 | ANLI-R2 | PAWS |
|------|------|------|---------|---------|------|
| Set-BSR | 85.40 | 79.99 | 74.42 | 58.69 | **72.25** |
| X-ICL | 86.35 | 81.40 | 75.58 | 63.87 | 63.80 |
| **X²-ICL** | **88.85** | **83.76** | **77.40** | **67.61** | 70.85 |

### 关键发现

1. X²-ICL 在 GPT-4o 上的 8 个 OOD 数据集全部超越 ICL 和 X-ICL，改进幅度在 ANLI-R2 上最大（+6.56 vs ICL，+3.74 vs X-ICL）。
2. 高性能 LLM 从 X²-ICL 获益更多——这是因为 X²-ICL 需要更强的推理能力来同时评估多条推理路径。
3. 在同分布数据（SNLI、QQP）上，X²-ICL 和 X-ICL 表现略低于普通 ICL，存在 ID-OOD 性能权衡。
4. 推理空间的多样性比示例空间的多样性对 OOD 鲁棒性贡献更大——X²-ICL 一致超越检索式 ICL 方法 Set-BSR。
5. 即使是小规模开源模型（DeepSeek-R1-8B），X²-ICL 也能在大多数 OOD 数据集上带来改进。

## 亮点与洞察

1. **优雅的统计学框架**：从隐变量建模的角度出发，将 ICL → X-ICL → X²-ICL 的演进清晰地表达为隐变量空间从空 → 局部 → 完整的渐进扩展，理论动机非常自然。
2. **极简的方法设计**：X²-ICL 不需要任何训练或额外模型，仅通过在预处理阶段生成更多解释即可实现，工程复杂度极低。
3. **"推理多样性 > 示例多样性"的洞察**：实验清楚地表明，为同一示例探索不同推理路径比检索不同的示例更能提升 OOD 鲁棒性。
4. **meta-prompt 的可扩展性**：每个标签仅需一个人工解释示例，标注成本极低，实际可用性强。
5. **五模型、八数据集的大规模验证**：实验覆盖面广，结论可信度高。

## 局限与展望

1. **ID-OOD 性能权衡**：在同分布数据上 X²-ICL 可能不如普通 ICL，如何同时优化两者是开放问题。
2. **计算成本增加**：为每个标签生成解释导致预处理和推理时的 token 消耗增加 L 倍（L 为标签数），对多类别任务可能成为瓶颈。
3. **仅验证分类任务**：NLI 和释义识别都是分类任务，对于生成任务、回归任务等场景的适用性未验证。
4. **解释质量依赖**：解释由 GPT-4o 生成，解释质量上限受限于生成器 LLM 的能力。
5. **仅英文数据**：所有评估数据均为英文，跨语言场景下的表现未知。
6. **理论分析较弱**：虽然有隐变量框架的直觉解释，但缺乏关于 OOD 鲁棒性改进的严格理论保证。

## 相关工作与启发

- **X-ICL (He et al., 2024)**：本文的直接前驱，通过为示例生成正确标签的解释来增强 ICL。X²-ICL 将其从单标签解释扩展到全标签解释。
- **Few-shot CoT (Wei et al., 2022)**：提供人工编写的推理步骤作为上下文。X-ICL/X²-ICL 通过机器生成解释实现了可扩展化。
- **Set-BSR (Gupta et al., 2023)**：通过检索多样化示例来增强 ICL，但实验表明推理多样性比示例多样性更重要。
- **Self-Consistency (Wang et al., 2022)**：通过采样多条推理路径并投票来改进 CoT，与 X²-ICL 的"多路径推理"思想有呼应。
- **启发**：X²-ICL 的核心思想——"考虑所有可能标签的推理"——可能推广到其他需要多角度分析的场景，如多选题推理、辩论式推理、思维链批判等。

## 评分

- 新颖性: ⭐⭐⭐⭐ — 从隐变量建模角度重新诠释 ICL 并自然推导出方法，优雅但不复杂
- 实验充分度: ⭐⭐⭐⭐⭐ — 5 个模型 × 10 个数据集，对比全面且结果一致
- 写作质量: ⭐⭐⭐⭐⭐ — 统计框架清晰，方法推导自然，图示直观
- 价值: ⭐⭐⭐⭐ — 为提升 ICL 鲁棒性提供了简单有效的方案，洞察有推广价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] ArithmAttack: Evaluating Robustness of LLMs to Noisy Context in Math Problem Solving](arithmattack_evaluating_robustness_of_llms_to_noisy_context_in_math_problem_solv.md)
- [\[ACL 2025\] Leveraging In-Context Learning for Political Bias Testing of LLMs](leveraging_in-context_learning_for_political_bias_testing_of_llms.md)
- [\[ACL 2025\] Factual Knowledge in Language Models: Robustness and Anomalies under Simple Temporal Context Variations](factual_knowledge_in_language_models_robustness_and_anomalies_under_simple_tempo.md)
- [\[ACL 2025\] Beyond Output Matching: Bidirectional Alignment for Enhanced In-Context Learning](beyond_output_matching_bidirectional_alignment_for_enhanced_in-context_learning.md)
- [\[ACL 2025\] Can Input Attributions Explain Inductive Reasoning in In-Context Learning?](can_input_attributions_explain_inductive_reasoning_in_in-context_learning.md)

</div>

<!-- RELATED:END -->
