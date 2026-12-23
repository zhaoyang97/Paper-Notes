---
title: >-
  [论文解读] Systematic Generalization in Language Models Scales with Information Entropy
description: >-
  [ACL 2025][LLM 其他][系统泛化] 本文提出用训练数据中组成部分的信息熵来量化系统泛化难度，实验证明 Transformer/RNN/CNN 等模型在高熵训练数据下即使没有组合先验也能实现 OOD 系统泛化，泛化性能与熵正相关。 领域现状：系统泛化（将已学成分组合到新位置/新组合中）是语言理解的核心能力…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "系统泛化"
  - "组合泛化"
  - "信息熵"
  - "SCAN"
  - "序列到序列"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/systematic_generalization_in_language_models_scales_with_information_entropy/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/systematic_generalization_in_language_models_scales_with_information_entropy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Systematic Generalization in Language Models Scales with Information Entropy

**会议**: ACL 2025  
**arXiv**: [2505.13089](https://arxiv.org/abs/2505.13089)  
**代码**: 有  
**领域**: LLM NLP  
**关键词**: 系统泛化, 信息熵, 组合性, SCAN, 分布外泛化  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/systematic_generalization_in_language_models_scales_with_information_entropy/](https://papernotes.org/ACL2025/llm_nlp/systematic_generalization_in_language_models_scales_with_information_entropy/)  

## 一句话总结

本文提出用训练数据中组成部分的信息熵来量化系统泛化难度，实验证明 Transformer/RNN/CNN 等模型在高熵训练数据下即使没有组合先验也能实现 OOD 系统泛化，泛化性能与熵正相关。

## 研究背景与动机

1. **系统泛化是语言能力核心**: 人类可以轻松将已知概念重组到新上下文中（如交换主宾语），但神经网络一直难以做到这种组合性泛化，这是 NLP 领域的长期开放问题。
2. **连接主义 vs 符号主义之争**: Fodor & Pylyshyn (1988) 曾批评连续表示无法支持系统泛化，30 多年后研究者仍在探索神经网络是否能实现鲁棒的组合行为。
3. **现有解决方案依赖先验**: 先前研究通过在架构中引入组合先验（如 Gordon et al., 2019 的置换等变模型）或特殊训练流程（如 Lake & Baroni, 2023）来改善泛化，但这些方法是任务依赖的。
4. **泛化难度缺乏统一度量**: 虽然存在 SCAN 等组合泛化基准，但缺少对"系统泛化问题有多难"的量化指标，使得不同实验的可比性差。
5. **数据分布角度被忽视**: 大多数工作关注架构设计，很少从训练数据的分布属性角度研究泛化能力的边界条件。
6. **本文切入点**: 作者提出以数据为中心的视角，用训练集中组件部分的信息熵来量化系统泛化难度，探索"无先验条件下神经网络能否泛化"这一基本问题。

## 方法详解

### 任务设定

基于修改版 SCAN 语法构建序列到序列任务：输入 x = (e₁, c, e₂)，其中 e₁/e₂ 是嵌入句子，c 是连接词（and/after）。输出 y 是对应的动作序列。词表包含 8 个动词（比原始 SCAN 的 4 个更多）和若干副词修饰语。

### 系统泛化的熵框架

- **训练/测试分布构造**: 训练集中，某个动词 v₁ 从不出现在 e₁ 中但出现在 e₂ 中；测试集中 e₁ 仅包含 v₁。这构成 OOD 系统泛化问题。
- **核心度量**: 用 e₂ 中动词分布的信息熵 H 来量化泛化难度。H=0（退化分布，最难）到 H=log₂|V|=3（均匀分布，最易）。
- **即使在最大熵下仍是 OOD**: 注意即使 H 最大，v₁ 仍然从未在 e₁ 中出现过，因此泛化始终是分布外的。

### 两种增加熵的方式

1. **垂直缩放（Distribution Mixing）**: 固定词表大小，通过混合退化分布 D（仅含 v₁）和均匀分布 U（不含 v₁），用参数 λ 控制混合比例，从而连续调节 H。
2. **水平缩放（Incremental Support）**: 逐步增加 e₂ 中动词支撑集的大小（从 {v₁} 扩展到全部 V），每一步都用均匀分布，H 以对数形式增长。

### 实验模型

- **Transformer**: 原始编码器-解码器架构，绝对位置编码 + GLU 激活
- **RNN**: 双向编码器-解码器 + 注意力
- **CNN**: Gehring et al. (2017) 的编码器-解码器 + 注意力
- **置换等变模型**: Gordon et al. (2019)，用循环群强制动词等变性（作为 baseline/上界）

## 实验关键数据

### 实验一：垂直缩放（固定 6000 条训练样本）

| 模型 | H≈0 | H≈1 | H≈2 | H≈3 |
|------|------|------|------|------|
| Transformer | ~0% | ~30% | ~98% | ~100% |
| RNN | ~0% | ~10% | ~50% | ~95% |
| CNN | ~0% | ~5% | ~40% | ~90% |
| 等变模型 | ~100% | ~100% | ~100% | ~100% |

**关键发现**: 三种标准架构的准确率均与 H 正相关，Transformer 在全支撑情况下信息效率最高，H≈2 时已接近 100%。

### 实验二：水平缩放（训练集大小随支撑集增长）

| 模型 | H=0 | H=1 | H=2 | H=3 |
|------|------|------|------|------|
| Transformer | ~0% | ~10% | ~80% | ~100% |
| RNN | ~0% | ~15% | ~85% | ~100% |
| CNN | ~0% | ~20% | ~90% | ~100% |
| 等变模型 | ~100% | ~100% | ~100% | ~100% |

**关键发现**: 在水平缩放下三个模型性能接近；CNN 平均略优。对 Transformer 而言，支撑集减少比分布偏移更致命。

### 补充实验

- **样本量无关**: 在 3000/4000/6000 条训练样本下，Transformer 性能-熵关系一致，说明泛化与熵有关而非数据量。
- **位置编码**: 绝对编码优于 RoPE 和 DeBERTa 式相对编码，因为动词位置信息与序列其余部分独立。

## 亮点

- 首次将系统泛化难度与信息熵建立形式化关联，提供了可量化的理论框架
- 证明了标准架构（无先验）在高熵训练数据下确实能实现 OOD 组合泛化，挑战了"必须有组合先验"的传统观点
- 区分了两种不同的熵增方式（垂直/水平），揭示了模型对分布形状 vs 支撑集大小的不同敏感性
- 实验设计精巧：通过控制退化情况（H=0 需 |C|>1）避免了不可解的边界条件
- 泛化能力与模型大小/数据量无关这一发现具有重要理论启示

## 局限与展望

- 仅研究了基于嵌入句子的系统性泛化（Hadley 定义的子集），未覆盖更广义的组合泛化场景
- 依赖合成 SCAN 数据，自然语言中无法精确计算训练数据的组件分布熵
- 词表仅 8 个动词，规模较小；更大词表或更复杂语法下结论是否成立需验证
- 未探索 decoder-only Transformer（如 GPT 类模型），仅用 encoder-decoder 架构
- 低熵下（H≤1）所有标准模型都表现不佳，文章未提出改进方案

## 与相关工作的对比

- **vs SCAN (Lake & Baroni, 2018)**: 在 SCAN 基础上扩展为 8 个动词、去掉 turn 算子、所有样本含嵌入句子
- **vs Gordon et al. (2019)**: 他们的等变模型通过架构先验解决泛化，本文证明高熵数据可部分替代先验
- **vs Keysers et al. (2020)**: 他们用 KL 散度量化训练/测试分布差异，本文关注训练集内部组件分布的熵
- **vs Zhou et al. (2023)**: 他们同时修改组合函数和基元分布来研究复杂性，本文固定组合函数仅变化基元分布
- **vs Wiedemer et al. (2023)**: 他们在图像生成领域关注支撑集一致性，本文进一步证明支撑集不够——熵才是关键度量

## 评分

- 新颖性: ⭐⭐⭐⭐ — 信息熵视角量化系统泛化难度是新颖且有洞察力的贡献
- 实验充分度: ⭐⭐⭐⭐ — 四种模型、两种熵增方式、多个控制实验，设计严谨
- 写作质量: ⭐⭐⭐⭐ — 形式化清晰，图表配合好，但部分符号较重
- 价值: ⭐⭐⭐⭐ — 为组合泛化研究提供了可量化的理论框架和新 baseline

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Revisiting Compositional Generalization Capability of Large Language Models Considering Instruction Following Ability](compositional_generalization_instruction.md)
- [\[ACL 2025\] A Systematic Study of Compositional Syntactic Transformer Language Models](a_systematic_study_of_compositional_syntactic_transformer_language_models.md)
- [\[ACL 2025\] Information Locality as an Inductive Bias for Neural Language Models](information_locality_as_an_inductive_bias_for_neural_language_models.md)
- [\[ACL 2025\] Comparing Large Language Models in Extracting Subjective Information from Political News](comparing_large_language_models_in_extracting_subjective_information_from_politi.md)
- [\[ACL 2025\] ToolCoder: A Systematic Code-Empowered Tool Learning Framework for Large Language Models](toolcoder_code_empowered_tool_learning.md)

</div>

<!-- RELATED:END -->
