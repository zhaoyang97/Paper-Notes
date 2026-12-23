---
title: >-
  [论文解读] Establishing Trustworthy LLM Evaluation via Shortcut Neuron Analysis
description: >-
  [ACL 2025][可解释性][Data Contamination] 提出通过对比分析和因果分析定位污染模型中的"捷径神经元"（shortcut neurons），并通过 activation patching 抑制这些神经元，实现更可信的 LLM 评估，与 MixEval 的 Spearman 相关系数超过 0.95。
tags:
  - "ACL 2025"
  - "可解释性"
  - "Data Contamination"
  - "Shortcut Neuron"
  - "Activation Patching"
  - "Trustworthy Evaluation"
  - "Benchmark Fairness"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/interpretability/shortcut_neuron_eval/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/interpretability/shortcut_neuron_eval/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Establishing Trustworthy LLM Evaluation via Shortcut Neuron Analysis

**会议**: ACL 2025  
**arXiv**: [2506.04142](https://arxiv.org/abs/2506.04142)  
**代码**: [https://github.com/GaryStack/Trustworthy-Evaluation](https://github.com/GaryStack/Trustworthy-Evaluation)  
**领域**: 可解释性  
**关键词**: Data Contamination, Shortcut Neuron, Activation Patching, Trustworthy Evaluation, Benchmark Fairness  
**网页版**: [https://papernotes.org/ACL2025/interpretability/shortcut_neuron_eval/](https://papernotes.org/ACL2025/interpretability/shortcut_neuron_eval/)  

## 一句话总结

提出通过对比分析和因果分析定位污染模型中的"捷径神经元"（shortcut neurons），并通过 activation patching 抑制这些神经元，实现更可信的 LLM 评估，与 MixEval 的 Spearman 相关系数超过 0.95。

## 研究背景与动机

**领域现状**:
   - LLM 快速发展，评估变得越来越关键
   - 大多数评估依赖公开 benchmark（如 GSM8K、MATH），但训练数据的大规模和不透明性导致数据污染问题严重
   - 数据污染会导致模型在 benchmark 上的分数虚高，严重损害评估公正性
   - 当前解决污染的主流方法是构建动态 benchmark，但成本高且无法根治

**现有痛点**:
   - **行为捷径（A1）**：端到端 LLM 可能走"捷径"推理而非真正的推理过程，导致对推理能力的不信任
   - **输入格式捷径（A2）**：模型可能过拟合 benchmark 的特定输入格式，而非真正学到解题能力
   - 动态 benchmark 构建成本高，且新 benchmark 仍面临被污染的风险
   - 现有方法关注外部 benchmark 更替，缺乏从模型内部机制角度理解和解决污染的方法

**核心矛盾**:
   - 需要让被污染模型"假装没见过"这些数据地展示真实能力，而非简单替换测试数据
   - 如何在不影响模型真实能力的前提下，精确抑制因污染获得的"捷径"？

**本文目标**
   - 从模型内部神经元层面理解和消除数据污染的影响，建立更可信的评估方法

**切入角度**:
   - 从 Transformer 神经元机制出发，发现污染模型中存在稀疏的"捷径神经元"
   - 通过对比分析和因果分析定位这些神经元，用 base model 的激活值进行 patching 来抑制捷径

**核心 idea**:
   - 污染导致模型获得了少量"捷径神经元"来走捷径解题，找到并抑制它们即可恢复模型的真实表现

## 方法详解

### 整体框架

方法分两个阶段：
1. **Locate 阶段**：通过对比分析 + 因果分析定位捷径神经元
2. **Patch 阶段**：用 base model 的激活值替换被测模型中捷径神经元的激活值

### 关键设计

1. **Comparative Analysis (对比分析)**:

    - 功能：比较污染模型 M_con 和未污染模型 M_un 在处理相同 benchmark 样本时的神经元激活差异
    - 核心公式：S_i^l = sqrt(Σ(a_i^l(x_T|M_con) - a_i^l(x_T|M_un))² / |D|)
    - 使用最后一个 token 的激活值（比均值更有效）
    - 设计动机：激活差异大的神经元更可能与记忆捷径相关
    - 实现：对每个层的每个神经元，计算其在污染 benchmark 数据上的 RMS 激活差异

2. **Causal Analysis (因果分析)**:

    - 功能：通过 activation patching 验证候选神经元的因果效应
    - 核心思路：一个真正的捷径神经元应满足两个条件：
        - (a) patch 后显著降低污染模型的分数（影响捷径推理）
        - (b) patch 后对未污染模型的分数影响很小（不影响真实能力）
    - 因果分数公式：C_N = [a(M_con) - a_patch(M_con|M_0)] + [1 - (a(M_un) - a_patch(M_un|M_0))]
    - 设计动机：仅依赖对比分析可能引入噪声，因果分析提供更精确的验证

3. **Dynamic Patching (动态补丁)**:

    - 功能：在生成过程中逐 token 地进行 activation patching
    - 核心思路：
        - Step 1：运行 patching model（base model）并缓存指定神经元的激活值
        - Step 2：运行 patched model 并替换对应神经元的激活值
        - Step 3：预测下一个 token 并追加到 prompt，重复上述步骤
    - 设计动机：传统 patching 方法针对短输出任务，数学推理等开放式任务需要逐步动态 patching

4. **Trustworthy Evaluation Framework**:

    - 功能：用 base model M_0 的捷径神经元激活值 patch 被测模型 M_e
    - 核心逻辑：
        - 如果 M_e 被污染 → patch 后分数显著下降（捷径被抑制）
        - 如果 M_e 未被污染 → patch 后分数基本不变（没有捷径可抑制）
    - 实际应用：无需知道模型是否被污染，直接 patch 后得到的就是更可信的分数

### 损失函数 / 训练策略

- 方法本身**不需要训练**，核心是推理时的激活值替换
- 需要预先准备的：
    - 同架构的 base model M_0（如 LLaMA2-7B base）
    - 一个污染模型 M_con 和一个未污染模型 M_un（用于定位捷径神经元）
- 超参数：temperature=1, top-p=1, top-k=50
- 神经元分组：每 512 个相邻神经元为一组计算因果效应

## 实验关键数据

### 主实验

**GSM8K 可信评估结果**（LLaMA2-7B）：

| 模型变体 | 参考分数 | 原始分数 | TE 分数 | Δ_acc |
|----------|---------|---------|---------|-------|
| Vanilla | 16.7 | 18.5 | 18.5 | — |
| +GSM-i（污染） | 26.7 | 40.5 | 27.0 | **-13.5** |
| +5×GSM-i（重度污染）| 23.7 | 80.0 | 30.2 | **-49.8** |
| +OpenOrca（无污染）| 21.0 | 20.2 | 21.5 | +1.3 |
| +GSM8K Train | 24.6 | 35.0 | 28.5 | -6.5 |
| +MATH（无污染）| 20.6 | 19.5 | 19.0 | -0.5 |

- 重度污染模型（5×GSM-i）原始分数 80.0 → TE 分数 30.2，大幅消除虚高
- 未污染模型（+OpenOrca, +MATH）patch 后分数几乎不变

**Mistral-7B 上也有类似结果**：5×GSM-i 从 88.7 → 45.6（-43.1）

### 关键发现

1. **捷径神经元是稀疏的**：仅约 5,000 个神经元（占 LLaMA2-7B 总神经元的 1.4%）即可有效消除污染
2. **超过 5,000 后效果饱和**：patch 更多神经元开始影响模型的正常能力
3. **与 MixEval 高度相关**：在真实世界模型上，patch 后的评估分数与 MixEval 参考分数的 Spearman 系数 > 0.95
4. **输入格式捷径也被消除**：即使模型只在 GSM8K 训练集上微调（非直接污染），也会有格式捷径被检出
5. **不影响通用能力**：patch 后模型在 MAWPS 和 MMLU 上的表现无显著变化
6. **跨架构有效**：在 LLaMA2 和 Mistral 两种架构上均验证有效

## 亮点与洞察

- **从污染机制出发解决问题**：不同于构建新 benchmark 的"防御"思路，本文从模型内部机制入手"治疗"已有污染
- **稀疏性发现意义深远**：仅 1.4% 的神经元就决定了污染带来的虚高，暗示 LLM 的"记忆"是高度局部化的
- **双重因果检验**：同时要求对污染模型有大影响 + 对正常模型无影响，避免误伤
- **实际应用前景**：
    - 无需访问模型训练数据
    - 无需知道模型是否被污染
    - 仅需同架构的 base model 即可实施
- **与 MixEval 的高相关性**提供了强有力的外部验证

## 局限与展望

1. **需要未污染模型**：定位捷径神经元需要同架构的污染和未污染模型对，实际中可能难以获得
2. **依赖 base model**：patch 时需要同架构 base model 的激活值，限制了对闭源模型的适用性
3. **仅在数学推理 benchmark 上验证**：对代码、阅读理解等其他类型 benchmark 的效果有待验证
4. **分组评估（512 神经元一组）**可能丧失精细度
5. **动态 patching 的推理成本**：需要同时运行两个模型，推理成本翻倍
6. **污染程度不同时最优神经元数量可能需调整**

## 相关工作与启发

- **Knowledge Neurons** (Dai et al., 2021)：发现存储事实知识的神经元，本文类比发现存储"捷径知识"的神经元
- **Skill Neurons** (Wang et al., 2022)：与特定语言技能相关的神经元
- **Activation Patching** (Meng et al., 2022; Vig et al., 2020)：因果干预的标准方法
- **MixEval** (Ni et al., 2024)：与真实用户查询对齐的可信 benchmark，作为本文的外部参考
- 启发：从神经元层面理解 LLM 行为并干预，可以应用到更多场景（如安全对齐、幻觉消除）

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ — 首次从神经元机制角度分析和消除数据污染的影响
- 实验充分度: ⭐⭐⭐⭐ — 模拟污染+真实模型评估，但 benchmark 类型有限
- 写作质量: ⭐⭐⭐⭐ — 框架图清晰，数学形式化严谨
- 价值: ⭐⭐⭐⭐⭐ — 对 LLM 评估公正性有重要贡献，方法实用且可扩展

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Rectifying Shortcut Behaviors in Preference-based Reward Learning](../../NeurIPS2025/interpretability/rectifying_shortcut_behaviors_in_preference-based_reward_learning.md)
- [\[ICML 2026\] Accurate Evaluation of Quickest Changepoint Detectors via Non-parametric Survival Analysis](../../ICML2026/interpretability/accurate_evaluation_of_quickest_changepoint_detectors_via_non-parametric_surviva.md)
- [\[ACL 2025\] EXPERT: An Explainable Image Captioning Evaluation Metric with Structured Explanations](expert_an_explainable_image_captioning_evaluation_metric_with_structured_explana.md)
- [\[AAAI 2026\] Probing Preference Representations: A Multi-Dimensional Evaluation and Analysis Method for Reward Models](../../AAAI2026/interpretability/probing_preference_representations_a_multi-dimensional_evaluation_and_analysis_m.md)
- [\[ACL 2025\] A Dual-Perspective NLG Meta-Evaluation Framework with Automatic Benchmark and Better Interpretability](a_dual-perspective_nlg_meta-evaluation_framework_with_automatic_benchmark_and_be.md)

</div>

<!-- RELATED:END -->
