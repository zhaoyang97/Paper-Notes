---
title: >-
  [论文解读] Evaluating the Evaluation of Diversity in Commonsense Generation
description: >-
  [ACL 2025][多样性评估] 对常识生成（GCR）任务中的12种多样性评估指标进行系统元评估，发现基于形式（n-gram）的指标在低质量生成上严重高估多样性，而基于内容（句子嵌入）的指标与人类判断一致性更高，推荐未来 GCR 研究使用 VS-Embed 或 Chamfer Distance 等内容级指标。
tags:
  - "ACL 2025"
  - "多样性评估"
  - "常识生成"
  - "元评估"
  - "内容级指标"
  - "LLM标注"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/evaluating_the_evaluation_of_diversity_in_commonsense_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/evaluating_the_evaluation_of_diversity_in_commonsense_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Evaluating the Evaluation of Diversity in Commonsense Generation

**会议**: ACL 2025  
**arXiv**: [2506.00514](https://arxiv.org/abs/2506.00514)  
**代码**: 有 ([https://github.com/LivNLP/Evaluating-Diversity-Metrics](https://github.com/LivNLP/Evaluating-Diversity-Metrics))  
**领域**: 其他  
**关键词**: 多样性评估, 常识生成, 元评估, 内容级指标, LLM标注  
**网页版**: [https://papernotes.org/ACL2025/others/evaluating_the_evaluation_of_diversity_in_commonsense_generation/](https://papernotes.org/ACL2025/others/evaluating_the_evaluation_of_diversity_in_commonsense_generation/)  

## 一句话总结

对常识生成（GCR）任务中的12种多样性评估指标进行系统元评估，发现基于形式（n-gram）的指标在低质量生成上严重高估多样性，而基于内容（句子嵌入）的指标与人类判断一致性更高，推荐未来 GCR 研究使用 VS-Embed 或 Chamfer Distance 等内容级指标。

## 研究背景与动机

常识生成推理（Generative Commonsense Reasoning, GCR）要求模型对给定概念集生成既符合常识又多样化的句子。评估生成质量已有成熟指标（BLEU、ROUGE等），但**评估多样性的指标选择仍然混乱**——各论文随意选用 self-BLEU、Distinct、Vendi Score 等指标，却没有人系统验证这些指标是否真正捕捉了有意义的多样性。

论文用一个直观例子揭示了问题的严重性：给定概念 {walk, dog, take, park, couple}，Set-1 包含语义多样的句子，Set-2 只是近同义句的重复。然而 self-BLEU-3 却给 Set-2 更高的多样性分数——因为 Set-2 的改写导致 n-gram 重叠减少，但语义上毫无新意。

核心问题：**哪些多样性指标最适合评估常识生成？在什么条件下？**

## 方法详解

### 整体框架

论文设计了一套完整的元评估（meta-evaluation）方法论：

1. **创建多样性标注数据集**：用 LLM（GPT-4o）对句子集对进行多样性评分
2. **构造不同质量的句子集**：通过改写、打乱等操作生成高/低质量的候选集
3. **计算目标指标的准确率**：将每个指标视为"标注者"，与 LLM 的偏好判断做配对比较

### 关键设计

1. **LLM 作为多样性标注者**：

    - 为什么不用人工？Tevet & Berant (2021) 发现众包标注者的多样性判断一致性很低且成本高
    - 使用 GPT-4o 做评分，配合精心设计的 few-shot prompt（8个人类高一致性示例）
    - 采用 1-5 分打分制而非直接选择偏好（避免 LLM 的顺序敏感问题——预实验中直接选择时 87% 选了 Set-2）
    - 每对评 5 次取平均，温度设为 1.0 以获得统计稳定的评分
    - 人工验证：5位语言学训练过的人类标注者在70对上与 GPT-4o 的一致率为 **80.6%**

2. **高质量候选集构造**：

    - **Default**：用三个 LLM（GPT-4-turbo, Llama3.1-8B, Qwen2.5-14B）按 CommonGen 原始指令生成4个句子
    - **Para-1/2/3**：对 Default 中的句子做递增程度的改写替换，预期多样性递减
        - Para-1: {A, A*, B, C} — 1个改写
        - Para-2: {A, A*, B, B*} — 2个改写
        - Para-3: {A, A*, A**, B} — 3个改写（同源）

3. **低质量候选集构造**：

    - **Nonsensical**：让 LLM 生成语法正确但无常识的句子
    - **NounShuff**：仅打乱句中的名词和代词位置
    - **RndShuff**：完全随机打乱所有词序

4. **12种多样性指标**：

    - 形式级（6种）：self-BLEU-3/4, VS-ngram-0.5/1/∞, Distinct-4, Entropy-2
    - 内容级（6种）：self-CosSim, Chamfer Distance, VS-Embed-0.5/1/∞（均基于 SimCSE 句子嵌入）

### 评估方法

对每对共享输入概念的候选集，若 LLM 和目标指标都认为同一集更多样，算一致。准确率 = 一致对数 / 总对数。过滤掉 LLM 评分差异 < 0.5 的模糊对。

## 实验关键数据

### 主实验：CommonGen 上的指标准确率

| 指标类型 | 指标名 | GPT-4-turbo | Qwen2.5 | Llama3.1 |
|----------|--------|-------------|---------|----------|
| **形式级** | self-BLEU-3 | 48.4 | 50.7 | 52.7 |
| | VS-ngram-∞ | 47.5 | 58.9 | 56.5 |
| | Distinct-4 | 64.0 | 69.0 | 61.7 |
| | Entropy-2 | 62.9 | 74.0 | 62.5 |
| **内容级** | Chamfer | 80.6 | 78.9 | 71.9 |
| | self-CosSim | 76.9 | 80.0 | 71.9 |
| | **VS-Embed-0.5** | **80.7** | **80.8** | **73.2** |
| | VS-Embed-1 | 79.3 | 81.1 | 73.1 |

### 消融：高/低质量生成下的分离表现

| 指标 | 高质量(GPT-4t) | 低质量(GPT-4t) | 高质量(Qwen) | 低质量(Qwen) |
|------|---------------|---------------|-------------|-------------|
| self-BLEU-3 | 73.5 | **27.6** | 68.4 | **35.3** |
| self-BLEU-4 | 72.0 | 30.0 | 67.1 | 38.7 |
| Distinct-4 | 61.7 | 65.9 | 58.6 | 79.4 |
| Chamfer | **80.2** | **80.8** | 67.5 | **88.9** |
| VS-Embed-0.5 | **80.2** | **81.1** | **72.3** | **88.2** |

### 关键发现

1. **内容级指标在所有条件下一致优于形式级指标**：VS-Embed-0.5 和 Chamfer 在 CommonGen、ComVE、DimonGen 三个数据集上准确率均最高

2. **形式级指标在低质量生成上彻底失败**：self-BLEU 在低质量集上准确率跌至 ~28%（低于随机的50%！），因为随机打乱词序会减少 n-gram 重叠，被错误判断为"更多样"

3. **所有指标都给低质量生成更高的多样性分数**——随机无意义的句子看起来更"多样"。这暴露了一个根本限制：**多样性不应与质量分开评估**

4. **Cohen's Kappa 分析**显示：内容级指标间高度一致（Kappa > 0.8），形式级vs内容级指标在低质量集上 Kappa 为负（反相关！），说明两类指标测量的是根本不同的东西

5. **分布可视化**：self-BLEU-3 的 Default/Paraphrased 分布高度重叠（无法区分），而 Chamfer 的分布分离良好

## 亮点与洞察

- **"评估评估指标"的元研究**：不提出新方法、新模型，而是严谨验证现有工具是否可靠——这类工作对社区规范化非常重要
- **LLM-as-Annotator 的方法论**：用 GPT-4o 做大规模多样性标注，配合 few-shot 校准和人工验证（80.6%一致率），展示了LLM做主观评估任务的可行路径
- **对形式级指标的有力批判**：self-BLEU 在高/低质量混合场景中完全不可靠（准确率 < 30%），而很多现有论文仍在使用——这个发现应该影响未来的评估实践
- **务实的建议**：推荐使用 VS-Embed-0.5 或 Chamfer Distance，基于 SimCSE 嵌入，计算成本可控

## 局限与展望

1. 仅在英语上评估——形态丰富的语言中形式级指标可能表现不同
2. 仅用 GPT-4o 作为标注LLM——其他LLM可能有不同偏好
3. 内容级指标依赖 SimCSE 嵌入的质量——换用不同嵌入模型可能有不同结论
4. 所有指标在低质量生成上都给出高多样性分数——未来需要开发同时考虑质量和多样性的联合指标
5. 只考虑了3个GCR数据集和3个生成器LLM，覆盖面可进一步扩大

## 相关工作与启发

- **Tevet & Berant (2021)**：NLG多样性的人工评估研究，但依赖众包标注（一致性低）、需调参（温度）控制多样度，且无常识约束
- **Zhang et al. (2024)**：LLM评估GCR多样性的先驱工作，报告LLM与人类有moderate agreement。本文在此基础上做了更大规模的系统评估
- **Friedman & Dieng (2023)**：提出 Vendi Score，基于核矩阵特征值的多样性度量。本文证实了其嵌入版本（VS-Embed）的优越性
- **启发**：对其他NLG评估维度（如创造性、信息量）也应做类似的元评估——当前社区可能在用不可靠的指标衡量不该衡量的维度

## 评分

- **新颖性**: ⭐⭐⭐ — 元评估方法论清晰但非全新，核心贡献在于实证发现而非方法创新
- **实验充分度**: ⭐⭐⭐⭐⭐ — 12个指标×3个数据集×3个生成器LLM×高低质量分析×分布可视化×Cohen's Kappa，实验设计极为严谨
- **写作质量**: ⭐⭐⭐⭐ — Figure 1 的例子直观说明问题，表格丰富但略有冗余，整体结构清晰
- **价值**: ⭐⭐⭐⭐ — 对GCR评估实践有直接影响：应明确弃用 self-BLEU，转向内容级指标。"多样性不应脱离质量评估"的洞察有深远意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] What Matters in Evaluating Book-Length Stories? A Systematic Study of Long Story Evaluation](what_matters_in_evaluating_book-length_stories_a_systematic_study_of_long_story_.md)
- [\[ACL 2025\] Spotting Out-of-Character Behavior: Atomic-Level Evaluation of Persona Fidelity in Open-Ended Generation](spotting_out-of-character_behavior_atomic-level_evaluation_of_persona_fidelity_i.md)
- [\[ACL 2025\] Evaluating Design Decisions for Dual Encoder-based Entity Disambiguation](evaluating_design_decisions_for_dual_encoder-based_entity_disambiguation.md)
- [\[ACL 2025\] Minimal Pair-Based Evaluation of Code-Switching](minimal_pair-based_evaluation_of_code-switching.md)
- [\[ACL 2025\] Towards Better Evaluation for Generated Patent Claims](patclaimeval_patent_evaluation.md)

</div>

<!-- RELATED:END -->
