---
title: >-
  [论文解读] DICE: Discrete Interpretable Comparative Evaluation with Probabilistic Scoring for RAG
description: >-
  [NeurIPS 2025 (ResponsibleFM Workshop)][信息检索/RAG][RAG evaluation] 提出 DICE 框架，通过两阶段评估（证据耦合深度分析 + 概率化 {A,B,Tie} 打分）和瑞士赛制锦标赛实现 RAG 系统的可解释、鲁棒、高效评估，在中文金融 QA 数据集上达到 85.7% 人类专家一致率，远超 RAGAS（45.7%）。
tags:
  - "NeurIPS 2025 (ResponsibleFM Workshop)"
  - "信息检索/RAG"
  - "RAG evaluation"
  - "LLM-as-judge"
  - "pairwise comparison"
  - "Swiss tournament"
  - "probabilistic scoring"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/information_retrieval/dice_discrete_interpretable_comparative_evaluation_with_probabilistic_scoring_fo/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/information_retrieval/dice_discrete_interpretable_comparative_evaluation_with_probabilistic_scoring_fo/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DICE: Discrete Interpretable Comparative Evaluation with Probabilistic Scoring for RAG

**会议**: NeurIPS 2025 (ResponsibleFM Workshop)  
**arXiv**: [2512.22629](https://arxiv.org/abs/2512.22629)  
**代码**: [GitHub](https://github.com/shiyan-liu/DICE)  
**领域**: LLM效率 / RAG评估  
**关键词**: RAG evaluation, LLM-as-judge, pairwise comparison, Swiss tournament, probabilistic scoring  
**网页版**: [https://papernotes.org/NeurIPS2025/information_retrieval/dice_discrete_interpretable_comparative_evaluation_with_probabilistic_scoring_fo/](https://papernotes.org/NeurIPS2025/information_retrieval/dice_discrete_interpretable_comparative_evaluation_with_probabilistic_scoring_fo/)  

## 一句话总结
提出 DICE 框架，通过两阶段评估（证据耦合深度分析 + 概率化 {A,B,Tie} 打分）和瑞士赛制锦标赛实现 RAG 系统的可解释、鲁棒、高效评估，在中文金融 QA 数据集上达到 85.7% 人类专家一致率，远超 RAGAS（45.7%）。

## 研究背景与动机
**领域现状**：RAG 系统评估主要依赖标量度量（BLEU、ROUGE、BERTScore）和 RAG 专用框架（RAGAS 的 faithfulness/relevancy/context 三维评分），但这些方法存在可解释性差、缺乏不确定性量化的问题。

**现有痛点**：(1) 标量分数掩盖系统间的有意义差异，无法解释"为什么A比B好"；(2) LLM-as-judge 方法存在系统性偏见（位置偏见、冗长偏见）且缺乏置信度估计；(3) 多系统比较时穷举配对的 $O(N^2)$ 复杂度不可扩展。

**核心矛盾**：如何同时实现可解释性（为什么一个系统更好）、鲁棒性（置信度感知）和效率（多系统比较可扩展）？

**本文目标** 设计证据耦合、概率化、高效的 RAG 评估框架。

**切入角度**：将评估分为两阶段——先做深度分析生成推理痕迹，再从 logits 提取 {A,B,Tie} 的概率分布进行置信度感知评分。

**核心 idea**：两阶段证据耦合评估（深度分析→概率打分）+ 瑞士制锦标赛高效排名。

## 方法详解

### 整体框架
DICE 框架包含：(1) Stage I 证据耦合深度分析——LLM 评审员对每对系统输出进行多维度分析，生成结构化推理痕迹和 {A,B,Tie} 单 token 判断；(2) Stage II 概率化置信度打分——提取 logits 计算 softmax 概率分布，根据置信度阈值选择硬打分或软打分；(3) 瑞士制锦标赛——动态配对 + Elo 评分实现 $O(N\log N)$ 多系统排名。

### 关键设计

1. **两阶段评估协议**:

    - 功能：Stage I 产生推理痕迹和初步判断，Stage II 将判断量化为概率分数
    - 核心思路：分离分析与决策——先对每个证据-回答对进行全面分析（事实准确性、完整性、证据整合质量），再从 logits 提取 $P = \text{softmax}([l_A, l_B, l_{Tie}])$
    - 设计动机：将深度分析和数值评分解耦，既保证评估的透明性（推理痕迹可追溯），又获得量化的置信度指标

2. **置信度感知打分**:

    - 功能：根据概率裕度 $\Delta P = P_{max} - P_{second}$ 区分高/低置信度判断
    - 核心思路：高置信度（$\Delta P \geq 0.1$）用硬打分 (1,0)/(0,1)/(0.5,0.5)；低置信度用软打分——将 Tie 概率按 A/B 比例重新分配
    - 设计动机：避免将边界情况强制二分化，低置信度时保留概率信息以提供更稳健的比较

3. **瑞士制锦标赛**:

    - 功能：将 $O(N^2)$ 穷举配对降为 $O(N\log N)$ 的动态配对锦标赛
    - 核心思路：系统初始 Elo 1500，每轮按当前 Elo 相近原则配对（避免重复），用加权 Elo 更新（含逆转奖励加速收敛）
    - 设计动机：8 个系统只需 16 次比较（vs 穷举 28 次），节省 42.9% 计算量且排名与穷举完全一致

### 评估判断层次
系统回答分为四个等级：完全正确 > 部分正确 > 信息不足 > 完全错误，配对比较时按此层次确定胜负。

## 实验关键数据

### 人类专家验证（70 条中文金融 QA）

| 系统 | 准确率 | Cohen's κ |
|------|--------|-----------|
| **DICE** | **85.7%** | **0.742** |
| RAGAS | 45.7% | 0.096 |

### 瑞士制 vs 穷举

| 指标 | 瑞士制 | 穷举 |
|------|--------|------|
| 比较次数 | 16 | 28 |
| 节省 | 42.9% | - |
| 排名一致性 | 100%相同 | 基线 |
| Elo 方差 | 更小 | 更大 |

### 关键发现
- DICE 在所有分歧案例中都比人类专家更"严格"——倾向于判 Tie 而非给出胜负
- 生成模型容量是主导因素：Qwen2.5-7B 系统一致性地优于 Qwen2.5-0.5B 系统
- 瑞士制不仅节省计算量，还因为动态配对的信息增益最优化，产生了比穷举更稳定的 Elo 评分

## 亮点与洞察
- **两阶段分离**：将"为什么"（推理痕迹）和"多少"（概率分数）分开，比直接用 LLM 打分更可解释
- **概率裕度阈值**：用 logits 概率分布的裕度区分高/低置信度，简单有效地量化评估不确定性
- **瑞士制在 AI 评估中的应用**：从国际象棋借鉴的锦标赛算法完美适配多系统 RAG 评估场景

## 局限与展望
- **数据集规模小**：仅 70 条 QA 对，且限于中文金融领域
- **依赖单一 judge 模型**（DeepSeek-R1）：未评估不同 judge 模型间的一致性
- **Workshop paper**：实验规模和系统多样性有限

## 相关工作与启发
- **vs RAGAS**: RAGAS 用标量三维评分（faithfulness + relevancy + context），缺乏比较维度；DICE 直接做 pairwise 比较并输出推理痕迹
- **vs Chatbot Arena**: Arena 用众包偏好 + Elo，但缺乏证据耦合和置信度量化；DICE 将证据分析融入评估流程

## 评分
- 新颖性: ⭐⭐⭐⭐ 两阶段概率化评估和瑞士制结合有创意
- 实验充分度: ⭐⭐⭐ Workshop 规模，数据集较小
- 写作质量: ⭐⭐⭐⭐ 框架描述清晰，公式规范
- 价值: ⭐⭐⭐⭐ 对 RAG 评估实践有直接指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] GaRAGe: A Benchmark with Grounding Annotations for RAG Evaluation](../../ACL2025/information_retrieval/garage_a_benchmark_with_grounding_annotations_for_rag_evaluation.md)
- [\[ACL 2025\] RAGEval: Scenario Specific RAG Evaluation Dataset Generation Framework](../../ACL2025/information_retrieval/rageval_scenario_specific_rag_evaluation_dataset_generation_framework.md)
- [\[ICLR 2026\] Hierarchical Concept-based Interpretable Models](../../ICLR2026/information_retrieval/hierarchical_concept-based_interpretable_models.md)
- [\[CVPR 2026\] ProM3E: Probabilistic Masked MultiModal Embedding Model for Ecology](../../CVPR2026/information_retrieval/prom3e_probabilistic_masked_multimodal_embedding_model_for_ecology.md)
- [\[ACL 2025\] LDIR: Low-Dimensional Dense and Interpretable Text Embeddings with Relative Representations](../../ACL2025/information_retrieval/ldir_low-dimensional_dense_and_interpretable_text_embeddings_with_relative_repre.md)

</div>

<!-- RELATED:END -->
