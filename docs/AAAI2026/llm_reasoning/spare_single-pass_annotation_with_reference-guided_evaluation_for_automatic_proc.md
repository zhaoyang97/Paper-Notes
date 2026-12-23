---
title: >-
  [论文解读] SPARE: Single-Pass Annotation with Reference-Guided Evaluation for Automatic Process Supervision
description: >-
  [AAAI 2026 Oral][LLM推理][过程奖励模型] 提出 SPARE 框架，通过单次结构化生成同时完成解题步骤与参考解的对齐和准确性判断（含显式推理），无需额外训练数据，比 MCTS 方法快 2.3 倍且仅需 16% 训练样本即可实现 OOD 泛化。 过程奖励模型（PRM）通过步骤级别的监督信号来指导 LLM 的…
tags:
  - "AAAI 2026 Oral"
  - "LLM推理"
  - "过程奖励模型"
  - "自动标注"
  - "参考引导"
  - "单次生成"
  - "数据高效"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_reasoning/spare_single-pass_annotation_with_reference-guided_evaluation_for_automatic_proc/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_reasoning/spare_single-pass_annotation_with_reference-guided_evaluation_for_automatic_proc/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SPARE: Single-Pass Annotation with Reference-Guided Evaluation for Automatic Process Supervision

**会议**: AAAI 2026 Oral  
**arXiv**: [2506.15498](https://arxiv.org/abs/2506.15498)  
**代码**: [https://github.com/UKPLab/aaai2026-spare-prm](https://github.com/UKPLab/aaai2026-spare-prm)  
**领域**: LLM推理  
**关键词**: 过程奖励模型, 自动标注, 参考引导, 单次生成, 数据高效  
**网页版**: [https://papernotes.org/AAAI2026/llm_reasoning/spare_single-pass_annotation_with_reference-guided_evaluation_for_automatic_proc/](https://papernotes.org/AAAI2026/llm_reasoning/spare_single-pass_annotation_with_reference-guided_evaluation_for_automatic_proc/)  

## 一句话总结

提出 SPARE 框架，通过单次结构化生成同时完成解题步骤与参考解的对齐和准确性判断（含显式推理），无需额外训练数据，比 MCTS 方法快 2.3 倍且仅需 16% 训练样本即可实现 OOD 泛化。

## 研究背景与动机

过程奖励模型（PRM）通过步骤级别的监督信号来指导 LLM 的多步推理，比仅看最终答案的结果奖励模型（ORM）效果更好。但 PRM 的核心瓶颈是**步骤标注数据的获取**——需要判断每个推理步骤是否正确。

**现有自动标注方案的不足**：

**人工标注（PRM800K）**：需要高水平数学专家逐步评审，成本极高且不可扩展

**MCTS 方法**：从每个中间步骤做多次前瞻搜索（rollout），根据最终答案正确率判断步骤质量。计算开销巨大——每个步骤需要数十次完整推理

**现有参考引导方法**：要么依赖更强大的教师模型生成合成推理轨迹（GenRM、ThinkPRM），要么需要人工步骤标签做过滤，限制了通用性

**关键浪费**：所有方法都忽略了 SFT 数据集中已有的参考解（ground-truth reasoning traces）——这些高质量的步骤推理过程没有被充分利用

**SPARE 的核心洞察**：SFT 训练时已有的参考解包含了丰富的步骤级别信息。与其丢弃这些信息从头做 MCTS 搜索，不如直接让 LLM 将候选输出的每一步与参考解的对应步骤进行对齐和评估——在单次生成中完成。

## 方法详解

### 整体框架

SPARE 是一个统一的单阶段评估框架。给定：上下文问题 $\mathcal{C}$、参考推理路径 $\mathcal{R}$（$m$ 步）、模型生成输出 $\mathcal{O}$（$n$ 步），SPARE 在单次 LLM 生成中产出评估序列 $\mathcal{E}$，包含每步的对齐信息和正确性标签。

输入：$(S, C, R, O) \rightarrow \mathcal{E}$

对每步 $o_i$，评估元组 $\varepsilon = (e, c^+, o^+, r^+, \epsilon, y_i)$ 包含：
- $e$：自然语言解释（为什么对/错）
- $c^+$：相关的上下文句子
- $o^+$：相关的其他输出步骤
- $r^+$：对齐的参考解步骤
- $\epsilon$：错误类别列表（如计算错误、逻辑跳步）
- $y_i \in \{-1, +1\}$：正确性标签

### 关键设计

1. **联合对齐+评估的 ICL 方案**

    - 将步骤评估类比为自然语言推理（NLI）+ 证据定位：不仅判断步骤是否正确，还要找出支持判断的参考依据
    - 系统提示编码了与具体实例无关的对齐和评估准则
    - 上下文示例展示如何将准则应用到具体实例
    - 单次生成完成所有步骤的评估，计算量相对于响应和参考的 token 长度仅为加性增长

2. **显式推理标注**

    - 不只给二元标签（对/错），而是要求 LLM 解释每步判断的推理过程
    - 错误分类体系：计算错误、逻辑跳步、未对齐参考、前提假设错误等
    - 提高了标注的可解释性和可调试性——标注不再是黑盒

3. **两种下游应用**

    - **PRM 训练**（排序/聚合）：用 SPARE 标注数据训练过程奖励模型，在推理时对 N 个候选输出做 Best-of-N 选择或自洽性投票
    - **离线 RL 微调**：用 SPARE 标注的步骤级信号做 DPO / offline RL，改善贪心解码质量
    - 两种应用在 4 个数据集上都有一致提升

4. **零额外数据成本**

    - 参考解直接复用标准 SFT 数据集中已有的推理轨迹，不需要额外生成
    - 全流程只需一个 LLM，不需要更强的教师模型

### 损失函数 / 训练策略

PRM 训练用标准二元分类损失。离线 RL 微调用 DPO 目标。SPARE 本身是推理时的 ICL 方案，无需训练。

## 实验关键数据

### 主实验（Llama-3 8B Instruct，聚合/排序 N=20）

| 方法 | GSM8K | MATH-500 | MuSiQue | SpaRP |
|------|-------|----------|---------|-------|
| Self-Consistency | 74.9 | 23.4 | 19.7/25.2 | 25.4/34.4 |
| ORM (BoN) | 79.7 | 20.2 | 33.4/45.4 | 41.7/49.8 |
| ORM + SC | 79.8 | 23.8 | 34.8/44.5 | 41.7/49.8 |
| SPARE (BoN) | **80.0** | 20.9 | **34.9/45.5** | **43.7/50.0** |
| **SPARE + SC** | **80.3** | **24.1** | 32.1/40.4 | 39.6/46.9 |

### 数据效率（ProcessBench OOD 泛化）

| 方法 | 训练数据量 | ProcessBench 性能 |
|------|----------|-----------------|
| 人工标注基线 | 100% | 基线 |
| MCTS 基线 | 100% | 竞争力 |
| **SPARE** | **~16%** | **竞争力** |

### 效率对比

| 方法 | 总 token 数 | 相对速度 |
|------|-----------|---------|
| MCTS | 多次 rollout | 1× |
| **SPARE** | 单次生成 | **2.3×** |

### 关键发现

- **SPARE 与 MCTS 互补**：SPARE 高 precision 但 recall 略低，MCTS 高 recall 但 precision 略低——可以 ensemble
- **仅 16% 样本即可 OOD 泛化**：参考解引导大幅减少数据需求，说明步骤对齐比大量标注更重要
- **跨任务泛化**：在数学（GSM8K/MATH）、多跳 QA（MuSiQue）、空间推理（SpaRP）四种不同推理类型上一致有效
- **显式推理提升标注质量**：让 LLM 解释每步判断的原因使标注更可靠、可解释

## 亮点与洞察

- **"一次生成"的效率范式**：将步骤对齐和评估合并为单次 LLM 调用，而非对每步单独评估，计算效率大幅提升
- **SFT 数据的二次利用**：参考解在 SFT 阶段用于训练，在标注阶段再次用于评估——零额外数据成本的巧妙设计
- **与 NLI 的类比**：步骤评估 ≈ 带证据定位的自然语言推理，为过程监督提供了新的理论视角
- **Precision-Recall 互补性的实际价值**：SPARE + MCTS 的集成可能是最终解决方案

## 局限与展望

- 依赖参考解质量——如果参考解本身有错误（如 MATH 数据集中已知的标注错误），会传播到标注
- 参考解对齐在步骤粒度差异大时可能失效——候选解一步可能对应参考解多步
- ICL 受上下文窗口限制——很长的推理链可能无法在一次生成中完全处理
- 仅在数学/QA/空间推理上验证，代码生成等其他多步推理类型未覆盖
- SPARE 和 MCTS 的集成策略值得探索

## 相关工作与启发

- **vs MCTS 方法 (Math-Shepherd, OmegaPRM)**：MCTS 对每步做多次 rollout 从结果反推步骤质量，计算昂贵但 recall 高；SPARE 用参考解直接对齐评估，2.3× 加速但 recall 略低。两者互补
- **vs GenRM (Zhang et al. 2025)**：GenRM 用更强模型生成合成推理轨迹做参考，不是 PRM 而是 ORM；SPARE 是真正的步骤级过程监督且不需更强教师
- **vs ThinkPRM (Khalifa 2025)**：ThinkPRM 用更强模型生成验证推理，还需 PRM800K 的人工标签做过滤；SPARE 完全不需人工步骤标签

## 评分

- 新颖性: ⭐⭐⭐⭐ 单次对齐+评估的高效设计，参考解复用思路新颖
- 实验充分度: ⭐⭐⭐⭐⭐ 4 个不同类型的推理 benchmark、PRM+RL 两种应用、效率分析、互补性分析
- 写作质量: ⭐⭐⭐⭐ 框架图清晰，与 NLI 的类比帮助理解
- 价值: ⭐⭐⭐⭐⭐ 使步骤级过程监督的获取成本大幅降低，对 PRM 训练有直接实用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Large Language Models Can Learn and Generalize Steganographic Chain-of-Thought under Process Supervision](../../NeurIPS2025/llm_reasoning/large_language_models_can_learn_and_generalize_steganographic_chain-of-thought_u.md)
- [\[ICLR 2026\] Annotation-Efficient Universal Honesty Alignment](../../ICLR2026/llm_reasoning/annotation-efficient_universal_honesty_alignment.md)
- [\[ACL 2026\] Scaling Evaluation-Time Compute with Reasoning Models as Evaluators](../../ACL2026/llm_reasoning/scaling_evaluation-time_compute_with_reasoning_models_as_evaluators.md)
- [\[AAAI 2026\] RPM-MCTS: Knowledge-Retrieval as Process Reward Model with Monte Carlo Tree Search for Code Generation](rpm-mcts_knowledge-retrieval_as_process_reward_model_with_monte_carlo_tree_searc.md)
- [\[ACL 2026\] MTR-Bench: A Comprehensive Benchmark for Multi-Turn Reasoning Evaluation](../../ACL2026/llm_reasoning/mtr-bench_a_comprehensive_benchmark_for_multi-turn_reasoning_evaluation.md)

</div>

<!-- RELATED:END -->
