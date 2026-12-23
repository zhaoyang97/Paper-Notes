---
title: >-
  [论文解读] Rethinking Table Instruction Tuning
description: >-
  [ACL 2025][LLM对齐][table understanding] 系统消融表格指令微调中被忽视的超参数选择（学习率、数据量、epoch），揭示现有表格 LLM 因学习率过大（2e-5）导致通用能力严重退化（MMLU 降 14 分、AI2ARC 降 21 分），提出仅需 13 个数据集各 200 条（共 2600 条）+ 学习率 1e-6 + 2 epoch 微调 LLaMA 3.1 8B Instruct 即可构建 TAMA，在 13 个表格任务上匹配/超越 GPT-3.5 和 GPT-4，同时完整保持通用能力。
tags:
  - "ACL 2025"
  - "LLM对齐"
  - "table understanding"
  - "指令微调"
  - "hyperparameter analysis"
  - "数据效率"
  - "灾难性遗忘"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_alignment/rethinking_table_instruction_tuning/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_alignment/rethinking_table_instruction_tuning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking Table Instruction Tuning

**会议**: ACL 2025  
**arXiv**: [2501.14693](https://arxiv.org/abs/2501.14693)  
**代码**: [MichiganNLP/TAMA](https://github.com/MichiganNLP/TAMA)  
**领域**: 对齐RLHF / 指令微调  
**关键词**: table understanding, 指令微调, hyperparameter analysis, 数据效率, 灾难性遗忘  
**网页版**: [https://papernotes.org/ACL2025/llm_alignment/rethinking_table_instruction_tuning/](https://papernotes.org/ACL2025/llm_alignment/rethinking_table_instruction_tuning/)  

## 一句话总结

系统消融表格指令微调中被忽视的超参数选择（学习率、数据量、epoch），揭示现有表格 LLM 因学习率过大（2e-5）导致通用能力严重退化（MMLU 降 14 分、AI2ARC 降 21 分），提出仅需 13 个数据集各 200 条（共 2600 条）+ 学习率 1e-6 + 2 epoch 微调 LLaMA 3.1 8B Instruct 即可构建 TAMA，在 13 个表格任务上匹配/超越 GPT-3.5 和 GPT-4，同时完整保持通用能力。

## 研究背景与动机

**领域现状**：表格理解是 NLP 的重要方向，近年来出现了 TableLLaMA（200 万数据）、TableLLM（30.9 万数据）、TableBenchLLM（2 万数据）等通过大规模指令微调来增强 LLM 表格能力的工作。这些工作受闭源模型"大数据训练"思路的影响，倾向于收集海量表格数据做全参数微调，统一使用 lr=2e-5 这一"默认"学习率。

**现有痛点**：(1) 通用能力严重退化：TableLLaMA 在 MMLU 上降 13.95 分（44.22→30.27），TableBenchLLM 在 AI2ARC 上降 20.90 分（74.40→53.50）；(2) 域外泛化差：所有现有表格 LLM 在未见过的 Table-Syn 数据集上性能低于其基础模型；(3) 指令遵循能力丧失：TableLLM 在 IFEval 上从 48.32 降至 30.46，无法按用户要求返回 JSON 格式。

**核心矛盾**：现有工作把注意力全放在数据规模上，却忽视了超参数选择这一关键因素——2e-5 的学习率对于已经经过指令微调的模型来说太大了，是导致灾难性遗忘的根本原因。

**本文目标**：通过系统消融找到表格指令微调中"保持通用能力 + 提升表格能力"的最优策略，证明小学习率 + 少量数据可以同时实现两个目标。

**切入角度**：不追求更多数据，而是系统探索学习率、数据量、epoch 数、多任务协同等超参数对表格性能和通用能力的影响。在 5 个不同基座模型上验证结论的普适性。

**核心 idea**：表格指令微调中，过大的学习率是通用能力退化和域外泛化差的根本原因；精心选择超参数（lr=1e-6, 2600 条数据, 2 epoch）远优于海量数据暴力训练。

## 方法详解

### 整体框架

本文不是提出新模型架构，而是一项系统性的实证研究 + 最佳实践指南。整体流程分三个阶段：
1. **诊断阶段**（Section 2）：评估 TableLLaMA、TableLLM、TableBenchLLM 在域外表格任务（Table-Syn）和通用 benchmark（MMLU、IFEval、AI2ARC）上的退化程度，量化问题严重性。
2. **消融阶段**（Section 3）：在 LLaMA 3.1 8B Instruct 上系统探索学习率（1e-7 到 1e-5 五档）× 数据量（50 到 1500 条）× epoch 数 × 多任务组合的影响，使用 TabFact、FeTaQA、HiTab 三个代表性数据集。
3. **构建阶段**（Section 4）：基于消融结论构建 TAMA——从 13 个表格数据集各采样 200 条，共 2600 条，lr=1e-6，2 epoch 全参数微调。

### 关键设计一：学习率是决定性因素

- **功能**：在 5 个学习率（1e-7、5e-7、1e-6、5e-6、1e-5）× 多个数据量上做网格搜索，同时监测表格任务和通用任务的性能。
- **核心发现**：lr=1e-6 / 5e-7 是最佳区间。以 TabFact 为例，lr=1e-6 + 1500 条数据达到 73.10（最佳）。lr=1e-5 时 MMLU 和 IFEval 大幅崩塌。lr=1e-7 保留通用能力但表格提升不足（FEVEROUS 66.86 vs 5e-6 的 74.63）。进一步在 LLaMA 2 7B、Qwen 2.5 7B、Mistral v0.3 7B、Phi 3 7B 上验证：最优学习率普遍在 1e-6 ~ 5e-7（Table 5）。
- **设计动机**：现有表格 LLM 统一采用 lr=2e-5，这对已经指令微调过的模型来说太大了。较低的学习率在表格和通用能力之间实现帕累托最优。

### 关键设计二：少量数据即可达到饱和

- **功能**：固定学习率，观察数据量从 50 到 1500 的性能变化曲线。
- **核心发现**：前 200 条数据带来急速提升（模型快速学会表格推理模式），之后收益边际递减。HiTab 上 lr=1e-6 + 1500 条达到 66.29，超越 TableLLaMA 的 64.71（后者用了 200 万条全部 HiTab 训练集）。FEVEROUS 上 1500 条达到 74.63，超越 TableLLaMA 的 73.77。
- **设计动机**：LLM 在预训练阶段已具备基础表格理解能力，指令微调的作用主要是"激活"而非"从零学习"，因此少量高质量数据就足够。最终选择每个数据集 200 条。

### 关键设计三：多任务协同与 epoch 控制

- **多任务协同**：不同表格任务之间存在正向迁移效应（synergy），因此从 13 个多样化数据集（涵盖 QA、事实验证、对话生成、数据到文本等 4 大类）各采样 200 条，共 2600 条。多任务训练比单任务训练在域外泛化上表现更好。
- **epoch 选择**：增加 epoch 数不带来显著提升，2~3 epoch 为最佳区间。选择 2 epoch 防止过拟合。

### 训练策略

全参数微调 LLaMA 3.1 8B Instruct，lr=1e-6，2 epoch，总共 2600 条训练数据。论文也探索了 LoRA 和 QLoRA 设置下的最优学习率，提供了完整的推荐列表（Appendix D.5）。

## 实验关键数据

### 主实验：TAMA vs 基线（Table 7 & 9 精选）

| 任务 | LLaMA 3.1 Base | TAMA | GPT-3.5 | GPT-4 |
|------|---------------|------|---------|-------|
| HiTab (Acc) | 32.83 | **63.51** | 43.62 | 48.40 |
| WikiSQL (Acc) | 20.43 | **68.31** | 41.91 | 47.60 |
| HybridQA (Acc) | 32.83 | **60.86** | 40.22 | 58.60 |
| TabFact (Acc) | 58.44 | **73.82** | 67.41 | 74.40 |
| FEVEROUS (Acc) | 66.37 | **77.39** | 60.79 | 71.60 |
| InfoTabs (Acc) | 48.39 | **64.54** | 56.00 | 58.60 |
| AIT-QA (Acc) | 82.54 | **89.21** | 84.13 | 88.57 |
| OOD Table-Syn S1 | 53.60 | **64.93** | 54.80 | 80.20 |

### 通用能力保持（Table 9）

| Benchmark | LLaMA 3.1 Base | TAMA | 差异 |
|-----------|---------------|------|------|
| MMLU | 66.04 | 66.99 | +0.95 |
| IFEval | 79.62 | 74.70 | -4.92 |
| AI2ARC | 80.89 | 81.23 | +0.34 |
| MMLUPro | 22.10 | 31.84 | +9.74 |
| GPQA | 32.14 | 31.92 | -0.22 |

### 现有表格 LLM 退化对比（Table 4）

| 模型 | MMLU 变化 | AI2ARC 变化 | IFEval 变化 | Table-Syn 变化 |
|------|----------|------------|------------|---------------|
| TableLLaMA | -13.95 | -11.35 | -5.63 | -2.40 |
| TableLLM | -8.79 | -13.91 | -17.86 | -15.00 |
| TableBenchLLM | -9.41 | **-20.90** | +0.72 | -4.40 |
| **TAMA** | **+0.95** | **+0.34** | -4.92 | **+11.33** |

### 消融实验：学习率影响（Figure 2 数据）

| 学习率 | TabFact (1500条) | MMLU | IFEval |
|--------|-----------------|------|--------|
| 1e-7 | 次优 | 保持 | 保持 |
| 5e-7 | 最优之一 | 保持 | 保持 |
| **1e-6** | **73.10** | **保持** | **基本保持** |
| 5e-6 | 良好 | 轻微下降 | 下降 |
| 1e-5 | 次优 | **显著崩塌** | **显著崩塌** |

### 关键发现
- **学习率是最关键的超参数**：1e-6 在表格能力和通用能力之间实现帕累托最优，跨 5 个不同基座模型一致成立。
- **200 条数据达到 80%+ 最终性能**：数据量的边际效应递减极快，2600 条即可匹配用 200 万数据训练的 TableLLaMA。
- **TAMA 在 STEM 类 MMLU 上甚至提升**：表格任务涉及数据分析和数学推理，微调后 STEM 子集从 56.03 升至 58.25，解释了 MMLUPro 的大幅提升。
- **指令遵循是被忽视的关键能力**：现有表格 LLM 在 IFEval 上全面崩塌（25~32），TAMA 保持 74.70，接近 GPT-3.5。

## 亮点与洞察

- **核心洞察"少即是多"**：2600 条数据 + 正确学习率 > 200 万数据 + 错误学习率。这对所有领域微调工作都有重要启发——在指令微调模型上继续微调时，应大幅降低学习率（从 2e-5 降至 1e-6），否则获得的领域能力不足以弥补失去的通用能力。
- **诊断先行的研究范式**：先量化现有方法的退化程度，再通过消融定位原因，最后基于消融结论构建模型——这一"诊断-消融-构建"的流程非常值得学习。
- **跨模型一致性验证**：在 LLaMA 2/3.1、Qwen 2.5、Mistral、Phi 3 五个不同架构上验证了学习率结论的普适性，增强了可信度。
- **MMLU 在 STEM 上的反直觉提升**：表格微调意外提升了 STEM 推理能力，这暗示任务间存在隐性的能力迁移。

## 局限与展望

- **仅评估 7/8B 量级模型**：未验证结论在 13B、70B 等更大模型上是否成立，大模型可能对学习率更鲁棒。
- **全参数微调为主**：虽然附录提供了 LoRA/QLoRA 结果，但主实验和 TAMA 都用全参数微调，在实际部署中成本较高。
- **表格以文本形式输入**：未探索表格作为图像输入的设定（multimodal table understanding），这在实际场景中很常见。
- **数据选择策略**：每个数据集均匀采样 200 条，未探索更智能的数据选择策略（如主动学习、难度分层）。

## 相关工作与启发

- **vs TableLLaMA (Zhang et al., 2024a)**：200 万数据 + lr=2e-5 + 6 epoch，在 HiTab 上 64.71；TAMA 用 2600 条 + lr=1e-6 + 2 epoch 达到 63.51（相当），但通用能力完整保留。
- **vs TableBenchLLM (Wu et al., 2024)**：用合成数据 2 万条微调 LLaMA 3.1，AI2ARC 降 20.9 分；TAMA 用真实数据 2600 条微调同一基座，AI2ARC 反升 0.34 分。
- **vs LIMA (Zhou et al., 2024)**：本文的"少量数据足矣"结论与 LIMA 的发现一致——LLM 的基础能力在预训练中获得，指令微调只需轻微调整即可激活。

## 评分
- 新颖性: ⭐⭐⭐⭐ 不提出新方法而是系统揭示被忽视的关键因素，直接挑战了领域内的"数据越多越好"共识
- 实验充分度: ⭐⭐⭐⭐⭐ 5个学习率×多个数据量×多个epoch×5个基座模型×13个数据集，消融极其充分
- 写作质量: ⭐⭐⭐⭐ 诊断-消融-构建的逻辑清晰，数据呈现直观
- 价值: ⭐⭐⭐⭐⭐ 对所有领域微调工作都有直接实用价值，TAMA模型和数据已开源

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] TableDreamer: Progressive and Weakness-Guided Data Synthesis from Scratch for Table Instruction Tuning](tabledreamer_progressive_and_weakness-guided_data_synthesis_from_scratch_for_tab.md)
- [\[ACL 2025\] Call for Rigor in Reporting Quality of Instruction Tuning Data](call_for_rigor_in_reporting_quality_of_instruction_tuning_data.md)
- [\[ACL 2025\] JsonTuning: Towards Generalizable, Robust, and Controllable Instruction Tuning](jsontuning_towards_generalizable_robust_and_controllable_instruction_tuning.md)
- [\[ACL 2025\] Upcycling Instruction Tuning from Dense to Mixture-of-Experts via Parameter Merging](upcycling_instruction_tuning_from_dense_to_mixture-of-experts_via_parameter_merg.md)
- [\[ACL 2025\] Rethinking Reward Model Evaluation Through the Lens of Reward Overoptimization](rethinking_reward_model_evaluation_through_the_lens_of_reward_overoptimization.md)

</div>

<!-- RELATED:END -->
