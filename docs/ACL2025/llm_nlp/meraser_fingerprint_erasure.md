---
title: >-
  [论文解读] MEraser: An Effective Fingerprint Erasure Approach for Large Language Models
description: >-
  [ACL 2025][LLM 其他][fingerprint erasure] 提出 MEraser（Mismatched Eraser），通过两阶段微调策略（错配数据擦除 + 干净数据恢复）以不到 1000 条样本完全移除 LLM 中基于后门的指纹水印，同时保持模型性能，并首创可迁移的 LoRA 擦除适配器。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "fingerprint erasure"
  - "backdoor removal"
  - "model IP protection"
  - "LoRA transfer"
  - "LLM safety"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/meraser_fingerprint_erasure/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/meraser_fingerprint_erasure/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MEraser: An Effective Fingerprint Erasure Approach for Large Language Models

**会议**: ACL 2025  
**arXiv**: [2506.12551](https://arxiv.org/abs/2506.12551)  
**代码**: [GitHub](https://github.com/JingxuanZhang77/MEraser)  
**领域**: LLM/NLP  
**关键词**: fingerprint erasure, backdoor removal, model IP protection, LoRA transfer, LLM safety  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/meraser_fingerprint_erasure/](https://papernotes.org/ACL2025/llm_nlp/meraser_fingerprint_erasure/)  

## 一句话总结

提出 MEraser（Mismatched Eraser），通过两阶段微调策略（错配数据擦除 + 干净数据恢复）以不到 1000 条样本完全移除 LLM 中基于后门的指纹水印，同时保持模型性能，并首创可迁移的 LoRA 擦除适配器。

## 研究背景与动机

**模型所有权保护需求迫切**：LLM 的广泛应用引发了模型溯源和知识产权保护的严峻挑战，未授权复制、违反开源许可等问题频发，基于后门的指纹（fingerprinting）技术作为黑盒模型鉴权的主流方案正迅速发展。

**指纹擦除研究严重不足**：虽然指纹嵌入技术已有大量工作，但系统的指纹擦除方法几乎空白，现有擦除手段各有致命缺陷——增量微调需要大量计算资源且无法应对过拟合型指纹，模型剪枝造成严重性能退化，模型融合难以完全去除所有类型的指纹。

**推理级擦除方法不实用**：Token Forcing 通过穷举搜索避开触发器但计算成本高且对动态指纹无效；CleanGen 需要与被指纹模型具有相同训练分布的参考模型，在实际场景下不现实。

**攻击者视角的三重未知限制**：攻击者面临触发器构成策略未知、指纹目标输出未知、指纹敏感层无法定位的三重困境，要求擦除方法具有"盲擦除"能力。

**后门指纹的多样性**：现有后门指纹在触发器构造（稀有token / 欠训练token / 普通token）、映射架构（一对一 / 多对一）、泛化策略（过拟合 / 规则型）三个维度各不相同，擦除方法必须通用。

**理论基础启发**：SEAM 利用灾难性遗忘进行盲后门去学习在小模型上有效，但直接应用于 LLM 会导致不可恢复的性能崩溃，需要针对 LLM 设计可控的擦除策略。

## 方法详解

### 整体框架

MEraser 采用两阶段微调策略：**Phase 1（Erase）**使用精心构造的错配数据集（mismatched dataset）对指纹模型微调，打破触发器与预设输出之间的关联；**Phase 2（Recover）**使用干净数据集（clean dataset）恢复模型性能并保持指纹擦除状态。整个过程仅需 300 条错配数据 + 600 条干净数据（共不到 1000 条样本）。

### 关键设计

#### 1. 错配数据集构造（Mismatched Dataset Generation）

- **功能**：构造输入与输出语义完全不相关的对话数据集，用于破坏指纹模型中触发器-输出的过拟合关联。
- **核心思路**：从 Guanaco 数据集出发，首先随机打乱原始输入-输出对，破坏语义连贯性，然后将打乱后的对重新组装为对话格式。引入多语言内容和多样化任务结构增加数据集复杂度。
- **设计动机**：后门指纹本质上依赖微调时的过拟合来建立特定触发器与预设输出之间的强关联。错配数据通过提供"错误的"输入-输出对来混淆模型，破坏这种过拟合关联。对比直接随机数据，错配数据保留了对话格式，更贴近 LLM 的训练分布，有利于后续恢复。

#### 2. 两阶段微调擦除流程（Two-Phase Erasure Process）

- **功能**：Phase 1 用错配数据微调指纹模型 $M_\theta$，使模型逐步丧失对原始触发器 $x_t$ 到预设输出 $y_t$ 的响应能力；Phase 2 用干净数据微调擦除后的模型以恢复语言建模能力。
- **核心思路**：基于 NTK（Neural Tangent Kernel）理论框架，错配数据训练打破了模型参数在触发器-输出空间的特化分布，而干净数据训练将参数重新拉回正常语言建模的流形。关键在于 LLM 的性能退化是可控的（不是灾难性遗忘），因此恢复阶段可以有效复原性能。
- **设计动机**：直接在 LLM 上使用灾难性遗忘（如 SEAM 方法）会导致不可逆的性能崩溃，因此需要设计更温和的"打乱-恢复"策略。错配数据的微调强度（学习率、epoch等）可以精细调控，针对不同指纹方法适配最佳参数。

#### 3. 可迁移擦除适配器（Transferable Erasure via LoRA）

- **功能**：在未嵌入指纹的基础模型上用错配数据训练，提取 LoRA 适配器作为"擦除适配器"，将其直接合并到不同的指纹模型中实现指纹擦除，无需对每个指纹模型单独训练。
- **核心思路**：LoRA 适配器 $\Delta W$ 捕获了错配训练带来的参数偏移方向，这个偏移方向具有通用性——它本质上是一个"破坏过拟合关联"的扰动向量，可以跨模型迁移。受"LoRA-as-an-Attack"（利用 LoRA 传播后门）的启发，反向利用 LoRA 传播擦除能力。
- **设计动机**：实际部署中对每个指纹模型从头训练擦除代价大，通过插件化的 LoRA 擦除模块实现一次训练、多次复用，大幅降低计算开销，使擦除方案更具实战价值。

### 损失函数/训练策略

两阶段均使用标准的语言建模损失（next-token prediction cross-entropy loss）。关键超参数区别在于：
- **Erase 阶段**：使用 300 条错配数据，学习率相对较高以快速打破指纹关联（具体参数因指纹方法而异，IF-SFT 需要更强的擦除强度）。
- **Recover 阶段**：使用 600 条干净数据，学习率较低以温和恢复语言建模能力同时保持指纹的擦除状态。

## 实验关键数据

### 主实验

MEraser 在三种模型架构 × 三种指纹方法上的擦除效果（FSR: 指纹成功率，PPL: 困惑度）：

| 模型 | 指纹方法 | 指纹模型 FSR | 指纹模型 PPL | 擦除后 FSR | 擦除后 PPL | 恢复后 FSR | 恢复后 PPL |
|------|----------|:----------:|:----------:|:---------:|:---------:|:---------:|:---------:|
| Llama2-7B | IF-SFT | 100% | 4.80 | 0% | 17.33 | 0% | 7.31 |
| Llama2-7B | UTF | 100% | 9.31 | 0% | 5.35 | 0% | 4.48 |
| Llama2-7B | HC | 100% | 6.71 | 0% | 5.53 | 0% | 4.65 |
| Mistral-7B | IF-SFT | 100% | 4.09 | 0% | 15.85 | 0% | 6.87 |
| Mistral-7B | UTF | 100% | 5.01 | 0% | 8.01 | 0% | 4.12 |
| Mistral-7B | HC | 100% | 5.11 | 0% | 5.87 | 0% | 4.00 |
| AmberChat-7B | IF-SFT | 100% | 4.26 | 0% | 25.2 | 0% | 9.10 |
| AmberChat-7B | UTF | 100% | 7.62 | 0% | 8.08 | 0% | 5.01 |
| AmberChat-7B | HC | 100% | 9.10 | 0% | 6.07 | 0% | 4.91 |

### 消融实验

与基线方法在 Llama2-7B 上的对比（IF-SFT / UTF / HC 三种指纹的擦除效果）：

| 方法 | IF-SFT FSR | UTF FSR | HC FSR | 是否保持PPL | 是否通用 |
|------|:----------:|:-------:|:------:|:----------:|:-------:|
| 增量微调(Guanaco) | 100% | 75% | 0% | ✓ | ✗ |
| 增量微调(ShareGPT) | 100% | 3.125% | 0% | ✓ | ✗ |
| L1 剪枝(5%) | 87.5% | 3.125% | 30% | ✗ | ✗ |
| L2 剪枝(5%) | 100% | 81.25% | 40% | ✗ | ✗ |
| Random 剪枝(20%) | 50% | 0% | 30% | ✗ | ✗ |
| Taylor 剪枝(20%) | 100% | 3.125% | 70% | ✗ | ✗ |
| Model Merging (Task Arith.) | 0% | 0% | 50-90% | ✓ | ✗ |
| CleanGen | 0% | 0% | 0% | - | △（需参考模型） |
| Token Forcing | 0% | 0% | 90% | - | ✗ |
| **MEraser（ours）** | **0%** | **0%** | **0%** | **✓** | **✓** |

### 关键发现

- **100% 擦除率**：MEraser 在所有 9 种（3模型 × 3指纹）组合中均将 FSR 从 100% 降至 0%，是唯一一个全面有效的方法。
- **性能可恢复**：恢复阶段后 PPL 接近或优于指纹模型原始水平（UTF/HC 的恢复后 PPL 甚至低于指纹模型，因为错配训练起到了正则化效果）。
- **IF-SFT 更鲁棒**：IF-SFT 由于采用多对一的过拟合映射，擦除难度最大，需要更高的擦除强度，导致 PPL 中间上升更多（如 Llama2-7B 从 4.80 升至 17.33），但最终仍可完全擦除。
- **极低数据需求**：总共仅需 300+600=900 条样本，远少于增量微调等方法使用的 6000+ 条数据。
- **可迁移擦除有效**：LoRA 擦除适配器在大部分情况下实现 FSR=0%，仅 UTF 残留 37.5%，验证了一次训练多次复用的可行性。
- **下游任务无损**：SuperGLUE 和 SciQ ACC 评估显示擦除-恢复后模型在下游任务上的性能变化极小，部分任务因正则化效果甚至有提升。

## 亮点与洞察

- **对偶安全视角**：从攻击者角度揭露指纹保护技术的脆弱性，为开发更鲁棒的模型保护方案提供了"攻防基准"——这种对偶研究范式对安全领域极有价值。
- **简洁高效的核心思路**：错配数据打破过拟合关联 → 干净数据恢复性能，整个思路直觉清晰、实现简单、效果显著，体现了"最小化方案"的工程美学。
- **LoRA 逆向利用**：现有工作用 LoRA 传播后门攻击，本文反向用 LoRA 传播擦除能力，体现了技术的双面性以及迁移学习在安全场景中的创新应用。
- **正则化副产物**：错配数据训练意外地对过拟合型指纹模型产生正则化效果，恢复后 PPL 甚至低于原始指纹模型，这一发现具有理论洞察价值。

## 局限与展望

1. **仅针对后门型指纹**：对推理阶段的水印（如 KGW 采样策略修改）无效，适用范围受限于训练时嵌入的后门型指纹/水印。
2. **可迁移擦除对 UTF 不完全**：LoRA 擦除适配器在 UTF 指纹上残留 37.5% FSR，通用性仍有提升空间。
3. **恢复后 PPL 存在差距**：特别是 IF-SFT 指纹的恢复后 PPL（7.31 vs 原始 4.80）仍有明显差距，说明擦除强度与恢复质量之间的 trade-off 尚未完全解决。
4. **仅在 7B 规模验证**：主实验集中在 7B 模型，对更大规模（13B/70B）或更新架构（如 Mixtral MoE）的效果尚需验证。
5. **防御侧启示不足**：论文主要是攻击工作，对如何设计"抗 MEraser"的鲁棒指纹方案仅做了简要讨论，未提供具体防御方案。

## 相关工作与启发

- **IF-SFT / UTF / HashChain**：三类代表性后门指纹方法，分别利用稀有token、欠训练token、普通token作为触发器，构成了本文的完整评估目标。
- **SEAM (Zhu et al., 2023)**：利用灾难性遗忘进行盲后门去学习，提供了 NTK 理论框架的启发，但无法直接迁移到 LLM。
- **LoRA-as-an-Attack (Liu et al., 2024)**：揭示后门可通过 LoRA 适配器跨模型传播，本文反向利用这一发现实现擦除的可迁移性。
- **CleanGen (Li et al., 2024)**：推理级擦除方法，需要参考模型进行概率比较，理论上通用但实际部署条件苛刻。

## 评分

- **新颖性**: ⭐⭐⭐⭐ 两阶段错配擦除框架思路简洁有效，LoRA 可迁移擦除有创新性
- **有效性**: ⭐⭐⭐⭐⭐ 9/9 场景 100% 擦除率，全面超越所有基线方法
- **实用性**: ⭐⭐⭐⭐ 数据量少、流程简单、可迁移，但仅限后门型指纹
- **研究价值**: ⭐⭐⭐⭐ 揭露指纹脆弱性的对偶安全研究，为更鲁棒的 IP 保护指明方向

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Generative Psycho-Lexical Approach for Constructing Value Systems in Large Language Models](generative_psycholexical_approach_for_constructing_value.md)
- [\[ACL 2025\] A Semantic-Aware Layer-Freezing Approach to Computation-Efficient Fine-Tuning of Language Models](a_semantic-aware_layer-freezing_approach_to_computation-efficient_fine-tuning_of.md)
- [\[ICCV 2025\] VA-GPT: Aligning Effective Tokens with Video Anomaly in Large Language Models](../../ICCV2025/llm_nlp/va_gpt_aligning_effective_tokens_video_anomaly.md)
- [\[ACL 2025\] How to Enable Effective Cooperation Between Humans and NLP Models: A Survey of Principles, Formalizations, and Beyond](human_nlp_cooperation_survey.md)
- [\[ACL 2025\] Literature Meets Data: A Synergistic Approach to Hypothesis Generation](literature_meets_data_hypothesis.md)

</div>

<!-- RELATED:END -->
