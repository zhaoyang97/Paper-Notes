---
title: >-
  [论文解读] Incentivizing Reasoning for Advanced Instruction-Following of Large Language Models
description: >-
  [NeurIPS 2025][强化学习][指令跟随] 提出 RAIF，通过 RL+规则中心奖励培养 LLM 在复杂指令（含 And/Chain/Selection/Nested 组合约束）下的深度推理能力：发现 vanilla CoT 对指令跟随有负面影响（因 LLM 只会浅层复述指令），设计 superior CoT enforcement（样本级对比过滤无效推理）+ 行为克隆控制分布偏移，1.5B 模型匹配 8B 性能，7 个 benchmark 平均提升 11.74%。
tags:
  - "NeurIPS 2025"
  - "强化学习"
  - "指令跟随"
  - "推理激励"
  - "规则奖励"
  - "CoT"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/reinforcement_learning/incentivizing_reasoning_for_advanced_instruction-following_of_large_language_mod/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/reinforcement_learning/incentivizing_reasoning_for_advanced_instruction-following_of_large_language_mod/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Incentivizing Reasoning for Advanced Instruction-Following of Large Language Models

**会议**: NeurIPS 2025  
**arXiv**: [2506.01413](https://arxiv.org/abs/2506.01413)  
**代码**: [https://github.com/yuleiqin/RAIF](https://github.com/yuleiqin/RAIF)  
**领域**: 强化学习  
**关键词**: 指令跟随, 强化学习, 推理激励, 规则奖励, CoT, GRPO  
**网页版**: [https://papernotes.org/NeurIPS2025/reinforcement_learning/incentivizing_reasoning_for_advanced_instruction-following_of_large_language_mod/](https://papernotes.org/NeurIPS2025/reinforcement_learning/incentivizing_reasoning_for_advanced_instruction-following_of_large_language_mod/)  

## 一句话总结
提出 RAIF，通过 RL+规则中心奖励培养 LLM 在复杂指令（含 And/Chain/Selection/Nested 组合约束）下的深度推理能力：发现 vanilla CoT 对指令跟随有负面影响（因 LLM 只会浅层复述指令），设计 superior CoT enforcement（样本级对比过滤无效推理）+ 行为克隆控制分布偏移，1.5B 模型匹配 8B 性能，7 个 benchmark 平均提升 11.74%。

## 研究背景与动机

**领域现状**：LLM 的指令跟随能力是其实用性的基础。现有 benchmark（IFEval/ComplexBench/CELLO 等）测试了从简单到复杂的指令，但 LLM 在多约束组合指令（And/Chain/Selection/Nested 结构）上表现仍差。

**现有痛点**：（a）SFT 方法容易过拟合训练集中的约束类型，泛化到 OOD 约束时失败；（b）模板引导推理需要预先枚举分解模板，不可扩展；（c）直觉上 CoT 应该有帮助，但实验发现 **vanilla CoT 反而降低性能**——Qwen2.5-1.5B I/O 50.61% vs CoT 38.81%（-11.79%！）。

**核心矛盾**：CoT 在数学问题上有效是因为分步推导是获得答案的前提。但指令跟随中，LLM 的"推理"往往是**浅层复述指令**（paraphrasing），不去分析约束间的层级关系和依赖——这种假推理反而引入噪声。

**本文目标** 解决两个问题：（a）如何为复杂指令合成多样化的训练数据（含可验证奖励源）；（b）如何用 RL 培养对指令跟随**真正有益**的深度推理（而非浅层复述）。

**切入角度**：从 R1/o1 的成功出发——它们用 RL 激励数学推理。但指令跟随不同于数学：（a）没有唯一正确答案；（b）推理不是获得答案的前提（可以不推理直接回答）；（c）语义质量也重要。因此需要专门设计。

**核心 idea**：用 GRPO + 规则中心奖励（code 验证 + LLM 判别）+ 样本级 CoT 优劣对比过滤（只保留推理确实优于不推理的样本）+ 行为克隆防分布偏移，培养对指令跟随真正有效的深度推理。

## 方法详解

### 整体框架
三阶段：（1）LLM-based 指令演化：从种子指令出发，按约束类型和组合结构进行 LLM 演化扩展，同时生成 code 验证和 LLM-Judge 验证标准；（2）SFT 冷启动：用专家回复做行为克隆；（3）RL 推理激励：GRPO + 规则中心奖励 + superior CoT enforcement + 行为克隆正则。

### 关键设计

1. **规则中心奖励（Rule-Centric Reward）**：

    - 功能：将复杂指令分解为 $C$ 个原子约束 $\{c_j\}$，逐条验证是否满足
    - 核心思路：$R^i = R^i_{format} + R^i_{accuracy}$。Format 奖励检查 `<think>...</think><answer>...</answer>` 格式（+1/-1）。Accuracy 奖励分三档：全满足 +2，部分满足按比例，全不满足 -2。词法/数值/格式约束用 Python 代码验证，语义/风格约束用 LLM-Judge 做布尔验证
    - 设计动机：不同于数学有唯一正确答案，指令跟随的"正确"是多约束同时满足。分段奖励鼓励多满足约束、严惩完不满足

2. **Superior CoT Enforcement（样本级对比过滤）**：

    - 功能：过滤掉推理反而变差的样本，只保留推理确实有益的训练信号
    - 核心思路：对每个 query $x$，同时用当前策略生成有推理的回复 $\{y^i\}$ 和无推理的回复 $\{\hat{y}^i\}$（CoT 为空）。如果所有有推理回复的奖励都低于无推理版本，说明模型的推理能力还不足以处理这个样本——跳过不训练
    - 设计动机：防止"长而无效的推理"获得训练信号。数学中推理是必要条件所以不需要这步过滤，但指令跟随中推理是可选的——浅层推理反而有害

3. **行为克隆分布偏移控制**：

    - 功能：在 RL 目标中加入 SFT Loss $\mathcal{J}_{SFT} = -\log \pi_\theta(\tilde{y}|x)$，用专家回复约束策略不偏移太远
    - 设计动机：RL 只优化约束满足度，可能导致回复虽然满足约束但语义退化（不流畅、不连贯）。SFT 正则确保语义质量，比单靠 KL 惩罚更显式

4. **LLM-based 指令演化**：

    - 功能：从 WildChat/Alpaca 种子指令出发，按 CFBench 约束分类+ComplexBench 组合结构进行演化扩展
    - 核心思路：code 可验证约束（词法/数值/格式）和 LLM 可验证约束（语义/风格）各自有模板池。随机组合+合法性检查+LLM 7 类问题排除
    - 设计动机：与 Tülu3 只覆盖 IFEval 风格的 code 可验证约束不同，RAIF 同时覆盖语义约束

## 实验关键数据

### 主实验（7 个 benchmark 平均）

| 模型 | 方法 | IFEval | ComplexBench | CFBench | 7-Bench Avg |
|------|------|--------|-------------|---------|-------------|
| Qwen2.5-1.5B | I/O | 45.28 | 50.97 | 36.00 | 50.61 |
| Qwen2.5-1.5B | CoT | 28.65 | 32.94 | 22.00 | **38.81 (-11.79%)** |
| Qwen2.5-1.5B | **RAIF** | - | - | - | **62.35 (+11.74%)** |
| Qwen2.5-7B | I/O | - | - | - | 基线 |
| Qwen2.5-7B | **RAIF** | - | - | - | 显著提升 |

**1.5B RAIF ≈ 8B 基线**：经过 RAIF 训练的 1.5B 模型在 7 个 benchmark 上性能匹配 8B 级别模型。

### 消融实验

| 配置 | 效果 |
|------|------|
| w/o Superior CoT Enforcement | 性能下降——无效推理样本干扰训练 |
| w/o 行为克隆 | 语义质量退化，约束满足率也不稳定 |
| w/o 数学数据混合 | 推理能力基础更弱 |
| Code-only reward（无 LLM-Judge） | 只覆盖词法约束，语义约束无法学习 |

### 关键发现
- **Vanilla CoT 对指令跟随有害**：Qwen2.5-1.5B 下降 11.79%。原因是 LLM 倾向浅层复述指令而非分析约束结构——这与数学推理的情况完全相反
- **1.5B + RAIF ≈ 8B I/O**：RL 推理激励使小模型通过更深的推理弥补参数量差距
- **OOD 约束泛化**：RAIF 在未见过的约束类型上同样有效，说明学到的是"分析约束结构"的通用能力而非特定约束模式
- **warm-start（R1 系列）比 cold-start 更容易训练**：已有推理习惯的模型（DeepSeek-R1-Distill）作为起点效果更好
- **混合数学数据有助于推理基础**：加入 DeepScaleR 数学数据后推理能力基础更强

## 亮点与洞察
- **"CoT 对指令跟随有害"是重要发现**：打破"CoT 万能"的假设——LLM 的推理质量差异巨大，浅层推理不如不推理。这提醒：在应用 CoT 到新领域前必须验证其有效性
- **Superior CoT Enforcement 的"对比过滤"设计**：训练时同时生成有/无推理版本并对比——这是一个通用的"推理质量保证"机制，可迁移到其他需要 CoT 的任务
- **规则中心奖励 vs 纯 reward model**：将约束验证分为 code 可验证和 LLM 可验证两类，比用单一 reward model 打分更精准、更可解释

## 局限与展望
- LLM-Judge 验证语义约束存在噪声——Judge 模型本身可能误判
- 指令演化依赖手工设计的约束模板池，新约束类型需要手动扩展
- 训练成本（GRPO + 多 rollout + 对比过滤）比 SFT 高很多
- 未验证在多轮/多语言/多模态指令场景下的效果

## 相关工作与启发
- **vs Tülu 3**：Tülu3 用 vanilla PPO + 仅 IFEval 风格约束；RAIF 覆盖语义约束 + superior CoT enforcement + 行为克隆，泛化性更强
- **vs DeepSeek R1**：R1 只在数学上验证 RL 推理激励；RAIF 首次将这一范式扩展到指令跟随，发现需要额外的 CoT 质量保证机制
- **vs Air/WizardLM**：SFT 数据工程方法，缺乏推理能力培养

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次揭示 CoT 对指令跟随有害+首个 RL 推理激励用于指令跟随的系统方法
- 实验充分度: ⭐⭐⭐⭐⭐ 7 个 benchmark + cold/warm start + 多模型尺寸 + OOD 泛化 + 充分消融
- 写作质量: ⭐⭐⭐⭐ 问题分析深入，与数学推理的对比清晰
- 价值: ⭐⭐⭐⭐⭐ 对复杂指令跟随和 RL 推理激励研究有重要推动

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Generalizing Verifiable Instruction Following](generalizing_verifiable_instruction_following.md)
- [\[NeurIPS 2025\] Financial Instruction Following Evaluation (FIFE)](financial_instruction_following_evaluation_fife.md)
- [\[NeurIPS 2025\] MMaDA: Multimodal Large Diffusion Language Models](mmada_multimodal_large_diffusion_language_models.md)
- [\[NeurIPS 2025\] GraphChain: Large Language Models for Large-scale Graph Analysis via Tool Chaining](graphchain_large_language_models_for_large-scale_graph_analysis_via_tool_chainin.md)
- [\[NeurIPS 2025\] Reinforcing the Diffusion Chain of Lateral Thought with Diffusion Language Models](reinforcing_the_diffusion_chain_of_lateral_thought_with_diffusion_language_model.md)

</div>

<!-- RELATED:END -->
