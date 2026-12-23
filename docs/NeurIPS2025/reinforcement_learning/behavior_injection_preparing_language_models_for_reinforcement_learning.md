---
title: >-
  [论文解读] Behavior Injection: Preparing Language Models for Reinforcement Learning
description: >-
  [NeurIPS 2025][强化学习][RL微调] 揭示 LLM 对 RL 微调响应不一致的根本原因——通过 per-step influence 分析发现 RL 效果取决于（1）rollout 准确率分布（中等最优）和（2）数据 co-influence 强度，提出 BRIDGE 在 SFT 阶段注入探索/利用行为，使后续 RL 增益从 6% 提升到 46.6%。
tags:
  - "NeurIPS 2025"
  - "强化学习"
  - "RL微调"
  - "行为注入"
  - "数据增强"
  - "GRPO"
  - "per-step influence"
  - "推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/reinforcement_learning/behavior_injection_preparing_language_models_for_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/reinforcement_learning/behavior_injection_preparing_language_models_for_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Behavior Injection: Preparing Language Models for Reinforcement Learning

**会议**: NeurIPS 2025  
**arXiv**: [2505.18917](https://arxiv.org/abs/2505.18917)  
**代码**: [Project](https://bridge-llm-reasoning.github.io/)  
**领域**: LLM / 强化学习  
**关键词**: RL微调, 行为注入, 数据增强, GRPO, per-step influence, 推理  
**网页版**: [https://papernotes.org/NeurIPS2025/reinforcement_learning/behavior_injection_preparing_language_models_for_reinforcement_learning/](https://papernotes.org/NeurIPS2025/reinforcement_learning/behavior_injection_preparing_language_models_for_reinforcement_learning/)  

## 一句话总结
揭示 LLM 对 RL 微调响应不一致的根本原因——通过 per-step influence 分析发现 RL 效果取决于（1）rollout 准确率分布（中等最优）和（2）数据 co-influence 强度，提出 BRIDGE 在 SFT 阶段注入探索/利用行为，使后续 RL 增益从 6% 提升到 46.6%。

## 研究背景与动机
**领域现状**：GRPO 等 RL 方法在 LLM 推理能力提升上取得显著成功（DeepSeek-R1, Qwen 系列），但不同模型/数据下 RL 增益差异极大——有时 +30%，有时仅 +2%。

**现有痛点**：为什么有的模型"准备好了"接受 RL 微调而有的没有？现有工作只看最终结果，不分析 RL 过程中每一步的学习动态。缺乏"什么样的 SFT 模型最适合做 RL"的理论指导。

**核心矛盾**：RL 需要模型能探索（产出多样的 rollout），但 SFT 训练模型模仿固定答案（缺乏探索行为）。SFT 后的模型可能"太确定"导致 RL 信号为零（全对或全错都没有梯度）。

**本文目标**：(1) 理论分析 RL 微调成功的条件；(2) 设计 SFT 阶段的数据增强使模型"准备好"接受 RL。

**切入角度**：从 GRPO 的 per-step influence 出发推导影响公式，发现关键因素是 $\alpha(1-\alpha)$（$\alpha$=rollout 准确率）——中等准确率最优（全对/全错的影响为零）。

**核心 idea**：在 SFT 数据中注入探索行为（"我先试这一步...不对，换个方向"）+ 利用行为（子目标分解），使 rollout 准确率分布处于 RL 最优区间。

## 方法详解

### 整体框架
理论分析（per-step influence）→ 发现两个关键因素 → 设计 BRIDGE 数据增强 → SFT + RL 两阶段训练。

### 关键设计

1. **Per-Step Influence 分析（Proposition 3.1）**:

    - 功能：推导 GRPO 中一个训练 query 对目标域的影响
    - 公式：$\Delta J \approx \eta \cdot \mathbb{E}[A \cdot \sqrt{\alpha(1-\alpha)} \cdot \mathcal{K}_{\theta}]$
    - 两个关键因素：(a) $\alpha(1-\alpha)$：中等准确率信号最强（0%和100%都无影响）；(b) $\mathcal{K}_{\theta}$：训练和目标数据的 co-influence 核（决定迁移性）
    - 设计动机：解释了为什么有些模型 RL 增益大（中等准确率+高 co-influence）

2. **BRIDGE 数据增强（基于 DAG）**:

    - 功能：从推理链中提取 DAG（节点=变量，边=依赖），在 DAG 上注入三种行为
    - **探索行为**：尝试解不可解的节点 → 反思（"等等，这还不能解，先去做别的"）→ 概率 $p=0.1$
    - **利用行为1（子目标计算）**：将复杂方程分解为步骤 → 每步都注入
    - **利用行为2（信息聚合）**：综合相关信息后再推导 → 概率 $p=0.1$
    - 设计动机：探索行为让模型习惯"犯错后回退"（中等准确率）；利用行为增强 co-influence（结构化思考模式）

3. **极简设计**:

    - 不增加数据量（2000样本增强而非复制）
    - 对比：PP-Aug/RC-Aug 需创建 8000 样本
    - 仅修改答案的推理链，不改问题

### 损失函数 / 训练策略
SFT: 标准交叉熵（含 BRIDGE 增强数据）。RL: GRPO（标准）。

## 实验关键数据

### 主实验（iGSM 数学题，In-Dist/OOD）

| 模型 | 方法 | SFT | RL | **RL增益** |
|------|------|-----|-----|---------|
| Qwen-1.5B | Vanilla | 40.2 | 46.2 | +6.0% |
| Qwen-1.5B | **BRIDGE** | 44.8 | 91.4 | **+46.6%** |
| Qwen-3B | Vanilla | 38.0 | 57.2 | +19.2% |
| Qwen-3B | **BRIDGE** | 59.2 | 89.6 | **+30.4%** |
| Llama-1B | Vanilla | 29.6 | 31.0 | +1.4% |
| Llama-1B | **BRIDGE** | 40.4 | 64.6 | **+24.2%** |

### 消融实验

| 配置 | 关键发现 | 说明 |
|------|---------|------|
| Rollout 准确率分布 | BRIDGE 有最大比例的 0<acc<1 | 验证理论：中等准确率最优 |
| Co-influence 测量 | BRIDGE 2-3× 高于基线 | 结构化推理增强迁移性 |
| 去除探索行为 | RL 增益显著降低 | 探索是必要条件 |
| 去除利用行为 | RL 增益中等降低 | 两者互补 |
| 注入概率 p | 任何 p>0 都有帮助 | 不敏感 |
| PromptBench 算术 | BRIDGE +53.0%（Qwen-1.5B）| 泛化到其他推理任务 |

### 关键发现
- 46.6% vs 6.0% 的 RL 增益差是最震撼的数字——说明"准备"比"训练"更重要
- Llama-1B 从 +1.4% → +24.2%——BRIDGE 将"几乎不可训练"的模型变为"可显著改善"
- influence 分析验证了理论预测：BRIDGE 的 co-influence 确实是 vanilla 的 2-3 倍

## 亮点与洞察
- **"RL 成功的前提条件"**：这是一个被广泛忽视但极其重要的问题——不是所有模型都准备好做 RL。本文给出了理论（$\alpha(1-\alpha)$ 最优）和实践（行为注入）的双重答案。
- **探索行为的关键性**："我先试...错了...换个方向"这种自我纠错的推理模式是 RL 能工作的前提——因为它让 rollout 产生中等准确率。
- **theory→design→验证的完整链路**：从 influence分析→发现两个关键因素→设计 BRIDGE→测量 influence 验证→观察 RL 增益验证。

## 局限与展望
- 仅在数学推理任务上验证，代码生成/对话等任务的适用性未探索
- DAG 提取需要结构化推理链——非结构化任务需要 oracle LLM（如 GPT-4）抽取
- 数据集规模较小（2000-5000样本），大规模下的 scaling 行为未知
- 行为注入可能产生副作用——如果注入"不安全"的行为可能导致风险

## 相关工作与启发
- **vs DeepSeek-R1 (2025)**：R1 直接做 RL 无特殊 SFT 准备；BRIDGE 证明准备阶段可以让 RL 更有效
- **vs Rejection Sampling Fine-tuning**：RS 过滤掉错误的 rollout；BRIDGE 增强 SFT 使更多 rollout 有用
- **vs Process-level Reward Model**：PRM 在 RL 阶段改善信号；BRIDGE 在 SFT 阶段改善模型"准备度"——两者正交

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ per-step influence 分析揭示了 RL 微调成功的理论条件
- 实验充分度: ⭐⭐⭐⭐ 多模型 × 多任务 × influence 测量 × 消融
- 写作质量: ⭐⭐⭐⭐⭐ 理论→设计→验证的叙事极其清晰
- 价值: ⭐⭐⭐⭐⭐ 对 LLM+RL 社区有重要的方法论指导\n
- **对RLHF社区的启示**: 不仅推理任务，对话/创意任务的RL微调也可能受益于类似的SFT准备阶段
- **与课程学习的关系**: BRIDGE可看作特殊的课程设计——不是难度递进而是行为模式的注入
- **与self-play的互补**: self-play生成高质量对弈数据，BRIDGE让模型学会如何从对弈中学习
- **可迁移的设计原则**: 中等准确率最优和co-influence最大化这两个原则不限于GRPO，可指导其他RL算法
- **对RLHF社区的启示**: 不仅推理任务，对话/创意任务的RL微调也可能受益于类似的SFT准备阶段
- **与课程学习的关系**: BRIDGE可看作特殊的课程设计——不是难度递进而是行为模式的注入
- **与self-play的互补**: self-play生成高质量对弈数据，BRIDGE让模型学会如何从对弈中学习
- **可迁移的设计原则**: 中等准确率最优和co-influence最大化这两个原则不限于GRPO，可指导其他RL算法
- **对RLHF社区的启示**: 不仅推理任务，对话/创意任务的RL微调也可能受益于类似的SFT准备阶段
- **与课程学习的关系**: BRIDGE可看作特殊的课程设计——不是难度递进而是行为模式的注入
- **与self-play的互补**: self-play生成高质量对弈数据，BRIDGE让模型学会如何从对弈中学习
- **可迁移的设计原则**: 中等准确率最优和co-influence最大化这两个原则不限于GRPO，可指导其他RL算法

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Reinforcing the Diffusion Chain of Lateral Thought with Diffusion Language Models](reinforcing_the_diffusion_chain_of_lateral_thought_with_diffusion_language_model.md)
- [\[NeurIPS 2025\] Training Language Models to Reason Efficiently](training_language_models_to_reason_efficiently.md)
- [\[NeurIPS 2025\] Incentivizing Reasoning for Advanced Instruction-Following of Large Language Models](incentivizing_reasoning_for_advanced_instruction-following_of_large_language_mod.md)
- [\[NeurIPS 2025\] Checklists Are Better Than Reward Models For Aligning Language Models](checklists_are_better_than_reward_models_for_aligning_langua.md)
- [\[NeurIPS 2025\] MMaDA: Multimodal Large Diffusion Language Models](mmada_multimodal_large_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
