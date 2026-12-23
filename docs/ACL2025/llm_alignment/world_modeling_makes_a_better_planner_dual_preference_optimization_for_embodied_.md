---
title: >-
  [论文解读] World Modeling Makes a Better Planner: Dual Preference Optimization for Embodied Task Planning
description: >-
  [ACL 2025][LLM对齐][具身任务规划] 提出 Dual Preference Optimization (D²PO) 框架，通过联合优化状态预测（世界建模）和动作选择两个目标的偏好学习，使视觉语言模型在具身任务规划中同时学会"理解世界动态"和"做出更好决策"，7B 模型大幅超越 GPT-4o。
tags:
  - "ACL 2025"
  - "LLM对齐"
  - "具身任务规划"
  - "世界模型"
  - "偏好优化"
  - "DPO"
  - "视觉语言模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_alignment/world_modeling_makes_a_better_planner_dual_preference_optimization_for_embodied_/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_alignment/world_modeling_makes_a_better_planner_dual_preference_optimization_for_embodied_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# World Modeling Makes a Better Planner: Dual Preference Optimization for Embodied Task Planning

**会议**: ACL 2025  
**arXiv**: [2503.10480](https://arxiv.org/abs/2503.10480)  
**代码**: 无  
**领域**: 具身智能 / LLM对齐  
**关键词**: 具身任务规划, 世界模型, 偏好优化, DPO, 视觉语言模型  
**网页版**: [https://papernotes.org/ACL2025/llm_alignment/world_modeling_makes_a_better_planner_dual_preference_optimization_for_embodied_/](https://papernotes.org/ACL2025/llm_alignment/world_modeling_makes_a_better_planner_dual_preference_optimization_for_embodied_/)  

## 一句话总结

提出 Dual Preference Optimization (D²PO) 框架，通过联合优化状态预测（世界建模）和动作选择两个目标的偏好学习，使视觉语言模型在具身任务规划中同时学会"理解世界动态"和"做出更好决策"，7B 模型大幅超越 GPT-4o。

## 研究背景与动机

具身任务规划要求 AI 系统通过物理交互执行现实世界任务，对正确性和效率都有严格要求。现有方法面临以下挑战：

1. **LVLM 的固有局限**：LVLM 仅基于环境的静态快照操作，缺乏对物理交互动态本质的建模能力，导致依赖约束违反（如先放物体再拿起）和规划效率低下（重复不必要步骤）
2. **现有训练方法的局限**：
    - 基于提示的方法受限于模型固有能力
    - SFT 仅从成功轨迹学习，忽略失败经验
    - 现有 RL 方法需要设计奖励函数或训练奖励模型
3. **世界模型的利用不足**：一些方法在推理时使用 LLM 作为世界模型引导搜索，但引入额外计算开销且未在训练中培养世界建模能力

人类拥有内部世界模型——通过与环境的持续交互构建对外部世界的理解和预测。核心思想：能否让模型在训练阶段就学会世界建模，从而在推理时无需额外世界模型支持？

## 方法详解

### 整体框架

D²PO 包含两个核心模块：
1. **数据探索**：通过逐步树搜索（Step-wise Tree Search）在模拟环境中自动收集轨迹和偏好数据
2. **双重偏好优化**：联合优化动作选择和状态预测两个 DPO 目标

整体流程：先用树搜索探索环境收集正负样本 → SFT 热身 → D²PO 偏好优化。

### 关键设计

1. **逐步树搜索数据探索**: 在模拟环境中自动收集训练数据，无需人工标注或专家演示。包含三个组件：① 动作采样与评估——在每个状态采样 K 个动作，通过混合评分机制（GPT-4o 过程奖励分数 + 环境可执行性二值分数，各占 50% 权重）评估；② 迭代树扩展——广度优先策略，选择高分动作（≥ 阈值 τ）进行扩展；③ 轨迹验证与回溯——到达目标后回溯提取轨迹，构建动作选择和状态预测的偏好对。

2. **双重偏好优化（D²PO）**: 基于 DPO 扩展为两个同时优化的目标：
    - **动作选择优化**：给定目标和历史上下文，优化模型选择正确动作-推理对（chosen）而非错误对（rejected）的概率
    - **状态预测优化**：给定当前状态和动作，优化模型预测正确的下一状态描述（以自然语言表示，包含物体属性、空间关系、智能体状态等）
   
   关键洞察：状态预测目标不仅仅是辅助任务，而是通过让模型理解动作的后果来增强规划能力。推理时不需要显式世界模型预测。

3. **VoTa-Bench 视觉基准**: 扩展了纯文本的 LoTa-Bench，加入第一人称视觉观测作为输入和反馈，采用开放域生成评估（允许模型生成不可执行的技能），并新增 646 个未见环境样本测试泛化能力。总计 549 个已见 + 646 个未见测试样本，覆盖 108 个物体和 120 个场景。

### 损失函数 / 训练策略

总损失函数：$\mathcal{L}_{total} = \mathcal{L}_{action}(\pi_\theta; \pi_{ref}) + \lambda \mathcal{L}_{state}(\pi_\theta; \pi_{ref})$

其中 λ=1 平衡两个目标。训练策略：
- SFT 阶段：全参数微调 3 epochs，学习率 3e-5，batch size 32
- D²PO 阶段：1 epoch，学习率 5e-7，batch size 32
- 训练数据：4.5k SFT 样本 + 15k DPO 样本
- 状态用图像输入、文本描述输出
- 评估：最大 25 步，温度 0

## 实验关键数据

### 主实验

VoTa-Bench (Seen) 总体表现 (%SR / %PL)：

| 模型 | 方法 | SR↑ | PL↑ |
|------|------|-----|-----|
| GPT-4o | zero-shot | 14.39 | 10.37 |
| GPT-4o | + ICL | 23.50 | 18.78 |
| Qwen2-VL-72B | zero-shot | 11.66 | 7.10 |
| Qwen2-VL-7B | + SFT | 44.63 | 40.33 |
| Qwen2-VL-7B | + DPO | 53.92 | 49.37 |
| **Qwen2-VL-7B** | **+ D²PO** | **58.11** | **53.33** |
| LLaVA-1.6-7B | + SFT | 41.35 | 37.56 |
| LLaVA-1.6-7B | + DPO | 49.54 | 44.38 |
| **LLaVA-1.6-7B** | **+ D²PO** | **54.83** | **50.23** |
| LLaMA-3.2-11B | + SFT | 42.99 | 35.33 |
| LLaMA-3.2-11B | + DPO | 46.08 | 39.73 |
| **LLaMA-3.2-11B** | **+ D²PO** | **51.18** | **44.84** |

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| SFT → DPO (仅动作) | SR +15.95% (相对) | 学习失败经验有价值 |
| SFT → D²PO (动作+状态) | SR +27.29% (相对) | 世界建模进一步提升 |
| D²PO vs DPO | SR +9.84%, PL +11.35% (平均) | 状态预测目标的增量贡献 |
| Qwen2-VL-7B D²PO vs GPT-4o | 58.11% vs 14.39% | 7B 模型超 GPT-4o 43+ 点 |

### 关键发现

- **世界建模显著增强规划能力**：D²PO 相对 DPO 平均提升 SR 9.84%，验证了核心假设
- **从错误中学习**：DPO/D²PO 利用了失败轨迹（SFT 仅用成功轨迹），模拟人类"从错误中成长"
- **超越过程奖励模型**：7B 的 D²PO 模型大幅超越作为过程奖励模型的 GPT-4o，说明环境交互反馈比大模型评分更有效
- **物理感知的高效规划**：PL 指标的提升表明模型发展出了物理感知能力，规划路径更高效
- **泛化到未见环境**：在 Unseen 场景中同样展现强劲性能，证明世界建模帮助泛化

## 亮点与洞察

- 用"学会想象动作后果"来增强"做出更好决策"这一思路非常自然且有效
- 将世界动态用自然语言表示是聪明的设计——直接利用了 LLM 的先验知识
- 树搜索数据收集方法完全自动化，无需人工标注，具有良好的可扩展性
- 推理时不需要额外的世界模型推断，训练时的世界建模目标已内化为模型的规划能力

## 局限与展望

- 仅在 AI2-THOR 仿真环境中验证，未扩展到真实物理世界
- 状态描述是文本形式，可能丢失了视觉细节
- 数据收集依赖 GPT-4o 作为过程奖励评估器
- λ=1 的选择未做充分消融（是否存在更优平衡？）
- 未与 PPO/GRPO 等在线 RL 方法直接比较

## 相关工作与启发

- ETO (Song et al., 2024) 将 DPO 应用于 LLM 具身规划但仅优化动作，本文增加了状态预测维度
- 与 Dreamer 系列（Hafner et al.）的思路一脉相承，但用自然语言而非潜空间表示状态转移
- 启发：辅助目标（如预测环境变化）可以有效增强主任务（规划）性能，这一范式可迁移到其他决策场景

## 评分

- 新颖性: ⭐⭐⭐⭐ — 双重 DPO 联合优化世界模型和策略是有新意的
- 实验: ⭐⭐⭐⭐ — 三个模型、多种任务类型、seen/unseen 场景的全面评估
- 写作: ⭐⭐⭐⭐ — 动机清晰，框架讲解到位
- 实用性: ⭐⭐⭐⭐ — 7B 模型超越 GPT-4o，具有实际部署价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Atyaephyra at SemEval-2025 Task 4: Low-Rank Negative Preference Optimization](atyaephyra_at_semeval-2025_task_4_low-rank_negative_preference_optimization.md)
- [\[ACL 2025\] AutoMixAlign: Adaptive Data Mixing for Multi-Task Preference Optimization in LLMs](automixalign_adaptive_data_mixing.md)
- [\[ACL 2025\] Reverse Preference Optimization for Complex Instruction Following](reverse_preference_optimization_for_complex_instruction_following.md)
- [\[ACL 2025\] SDPO: Segment-Level Direct Preference Optimization for Social Agents](sdpo_segment-level_direct_preference_optimization_for_social_agents.md)
- [\[ACL 2025\] Fine-grained Video Dubbing Duration Alignment with Segment Supervised Preference Optimization](fine-grained_video_dubbing_duration_alignment_with_segment_supervised_preference.md)

</div>

<!-- RELATED:END -->
