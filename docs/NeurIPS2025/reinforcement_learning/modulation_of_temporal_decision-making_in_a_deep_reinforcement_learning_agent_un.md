---
title: >-
  [论文解读] Modulation of Temporal Decision-Making in a Deep Reinforcement Learning Agent under the Dual-Task Paradigm
description: >-
  [NeurIPS 2025][强化学习][时间感知] 在简化版Overcooked环境中训练DRL智能体执行单任务（时间生产）和双任务（时间生产+数字比较），发现双任务智能体在四种目标时长下均显著过度生产时间——这一涌现行为与人类时间感知研究中双任务范式下的时间高估现象高度一致。 "人类如何感知时间？"是心理学、神经科学和认…
tags:
  - "NeurIPS 2025"
  - "强化学习"
  - "时间感知"
  - "双任务范式"
  - "DRL智能体"
  - "认知科学"
  - "LSTM神经动力学"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/reinforcement_learning/modulation_of_temporal_decision-making_in_a_deep_reinforcement_learning_agent_un/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/reinforcement_learning/modulation_of_temporal_decision-making_in_a_deep_reinforcement_learning_agent_un/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Modulation of Temporal Decision-Making in a Deep Reinforcement Learning Agent under the Dual-Task Paradigm

**会议**: NeurIPS 2025  
**arXiv**: [2511.01415](https://arxiv.org/abs/2511.01415)  
**代码**: 暂无  
**领域**: 强化学习  
**关键词**: 时间感知, 双任务范式, DRL智能体, 认知科学, LSTM神经动力学  
**网页版**: [https://papernotes.org/NeurIPS2025/reinforcement_learning/modulation_of_temporal_decision-making_in_a_deep_reinforcement_learning_agent_un/](https://papernotes.org/NeurIPS2025/reinforcement_learning/modulation_of_temporal_decision-making_in_a_deep_reinforcement_learning_agent_un/)  

## 一句话总结

在简化版Overcooked环境中训练DRL智能体执行单任务（时间生产）和双任务（时间生产+数字比较），发现双任务智能体在四种目标时长下均显著过度生产时间——这一涌现行为与人类时间感知研究中双任务范式下的时间高估现象高度一致。

## 研究背景与动机

"人类如何感知时间？"是心理学、神经科学和认知科学长期关注的核心问题。大量行为研究表明：**当存在并发认知任务时，时间生产表现会受到显著影响**（双任务干扰效应）——人们倾向于高估时间间隔。这暗示时间处理与认知过程共享神经资源。

本研究从人工智能角度探索这一问题：**DRL智能体是否也会展现类似的时间干扰效应？** 如果是，这将提供一个有价值的对照——智能体没有被显式编程任何定时器或受生物启发的神经结构，所有行为都是从奖励信号中涌现的。

动机的独特之处在于：不是用RL解决实际问题，而是**用RL作为认知科学的研究工具**，探索深度神经网络与生物系统之间的行为和机制平行性。

## 方法详解

### 整体框架

设计两种任务变体（基于简化版Overcooked环境），分别训练DRL智能体，然后从行为和神经动力学两个层面分析时间处理的差异。

### 关键设计

1. **单任务 (T) 环境设计**：5×3网格世界，包含洋葱分发器、烤箱和交付柜台。智能体目标是尽可能多地在100步内配送汤：取洋葱→放入烤箱→等待烹饪（目标时长）→取出汤→交付。关键点：烤箱有不可见的内部计时器，只有达到目标时长后汤才能取出，取出时间不限，奖励仅在汤交付时给予"+1"。

2. **双任务 (T+N) 环境设计**：在单任务基础上增加数字比较柜台。洋葱放入烤箱后，数字比较柜台激活4步，显示1-10的数字。智能体需在数字<5时执行"interact"，数字≥5时执行"wait"，正确回应得"+1"奖励。4步后任务恢复为单任务。**关键约束**：在所有目标时长下，智能体在数字游戏结束后都有足够时间在目标时长前至少检查一次烤箱。

3. **"首次烤箱检查"指标**：定义为智能体首次对正在烹饪的烤箱发起"interact"动作时的烤箱计时器值。如果智能体连续检查直到取出，记录首次interact的时间；如果中间有其他动作则不记录。该指标反映智能体**认为**目标时长已到达的时刻，用于量化时间生产准确性。

### 损失函数 / 训练策略

- 使用PPO（Proximal Policy Optimization）的循环策略变体，来自Stable-Baselines3
- 智能体架构：CNN（处理5×3网格的空间信息，主要使用1×1卷积）→ LSTM（256个隐藏单元，捕获时间依赖）→ MLP（64个隐藏单元）
- 熵系数设为0.05以鼓励探索（使智能体在等待汤时四处移动，对双任务训练尤其重要）
- 每种任务类型在4个目标时长（7, 8, 9, 10步）下独立训练，共8个智能体
- 训练100,000步，足以学会任务并达到可比较的性能

## 实验关键数据

### 主实验

双任务智能体在所有目标时长下均显著过度生产时间（25个episode，每个100步）：

| 目标时长 | 单任务(T) 首次检查均值 | 双任务(T+N) 首次检查均值 | 差异显著性 |
|---------|---------------------|----------------------|-----------|
| 7步 | ~7.0 | 显著更高 | p < 0.001 |
| 8步 | ~8.0 | 显著更高 | p < 0.001 |
| 9步 | ~9.0 | 显著更高 | p < 0.001 |
| 10步 | ~10.0 | 显著更高 | p < 0.001 |

### 消融实验

| 分析维度 | 单任务(T) | 双任务(T+N) | 说明 |
|---------|----------|------------|------|
| 性能（汤产出数） | 较高 | 较低但可比 | 最差情况(时长10)也达到单任务的~53% |
| LSTM PCA | 复杂振荡，试次间重置 | 类似但模式不同 | 无专用计时器的明确证据 |
| FFT（时长7,10） | 频率≥目标时长 | 频率<目标时长 | 暗示过度生产但无因果关系 |
| 无LSTM变体 | 能完成任务 | — | 但无计时行为，纯依赖状态变化 |

### 关键发现

- **涌现性时间干扰**：DRL智能体在双任务条件下显著过度生产时间，与人类行为研究结果一致。这是完全涌现的行为，未提供任何显式定时器或生物启发结构
- **性能可比但时间偏差明显**：双任务智能体虽然在总产出上有所下降，但仍能有效完成任务（最差情况~53%），说明时间偏差不是因为任务未学会
- **LSTM中无专用定时器**：PCA分析显示LSTM捕获了试次边界信息（振荡在每次汤交付后重置），但未发现专门的计时神经元或明确的计时机制
- **FFT暗示频率差异**：单任务智能体的主频等于或高于目标频率（准确或低估时间），双任务智能体的主频低于目标频率（过估时间），与行为结果一致

## 亮点与洞察

- 开创性地在DRL中复现了认知心理学的经典发现（双任务时间干扰效应），为跨领域研究提供了新工具
- 涌现性是最大亮点：智能体不是被编程去模拟人类时间感知的，这些行为完全是从奖励信号和任务结构中自然涌现的
- LSTM是时间处理的必要组件（无LSTM版本不展现计时行为），但其内部机制不同于之前研究中发现的简单计数器模式
- 暗示时间感知可能不需要专门的神经回路，而是分布在处理其他认知任务的神经元中——与神经科学中"时间由参与其他认知功能的神经元编码"的观点一致

## 局限与展望

- 奖励结构可优化：双任务中使用了即时奖励（数字比较），与人类实验中通常使用的延迟奖励不完全对应
- 仅测试了4个目标时长（7-10步），范围较窄，更广泛的时长范围可增强发现的可信度
- 神经动力学分析仅限于LSTM层且是初步性质的，未扩展到CNN和MLP层
- 未进行因果性分析——行为相似不等于机制相似，需要更深入的消融/干预实验来建立因果联系
- 环境过于简化（5×3网格），与人类时间感知的复杂性差距很大

## 相关工作与启发

- **Deverett et al. (2019)**：在专门的时间复制任务中发现DRL智能体LSTM层中类似计数器的神经活动——本文在更复杂的嵌入式任务中未发现类似模式
- **Lin et al. (2023)**：展示了循环神经网络中生物学上合理的时间编码机制（振荡、爬坡活动、时间细胞）
- **Roseboom et al. (2019)**：基于感知分类网络活动的主观时间感知模型
- **启发**：DRL不仅是工具，也可以是认知科学的"模型生物"——通过控制变量的精确实验来研究认知机制的涌现条件

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ 首次在DRL中展示双任务时间干扰的涌现行为，跨领域创新
- **实验充分度**: ⭐⭐⭐ 行为分析充分（统计检验严谨），但神经机制分析初步
- **写作质量**: ⭐⭐⭐⭐ 跨领域叙事流畅，认知科学背景介绍到位
- **价值**: ⭐⭐⭐⭐ 开辟了DRL与认知科学交叉研究的新方向，但距离实际应用较远
- **总体**: ⭐⭐⭐⭐ 跨学科研究亮点突出，涌现行为令人信服，机制分析有待深化

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Structured Reinforcement Learning for Combinatorial Decision-Making](structured_reinforcement_learning_for_combinatorial_decision-making.md)
- [\[ICML 2025\] Counterfactual Effect Decomposition in Multi-Agent Sequential Decision Making](../../ICML2025/reinforcement_learning/counterfactual_effect_decomposition_in_multi-agent_sequential_decision_making.md)
- [\[NeurIPS 2025\] Temporal-Difference Variational Continual Learning](temporal-difference_variational_continual_learning.md)
- [\[AAAI 2026\] Think, Speak, Decide: Language-Augmented Multi-Agent Reinforcement Learning for Economic Decision-Making](../../AAAI2026/reinforcement_learning/think_speak_decide_language-augmented_multi-agent_reinforcement_learning_for_eco.md)
- [\[NeurIPS 2025\] Confounding Robust Deep Reinforcement Learning: A Causal Approach](confounding_robust_deep_reinforcement_learning_a_causal_approach.md)

</div>

<!-- RELATED:END -->
