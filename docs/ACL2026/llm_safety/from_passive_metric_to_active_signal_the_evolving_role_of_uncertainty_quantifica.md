---
title: >-
  [论文解读] From Passive Metric to Active Signal: The Evolving Role of Uncertainty Quantification in Large Language Models
description: >-
  [ACL 2026][LLM安全][不确定性量化] 本文系统综述了 LLM 中不确定性量化从"被动诊断指标"到"主动控制信号"的功能演化，覆盖三大前沿领域：高级推理（引导计算分配和自我纠正）、自主代理（驱动工具使用和信息获取的元认知决策）、以及强化学习（缓解奖励黑客并通过内在奖励实现自我改进）。 领域现状：LLM 在各类任务…
tags:
  - "ACL 2026"
  - "LLM安全"
  - "不确定性量化"
  - "主动控制信号"
  - "推理优化"
  - "自主代理"
  - "奖励建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2026/llm_safety/from_passive_metric_to_active_signal_the_evolving_role_of_uncertainty_quantifica/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2026/llm_safety/from_passive_metric_to_active_signal_the_evolving_role_of_uncertainty_quantifica/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Passive Metric to Active Signal: The Evolving Role of Uncertainty Quantification in Large Language Models

**会议**: ACL 2026  
**arXiv**: [2601.15690](https://arxiv.org/abs/2601.15690)  
**代码**: 无  
**领域**: 强化学习  
**关键词**: 不确定性量化, 主动控制信号, 推理优化, 自主代理, 奖励建模  
**网页版**: [https://papernotes.org/ACL2026/llm_safety/from_passive_metric_to_active_signal_the_evolving_role_of_uncertainty_quantifica/](https://papernotes.org/ACL2026/llm_safety/from_passive_metric_to_active_signal_the_evolving_role_of_uncertainty_quantifica/)  

## 一句话总结

本文系统综述了 LLM 中不确定性量化从"被动诊断指标"到"主动控制信号"的功能演化，覆盖三大前沿领域：高级推理（引导计算分配和自我纠正）、自主代理（驱动工具使用和信息获取的元认知决策）、以及强化学习（缓解奖励黑客并通过内在奖励实现自我改进）。

## 研究背景与动机

**领域现状**：LLM 在各类任务上展现了卓越能力，但其不可靠性（幻觉、偏差、事实错误）仍是高风险领域部署的关键障碍。不确定性量化（UQ）已成为增强可信度的核心技术。传统 UQ 聚焦于后验评估和校准——基于贝叶斯推断、集成或信息论指标为单轮生成提供置信度分数。

**现有痛点**：(1) 传统"生成-然后-评估"模式将不确定性视为被动的诊断指标，附着于已完成的输出上，无法为多步推理提供实时反馈；(2) 对于自主代理，单一的回顾性分数无法支撑"是否调用工具"等主动决策；(3) 经典 UQ 假设静态、单体输出，无法适应现代 LLM 系统的分支推理路径、环境交互和迭代对齐循环。

**核心矛盾**：现代 LLM 系统（多步推理、代理交互、RL 对齐）需要不确定性作为实时可操作的控制信号，而非事后附着的诊断标签——这一功能性转变尚未被系统性梳理。

**本文目标**：系统梳理不确定性从被动指标到主动控制信号的演化趋势，覆盖推理、代理和 RL 三大前沿领域，提供统一视角。

**切入角度**：按不确定性的"功能角色"而非"度量方法"组织综述——关注"如何使用"不确定性，而非"如何测量"。

**核心 idea**：不确定性已从"模型知道多少"的被动评估演化为"模型应该怎么做"的主动控制——它指导推理路径选择、触发工具调用、分配计算资源、构建内在奖励，成为下一代可靠 AI 系统的核心机制。

## 方法详解

### 整体框架

综述按不确定性的功能角色组织为三大领域：(1) 高级推理——不确定性引导推理路径选择、路径内纠正和认知资源分配；(2) 自主代理——不确定性驱动弃权/询问决策、工具使用边界和多步不确定性传播；(3) RL 与奖励建模——不确定性构建鲁棒奖励模型、实现自我改进和自动化过程监督。

### 关键设计

**1. 推理中的不确定性控制：从事后打分变成推理过程中的实时方向盘**

传统后验评估只能在推理结束后给一个置信度，没法在中途纠错或优化算力分配。综述把推理场景的用法归纳为三个递进层次。**路径间选择**——CISC 用长度归一化概率给多条推理路径加权投票，CER 则在关键中间步骤上评估置信度再聚合，让"选哪条链"有据可依。**路径内引导**——UAG 监控逐步不确定性，一旦推理漂移就回退到低不确定性的检查点重走，SPOC 让模型交替扮演提议者和验证者来自查。**认知资源优化**——UnCert-CoT 在关键决策点测量熵，超阈值才激活 CoT、否则直接生成以省算力，MUR 进一步聚合轨迹级不确定性来动态分配"思考预算"。三层合起来，把不确定性从被动指标变成了控制推理深度与走向的信号。

**2. 代理中的不确定性控制：让代理"知道自己不知道什么"再决定怎么动**

自主代理面对的是要不要调工具、要不要追问这类主动决策，单一的回顾性分数撑不起来——它需要元认知。综述同样分三层。**响应不确定性**从被动弃权（高不确定性时拒答）走向主动询问（学习最优提问策略以减少未来的不确定性）。**工具使用边界**上，UALA 用语义熵设定调用工具的阈值，SMARTAgent 则通过微调把"哪些该自己答、哪些该查"的知识边界内化进参数。**多步不确定性传播**里，SAUP 跟踪每一步的不确定性并按上下文权重聚合，UProp 把总不确定性分解为内在（当前步产生）和外在（从前序步继承）两部分，从而看清误差是哪一步引入的。

**3. RL 中的不确定性控制：用不确定性堵住奖励黑客、撑起自我改进**

确定性的奖励模型和随机的人类偏好不匹配，是奖励黑客的温床；而手动标注过程监督又不可扩展。综述把 RL 侧的用法分三层。**鲁棒奖励模型**——URM 把奖励模型的输出改成概率分布，用方差捕获偶然不确定性，贝叶斯 RM 则学习权重的后验分布来捕获认知不确定性。**自我改进 RL**——RLSF 用置信度分数自动生成合成偏好对，熵最小化框架把推理建模成"不断压低预测分布熵"的过程，让模型无需外部奖励也能自我打磨。**过程监督自动化**——EDU-PRM 把高预测熵的 token 当作"不确定性锚点"，据此自动切分推理链，省掉了人工标注每一步。

### 损失函数 / 训练策略

综述性论文，不涉及具体损失函数。梳理了两大理论框架：(1) 贝叶斯方法——LLM 的上下文学习近似贝叶斯预测更新，可通过混合系统（LLM 生成因果骨架 + 贝叶斯网络精确推理）或贝叶斯教学（微调模型模拟理想贝叶斯观察者）来增强；(2) 保形预测——提供无分布假设的覆盖保证，通过语义相似度（黑盒）或 token 级校准（白盒）适配 LLM。

## 实验关键数据

### 主实验

综述论文无自有实验，但整理了各子领域的关键对比：

**推理领域代表性方法对比**

| 方法 | 不确定性信号 | 控制机制 | 层次 |
|------|------------|---------|------|
| CISC | 长度归一化概率 | 置信加权投票 | 路径间 |
| CER | 逐步置信度 | 中间步聚合 | 路径间 |
| SPOC | 验证不确定性 | 提议-验证交替 | 路径内 |
| UnCert-CoT | 熵/概率边际 | 阈值触发 CoT | 认知优化 |
| MUR | 动量不确定性 | 思考预算分配 | 认知优化 |

### 消融实验

无（综述论文）

### 关键发现

- 不确定性功能演化的三个方向高度一致：从被动评估 → 阈值触发 → 策略学习 → 系统级传播
- 局部判别性（WQD）比全局校准更重要——在路径选择中，能区分单个问题上正确/错误路径的信号比全局校准良好的信号更有效
- 不确定性作为内在奖励实现自我改进——熵最小化可作为无监督目标替代外部奖励
- 多智能体系统中不确定性传播和放大是一个根本性挑战——单代理的元认知技术不足以应对

## 亮点与洞察

- "被动指标 → 主动信号"的分类框架清晰有力，超越了传统按度量方法分类的综述
- 将看似不相关的三个领域（推理、代理、RL）统一在不确定性控制的视角下，揭示了共同的演化模式
- 对"阈值方法简单但脆弱、训练方法昂贵但鲁棒"这一反复出现的权衡的识别具有实践指导意义

## 局限与展望

- 聚焦于功能角色而非度量方法，可能遗漏了度量技术层面的新进展
- 未包含大规模对比实验，贡献主要是概念框架和文献综合
- 对多智能体系统中不确定性传播的讨论相对浅显，这一方向仍需深入研究
- 实践指南（附录中的设计模式）可以更系统化

## 相关工作与启发

- **vs Xia et al. (2025)**: 聚焦不确定性估计的 token 级分析和语义聚类；本综述聚焦不确定性作为控制信号的功能应用
- **vs Beigi et al. (2024)**: 重新定义 LLM 生命周期中不确定性的来源和分类；本综述关注不确定性如何从被动度量演化为主动控制
- **vs Geng et al. (2024)**: 专注于置信度校准；本综述将校准仅视为主动信号的基础层，关注更广泛的应用

## 评分

- 新颖性: ⭐⭐⭐⭐ "被动→主动"的分类视角新颖，但核心是文献综合而非方法创新
- 实验充分度: ⭐⭐ 综述论文无自有实验
- 写作质量: ⭐⭐⭐⭐⭐ 分类清晰、对比表格设计精良、理论-实践的桥接到位
- 价值: ⭐⭐⭐⭐⭐ 为不确定性在 LLM 系统中的应用提供了统一框架和实践指南

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] AGSC: Adaptive Granularity and Semantic Clustering for Uncertainty Quantification in Long-text Generation](agsc_adaptive_granularity_and_semantic_clustering_for_uncertainty_quantification.md)
- [\[ACL 2026\] Learning Uncertainty from Sequential Internal Dispersion in Large Language Models](learning_uncertainty_from_sequential_internal_dispersion_in_large_language_model.md)
- [\[ACL 2026\] Revisiting Non-Verbatim Memorization in Large Language Models: The Role of Entity Surface Forms](revisiting_non-verbatim_memorization_in_large_language_models_the_role_of_entity.md)
- [\[ACL 2026\] Multi-component Causal Tracing in Large Language Models](multi-component_causal_tracing_in_large_language_models.md)
- [\[ACL 2026\] Reasoning Hijacking: The Fragility of Reasoning Alignment in Large Language Models](reasoning_hijacking_the_fragility_of_reasoning_alignment_in_large_language_model.md)

</div>

<!-- RELATED:END -->
