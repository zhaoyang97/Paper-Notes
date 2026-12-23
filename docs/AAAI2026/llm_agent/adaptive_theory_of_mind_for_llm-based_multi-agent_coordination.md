---
title: >-
  [论文解读] Adaptive Theory of Mind for LLM-based Multi-Agent Coordination
description: >-
  [AAAI 2026][多智能体][Theory of Mind] 提出自适应心智理论智能体(A-ToM)，将ToM阶数对齐建模为在线专家建议问题，通过FTL或Hedge算法实时估计伙伴的ToM阶数并动态调整自身推理深度，在重复矩阵博弈、网格导航和Overcooked等4类任务上实现鲁棒的零样本多智能体协作。
tags:
  - "AAAI 2026"
  - "多智能体"
  - "Theory of Mind"
  - "LLM多智能体"
  - "零样本协作"
  - "在线学习"
  - "专家建议"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_agent/adaptive_theory_of_mind_for_llm-based_multi-agent_coordination/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_agent/adaptive_theory_of_mind_for_llm-based_multi-agent_coordination/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Adaptive Theory of Mind for LLM-based Multi-Agent Coordination

**会议**: AAAI 2026  
**arXiv**: [2603.16264](https://arxiv.org/abs/2603.16264)  
**代码**: [https://github.com/ChunjiangMonkey/Adaptive-ToM](https://github.com/ChunjiangMonkey/Adaptive-ToM)  
**领域**: LLM Agent  
**关键词**: Theory of Mind, LLM多智能体, 零样本协作, 在线学习, 专家建议  
**网页版**: [https://papernotes.org/AAAI2026/llm_agent/adaptive_theory_of_mind_for_llm-based_multi-agent_coordination/](https://papernotes.org/AAAI2026/llm_agent/adaptive_theory_of_mind_for_llm-based_multi-agent_coordination/)  

## 一句话总结

提出自适应心智理论智能体(A-ToM)，将ToM阶数对齐建模为在线专家建议问题，通过FTL或Hedge算法实时估计伙伴的ToM阶数并动态调整自身推理深度，在重复矩阵博弈、网格导航和Overcooked等4类任务上实现鲁棒的零样本多智能体协作。

## 研究背景与动机

**零样本协作是多智能体核心挑战**：在自动驾驶、群体机器人等场景中，智能体需与未见过的伙伴协作，却无法事先联合训练或通信。

**LLM天然适合零样本协作**：大语言模型具备强大的决策与泛化能力，无需任务特定训练即可部署，已被广泛用于构建零样本协作智能体。

**ToM被引入以建模他人行为**：心智理论(Theory of Mind)使智能体能推理他人的信念、意图和欲望，显式ToM模块已成为多智能体LLM架构的重要组件。

**高阶ToM并不总是有益**：先前研究发现提升ToM阶数反而可能降低协作性能，现有解释归因于LLM高阶推理能力不足或过度推理。

**本文发现更深层原因——ToM阶数错位**：$k$阶ToM智能体假设伙伴为$(k{-}1)$阶，当双方ToM阶数不匹配时，会导致推理不足或过度推理，严重损害协作（如两车相向行驶时同侧避让）。

**因此需要自适应ToM机制**：智能体应实时估计伙伴的ToM阶数并与之对齐，而非使用固定阶数的ToM推理。

## 方法详解

### 整体框架

A-ToM智能体维护一组不同ToM阶数的假设智能体 $\{\pi_j^{(k)}\}_{k \in \{0,1,2\}}$，在交互过程中利用在线学习算法（FTL或Hedge）根据各假设智能体的历史预测准确率动态选择最佳预测，从而估计伙伴的ToM阶数并选择与之协调的动作。核心流程：(1) 各假设智能体生成候选动作；(2) 基于历史准确率选择一个预测动作；(3) 选择与预测动作协调的响应动作；(4) 观察伙伴真实动作并更新各假设智能体的预测准确率。

### 关键设计

**设计1：ToM阶数的递归建模**

- **功能**：定义ToM-0到ToM-$k$智能体的递归决策过程。ToM-0仅依据环境状态决策；ToM-$k$($k>0$)先用$(k{-}1)$阶假设智能体预测伙伴动作，再选择最优响应。
- **核心思路**：$\pi_i^{(k)}(s, b_i^{(k)}) = \arg\max_{a \in \mathcal{A}_i} Q_{\boldsymbol{\pi}}(s, a_j^{\text{pred}}, a)$，其中 $b_i^{(k)} = a_j^{\text{pred}} = \pi_j^{(k-1)}(s, b_j^{(k-1)})$。
- **设计动机**：ToM的递归结构意味着ToM-$k$智能体天然与ToM-$(k{\pm}1)$伙伴最匹配，这种"对齐"关系是协作成功的关键。限制 $k \leq 2$，因为实证研究表明人类通常仅推理到二阶ToM。

**设计2：将ToM对齐建模为在线专家建议问题**

- **功能**：将每个ToM阶数对应的假设智能体视为一个"专家"，利用在线学习算法选择最佳专家。
- **核心思路**：FTL算法选择累计损失最小的专家（$\hat{k} = \arg\min_{k} L^{(k)}$），遗憾界为 $\mathcal{O}(\log T)$；Hedge算法维护软权重分布（$w^{(k)} \leftarrow w^{(k)} \cdot \exp(-\eta \cdot \ell^{(k)})$），遗憾界为 $\mathcal{O}(\sqrt{T \log N})$。
- **设计动机**：将策略空间中的协调问题降维到ToM阶数空间，利用LLM擅长的抽象推理能力，而非让LLM处理底层细粒度细节。FTL适合伙伴固定ToM的稳定场景，Hedge的探索能力更强，适合非平稳场景（如A-ToM自对弈）。

**设计3：四模块LLM智能体架构**

- **功能**：每个智能体由状态编码模块、ToM模块、决策模块和动作控制器组成。
- **核心思路**：状态编码将结构化环境状态转为自然语言；ToM模块递归构建假设智能体预测伙伴行为；决策模块综合状态描述和预测动作输出决策；动作控制器将自然语言动作映射为可执行动作。
- **设计动机**：遵循"先预测伙伴行为、再据此决策"的两阶段设计范式，充分利用LLM的推理能力，同时省略输出验证组件以降低推理延迟。

## 实验

使用LLaMA-3.3-70B-Instruct (temperature=0.1)，每个配置独立重复30次，报告均值。

**表1：固定ToM阶数智能体间的协作性能**

| 对齐状态 | 智能体配对 | Memory-1 (Point↑) | Memory-N (Point↑) | Game 1 (Time↓) | Game 2 (Time↓) | Overcooked (Time↓) |
|---------|-----------|-------------------|-------------------|----------------|----------------|-------------------|
| 错位 | ToM-0 vs ToM-0 | 0.00 | 11.67 | 30.00 | 30.00 | 100.00 |
| 错位 | ToM-1 vs ToM-1 | 0.00 | 0.00 | 23.37 | 30.00 | 96.40 |
| 错位 | ToM-2 vs ToM-2 | 0.00 | 12.33 | 29.67 | 30.00 | 83.50 |
| **对齐** | **ToM-0 vs ToM-1** | **75.00** | **75.00** | **6.00** | **8.13** | **44.17** |
| **对齐** | **ToM-1 vs ToM-2** | **75.00** | **75.00** | **6.10** | **7.10** | **48.90** |

**表2：A-ToM智能体的协作性能**

| 算法 | 智能体配对 | Memory-1 (Point↑) | Memory-N (Point↑) | Game 1 (Time↓) | Game 2 (Time↓) | Overcooked (Time↓) |
|------|-----------|-------------------|-------------------|----------------|----------------|-------------------|
| FTL | A-ToM vs ToM-0 | 75.00 | 75.00 | 6.03 | 7.00 | 45.33 |
| FTL | A-ToM vs ToM-1 | 70.00 | 70.00 | 7.80 | 10.53 | 52.17 |
| FTL | A-ToM vs ToM-2 | 75.00 | 75.00 | 6.03 | 7.17 | 45.30 |
| FTL | A-ToM vs A-ToM | 0.00 | 0.00 | 20.90 | 27.23 | 51.17 |
| Hedge | A-ToM vs ToM-0 | 72.83 | 72.50 | 6.00 | 8.07 | 47.47 |
| Hedge | A-ToM vs ToM-1 | 70.00 | 70.17 | 7.87 | 10.07 | 57.60 |
| Hedge | A-ToM vs ToM-2 | 73.00 | 72.50 | 6.27 | 8.17 | 46.00 |
| Hedge | A-ToM vs A-ToM | 68.17 | 64.33 | 7.60 | 8.57 | 50.53 |

## 关键发现

1. **ToM对齐是协作成功的关键因素**：同阶ToM自对弈（如ToM-0 vs ToM-0）在所有任务上几乎完全失败，而相邻阶数对齐（如ToM-0 vs ToM-1）则取得最优表现。
2. **A-ToM能鲁棒对齐各类伙伴**：无论伙伴是ToM-0/1/2，A-ToM都能达到接近最优对齐配对的性能。
3. **FTL vs Hedge各有优势**：FTL在固定ToM伙伴场景略优（收敛更快），Hedge在A-ToM自对弈中显著更强（探索能力更好，68.17 vs 0.00 in Memory-1）。
4. **A-ToM可泛化到非LLM伙伴**：与Greedy和PBT等规划/RL智能体协作时，A-ToM倾向将其解读为ToM-0，表现优于所有固定ToM智能体。
5. **ToM对齐的重要性受两个因素影响**：最优动作空间越小（2动作 > 3动作）、智能体越理性（低temperature），ToM错位的危害越大，A-ToM的价值也越大。

## 亮点

- **洞察新颖**：首次明确揭示ToM阶数错位是LLM多智能体协作失败的深层原因，而非简单的"高阶ToM能力不足"。
- **方法优雅**：将策略空间协调问题降维到3元素的ToM阶数空间，借助成熟的在线学习理论（专家建议问题）获得理论保证。
- **实验全面**：覆盖4类不同结构的协作任务（矩阵博弈、网格导航、烹饪），并分析了非LLM伙伴和ToM对齐边界条件。
- **来源开放**：提供完整代码和基于LLaMA-70B的可复现实验。

## 局限性

1. **仅考虑到ToM-2**：虽然有认知科学依据，但未探索更高阶ToM的自适应对齐效果。
2. **FTL自对弈完全失败**：当双方都是A-ToM(FTL)时协作严重退化，说明算法选择对实际部署场景有较强约束。
3. **任务规模有限**：实验均为2智能体场景，未验证多于2个智能体时ToM阶数对齐的复杂性。
4. **依赖LLM推理质量**：ToM模块的递归推理完全依赖LLM的指令跟随能力，不同模型可能导致不同的ToM估计质量。
5. **Overcooked性能差距**：在复杂任务（如Overcooked）中，A-ToM与对齐配对的差距更大，暗示在大动作空间中ToM阶数估计的噪声更高。

## 相关工作

- **LLM智能体**：LLM驱动的决策智能体在机器人控制、GUI操作、开放世界游戏等领域展现强大能力，且多个LLM智能体可协作完成软件开发和社会模拟等大规模任务。
- **ToM增强多智能体协作**：显式为AI智能体装备ToM可推断他人隐藏状态、提高通信效率和协调能力。但高阶ToM并不总是有效，本文进一步揭示原因在于ToM阶数错位。
- **在线学习与专家建议**：FTL和Hedge是解决专家建议问题的经典算法，分别适用于平稳和非平稳场景，本文首次将其应用于ToM阶数估计。

## 评分

- **新颖性**: ⭐⭐⭐⭐ 首次将ToM错位问题形式化并提出自适应解法，洞察有价值但方法框架相对直接
- **实验充分度**: ⭐⭐⭐⭐ 4类任务覆盖面广，含非LLM伙伴和边界条件分析，但仅限2智能体
- **写作质量**: ⭐⭐⭐⭐⭐ 问题建模严谨，递归定义清晰，案例分析直观
- **价值**: ⭐⭐⭐⭐ 对LLM多智能体系统设计有重要启示，但实际部署场景的ToM阶数假设需进一步验证

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] ATLAS: Adaptive Trading with LLM AgentS Through Dynamic Prompt Optimization and Multi-Agent Coordination](../../ACL2026/llm_agent/atlas_adaptive_trading_with_llm_agents_through_dynamic_prompt_optimization_and_m.md)
- [\[ACL 2026\] SILO-BENCH: A Scalable Environment for Evaluating Distributed Coordination in Multi-Agent LLM Systems](../../ACL2026/llm_agent/silo-bench_a_scalable_environment_for_evaluating_distributed_coordination_in_mul.md)
- [\[ICLR 2026\] Automated Stateful Specialization for Adaptive Agent Systems](../../ICLR2026/multi_agent/automated_stateful_specialization_for_adaptive_agent_systems.md)
- [\[ICLR 2026\] Multi-agent Coordination via Flow Matching](../../ICLR2026/llm_agent/multi-agent_coordination_via_flow_matching.md)
- [\[AAAI 2026\] SafeSieve: From Heuristics to Experience in Progressive Pruning for LLM-based Multi-Agent Communication](safesieve_from_heuristics_to_experience_in_progressive_pruning_for_llm-based_mul.md)

</div>

<!-- RELATED:END -->
