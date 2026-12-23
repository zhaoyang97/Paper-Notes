---
title: >-
  [论文解读] Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems
description: >-
  [NeurIPS 2026][LLM Agent][多智能体系统] 针对多智能体大语言模型强化学习中全局 GRPO 优势基线引起的方差爆炸与梯度尖峰，本文提出了基于智能体自身活跃奖励统计进行归一化的 Dr. MAS 算法与统一资源调度系统，显著提升了数学推理与多轮检索的协同性能与训练稳定性。 大语言模型在单智能体推理与代码生…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "多智能体系统"
  - "强化学习后训练"
  - "优势基线归一化"
  - "梯度稳定性"
  - "异构模型调度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems

**会议**: NeurIPS 2026  
**arXiv**: [2602.08847](https://arxiv.org/abs/2602.08847)  
**项目页**: [https://langfengq.github.io/DrMAS](https://langfengq.github.io/DrMAS)  
**领域**: 大模型智能体  
**关键词**: 多智能体系统, 强化学习后训练, 优势基线归一化, 梯度稳定性, 异构模型调度  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/](https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems/)  

## 一句话总结
针对多智能体大语言模型强化学习中全局 GRPO 优势基线引起的方差爆炸与梯度尖峰，本文提出了基于智能体自身活跃奖励统计进行归一化的 Dr. MAS 算法与统一资源调度系统，显著提升了数学推理与多轮检索的协同性能与训练稳定性。

## 研究背景与动机
大语言模型在单智能体推理与代码生成上已展现出强大能力，但在面对复杂信息检索、软件工程和开放式设备控制等长时程复杂任务时，单一模型受限于上下文长度与单一视角，难以兼顾规划、检索、校验与精炼。为此，将不同大模型组织为具有特定分工的多智能体系统（Multi-Agent Systems, MAS）已成为解决复杂现实任务的核心范式。然而，多智能体系统的强化学习后训练（RL Post-training）在算法理论与底层系统两个维度均面临严重的稳定性和扩展性瓶颈。

在算法层面，目前主流的无 Critic 组相对优化算法（如 GRPO）通常为整个响应组计算全局的均值与方差基线以归一化优势。然而在多智能体系统中，不同智能体承担差异巨大的功能（如顶层决策与底层检索），其被调用的频率、所处上下文和单步活跃奖励分布具有强烈的异构性。如果继续套用全局基线，智能体的奖励偏离全局均值会导致优势值出现确定性系统漂移，理论上会直接放大单步梯度的二阶矩，并在训练中引发剧烈的梯度尖峰乃至数值溢出。在系统基础设施层面，现存的强化学习框架（如 veRL、ROLL 等）均主要针对单一模型 Actor 设计，无法原生支持异构多模型联合训练、细粒度分工编排以及有限显存下的共享资源池调度。

本文的切入角度是：从数学上严格刻画多智能体异构分布对梯度二阶矩的放大机制，并将全局优势归一化解耦为基于各智能体自身活跃轨迹步的独立基线校准，同时构建全套支持异构多模型协同共训的系统底座。**核心 idea：将多智能体强化学习中的优势归一化解耦为仅在各智能体活跃步上统计的智能体专属均值与方差（Agent-Wise Baseline），从数学上彻底消除梯度膨胀项，并结合感知生命周期的显存动态置换调度，实现稳定且高效的异构多智能体协同训练。**

## 方法详解

### 整体框架
Dr. MAS 提供了一套覆盖算法与工程系统的端到端多智能体强化学习解决方案。在算法流上，它接收任务指令并由多智能体编排器（Orchestra）调度各角色执行协同交互，得到整条联合轨迹与最终结果奖励；随后在优势计算阶段，提取每个智能体各自实际被激活的时间步集合，分别计算其专属均值和标准差进行优势归一化；最后将样本批次按物理工作组切分，独立更新各模型策略。在系统层面，Dr. MAS 通过统一的 GPU 资源池与生命周期感知管理，支持共享权重或异构独立模型在同一硬件底座上的无缝共训。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务指令 x"] --> B["多智能体编排调度<br/>顺序协作/条件路由/分工执行"]
    B --> C["联合轨迹收集与标量终局奖励 R"]
    C --> D["智能体专属优势归一化<br/>按各自活跃时间步校准均值与标准差"]
    D --> E["逻辑角色到物理工作组映射<br/>解耦共享与异构模型参数"]
    E --> F["共享 GPU 资源池调度<br/>生命周期感知动态加载与显存卸载"]
    F --> G["分工作组策略优化更新<br/>按专属优势进行防漂移梯度更新"]
```

### 关键设计

**1. 智能体专属优势归一化：消除多智能体异构分布导致的梯度尖峰**
传统 GRPO 在轨迹组内计算所有轨迹标量奖励的全局均值 $\mu$ 与方差 $\sigma^2$。然而在多角色协同中，不同智能体 $k$ 在轨迹中出现的频率不同，其活跃步输出集合 $\mathcal{Y}_k=\{a_t^i \mid k_t^i=k\}$ 对应的有效奖励分布往往与全局分布存在显著偏移。论文通过理论推导证明，全局归一化下智能体 $k$ 的单步梯度二阶矩满足：
$$\mathbb{E}_{a_t^i \sim \mathcal{Y}_k} \left[ \|\tilde{g}_k^{\text{global}}\|^2 \right] = \mathbb{E}_{a_t^i \sim \mathcal{Y}_k} \left[ \|z_{i,t}^{(k)}\|^2 \right] \frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2} + \Delta_k$$
其中 $z_{i,t}^{(k)} \triangleq \nabla_{\theta_k} \rho_{\theta_k}(a_t^i)$ 为策略得分函数，$\mu_k$ 与 $\sigma_k^2$ 是智能体 $k$ 在自身活跃时间步上的样本均值和方差，$\Delta_k$ 为协方差校正项。当智能体子分布均值偏离全局均值或方差不一致时，放大因子 $\frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2}$ 会剧烈膨胀，导致梯度尖峰和训练崩溃。Dr. MAS 的关键解决机制是抛弃全局统计量，针对每个智能体 $k$ 独立计算专属均值 $\mu_k = \frac{1}{|\mathcal{Y}_k|} \sum_{a_t^i \in \mathcal{Y}_k} R^i$ 与方差 $\sigma_k^2 = \frac{1}{|\mathcal{Y}_k|} \sum_{a_t^i \in \mathcal{Y}_k} (R^i - \mu_k)^2$，并将优势计算重定义为：
$$A^{i,k}_{\text{agent}} = \frac{R^i - \mu_k}{\sigma_k + \varepsilon}$$
这种设计强制使得缩放乘数严格恒等于 1，将各智能体的梯度二阶矩严格约束在其自身的得分函数尺度内，彻底根除了分布不匹配引发的梯度爆炸。

**2. 灵活的智能体-模型映射机制：兼顾同质共享与异构特化**
在系统抽象上，Dr. MAS 将上层逻辑智能体（Logical Agents）与底层物理工作组（Worker Groups, `wg_id`）严格解耦。针对不同应用需求，系统原生支持两种模式：在共享模型（LLM Sharing）模式下，具有相同模型架构的多个逻辑角色（例如数学任务中的解题者与验证者）被映射到同一个共享物理工作组，复用模型权重与梯度更新，以极低资源完成角色提示微调；在非共享（LLM Non-Sharing）模式下，各逻辑智能体分别拥有独立的物理工作组，允许异构模型（如 7B 规划者搭配 3B 执行者）各自特化演进。映射模块维护一张双向调度表 `agent_to_wg_mapping`，在采样时完成精确路由，在训练反向传播时将样本池按工作组自动拆分为子批次 $\mathcal{B}_{\text{wg}}$，保证梯度更新完全隔离且互不干扰。

**3. 统一 GPU 资源池与感知生命周期的后端调度：突破多模型共训显存壁垒**
传统的单 Actor 强化学习框架如果简单推广到多模型共训，往往需要为每个智能体分配独立的专用 GPU 集群，造成极低的硬件利用率与巨大的显存浪费。Dr. MAS 基于 Ray Placement Groups 构建了统一的共享 GPU 资源池，所有 Actor 采样后端基于 SGLang 进行统一编排。系统引入了感知生命周期的模型后端管理（Lifecycle-Aware Backend Management），为每个后端提供 `resume()` 与 `offload()` 接口：在多轮推演展开时，仅当前处于活动执行状态的模型后端将权重与 KV Cache 载入 GPU 显存，未激活的后端则动态释放显存与缓存空间。这种按需激活与显存分时复用机制，使得多智能体乃至异构多模型的联合训练能够在与单模型完全相同的 GPU 硬件配额下完成，额外的时间开销仅局限于极小比例的权重换入换出与上下文清理。

### 一个完整示例
以三智能体分层多轮检索系统（包含验证者 Verifier、检索者 Searcher 与回答者 Answerer）为例：
1. **输入与首轮决策**：面对多跳复杂问题，编排器首先唤醒 Verifier（工作组 1）。Verifier 分析当前可用信息不足，发出检索指令。
2. **工具调用与反馈**：编排器根据映射表将请求路由至 Searcher（工作组 2），Searcher 生成检索关键词并调用检索器返回外部证据。
3. **循环终止与回答生成**：返回的外部证据更新至团队上下文，Verifier 再次介入复核，判定信息已充分，触发向下委派分支唤醒 Answerer（工作组 3），生成最终整合答案。
4. **终局奖励与优势归一化**：任务完成后比对答案与标准答案，赋予整条轨迹标量奖励 $R^i \in \{0, 1\}$。同一组 5 次推演中，Searcher 仅被调用了 6 次（分布在 3 条失败和 1 条成功轨迹中），而 Verifier 被调用了 14 次。Dr. MAS 分别对 Searcher 和 Verifier 的活跃时间步计算 $\mu_{\text{Searcher}}$、$\sigma_{\text{Searcher}}$ 与 $\mu_{\text{Verifier}}$、$\sigma_{\text{Verifier}}$，各自计算标准化优势 $A^{i, \text{Searcher}}$ 与 $A^{i, \text{Verifier}}$。
5. **梯度反向传播**：将样本按工作组切分，Verifier 和 Searcher 各自接收专属优势，在极其平稳的梯度范数下分别更新模型参数，避免了 Searcher 步数少、方差偏离导致的梯度剧烈跳变。

## 实验关键数据

### 主实验
论文在两智能体数学推理（Qwen3-4B/8B，两轮 Loop 结构）和三智能体分层多轮检索（Qwen2.5-3B/7B，4 轮上限）上进行了深入评估，涵盖单智能体 GRPO、多智能体 LLM 共享 GRPO、多智能体 LLM 共享 Dr. MAS、多智能体非共享 GRPO 以及多智能体非共享 Dr. MAS 等不同配置。

| 任务与模型 | 评测基准 | 指标 | 单智能体 GRPO | 多智能体共享 GRPO | 多智能体共享 Dr. MAS | 多智能体非共享 GRPO | 多智能体非共享 Dr. MAS |
|---|---|---|---|---|---|---|---|
| **数学推理** (Qwen3-4B) | AIME'24 | avg@16 / pass@16 | 38.8 / 63.3 | 39.3 / 64.0 | 39.3 / 63.3 | 42.7 / 73.3 | **46.9** (+4.2) / **80.0** (+6.7) |
|  | AIME'25 | avg@16 / pass@16 | 33.1 / 56.7 | 31.4 / 53.3 | 38.1 (+6.7) / 63.3 (+10.0) | 35.6 / 63.3 | **38.1** (+2.5) / **66.7** (+3.4) |
|  | 全基准均值 | avg@16 / pass@16 | 55.9 / 70.9 | 56.8 / 70.7 | 59.0 (+2.2) / 73.2 (+2.6) | 57.5 / 74.4 | **61.1** (+3.6) / **77.7** (+3.3) |
| **数学推理** (Qwen3-8B) | AIME'24 | avg@16 / pass@16 | 36.0 / 67.3 | 42.7 / 66.7 | 54.8 (+12.1) / 80.0 (+13.3) | 42.9 / 70.0 | **44.6** (+1.7) / **73.3** (+3.3) |
|  | AIME'25 | avg@16 / pass@16 | 32.7 / 50.0 | 31.4 / 53.3 | 39.4 (+8.0) / 70.0 (+16.7) | 31.8 / 53.3 | **41.5** (+9.7) / **56.7** (+3.4) |
|  | 全基准均值 | avg@16 / pass@16 | 56.6 / 70.2 | 57.8 / 72.1 | **62.3** (+4.5) / **77.6** (+5.5) | 58.1 / 72.2 | 60.7 (+2.6) / 74.2 (+2.0) |
| **多轮检索** (Qwen2.5-3B) | 全基准均值 | avg@16 / pass@16 | 32.5 / 42.8 | 34.8 / 52.9 | 36.7 (+1.8) / 53.8 (+0.9) | 34.5 / 46.7 | **36.9** (+2.4) / **53.0** (+6.3) |
| **多轮检索** (Qwen2.5-7B) | NQ | avg@16 / pass@16 | 46.4 / 57.6 | 45.2 / 60.0 | 47.4 (+2.2) / 60.7 (+0.7) | 27.1 / 39.0 | **47.7** (+20.6) / **59.5** (+20.5) |
|  | PopQA | avg@16 / pass@16 | 47.2 / 53.6 | 43.9 / 55.0 | 45.9 (+2.0) / 57.3 (+2.3) | 20.7 / 27.9 | **46.7** (+26.0) / **57.8** (+29.9) |
|  | HotpotQA | avg@16 / pass@16 | 43.0 / 55.1 | 40.3 / 55.0 | 42.5 (+2.2) / 56.0 (+1.0) | 24.4 / 36.2 | **44.0** (+19.6) / **57.5** (+21.3) |
|  | 全基准均值 | avg@16 / pass@16 | 42.1 / 55.6 | 41.5 / 57.0 | 42.5 (+1.1) / 57.7 (+0.7) | 28.0 / 40.5 | **43.8** (+15.8) / **58.3** (+17.8) |

### 消融实验
在 Qwen2.5-7B 非共享多轮检索任务上，针对优势归一化中的均值与标准差配置进行正交消融：

| 配置 | 均值基准 | 方差基准 | avg@16 | pass@16 | 核心说明 |
|---|---|---|---|---|---|
| GRPO 基线 | 全局 $\mu$ | 全局 $\sigma$ | 28.0 | 40.5 | 全局归一化导致梯度爆炸，模型崩塌回避调用检索 |
| 仅专属均值 | 专属 $\mu_k$ | 全局 $\sigma$ | 39.1 (+11.1) | 53.5 (+13.0) | 纠正了不同角色的平均奖励偏置，显著缓解漂移 |
| 仅专属方差 | 全局 $\mu$ | 专属 $\sigma_k$ | 42.9 (+14.9) | 57.6 (+17.1) | 校准方差对平抑极值梯度尖峰的效果更为显著 |
| **Dr. MAS (Full)** | 专属 $\mu_k$ | 专属 $\sigma_k$ | **43.8** (+15.8) | **58.3** (+17.8) | 均值与方差同时解耦对齐，获得最佳稳定性与最高最终得分 |

### 关键发现
- **非共享架构对梯度噪声极度脆弱**：在 Qwen2.5-7B 的多轮检索任务中，非共享 GRPO 因频繁的梯度尖峰（Searcher 梯度范数迅速飙升至 80 以上乃至出现 NaN），导致策略迅速退化，模型甚至学会了完全不调用检索智能体，性能直接暴跌至 28.0/40.5；而 Dr. MAS 将各智能体梯度范数约束在平稳低位区间，性能恢复并提升至 43.8/58.3。
- **方差校准比均值偏移更为关键**：消融实验表明，单独引入 $(\mu, \sigma_k)$ 获得的增益（+14.9% avg@16）显著高于单独引入 $(\mu_k, \sigma)$（+11.1% avg@16），证明多智能体异构分布中优势离散度的失配是诱发梯度失控的主要推手。
- **异构模型组合实现高性价比部署**：在三智能体检索中，将顶层 Verifier 设为 7B，底层 Searcher 与 Answerer 降配为 Llama-3.2-3B，模型性能几乎与全 7B 架构持平，且由于高层裁决准确，单轨迹 Token 开销略有下降，推理延迟降低了 31.6%，总 API 成本大幅降低了 41.8%。

## 亮点与洞察
- 抓住了全局优势归一化与异构角色活跃频率错配的数学本质，用一行极为简练的局部均值/方差替换消除了梯度二阶矩发散项，理论自洽且易于复现。
- 将逻辑角色与物理工作组解耦，并通过 Ray 资源池与显存动态 offload/resume 机制，打破了“多模型共训需要翻倍显卡”的固有工程限制，训练资源开销与单模型共享保持同一量级。
- 异构多智能体实验给出了极具指导意义的结论：在层级式智能体网络中，只需将强化学习重点放在顶层裁决/验证者的大模型上，执行层使用小模型即可兼顾推理质量与推理成本。

## 局限与展望
- 尽管 Dr. MAS 成功解决了梯度范数爆炸问题，但它依然依赖轨迹级别的统一标量终局奖励，未解决多步和多角色之间的细粒度信用分配（Credit Assignment）难题。
- 实验评测主要集中在两智能体循环（数学）与三智能体层级（检索）两种固定工作流，以及 3B-8B 规模的模型，在超大规模模型（如 70B+）以及任意拓扑图（如去中心化全互联协作）上的泛化性仍有待进一步验证。
- 动态显存卸载虽节省了显存占用，但在更高频调用的复杂编排中，频繁的主存-显存模型权重同步可能成为新的吞吐瓶颈。

## 相关工作与启发
- **vs GRPO (Shao et al., 2024)**: GRPO 依赖单任务多轨迹的全局统计量消除 Critic，但在多角色协同下会导致异构子分布方差失配；Dr. MAS 引入智能体专属统计量，保留了无 Critic 的高效性同时恢复了梯度稳定性。
- **vs veRL (Sheng et al., 2024) / ROLL (Wang et al., 2025b)**: 现有高性能强化学习系统深度绑定单 Actor 工作流；Dr. MAS 提供了多角色编排、灵活映射与共享 GPU 显存生命周期调度的多模型共训基础设施。
- **vs Stronger-MAS (Zhao et al., 2025)**: Stronger-MAS 依赖额外的树搜索机制与辅助模块提升多智能体表现；Dr. MAS 证明仅通过纯粹的 RL 目标函数梯度校准与稳定优化，在相同基准上即可取得超越前者的泛化成绩。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 理论证明透彻，精准定位多智能体 GRPO 的梯度膨胀机理并给出简洁优雅的 Agent-wise 解法。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖数学推理与工具检索两类典型复杂场景，包含同质/异构模型、完备消融、梯度动态跟踪与资源消耗分析。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰，系统架构与算法伪代码完备，图表信息充实且论证严密。
- 价值: ⭐⭐⭐⭐⭐ 为多智能体大模型系统的在线强化学习后训练铺平了算法稳定性与系统基础设施的关键道路。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] UMAS: 面向多智能体系统级的不确定性量化 (System-Level Uncertainty Quantification for Multi-Agent LLM Systems)](https://papernotes.org/NeurIPS2026/llm_agent/umas_system_level_uncertainty_quantification_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi-agent_systems.md)
- [\[NeurIPS 2026\] UMAS: System-Level Uncertainty Quantification for Multi-Agent LLM Systems](https://papernotes.org/NeurIPS2026/llm_agent/umas_system-level_uncertainty_quantification_for_multi-agent_llm_systems/)
- [\[NeurIPS 2026\] Control Charts for Multi-Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/control_charts_for_multi-agent_systems/)
- [\[NeurIPS 2026\] Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems](https://papernotes.org/NeurIPS2026/llm_agent/market_regime_council_for_dynamic_credit_assignment_in_multi-agent_llm_decision_/)

</div>

<!-- RELATED:END -->
