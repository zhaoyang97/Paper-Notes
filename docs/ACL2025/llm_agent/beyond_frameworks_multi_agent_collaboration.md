---
title: >-
  [论文解读] Beyond Frameworks: Unpacking Collaboration Strategies in Multi-Agent Systems
description: >-
  [ACL 2025][多智能体][multi-agent collaboration] 本文系统化地将多智能体协作分解为四个维度（治理模式、参与控制、交互模式、上下文管理），通过两个上下文依赖任务的大量实验证明：集中治理+指导者控制参与+有序交互+指导者摘要的组合最优，在保持甚至提升准确率的同时减少高达 93% 的 token 消耗。
tags:
  - "ACL 2025"
  - "多智能体"
  - "multi-agent collaboration"
  - "governance"
  - "interaction patterns"
  - "context management"
  - "LLM agents"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_agent/beyond_frameworks_multi_agent_collaboration/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_agent/beyond_frameworks_multi_agent_collaboration/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Frameworks: Unpacking Collaboration Strategies in Multi-Agent Systems

**会议**: ACL 2025  
**arXiv**: [2505.12467](https://arxiv.org/abs/2505.12467)  
**代码**: 无  
**领域**: LLM Agent  
**关键词**: multi-agent collaboration, governance, interaction patterns, context management, LLM agents  
**网页版**: [https://papernotes.org/ACL2025/llm_agent/beyond_frameworks_multi_agent_collaboration/](https://papernotes.org/ACL2025/llm_agent/beyond_frameworks_multi_agent_collaboration/)  

## 一句话总结
本文系统化地将多智能体协作分解为四个维度（治理模式、参与控制、交互模式、上下文管理），通过两个上下文依赖任务的大量实验证明：集中治理+指导者控制参与+有序交互+指导者摘要的组合最优，在保持甚至提升准确率的同时减少高达 93% 的 token 消耗。

## 研究背景与动机

**领域现状**：多智能体 LLM 系统越来越多地用于复杂任务（医疗诊断、科学发现、软件开发等），但研究主要关注高层架构框架（如 CAMEL、MetaGPT 等）和角色分配。

**现有痛点**：
   - 现有框架多采用固定交互模式，缺乏对"谁说话、何时说、对谁说、用什么上下文"等细粒度协作机制的分析
   - 多数系统假设顺序流水线操作，忽略了真实团队中的迭代讨论和共识达成过程
   - 缺乏量化协作策略对性能和计算效率的trade-off分析

**核心矛盾**：多智能体系统的实际效果高度依赖交互策略的选择，但社区缺乏系统化的策略分析和最优组合指导

**本文目标** 形式化多智能体协作的四个维度，通过控制实验量化各策略的影响

**切入角度**：不是提出新框架，而是深入分析框架内部的"机制设计"——把协作策略拆解为可独立控制的维度

**核心 idea**：多智能体系统的性能更多取决于"怎么协作"而非"用什么框架"——集中治理+选择性参与+有序交互+摘要管理是最佳组合。

## 方法详解

### 整体框架
定义 4 个协作维度 × 每维度 2-4 种策略 → 组合出所有合法配置 → 在 2 个任务上评估 → 用 TAR（Token-Accuracy Ratio）度量效率-准确率 trade-off。

### 关键设计

1. **Governance（治理模式）**：

    - **G1 去中心化**：Agent 自组织，自主决定何时参与、如何交互，最终通过多数投票或共识达成决策
    - **G2 集中化**：一个 instructor agent 协调整个过程——决定谁说话、何时说、管理上下文、判断何时终止
    - 设计动机：这是最基础的维度，决定了其他三个维度的可选策略空间

2. **Participation（参与控制）**：

    - **P1 全员参与**（G1）：所有 agent 每轮都发言——多样性高但冗余多
    - **P2 选择性参与**（G1）：agent 自行判断是否发言——高效但可能遗漏关键信息
    - **P3 指导者控制参与**（G2）：instructor 决定谁在每轮说话——最精准但依赖 instructor 判断力

3. **Interaction Patterns（交互模式）**：

    - **I1 同步发言**：所有 agent 同时生成回复，广播给所有人——并行但可能冲突
    - **I2 有序轮流**：预定义顺序依次发言——后发者可看到前者输出，渐进式改进
    - **I3 随机轮流**：随机顺序发言——避免顺序偏差
    - **I4 选择性点对点**：agent 自主选择对谁发言——高相关性但上下文碎片化

4. **Context Management（上下文管理）**：

    - **C1 上一轮完整日志**：保留全部对话历史——上下文丰富但 token 爆炸
    - **C2 自行摘要**：每个 agent 自己摘要前几轮——分布式压缩
    - **C3 指导者摘要**：instructor 统一摘要——一致性高但有信息瓶颈

5. **Token-Accuracy Ratio (TAR)**：新提出的评估指标，同时考虑准确率和 token 消耗，TAR = Accuracy / Total Tokens，用于比较不同配置的效率-质量 trade-off。

### 任务设计
- **DEI（分布式证据整合）**：MIMIC-III 数据集上的患者出院预测。5 个 agent 各持有不同类型的临床信息（病程、手术、化验结果、药物、社会史），需要协作整合做出判断
- **SES（结构化证据综合）**：AMBIFC 数据集上的事实核查。多个 agent 中只有少数持有相关证据，持有关键证据的 agent 需说服其他人

## 实验关键数据

### DEI 任务（患者出院预测）

| 配置 | Acc | Input Token | Output Token | Rounds |
|------|-----|-------------|-------------|--------|
| 最佳单 Agent (BHC) | 60.8 | 541 | 109 | 1 |
| G2-P3-I2-C3（集中+有序+instructor摘要）| **67.5** | **~2K** | ~500 | ~3 |
| G1-P1-I1-C1（去中心+全员+同步+完整日志）| 62.3 | ~28K | ~3K | ~5 |
| Token 节省 | | **~93%** | | |

### SES 任务（事实核查）

| 配置 | Acc | Rounds |
|------|-----|--------|
| 理论上界 (A_consistent 单独) | 88.7 | 1 |
| G2-P3-I2-C3 | **85.2** | ~3 |
| G1-P1-I1-C1 | 78.5 | ~5 |

### 关键发现
- **集中化治理全面优于去中心化**：在两个任务上，G2 配置的准确率更高或持平，token 消耗显著更低
- **有序交互(I2)优于同步(I1)**：后发 agent 能看到前者输出，避免重复并渐进式改进
- **Instructor 摘要(C3)是效率的关键**：相比 C1 保留完整日志，C3 减少 token 高达 93% 且不损失准确率
- **选择性参与在 SES 上尤为重要**：当多数 agent 持有无关信息时，让 instructor 筛选发言者避免噪声
- **TAR 指标揭示了最高准确率不一定是最优选择**：考虑计算成本后，中等准确率但低 token 的配置可能更实际

## 亮点与洞察
- **四维度分解是多智能体协作研究的好框架**：将模糊的"协作方式"操作化为可控变量，为社区提供了标准化的分析维度。可迁移到任何多智能体系统的设计评估
- **"集中化反而更高效"的发现有实际指导意义**：与直觉中"去中心化更灵活"相反，在 LLM 多智能体场景中，一个好的 coordinator/instructor 比 agent 自组织更有效——因为 LLM agent 的自我判断和协调能力有限
- **TAR 指标填补了效率评估的空白**：纯准确率评估忽略了 API 成本，TAR 对实际部署更有参考价值

## 局限与展望
- **仅在 ChatGPT-4o 上实验**：不同模型的协作能力差异可能导致不同策略最优
- **仅测试两个任务**：DEI 和 SES 代表两种极端范式，中间的混合场景未覆盖
- **集中化依赖 instructor 质量**：如果 instructor agent 判断力差，整体性能可能急剧下降（论文承认这是单点故障风险）
- **策略组合空间未完全穷举**：某些组合因逻辑冲突被排除，但可能存在更灵活的混合策略

## 相关工作与启发
- **vs CAMEL (Li et al., 2023)**：CAMEL 固定 instructor-agent 两人对话模式，本文分析了更多参与者和交互模式
- **vs MetaGPT (Qian et al., 2025)**：MetaGPT 用流水线架构，本文关注的是非流水线的讨论式协作
- **vs Debate (Du et al., 2024)**：Debate 是本文 G1-P1-I1 配置的特例，本文证明这不是最优选择

## 评分
- 新颖性: ⭐⭐⭐⭐ 四维度分解框架系统化，虽非全新概念但形式化程度高
- 实验充分度: ⭐⭐⭐⭐ 多种策略组合的消融实验详尽，但仅限 GPT-4o 和两个任务
- 写作质量: ⭐⭐⭐⭐⭐ 结构极为清晰，图表直观，分类体系完整
- 价值: ⭐⭐⭐⭐ 对多智能体系统的设计有直接指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Scaling External Knowledge Input Beyond Context Windows of LLMs via Multi-Agent Collaboration](../../ACL2026/llm_agent/scaling_external_knowledge_input_beyond_context_windows_of_llms_via_multi-agent_.md)
- [\[ACL 2025\] Multi-Agent Collaboration via Cross-Team Orchestration](multi-agent_collaboration_via_cross-team_orchestration.md)
- [\[ACL 2025\] Preventing Rogue Agents Improves Multi-Agent Collaboration](preventing_rogue_agents_improves_multi-agent_collaboration.md)
- [\[ACL 2026\] LLM-Based Human-Agent Collaboration and Interaction Systems: A Survey](../../ACL2026/llm_agent/llm-based_human-agent_collaboration_and_interaction_systems_a_survey.md)
- [\[AAAI 2026\] Beyond Detection: Exploring Evidence-based Multi-Agent Debate for Misinformation Intervention and Persuasion](../../AAAI2026/llm_agent/beyond_detection_exploring_evidence-based_multi-agent_debate_for_misinformation_.md)

</div>

<!-- RELATED:END -->
