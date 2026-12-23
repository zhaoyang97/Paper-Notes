---
title: "From Patches to Trajectories: Privileged Process Supervision for Software-Engineering Agents"
description: "P2T利用开发人员参考补丁作为特权信息构建过程图，以双目标优化提取高效且有根据的软件工程Agent监督轨迹，在SWE-bench上实现大幅性能提升并降低推理成本。"
tags:
  - "软件工程"
  - "代码智能体"
  - "过程监督"
  - "特权信息"
  - "SWE-bench"
date: "2026-10-30"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/code_intelligence/from_patches_to_trajectories_privileged_process_supervision_for_software_enginee/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/code_intelligence/from_patches_to_trajectories_privileged_process_supervision_for_software_enginee/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Patches to Trajectories: Privileged Process Supervision for Software-Engineering Agents

**会议**: NeurIPS 2026  
**arXiv**: [2605.21996](https://arxiv.org/abs/2605.21996)  
**领域**: 代码智能  
**关键词**: 软件工程智能体, 过程监督, 特权信息, 轨迹构建, 双目标优化  
**网页版**: [https://papernotes.org/NeurIPS2026/code_intelligence/from_patches_to_trajectories_privileged_process_supervision_for_software_enginee/](https://papernotes.org/NeurIPS2026/code_intelligence/from_patches_to_trajectories_privileged_process_supervision_for_software_enginee/)  

## 一句话总结
P2T (Patches-to-Trajectories) 将真实仓库修复补丁作为特权信息提炼为无泄漏前置过程图，并结合后退地平线双目标选择机制，构建兼顾有效性与极简长度的高质量过程监督轨迹，显著提升代码智能体表现并降低推理成本。

## 研究背景与动机
基于大语言模型（LLM）的自主软件工程智能体（SWE Agents）已成为解决真实 GitHub Issue 的核心技术方案。为了让开源基础模型掌握定位代码、复现缺陷、修改代码和回归测试的长程交互能力，主流范式依赖教师模型长轨迹的监督微调（SFT）。然而，在序列决策的行为克隆框架下，训练轨迹中的每一步都被作为模仿目标，学生模型不仅继承了终端成功，同样会无差别模仿教师的中间缺陷，如无依据推理、无效冗余探索以及死循环。

现有数据构建管线普遍采用基于测试通过的拒绝采样（Outcome-Filtered Rejection Sampling），仅依赖二元终端验证信号。这种机制存在根本局限：它只关注最终补丁是否通过测试，对中间过程的有效性（步骤是否步步为营、缩小认知差距）与效率（步骤是否承载增量信息而非冗余试探）完全盲目。在真实环境中，教师模型经常耗尽多达 100 轮交互才偶然通过测试，大量文件查看动作反复读取已见内容；更严重的是，教师无法通过的 65%~70% 的疑难 Issue 无法提供任何有效训练监督。

面对这种困境，本文发现每个真实 Issue 天然配备了人类开发者编写的参考补丁（Reference Patch），它明确指示了正确修复所需的关键文件、函数、依赖关系与运行规范。**核心 idea：将参考补丁作为特权信息（Privileged Information）引入数据清洗与生成，通过两阶段框架先将其逆向提炼为无泄漏的前置过程图，再以前向双目标滑窗机制引导生成兼具强证据支撑与极简长度的优质过程轨迹。**

## 方法详解

### 整体框架
P2T 框架将训练轨迹构建形式化为一个兼顾“单步有效性（Effectiveness）”与“轨迹长度（Efficiency）”的双目标优化问题。整个管线包含两个阶段：第一阶段为逆向提炼阶段（Phase 1: Process Graph Distillation），由专门的 Proposer–Critic 循环将参考补丁分解为最小潜在前置过程图 $G^\star=(V, E)$，包含上下文事实节点与解决方案里程碑节点，确保推导充分且杜绝答案信息提前泄漏；第二阶段为前向退缩地平线双目标实现阶段（Phase 2: Receding-Horizon Bi-Objective Realization），盲态求解器在滑动窗口内生成候选片段，经单步变异对齐可用前置节点，并通过符号与语义双重扎根门控（Groundedness Gate）与最短有效阈值准则逐段提交。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入: Issue描述 + 目标代码仓 + 参考补丁 p*"] --> B["阶段1: 逆向过程图提炼<br/>Proposer-Critic 循环提炼充分且无泄漏的前置 DAG G*"]
    B --> C["节点集合与前置依赖<br/>静态/动态事实节点 + 复现/根因/方案里程碑"]
    C --> D["阶段2: 盲态候选采样与变异<br/>盲态求解器采样种子，单步变异对齐可用前沿节点"]
    D --> E["双重扎根门控拦截<br/>符号引用完整性检查 + 语义因果蕴含评判"]
    E --> F["双目标最短达标提交<br/>滑窗贪心选择满足有效性阈值的最短候选片段"]
    F -->|提交前半段并前移| D
    F --> G["终端测试套件验证<br/>产出高质量 SFT 过程监督数据集"]
```

### 关键设计

**1. 过程图提炼：逆向解耦充分性与非泄漏前置依赖**
直接以参考补丁为条件生成轨迹会导致严重的数据泄漏，模型会在缺乏前置探索证据的情况下突兀写出最终修改。为避免这种无根据跳跃，P2T 将参考补丁抽象为有向无环图 $G^\star=(V, E)$。每个节点 $v = (s_v, \eta_v, u_v)$ 包含自然语言陈述、类型标签及明确解锁器（如读取文件、代码排查或测试执行）。节点涵盖上下文事实（静态代码结构与动态运行时报错）与解决方案里程碑（复现脚本、根因分析、修复方案与代码编辑）。提炼过程由 Proposer 智能体提出消除与补丁逻辑差距的候选节点（保证充分性），再由 Critic 智能体剔除那些其解锁依赖尚未被前置节点支持的超前节点（保证非泄漏），最终构建严格拓扑有序的前置依赖 DAG。

**2. 图感知进展评分与单步泄漏惩罚**
为了精准度量轨迹前进步伐并严惩冒进跳跃，P2T 定义了图感知单步进展得分 $\mathrm{Prog}_t$。设 $U_{t-1}$ 为 $t-1$ 步前已由轨迹观测合法蕴含并建立的节点集合，定义当前合法可用前沿为所有前置依赖均已完全满足的未建立节点：
$$\mathcal{A}_{t-1}(G^\star) = \{v \in V \setminus U_{t-1} : \mathrm{Pred}_{G^\star}(v) \subseteq U_{t-1}\}$$
在第 $t$ 步，新建立节点增量为 $\Delta_t = U_t \setminus U_{t-1}$。单步进展定义为：
$$\mathrm{Prog}_t = \frac{|\Delta_t|}{\max(|\mathcal{A}_{t-1}(G^\star)|, 1)} \cdot \mathbb{1}[\Delta_t \subseteq \mathcal{A}_{t-1}(G^\star)]$$
指示函数严格实施硬性惩罚：一旦新建立的任何节点超出当前合法可用前沿（即发生了跳步或早产推断），该步进展分立即归零，从而将泄漏抑制内嵌在进展计算之中。

**3. 混合扎根门控：符号实体核查与神经推理蕴含**
在滑动窗口中，算法对盲态生成的种子片段进行单步扰动变异以主动解锁前沿节点。为确保变异步骤绝对忠实于当前上下文，P2T 引入了二元扎根门控 $\mathrm{Ground}_t(s) \in \{0, 1\}$，由两道串联防线构成：
$$\mathrm{Ground}_t(s) = \mathbb{1}[\mathrm{Ents}(y'_{t+j}) \subseteq \mathrm{Obs}(h_{t+j})] \cdot \mathrm{Claim}(y'_{t+j}, h_{t+j})$$
第一道防线为符号级引用完整性检查，提取该步涉及的所有实体（文件路径、变量名、类函数名）$\mathrm{Ents}(y'_{t+j})$，严格要求其必须属于历史观测所见实体 $\mathrm{Obs}(h_{t+j})$，过滤低级实体幻觉；第二道防线为基于大模型的神经判定器 $\mathrm{Claim}$，评估分析推理是否被前置观测严谨蕴含，拦截在语法上合法但在逻辑上凭空断言根本原因的投机跳跃。

**4. 后退地平线双目标选择：最短达标局部提交**
在窗口长度为 $n$（实验中 $n=10$）的滑窗内，候选片段的段有效性由内部各步累积进展与扎根门控共同决定：$\mathrm{Eff}_t(s) = \mathrm{Ground}_t(s) \cdot \sum_{\tau \in s} \mathrm{Prog}_\tau$。根据“最短达标规则”（Shortest-Above-Floor Rule），系统在所有有效性达到局部阈值 $\eta_t$ 的候选片段中，选取代价最小（响应 Token 数量最少或步数最少）的片段：
$$s_t^\star = \arg\min_{s \in \mathcal{S}_t} \mathrm{Len}_t(s) \quad \text{s.t.} \quad \mathrm{Eff}_t(s; G^\star) \geq \eta_t$$
为防止模型锁死在陈旧的后续步骤中，P2T 采用半段步长机制（Half-Segment Stride，$\delta = 5$），仅向真实环境中固化提交 $s_t^\star$ 的前 $\delta$ 步，随后移动窗口重新采样规划。这种设计在保证整体覆盖度的同时，大幅剥离了冗余试探。

### 损失函数 / 训练策略
P2T 产出的优质轨迹 $\mathcal{D}_{\mathrm{ours}} = \{(h_t, y_t)\}$ 用于监督微调开源学生策略 $\pi_\theta$。训练采用标准自回归行为克隆损失：
$$\mathcal{L}_{\mathrm{SFT}}(\theta) = - \mathbb{E}_{(h_t, y_t) \sim \mathcal{D}_{\mathrm{ours}}} \left[ \log \pi_\theta(y_t \mid h_t) \right]$$
通过 YaRN 机制将上下文窗口扩展至 64k tokens，使用 SWIFT 框架在 1.8k 个 SWE-Gym 精选实例上进行高效并行全量微调。

## 实验关键数据

### 主实验
在 SWE-bench Verified（500 题）与 SWE-bench Lite（300 题）上，对比了基于测试通过的拒绝采样（Test-Pass RS）、带工具错误掩码的 SWE-Lego、同数据量控制组（Size-Matched）以及 P2T 全量版本。测试评估了两个学生模型（Qwen2.5-Coder-32B 和 14B）与两个教师模型（Qwen3-Coder-480B 和 GLM-5-FP8），以单次贪婪搜索评估 Pass@1 (%) 与每题推理美元成本（Cost, $）。

| 学生模型 | 教师模型 | 指标 | Verified: Test-Pass RS | Verified: SWE-Lego | Verified: P2T (Size-Matched) | Verified: P2T (Full) | Lite: Test-Pass RS | Lite: P2T (Full) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-C-32B | Qwen3-C-480B | Pass@1 (%) ↑ | 39.6 | 40.6 (+1.0) | 42.4 (+2.8) | **50.4 (+10.8)** | 28.7 | **36.0 (+7.3)** |
| Qwen2.5-C-32B | Qwen3-C-480B | Cost ($) ↓ | 0.92 | 0.95 (+0.03) | 0.85 (-0.07) | **0.78 (-0.14)** | 0.93 | **0.80 (-0.13)** |
| Qwen2.5-C-32B | GLM-5-FP8 | Pass@1 (%) ↑ | 38.4 | 38.8 (+0.4) | 39.2 (+0.8) | **49.0 (+10.6)** | 31.6 | **38.6 (+7.0)** |
| Qwen2.5-C-32B | GLM-5-FP8 | Cost ($) ↓ | 0.94 | 0.93 (-0.01) | 0.89 (-0.05) | **0.81 (-0.13)** | 0.92 | **0.78 (-0.14)** |
| Qwen2.5-C-14B | Qwen3-C-480B | Pass@1 (%) ↑ | 36.0 | 36.2 (+0.2) | 37.6 (+1.6) | **43.2 (+7.2)** | 22.0 | **30.0 (+8.0)** |
| Qwen2.5-C-14B | Qwen3-C-480B | Cost ($) ↓ | 0.92 | 0.93 (+0.01) | 0.87 (-0.05) | **0.78 (-0.14)** | 0.94 | **0.83 (-0.11)** |
| Qwen2.5-C-14B | GLM-5-FP8 | Pass@1 (%) ↑ | 34.8 | 35.4 (+0.6) | 36.6 (+1.8) | **42.8 (+8.0)** | 24.3 | **32.0 (+7.7)** |
| Qwen2.5-C-14B | GLM-5-FP8 | Cost ($) ↓ | 0.93 | 0.94 (+0.01) | 0.86 (-0.07) | **0.80 (-0.13)** | 0.93 | **0.80 (-0.13)** |

### 消融实验
基于 Qwen2.5-Coder-32B 学生与 Qwen3-Coder-480B 教师在 SWE-bench Verified 上的核心机制消融研究：

| 配置 | Pass@1 (%) | 平均交互步数 | 平均 Token 长度 | 说明 |
|---|---|---|---|---|
| **P2T (Full)** | **50.4** | **72.5** | **64k** | 完整双目标监督框架 |
| w/o 扎根门控 (Groundedness Check) | 43.2 (-7.2) | 73.1 | 65k | 缺失防泄漏约束，导致学生内化未落地的跳跃推理 |
| w/o 最短达标提交 (随机均匀选择) | 48.8 (-1.6) | 77.8 (+7.3%) | 72k (+12.5%) | 缺乏长度压缩压力，冗余步骤引入模仿噪声且推高成本 |
| 仅信息披露消融: B(0) 仅 Issue | 29.0 | - | - | 无图引导下盲态求解器基线（App. C） |
| 仅信息披露消融: B(1) 增加事实节点 | 65.0 (+36.0) | - | - | 验证前置静态/动态事实节点的实质性增量价值 |
| 仅信息披露消融: B(4) 包含完整过程图 | 94.0 (+65.0) | - | - | 证实过程图蕴含充分且关键的推导逻辑 |

### 关键发现
- **质量优于规模**：在规模匹配控制组（Size-Matched）中，P2T 仅用与 Baseline 相同数量的轨迹即取得 +2.8 点 Pass@1 提升并降低 0.07 美元推理成本，证明其收益源于单条轨迹的高信息密度与纯洁性。
- **攻克长尾疑难问题**：Full 模型相比 Size-Matched 额外激增 +8.0 点 Pass@1，这部分收益直接来源于普通拒绝采样直接放弃的 65%+ 疑难任务，通过特权信息成功逆向转化为高质量可学习轨迹。
- **行为克隆继承结构特性**：在测试阶段无外部监督引导的情况下，P2T 训练的学生在交互步数上缩减 10.3%，无效冗余文件浏览比例降低 19.5%，表明紧凑高效的推理习惯被成功内化。

## 亮点与洞察
- **特权信息的创新用法**：巧妙将开发人员参考补丁作为训练期特权信息，既不直接喂给模型造成作弊，也不随意弃用，而是解构为指导探索的潜在前置图。
- **双目标优化与防泄漏闭环**：通过指标硬性归零机制与符号/神经双重门控，彻底封死前置信息泄漏通路，保证数据自洽。
- **效果与成本双赢**：打破了“探索越充分、轨迹越冗长”的传统权衡，在提升 Pass@1 达 10.8 个百分点的同时将推理成本压低约 15%。

## 局限与展望
- **依赖参考补丁与完备测试**：P2T 依赖高质量的开发者参考补丁以及可执行验证的环境，对于缺乏基准修复或无法稳定构建执行的私有仓库难以直接应用。
- **数据构建阶段算力开销**：在逆向提炼和滑动窗口搜索变异过程中涉及多次模型调用与沙箱回滚，前期离线数据构建成本相对较高。
- **未来方向**：探索无测试套件支持下的弱监督过程图构建，以及将前置图引导机制扩展至在线强化学习（RL）密集过程奖励模型中。

## 相关工作与启发
- **vs SWE-Gym / Test-Pass RS**: 传统方法只看最后补丁能否通过测试，容忍大量冗余循环且丢失失败任务。P2T 利用参考补丁逆向引导，不仅清洗了冗余步骤，还成功从难题中回收了有效监督。
- **vs SWE-Lego**: SWE-Lego 仅对工具报错的步骤进行掩码处理，未改变轨迹拓扑与探索逻辑。P2T 在数据生成端直接通过双目标优化约束轨迹长度与因果有效性。
- **vs AgentDiet / ACON**: 后者是在推理阶段通过启发式修剪上下文历史。P2T 从训练源头培养内在紧凑高效的智能体，与推理期修剪正交且兼容。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将参考补丁形式化为特权过程图以进行长程代码智能体数据构建，设计极为严谨。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖双模型、双教师、跨基准验证，包含计算量对齐与信息披露消融，论证完整。
- 写作质量: ⭐⭐⭐⭐⭐ 符号体系完备，动机与双目标机制交代清晰明了。
- 价值: ⭐⭐⭐⭐⭐ 为解决开源代码大模型长程交互中的幻觉与冗长低效痛点提供了可扩展的标准范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Process-Level Trajectory Evaluation for Environment Configuration in Software Engineering Agents](../../ICLR2026/code_intelligence/process-level_trajectory_evaluation_for_environment_configuration_in_software_en.md)
- [\[ICLR 2026\] BOAD: Discovering Hierarchical Software Engineering Agents via Bandit Optimization](../../ICLR2026/code_intelligence/boad_discovering_hierarchical_software_engineering_agents_via_bandit_optimizatio.md)
- [\[ICLR 2026\] Ambig-SWE: Interactive Agents to Overcome Underspecificity in Software Engineering](../../ICLR2026/code_intelligence/ambig-swe_interactive_agents_to_overcome_underspecificity_in_software_engineerin.md)
- [\[ACL 2026\] EET: Experience-Driven Early Termination for Cost-Efficient Software Engineering Agents](../../ACL2026/code_intelligence/eet_experience-driven_early_termination_for_cost-efficient_software_engineering_.md)

</div>

<!-- RELATED:END -->
