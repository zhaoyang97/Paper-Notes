---
title: >-
  [论文解读] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?
description: >-
  [ICLR 2027][LLM Agent][自演化智能体] 本文提出统一流式评测框架 AgentStream，在 Isolated、Sequential 和 Interleaved 三种测试时任务流场景下，对 5 类自演化方法与 3 个前沿模型在 6 个智能体基准上做组合评测，揭示了自演化收益受模型能力门控且非单调、场景与方法架构强交互的核心规律。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "自演化智能体"
  - "流式任务评测"
  - "测试时学习"
  - "跨领域迁移"
  - "智能体基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?

**会议**: ICLR 2027  
**arXiv**: [2608.00155](https://arxiv.org/abs/2608.00155)  
**OpenReview**: [https://openreview.net/forum?id=GGUmZybpbd](https://openreview.net/forum?id=GGUmZybpbd)  
**领域**: LLM Agent  
**关键词**: 自演化智能体, 流式任务评测, 测试时学习, 跨领域迁移, 智能体基准  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/](https://papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/)  

## 一句话总结
本文提出统一流式评测框架 AgentStream，在 Isolated、Sequential 和 Interleaved 三种测试时任务流场景下，对 5 类自演化方法与 3 个前沿模型在 6 个智能体基准上做组合评测，揭示了自演化收益受模型能力门控且非单调、场景与方法架构强交互的核心规律。

## 研究背景与动机
大语言模型智能体正从静态的一次性部署系统转向能够在部署期间持续从自身交互经验中学习的自演化（self-evolving）架构。根据更新对象的不同，现有方法分别演化提示上下文（如 ACE）、结构化记忆（如 A-Mem、ReasoningBank）、可复用技能库（如 AutoSkill）或包含系统提示、技能与记忆的整体脚手架（Harness）。然而，绝大多数智能体基准和自演化研究仍停留在独立任务评测范式：每条任务孤立求解，跨任务之间不保留任何演化状态。即便少数工作（如 StreamBench、Evo-Memory）引入了流式评测，也只在单一基准内测试单一演化组件，无法回答一个更现实的问题：当智能体面对跨领域、无明确领域边界且缺乏真实标签监督的连续任务流时，这些在孤立设定下报告的收益究竟还能否保持？

此前缺少此类系统评测，一方面在于不同智能体基准的交互协议、工具接口与评测管线高度异构，难以放进同一条任务流中统一调度；另一方面，模型能力、演化方法架构与任务流结构三者强烈耦合，若不同时控制这三个维度，就无法分清性能提升或退化究竟源于基座模型本身、演化组件设计，还是任务流的跨域干扰。随着统一智能体交互基础设施（如 Exgentic）和新一代前沿推理模型的成熟，在受控的测试时流式环境下对这三维因素进行全因子解耦分析才成为可能。

本文由此设计了 AgentStream，将 6 个异构智能体基准组织成可配置的测试时任务流，并在无地面真值标签的条件下，从任务流结构、演化方法架构和基座模型能力三个正交维度展开系统评测。**核心 idea：构建统一的可配置测试时任务流评测框架，通过 Isolated、Sequential、Interleaved 三种流式场景与多模型、多演化组件的组合实验，解耦模型能力、演化机制与流式结构对自演化收益的联合影响。**

## 方法详解

### 整体框架
AgentStream 将多个异构智能体基准统一封装到基于 Exgentic 的测试时学习（test-time learning）闭环中。任务以流 $\mathcal{Q}=\{q_1,\ldots,q_N\}$ 的形式逐条到达，智能体在完成当前任务前无法看到后续任务，也无法获得任何真实标签；它依托基座模型和当前演化状态完成多步工具交互并给出最终解答，随后仅依据执行结果与自我反思等内在反馈更新演化状态，再进入下一条任务。

为了解耦不同任务流结构带来的领域内积累与跨领域干扰效应，AgentStream 在统一测试时闭环之上配置了三种流式场景（Isolated、Sequential、Interleaved），并与 5 类覆盖上下文、记忆、技能和整体脚手架的自演化方法及 3 个前沿模型构成三维组合评测矩阵，通过相对无演化基线的演化增益 $\Delta$ 与行为/成本诊断剖析自演化的适用边界。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["6 个异构智能体基准<br/>(各采样 50 条任务)"] --> B["三种流式场景编排<br/>Isolated / Sequential / Interleaved"]
    B --> C["无监督测试时演化闭环<br/>多步交互 -> 自反思更新状态"]
    C -->|经验耦合方式| D["五类自演化方法对比<br/>上下文集成 vs 外部检索"]
    D --> E["三维组合评测与诊断<br/>演化增益 Delta / 成本 / 状态动态"]
```

### 关键设计

**1. 无监督测试时演化闭环与演化增益度量：在无真实标签条件下量化自演化净收益**

真实部署中智能体无法在每条任务结束后拿到标准答案，因此 AgentStream 严格限定测试时无监督设定：演化状态初始化为空，每处理一条任务时，智能体基于当前演化状态完成多步动作-观测交互并输出解答，再由方法自带的反思模块根据完整轨迹和自生成反馈更新演化状态。整个过程只依赖环境执行反馈与模型自我评估，避免引入测试集标签泄漏。

为了剥离基座模型本身强弱的干扰、直接衡量自演化带来的净收益，论文将演化增益定义为有演化状态时的性能减去同一模型在空状态下的 Vanilla 基线性能：

$$\Delta = \mathrm{Perf}(\mathcal{M}, \mathcal{Q}, S) - \mathrm{Perf}(\mathcal{M}, \mathcal{Q}, \varnothing)$$

其中 $\Delta > 0$ 表示经验积累带来正向迁移，$\Delta < 0$ 则意味着历史经验引入了负向干扰。所有评测在 3 个随机种子下进行，随机打乱全局到达顺序的同时保持同一基准内部任务的相对出现顺序一致，以确保不同流式场景之间的可比性。

**2. 三种流式场景编排：解耦领域内学习、顺序迁移与混合流抗干扰能力**

现有流式评测多局限于单一基准，无法区分「域内经验积累」与「跨域干扰抑制」。AgentStream 将 6 个基准（AppWorld、BFCL、BrowseComp-Plus、HLE、SWE-bench Verified、Tau2）组织成三种结构截然不同的任务流，用来分别隔离不同部署挑战。

在 **Isolated** 场景中，每个基准分配独立智能体与独立演化状态，完全排除跨领域影响，纯粹度量域内自演化效率；在 **Sequential** 场景中，单个智能体按固定顺序（AppWorld → BFCL → BrowseComp+ → HLE → SWE → Tau2）依次处理 6 个基准并在跨基准边界保留演化状态，专门检验顺序课程下的前向迁移与旧领域经验残留问题；在 **Interleaved** 场景中，来自全部 6 个基准的任务被打散混排进同一条流中并共享单一演化状态，迫使智能体在无明确领域边界、任务多样性最大的条件下筛选相关经验并抑制无关干扰。

**3. 五类自演化方法对比：按经验与执行上下文的耦合紧密度划分架构谱系**

已有研究各自在不同基准上汇报效果，难以横向比较究竟该演化哪类组件。AgentStream 在统一框架下适配了覆盖四大演化对象的五种代表方法：以结构化提示条目演化上下文的 **ACE**、联合维护系统提示/技能/记忆的 **Harness**、基于 Zettelkasten 索引链接组织动态记忆的 **A-Mem**、同时从成功与失败轨迹中提炼推理策略的 **ReasoningBank**，以及执行技能提取、精炼与版本维护的 **AutoSkill**。所有检索类方法统一使用 `all-MiniLM-L6-v2` 作为文本嵌入模型，并将基准所需的裁判模型与用户模拟器统一为 GPT-5.4。

更重要的是，论文按「经验与执行上下文的绑定方式」将这五类方法抽象为两大谱系：**上下文集成型（context-integrated）**（ACE、Harness）直接把演化出的策略折叠进系统提示或常驻上下文，在单域任务流中能形成精准指导，但跨域混排时容易产生提示污染；**外部检索型（retrieval-based）**（A-Mem、ReasoningBank、AutoSkill）将经验存入外部库，仅按当前任务检索注入相关条目，天然具备过滤无关领域噪声的门控作用。

**4. 三维组合评测与诊断：从准确率、推理成本到演化状态动态的全方位刻画**

仅看平均准确率容易掩盖自演化在部署中的真实代价与内在机制差异。AgentStream 将 3 个前沿模型（GPT-5.4-medium、Gemini 3.1 Pro-medium、Claude Opus 4.7-high）、5 种自演化方法与 3 种流式场景做全组合评测（共 45 组配置，每组 3 个随机种子，单次流覆盖 6 基准 × 50 任务 = 300 任务）。

除各基准准确率、胜过 Vanilla 的正向率与 Top-1 胜率外，框架还联合追踪单任务 API 成本、平均交互步数变化，以及演化状态的累积规模与更新动态（例如 ACE 条目数、ReasoningBank 记忆条数、Harness 技能新增/编辑次数与提示/记忆字符数）。这使得分析不仅能回答「谁得分更高」，还能解释为什么同一方法在不同模型上呈现截然相反的成本与收益曲线。

## 实验关键数据

### 主实验
下表汇总了 3 个模型 × 5 种自演化方法在三种流式场景下的 6 基准平均准确率（%，3 种子均值，来源：Table 1 / Table 4 / Table 6）：

| 模型 | Vanilla 基线 | 方法 | Isolated | Sequential | Interleaved | 三场景均值 |
|------|-------------|------|----------|------------|-------------|-----------|
| GPT-5.4 | 45.8 | ACE | **47.1** | 44.5 | 42.4 | 44.6 |
| GPT-5.4 | 45.8 | A-Mem | 47.7 | 48.3 | **50.4** | **48.8** |
| GPT-5.4 | 45.8 | ReasoningBank | 44.2 | 44.4 | **45.4** | 44.7 |
| GPT-5.4 | 45.8 | AutoSkill | 42.8 | 43.7 | **43.9** | 43.5 |
| GPT-5.4 | 45.8 | Harness | **45.6** | 44.2 | 43.7 | 44.5 |
| Gemini 3.1 Pro | 56.6 | ACE | 59.1 | **62.0** | 58.3 | **59.8** |
| Gemini 3.1 Pro | 56.6 | A-Mem | **58.7** | 57.0 | 57.8 | 57.8 |
| Gemini 3.1 Pro | 56.6 | ReasoningBank | 58.9 | 59.0 | **60.1** | 59.4 |
| Gemini 3.1 Pro | 56.6 | AutoSkill | 58.6 | 58.5 | **59.1** | 58.8 |
| Gemini 3.1 Pro | 56.6 | Harness | **61.2** | 56.4 | 59.8 | 59.2 |
| Claude Opus 4.7 | 63.9 | ACE | **67.0** | 66.6 | 61.9 | 65.2 |
| Claude Opus 4.7 | 63.9 | A-Mem | 65.8 | **66.1** | 64.8 | **65.6** |
| Claude Opus 4.7 | 63.9 | ReasoningBank | 65.6 | 64.3 | **66.1** | 65.3 |
| Claude Opus 4.7 | 63.9 | AutoSkill | 64.7 | 64.6 | **65.4** | 64.9 |
| Claude Opus 4.7 | 63.9 | Harness | 65.3 | 63.1 | **65.8** | 64.7 |

（注：Table 1 中 GPT-5.4 + A-Mem Isolated 为 47.7、Claude + ReasoningBank Isolated 为 65.6、Claude + Harness Isolated 为 65.3，Table 6 四舍五入汇总中对应显示为 47.6、65.5、65.2；上表按 Table 1 原始值列示。）

### 消融实验
本文为多维组合评测，通过沿场景、模型、方法维度边际聚合开展受控因子分析。下表汇总了各流式场景总体表现（Table 2）以及不同方法架构在三种场景下的平均演化增益（Table 5，%）：

| 分析维度 / 配置 | Isolated | Sequential | Interleaved | 说明 |
|----------------|----------|------------|-------------|------|
| 全配置正向率 (> Vanilla) | **34/45 (75.6%)** | 28/45 (62.2%) | 28/45 (62.2%) | Isolated 可靠性最高 |
| 全配置平均增益 $\Delta$ | **+1.37 ± 0.80** | +0.75 ± 0.48 | +0.90 ± 0.34 | Interleaved 优于且稳于 Sequential |
| 全配置 Top-1 胜率 | **38%** | 29% | 33% | 15 组配对中 Interleaved 10:5 胜 Sequential |
| ACE（上下文集成） | **+2.28** | +2.26 | -1.26 | 单域最优，混排时因提示污染大幅掉点 |
| Harness（上下文集成） | **+1.91** | -0.86 | +1.01 | 同样偏爱 Isolated，顺序切换易受损 |
| A-Mem（外部检索） | +1.93 | +1.71 | **+2.22** | 跨模型混排增益最高，但 GPT-5.4 成本达 5.77× |
| ReasoningBank（外部检索） | +0.78 | +0.46 | **+1.79** | 唯一在三模型均具竞争力且降本稳健的方法 |
| AutoSkill（外部检索） | -0.07 | +0.19 | **+0.72** | 在混排流中表现最佳（7/9 配置高于 Isolated） |

按模型维度的平均演化增益（Table 3）进一步显示：GPT-5.4 在三种场景下平均增益均为负（Isolated -0.35%、Sequential -0.78%、Interleaved -0.62%，仅 4/15 配置超过基线）；Gemini 3.1 Pro 在 14/15 配置上为正（+2.71% / +1.98% / +2.41%，均值 +2.37%）；Claude Opus 4.7 在 13/15 配置上为正（+1.75% / +1.05% / +0.90%，均值 +1.23%）。

### 关键发现
- **Isolated 最稳健，但 Interleaved 反超 Sequential**：直觉上完全打散的 Interleaved 跨域干扰最大、应该最难，但实证上其平均增益（+0.90% vs +0.75%）、标准差（0.34 vs 0.48）以及 15 组两两对比（10 胜 5 负）均优于 Sequential，说明混排流的多样性比顺序切换更能抑制过拟合到单一旧领域。
- **自演化收益受模型能力门控，且随模型变强呈非单调变化**：在 Exgentic 评测设定下基线最弱的 GPT-5.4（45.8%）在多数方法下出现负迁移，因为低解题率导致经验库充斥失败轨迹、无法形成正反馈闭环；而跨过门槛后，中等强度的 Gemini 3.1 Pro（基线 56.6%）平均增益（+2.37%）反而显著高于最强的 Claude Opus 4.7（基线 63.9%，增益 +1.23%），且在 Interleaved 下两者增益差扩大至 1.51%，说明仍有提升空间的较强模型更能从跨域经验中获益。
- **方法敏感度随模型变强而收敛，但最优方法不可跨模型迁移**：最弱模型 GPT-5.4 上最优与最差方法差距达 5.3%（48.8% vs 43.5%），Gemini 缩至 2.0%，Claude 仅剩 0.9%。但最优方法随模型剧烈反转：A-Mem 在 GPT-5.4 上居首却在 Gemini 上垫底，ACE 在 Gemini 上最强但在另两个模型仅排第三，只有 ReasoningBank 在三个模型上均保持稳定竞争力。
- **方法与场景存在清晰的结构匹配**：上下文集成型方法（ACE、Harness）在 Isolated 表现最好，但 ACE 在 Interleaved 下从 +2.28% 暴跌至 -1.26%；外部检索型方法（A-Mem、ReasoningBank、AutoSkill）全部在 Interleaved 达到峰值，检索门控既过滤了无关领域干扰，又借助任务多样性沉淀出更泛化的经验。
- **自演化未必更贵，成本收益高度依赖模型与更新行为**：在 Gemini 3.1 Pro 上，ReasoningBank、Harness、AutoSkill、A-Mem 四种方法反而通过减少平均交互步数把单任务成本降到基线的 64%–84%（ReasoningBank 仅 64% 成本即获 +2.3% 增益）；但在 GPT-5.4 上除 ReasoningBank（92%）外普遍涨价，A-Mem 虽带来 +3.2% 增益却消耗 577% 基线成本。状态诊断（Appendix B）还发现三模型演化风格迥异：GPT-5.4 偏向只增不改（Harness 300 题仅编辑技能 5 次），Gemini 偏向精炼紧凑（仅 209 条 ACE 规则，集中更新提示与记忆），Claude 则高频精修技能库（96% 修订率，编辑技能 460 次）。

## 亮点与洞察
- **用「经验-上下文耦合紧密度」统一解释方法与场景的交互**：论文没有停留在罗列 45 组跑分，而是把五类异构演化方法提炼为「上下文集成 vs 外部检索」这一本质分化轴，精准解释了为何 ACE 在单域最强、混排骤降，而检索类方法反而在混排流中登顶。
- **揭示「能力门控 + 非单调收益」的自演化规律**：既有研究常默认自演化对任意模型都正向有效，本文首次在统一受控实验中证明存在能力阈值（弱模型会因失败轨迹污染产生负迁移），且中等能力强模型比顶级强模型吃到的红利更大。
- **将成本与演化状态动力学纳入评测维度**：把单任务花费、交互步数缩减以及技能/记忆的增删改动态结合分析，发现强模型上的自演化能够实现「提分又降本」，为工程落地提供了比单一准确率更有价值的选型依据。
- **可直接迁移的部署选型指南**：在实际构建自演化智能体时，应先验证基座模型是否越过正向自举门槛；单域重复工作流优先选用上下文集成型（如 ACE），开放跨域任务流优先选用外部检索型（如 ReasoningBank），并针对目标基座模型单独选型而非照搬其他模型的最优方案。

## 局限与展望
- **模型能力排序受限于特定脚手架与评测子集**：作者明确指出，文中对三款模型强弱的判断基于 Exgentic 框架及所选 6 个基准的特定子集（如 GPT-5.4 在 HLE 仅 2.0%，而 Gemini 达 52.0%），更换脚手架、提示模板或基准组合可能改变相对排序与门控阈值。
- **任务流长度与基准覆盖仍有限**：每基准仅采样 50 条任务（单次全流 300 条），且 Sequential 仅测试了单一固定顺序（AppWorld → BFCL → BrowseComp+ → HLE → SWE → Tau2），未能考察不同课程顺序、超长周期（数千任务）记忆膨胀或概念漂移下的长期稳定性。
- **成本与状态分析覆盖不完整**：Appendix A 的成本分析仅基于单次运行且只覆盖了 GPT-5.4 与 Gemini 3.1 Pro，缺少 Claude Opus 4.7 的成本对照；此外外部检索方法统一使用较小的 `all-MiniLM-L6-v2` 嵌入模型，未探讨更强检索器是否会进一步放大检索类方法的优势。
- **改进方向**：未来可探索自适应混合架构——在域内阶段动态折叠高频策略进上下文、在检测到领域切换时回退到检索门控，并引入轨迹质量过滤或置信度门控机制，以缓解弱模型因失败经验污染引发的负迁移。

## 相关工作与启发
- **vs StreamBench / Evo-Memory**：前两者虽开启了智能体流式评测，但局限于单一基准流和单一演化组件（主要是记忆）；AgentStream 将评测扩展到 6 个异构基准的三种跨领域流式结构，并横跨上下文、记忆、技能与整体脚手架四类组件做组合解耦。
- **vs ACE / ReasoningBank / A-Mem / AutoSkill**：这些代表性方法各自在独立或单域基准上验证了自演化潜力；AgentStream 将它们置于同一无监督测试时流式协议下公平对比，揭示了没有任何单一方法通吃所有模型与流式场景，且架构优劣高度依赖任务流跨域结构。
- **vs Misevolution 等自演化风险分析**：先前工作定性或局部指出自演化可能发生退化（misevolution）；本文通过三模型 × 五方法 × 三场景的大规模受控实验，把负迁移发生的条件定量锚定到「模型能力门控」和「上下文集成方法遭遇跨域混排」两类具体机制上。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将多基准异构流式场景、多类演化组件与多前沿模型纳入统一受控框架，提出的架构分化轴与能力门控洞察清晰有力。
- 实验充分度: ⭐⭐⭐⭐☆ 45 组配置 × 3 种子 × 300 任务的组合规模扎实，兼顾成本与演化状态动力学诊断，但 Sequential 仅测单一顺序且成本分析缺少 Claude。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定明确、图表与分析层层递进、结论克制且对局限交代诚实。
- 价值: ⭐⭐⭐⭐⭐ 对自演化智能体的基准设计、模型选型和线上部署具有直接指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?](servelearnbench_how_well_can_agents_self-improve_from_serving_experience.md)
- [\[NeurIPS 2026\] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](../../NeurIPS2026/llm_agent/skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks.md)
- [\[ICLR 2027\] My Fault: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning](my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)

</div>

<!-- RELATED:END -->
