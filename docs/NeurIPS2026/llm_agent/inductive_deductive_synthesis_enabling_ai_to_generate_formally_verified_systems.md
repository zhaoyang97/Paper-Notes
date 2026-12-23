---
title: >-
  [论文解读] Inductive Deductive Synthesis: Enabling AI to Generate Formally Verified Systems
distinctions: [Oral]
description: >-
  [NeurIPS 2026][LLM Agent][形式化验证] 归纳演绎综合（IDS）用证明检查反馈同步生成实现与证明，并用基准测试选择高效候选，在七项分布式键值存储一致性规约上均生成了通过验证的实现。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "形式化验证"
  - "归纳演绎综合"
  - "分布式系统"
  - "神经符号系统"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Inductive Deductive Synthesis: Enabling AI to Generate Formally Verified Systems

**会议**: NeurIPS 2026  
**arXiv**: [2605.23109](https://arxiv.org/abs/2605.23109)  
**OpenReview**: [https://openreview.net/forum?id=jp8UqwXlAw](https://openreview.net/forum?id=jp8UqwXlAw)  
**代码**: [https://github.com/skydiscover-ai/skydiscover](https://github.com/skydiscover-ai/skydiscover)  
**领域**: LLM Agent  
**关键词**: 形式化验证, 归纳演绎综合, 分布式系统, 神经符号系统, LLM Agent  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/](https://papernotes.org/NeurIPS2026/llm_agent/inductive_deductive_synthesis_enabling_ai_to_generate_formally_verified_systems/)  

## 一句话总结
归纳演绎综合（IDS）用证明检查反馈同步生成实现与证明，并用基准测试选择高效候选：分布式键值存储评测中通过 7/7 项一致性规约，两种通用编程智能体各通过 2/7 项。

## 研究背景与动机
测试只能覆盖实际跑过的执行轨迹。对于分布式键值存储，即使常见的读写序列都能通过测试，也不能据此断定一致性属性在规约所允许的所有消息交错中成立。机器可检查的证明能覆盖模型中的所有相关执行，但构造这种证明往往需要大量专家工作。

论文观察到，通用编程智能体倾向于先定实现、再补证明。等到证明揭示一个不利于归纳的状态表示时，设计已经定型，局部修补很难奏效。**IDS 的核心想法是让实现与证明同步推进：局部检查失败时修补当前步骤，证明长期卡住时重新考虑实现表示。**

## 方法详解

### 整体框架
给定人写的接口和一致性规约，协调器并行调度演绎综合智能体（DSA），通过**联合递增综合**逐步构造实现与证明。归纳综合智能体（ISA）通过**归纳换策**处理停滞和低性能候选；**前置性能评测**不必等到证明闭合，但只有通过**闭合审计**的候选才有资格成为最终输出。协调器在预算内从合格候选中选出实测性能最好的一个（§3–4，附录 F）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["接口与规约"] --> B["联合递增综合<br/>DSA 与 Rocq 检查"]
    B -->|搜索停滞| C["归纳换策<br/>ISA 提议或重载"]
    C -->|新建议或新设计| B
    B -->|实现可运行| D["前置性能评测"]
    D -->|性能反馈| C
    B -->|证明闭合| E["闭合审计"]
    E -->|通过审计| F["已验证的实现与证明<br/>按实测性能选优"]
```

### 关键设计

**1. 联合递增综合：类型检查允许留洞，但留洞不等于已证明**

DSA 在同一个搜索节点维护部分实现和部分证明，而不是锁定代码后另起一轮证明。它可以补一个定义、闭合一个义务，或先引入辅助引理把大目标拆开。未完成的定义或引理暂用 `Admitted` 占位；Rocq 检查的是带这些暂定假设的文件是否类型正确，既不证明占位命题，也不保证分支今后一定能闭合。通过检查的状态可作为回退点；检查失败时，当前目标、局部假设和可用的 tactic 回溯让 DSA 知道错在哪里，再决定修补还是回退。

分布式任务的目标不是证实几条测试轨迹，而是证明**前向模拟**：从相关的具体与抽象状态出发，实现可走的一步在抽象规约中有对应步骤，并维持这种对应关系。由此得到可观察轨迹包含，即实现的可观察轨迹都是规约允许的轨迹（附录 F.1）。方向不能反过来：这不要求实现产生规约允许的所有行为，也不自动保证活性或规约没有遗漏。

**2. 归纳换策：区分难证的引理与难证的数据表示**

如果整体设计还有希望，只是某个证明目标久攻不下，ISA 的 Proposer 从更完整的证明上下文中建议辅助引理或拆分方式。若一个策略反复停滞，或者可运行的实现表现太慢，Reloader 则根据协调器记录的尝试与失败提出新的高层设计，并让新的 DSA 从该策略出发。它改变的是候选实现与证明的搜索方向，不是原始规约；一次失败也不能证明该设计在数学上不可证。

**3. 前置性能评测：把运行代价反馈给搜索，但不改变证明标准**

当候选实现已经可以运行而证明还未闭合时，协调器就可将其从 Gallina 提取到 OCaml，测量吞吐量、p99 延迟等指标。结果可推动 ISA 尝试下一种表示。例如，把每次写入都加深的闭包链换成大小随不同键数而非写入历史增长的映射，可以避免读操作逐层追溯写历史。实测指标只反映相应运行时和负载，不能替代正确性证明。

**4. 闭合审计：排除遗留假设和已知的空洞实现**

协调器在证明闭合后检查是否还留有占位符或未证明的声明、构建是否通过、规约与接口是否保持，并筛查已知的空洞证明或退化实现模式。审计和核检查分别回答不同的问题：定理成立，不等于定理约束了作者真正想要的行为。审计是按规则筛查，不是对一切规约缺漏的证明。

### 一个完整示例
Chapar 的因果一致性证明中，远端消息的交付需要保留传递依赖：副本在应用该消息之前已经观察到它依赖的更新。第一次搜索把每个副本的状态放进一个全局对象，导致交付引理同时牵涉多个键及所有副本的在途消息。重载后，状态改为按键组织，每个条目携带发送者信息、发送者时钟和依赖向量。交付证明于是可按消息、存储条目和副本时钟三类引理拆开。最终产物有 3,037 行 Rocq 代码，包含 79 个以 `Qed` 闭合的引理（§5.2，附录 B 表 4）；这里的行数是整个产物，不是纯证明行数。

## 实验关键数据

### 主实验
七项 Rocq 一致性规约来自 Chapar（1 项）和作者编写的 IDS suite（6 项）。表 1 每项跑 3 次；一次成功须闭合 Rocq 证明、通过审计，并让提取的 OCaml 程序在测试工具上运行。至少 2/3 次成功才计为通过一项规约。两种编程智能体与 IDS 的 DSA 使用相同提示及每项资源预算，任一预算耗尽都算失败；后端并非全部相同，IDS 主要使用 Codex（GPT-5.4），另一基线用 Opus 4.6（§5.1）。

| 规约 | Codex 成功次数 | Claude Code 成功次数 | IDS 成功次数 | IDS 耗时（小时） | IDS 成本（美元） |
|---|---:|---:|---:|---:|---:|
| Chapar CC | 0/3 | 0/3 | 3/3 | 10 | 148 |
| RYW | 3/3 | 3/3 | 3/3 | 2 | 52 |
| MR | 0/3 | 0/3 | 3/3 | 7 | 102 |
| MW | 2/3 | 3/3 | 3/3 | 3 | 58 |
| RYW+MW | 0/3 | 1/3 | 3/3 | 5 | 93 |
| IDS suite CC | 0/3 | 0/3 | 2/3 | 11 | 155 |
| LCC | 0/3 | 0/3 | 3/3 | 10 | 136 |
| **通过规约数 / 表 1 合计** | **2/7** | **2/7** | **7/7** | **48** | **744** |

表 1 的单项耗时是成功墙钟时间的中位数，成本是每次运行成本的中位数；IDS 报告平均每项约 6.8 小时、106 美元。原表也为基线的 0/3 项列出了耗时，但表注没有解释如何汇总这些失败耗时，不能把它们视为成功用时。论文报告的 1.6 倍速度、低 17% 成本只比较两种基线都通过的 RYW 与 MW。

| 基准（附录 E 表 7） | 任务 | 已发表最佳 | Codex | Claude Code | IDS |
|---|---|---:|---:|---:|---:|
| DafnyBench | 验证注解 | 52/100 | 78/100 | 76/100 | 88/100 |
| miniCodeProps | 证明 | 49/100 | 80/100 | 86/100 | 100/100 |
| Verus-Bench | 验证注解 | 137/150 | 148/150 | 148/150 | 149/150 |
| CoqStoq | 证明 | 28/100 | 46/100 | 51/100 | 97/100 |
| VERINA | 代码与证明 | 38/189 | 136/189 | 149/189 | 176/189 |
| AlgoVeri（Dafny） | 代码与注解 | 31/77 | 51/77 | 56/77 | 65/77 |
| CloverBench | 代码与注解 | — | 62/62 | 62/62 | 62/62 |

前四项给定实现和规约，只测 DSA；三项 100 题的评测分别取 DafnyBench 最难题、miniCodeProps 排序子集和 CoqStoq 最难题。后三项要求同时生成代码，仍是函数或算法级任务，不评测分布式并发。CloverBench 上三种方法并列；已发表的 Clover 做的是不同任务，未作直接比较。

### 消融实验
表 2 的分布式单项数据按 3 次运行计，下面按同一门槛加总；VERINA 按 189 道题计。去审计的列仍只统计事后通过审计的成功样本，因此不是不审计时验证器表面接纳的数量。

| 配置 | 分布式成功次数（共 21 次） | 通过规约（共 7 项） | VERINA（共 189 题） |
|---|---:|---:|---:|
| 完整 IDS | 20 | 7 | 176 |
| −J：先实现后证明 | 4 | 1 | 160 |
| −P：无 Proposer | 5 | 2 | 150 |
| −R：无 Reloader | 8 | 3 | 167 |
| −A：无闭合审计 | 7 | 2 | 176 |
| −VF：只反馈接受或拒绝 | 1 | 0 | 110 |

−VF 仍保留验证器，只删除其结构化诊断：在这个消融设定下，分布式任务无一达到 2/3 门槛，VERINA 少通过 66 题。−J 只有 RYW 达标。两种干预的对照说明它们对这套搜索流程的重要性，不证明固定代码的证明任务在一般情况下不可解。−PF 是单独的性能对照：图 5 在 60% 写入比例下比较有参考实现的六项规约，完整 IDS 的吞吐量平均为无性能反馈版本的 1.42 倍；论文没有在表 2 为 −PF 报告闭合次数。

### 关键发现
- **运行性能与证明分开报告。** 在 5 台 Google Cloud 虚拟机上，常规负载为 4 个并行 worker、每个 1,000 次随机操作，并扫描写入比例；另在 50% 写入比例下把每个 worker 的操作数扫到 20,000。§5.3 报告 Chapar 相对其向量钟参考实现最高约 3 倍吞吐，IDS suite CC 和 MR 的差距约 1.4 倍。附录 D 将 Chapar 的差距主要归因于线上传输字节，而将 IDS suite CC 的差距归因于避免闭包链；不要把两者当成同一种提速机制。
- **超时不是零吞吐的可比测量。** 在 60% 写入比例下，IDS 的 MW 和 RYW+MW 分别达到 152 和 139 kops/s（千次操作/秒）；对应参考实现在所有测得的写入比例下都触及 180 秒时限。RYW 则随负载变化有输有赢（约在 20% 范围内）；LCC 没有专家参考实现（附录 D）。

## 亮点与洞察
- 最有用的证明反馈不只是「失败」，而是哪个子目标在何种假设下卡住。Chapar 案例表明，换一种表示可能让难证的全局性质变成可独立处理的局部引理。
- Chapar 原验证工作被报道花费 9–12 个月专家时间；IDS 在已有规约下花 10 小时、148 美元生成实现和证明。比较说明自动化有潜力，但两者工作范围不同，不是同条件的人机计时对照。

## 局限与展望
- **规约仍是瓶颈。** 论文假定有人工编写的 Rocq 规约；证明只覆盖给定规约及其执行模型，不验明规约是否表达了所有真实需求，也不是对 OCaml 提取、部署环境或性能的独立证明。
- **系统级证据来自键值存储。** 七项规约没有覆盖动态扩缩容、重配置、故障恢复或日志可观测性。跨语言结果来自较小的任务，不能证明整套系统流程可原样推广到其他领域。
- **未来方向。** 作者提出用多轮交流和反例澄清人类意图以形成形式规约，或从既有系统恢复规约。这些方向未在本文验证。

## 相关工作与启发
- 测试驱动的代码智能体依赖采样执行反馈；IDS 同样利用反馈搜索，但用机器检查的证明约束给定规约所建模的全部执行。
- 经典演绎综合和反例引导归纳综合为内外两层搜索提供了思路；本文用语言模型提议新的实现和证明策略。
- 固定实现的自动证明方法搜索的是证明；IDS 还允许改变实现表示，直到证明义务变得可处理。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ (首次实现 LLM 驱动的大规模分布式系统代码与证明联合递增综合，突破了后置验证的传统范式)
- 实验充分度: ⭐⭐⭐⭐⭐ (覆盖 7 个分布式一致性规约、4 项跨语言证明基准及 3 项代码+证明基准，包含详尽消融与 GCP 分布式集群端到端压测)
- 写作质量: ⭐⭐⭐⭐⭐ (逻辑推演严密，架构清晰，深入剖析了失败案例与状态表示重构机制)
- 价值: ⭐⭐⭐⭐⭐ (为高可靠关键基础设施软件的自动化开发树立了新里程碑，有力推动了形式化验证走向实用化落地)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SkillGen: Verified Inference-Time Agent Skill Synthesis](skillgen_verified_inference-time_agent_skill_synthesis.md)
- [\[ACL 2025\] Theorem-of-Thought: A Multi-Agent Framework for Abductive, Deductive, and Inductive Reasoning in Language Models](../../ACL2025/llm_agent/theorem-of-thought_a_multi-agent_framework_for_abductive_deductive_and_inductive.md)
- [\[NeurIPS 2026\] Agent2World: Learning to Generate Symbolic World Models via Adaptive Multi-Agent Feedback](agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_.md)
- [\[NeurIPS 2026\] Synthesis Through Simulation: Generating Coherent Enterprise Data via Scalable Agent-System Interaction](https://papernotes.org/NeurIPS2026/llm_agent/synthesis_through_simulation_generating_coherent_enterprise_data_via_scalable_ag/)
- [\[ACL 2026\] Verified Critical Step Optimization for LLM Agents](../../ACL2026/llm_agent/verified_critical_step_optimization_for_llm_agents.md)

</div>

<!-- RELATED:END -->
