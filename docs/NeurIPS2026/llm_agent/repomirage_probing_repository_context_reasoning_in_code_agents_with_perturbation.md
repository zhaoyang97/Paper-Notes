---
title: >-
  [论文解读] RepoMirage: Probing Repository Context Reasoning in Code Agents with Perturbations
description: >-
  [NeurIPS 2026][LLM Agent][代码智能体] 本文提出面向代码智能体的两阶段扰动评测基准 RepoMirage，揭示当前智能体在 SWE-Bench 上的高成功率依赖局部线索而非真正的仓库级上下文推理，并提出先提取仓库结构再求解的 RepoAnchor 架构显著提升了复杂推理能力。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "代码智能体"
  - "仓库级上下文推理"
  - "语义保持扰动"
  - "探索漂移"
  - "结构脚手架"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# RepoMirage: Probing Repository Context Reasoning in Code Agents with Perturbations

**会议**: NeurIPS 2026  
**arXiv**: [2605.26177](https://arxiv.org/abs/2605.26177)  
**代码**: [https://anonymous.4open.science/r/RepoMirage](https://anonymous.4open.science/r/RepoMirage)  
**领域**: 智能体 / LLM Agent  
**关键词**: 代码智能体, 仓库级上下文推理, 语义保持扰动, 探索漂移, 结构脚手架  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/](https://papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/)  

## 一句话总结
本文提出面向代码智能体的两阶段扰动评测基准 RepoMirage，揭示当前智能体在 SWE-Bench 上的高成功率依赖局部线索而非真正的仓库级上下文推理，并提出先提取仓库结构再求解的 RepoAnchor 架构显著提升了复杂推理能力。

## 研究背景与动机
大语言模型驱动的代码智能体在近年展现出从函数级生成迈向仓库级软件工程的显著进展，在以 SWE-Bench Verified 为代表的端到端修复基准上取得了令人瞩目的解决率。然而，软件工程实践中的真实问题定位与修复通常高度依赖跨文件的系统化推理：某处模块出现的异常往往源于深层依赖中调用的约束变更，需要智能体横跨多个文件追踪调用图、解析配置依赖并协调跨文件修改。这种在多文件之间辨识任务关键信息并推理其相互关系的能力被称为仓库上下文推理（Repository Context Reasoning）。

然而，当前评测对智能体能力的衡量普遍停留在端到端补丁是否通过测试的表象上，未能隔离出真正的上下文推理能力。作者在对 SWE-Bench Verified 上成功案例的实际执行轨迹进行审计时发现，智能体的文件访问呈现出极端的局部化模式：在 GPT-5 成功修复的案例中，高达 53.8% 的任务仅检查了 1 个文件，88.0% 的任务访问文件数不超过 3 个；DeepSeek-V3.2 也有超过 55.7% 的成功案例局限在 3 个文件以内。这表明当前基准上的高分很可能源于文件名与问题描述的高度文本契合、显式 import 路径以及局部常量定义等表面线索，而非充分的跨文件结构推理。

如果直接构建新基准，往往因为引入新的环境、语言规范或任务形式而导致失败难以归因。为了在严格控制任务语义和基准可比性的前提下解耦上下文推理能力，本文引入扰动诊断范式。**核心 idea：利用语义保持的代码语法树扰动隐藏局部表面线索，通过 RepoMirage-Perturb 和 RepoMirage-Extend 两阶段评测迫使智能体进行跨文件推理，诊断出智能体在面对广阔上下文时的「探索漂移」缺陷，并证明结构优先（Structure-First）脚手架是恢复推理能力的关键。**

## 方法详解

### 整体框架
RepoMirage 基于 SWE-Bench Verified 构建，包含两个互补的诊断阶段以及一个针对性缓解框架：
1. **RepoMirage-Perturb**：在保持原有问题描述、代码语义和验证测试完全不变的前提下，通过 LibCST 对任务相关上下文实施三类语义保持扰动，消除直接表面线索，迫使智能体扩大上下文探索范围；
2. **RepoMirage-Extend**：将扰动引入的结构瓶颈显式转化为独立的四大家族任务，直接量化评估智能体在跨文件上下文重构中的推理能力；
3. **RepoAnchor**：针对智能体在广阔上下文中陷入「无序探索-无法收敛至编辑」的探索漂移现象，将流程解耦为「结构探索与文档沉淀」和「结构引导的下游求解」两个独立阶段。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["SWE-Bench Verified 原始仓库与任务"] --> B["阶段一：语义保持代码库扰动<br/>LibCST 语法树变换保持功能等价"]
    B --> C["阶段二：显式结构推理任务构建<br/>将扰动瓶颈转化为4类可自动验证目标"]
    C --> D["行为诊断：探索漂移分析<br/>转移概率量化 explore→edit 决策瓶颈"]
    D --> E["阶段三：RepoAnchor 结构优先求解<br/>两阶段解耦：探索生成 INSTRUCTION.md 引导下游编辑"]
```

### 关键设计

**1. 语义保持代码库扰动：打破局部线索以迫使跨文件探索**

为了迫使代码智能体依赖真正的上下文推理而非浅层文本匹配定位代码，本文利用 LibCST 在抽象语法树级别设计了三类严格保持功能等价性的仓库扰动。一是**依赖路径间接化（Dependency-Path Indirection）**：将目标文件中原有的显式绝对导入（如标准库或顶层模块）替换为精心构造的 4 层中继代理链（Proxy Chain），消除直观的 import 语义提示，要求智能体顺着多跳代理文件反向解析真实依赖；二是**运行时目标掩码（Runtime-Target Masking）**：将真实的目标文件重命名，并在其原路径创建同名包目录，通过 `__init__.py` 动态加载真实文件，同时在同级目录下散布具有局部扰动（如颠倒布尔条件、混淆别名）但全局文本极度相似的伪装假文件（Fake Files），迫使智能体必须区分表层文本相似与真实运行时调用的差异；三是**局部常量外部化（Local-Value Externalization）**：将目标文件内部直接定义的常量提取并分组转储至外部独立 JSON 资源文件中，并在代码中改为运行时读取与合并字典，打破单文件闭环，要求智能体在跨文件资源和业务逻辑之间建立取值映射。所有扰动均经过严格的官方 PASS_TO_PASS 和针对黄金补丁的 FAIL_TO_PASS 自动化测试检验，确保语义与可解性完全保真。

**2. 显式结构推理任务构建：将隐式瓶颈转化为独立验证目标**

端到端修复基准常因测试用例覆盖不全或搜索启发式偏差而掩盖特定的推理缺陷。RepoMirage-Extend 将上述三类扰动对应的结构瓶颈直接改写为明确的推理任务目标，并保留多文件修复场景，构成四大任务家族：
- **多文件问题修复（Multi-File Issue Resolution）**：选取官方金标准补丁跨越多个文件的实例，在扰动环境下评测智能体协调多点编辑的综合能力；
- **代理链补全（Proxy Chain Completion）**：在 4 层代理导入链中随机抹除中间某个代理文件的转发实现，智能体必须追踪调用流与上下游导出，推断并重构代理逻辑，由测试脚本导入暴露的别名验证解析正确性；
- **运行时目标识别（Runtime Target Identification）**：隐藏同名包装目录中 `__init__.py` 对真实目标文件的映射，智能体需要对比分析候选假文件并编写探针，修复 `__init__.py` 使其精确导出真实的运行时目标；
- **缺失常量恢复（Missing-Constant Recovery）**：擦除外部 JSON 键值对中的 key（仅保留 value），智能体需研读目标代码的循环、索引或运算上下文，反推各缺失 key 的语义并填回 JSON，由自动化检验器比对合并后的字典映射。

**3. 行为轨迹诊断与探索漂移量化：定位智能体的决策阻塞**

为了深入揭示模型在扰动环境下的失败机制，本文将智能体的 shell 命令操作划分为探索（Explore，合并了搜索与读取）、编辑（Edit）和测试（Test）三类状态，并定义状态转移概率：
$$p_{a\rightarrow b} = \frac{\#(a \rightarrow b)}{\sum_{s \in \mathcal{S}} \#(a \rightarrow s)}, \quad a, b \in \{\textit{explore}, \textit{edit}, \textit{test}\}$$
通过分析轨迹发现，在上下文需求增加后，智能体访问的不同文件数和首次编辑前的探索步数占比均大幅攀升。然而，探索到探索的转移概率 $p_{\textit{explore} \rightarrow \textit{explore}}$ 显著增加，而探索向编辑的转移概率 $p_{\textit{explore} \rightarrow \textit{edit}}$ 急剧下降。这种现象被称为**探索漂移（Exploration Drift）**：智能体虽然感知到了环境复杂度并扩大了文件阅读面，但由于缺乏组织长程上下文的能力，无法将观察到的分散信息转化为结构化的行动决策，最终陷入盲目重复探索而耗尽步数预算。

**4. RepoAnchor 结构优先解耦工作流：以显式脚手架终结无序探索**

基于对探索漂移的实证诊断以及「结构提示词干预能大幅恢复模型性能」的实验发现，本文提出了 RepoAnchor 原型框架。传统的智能体在单条交互轨迹中杂糅搜索、阅读、编辑与测试，容易在复杂代码库中迷失上下文。RepoAnchor 将求解过程强制解耦为两个阶段：
- **阶段一（仓库定位与结构理解）**：智能体只允许进行探索，禁止修改业务源码，其唯一产出是格式规范的 `INSTRUCTION.md` 文档，记录检查过的文件清单、各模块真实角色、跨文件运行时依赖关系以及运行时探针证据；
- **阶段二（结构引导的代码求解）**：下游编程智能体以原始任务指令和阶段一生成的 `INSTRUCTION.md` 为输入，将结构骨架作为锚点直接定位可疑文件，集中精力执行具体的逻辑修改与回归测试。这种物理隔离打破了单轨迹内的上下文过载，有效阻断了探索漂移。

## 实验关键数据

### 主实验
实验基于 mini-swe-agent 在标准 bash-only 环境下评测了 8 款前沿大模型。主实验对比了原始 SWE-Bench Verified 与 RepoMirage-Perturb 下的解决率（Resolved %）与平均访问文件数（Avg. #Files）。

| 模型 | SWE-Bench 解决率 (%) | Perturb 解决率 (%) | 相对降幅 (%) | SWE-Bench 访问文件数 | Perturb 访问文件数 | 访问倍率 |
|---|---|---|---|---|---|---|
| GPT-4.1 | 38.40 | 18.20 | -52.60% | 1.69 | 7.10 | 4.20× |
| GPT-5 | 65.00 | 49.00 | -24.61% | 2.83 | 7.04 | 2.49× |
| Gemini-3.1-Pro | 70.60 | 54.40 | -22.95% | 17.32 | 24.94 | 1.44× |
| Claude-Sonnet-4.6 | 75.20 | 63.20 | -15.96% | 2.20 | 6.76 | 3.07× |
| DeepSeek-V3.2 | 70.00 | 52.00 | -25.71% | 4.66 | 14.32 | 3.07× |
| MiniMax-M2.7 | 78.20 | 65.40 | -16.37% | 2.24 | 6.92 | 3.09× |
| Qwen3-Coder-Next | 69.20 | 42.60 | -38.44% | 4.66 | 26.90 | 5.77× |
| Qwen3.6-35B-A3B | 67.80 | 53.40 | -21.24% | 2.52 | 11.90 | 4.72× |
| **全模型平均** | **66.80** | **49.78** | **-27.00%** | **4.77** | **13.24** | **3.49×** |

在进一步显式考察上下文推理的 RepoMirage-Extend 上，各大模型能力短板更为明显，平均表现从原始基准的 66.80% 暴跌至 25.25%：

| 模型 | Multi-File (%) | Proxy Chain (%) | Runtime Target (%) | Missing Const. (%) | 平均成功率 (%) |
|---|---|---|---|---|---|
| GPT-4.1 | 2.86 | 4.17 | 3.52 | 2.78 | 3.40 |
| GPT-5 | 25.71 | 11.11 | 35.92 | 36.80 | 27.60 |
| Gemini-3.1-Pro | 14.29 | 22.22 | 43.66 | 71.53 | 41.40 |
| Claude-Sonnet-4.6 | 15.71 | 36.81 | 30.28 | 23.61 | 28.20 |
| DeepSeek-V3.2 | 20.00 | 11.80 | 59.86 | 57.64 | 39.80 |
| MiniMax-M2.7 | 22.86 | 7.64 | 26.76 | 6.25 | 14.80 |
| Qwen3-Coder-Next | 17.14 | 29.17 | 7.04 | 34.03 | 22.60 |
| Qwen3.6-35B-A3B | 24.29 | 14.58 | 19.01 | 38.89 | 24.20 |
| **任务平均** | **17.86** | **17.19** | **28.26** | **33.94** | **25.25** |

### 消融实验与干预验证
为验证扰动的有效性及结构性信息的恢复效果，论文对比了结构提示词干预（+ Structural Hints）前后模型的表现：

| 配置 | Multi-File | Proxy Chain | Runtime Target | Missing Const. | 平均成功率 (%) | 说明 |
|---|---|---|---|---|---|---|
| GPT-5 (Baseline) | 25.71 | 11.11 | 35.92 | 36.80 | 27.60 | 基础 RepoMirage-Extend |
| GPT-5 + Hints | 28.57 | 81.94 | 60.56 | 61.81 | **62.60** | 增加全局结构先验提示 |
| DeepSeek-V3.2 (Baseline) | 20.00 | 11.80 | 59.86 | 57.64 | 39.80 | 基础 RepoMirage-Extend |
| DeepSeek-V3.2 + Hints | 24.29 | 86.11 | 84.51 | 85.42 | **76.80** | 增加全局结构先验提示 |

### 关键发现
- **扰动互补性**：单项消融（Fig. 3）显示，无论仅施加依赖间接化、运行时目标掩码还是局部常量外部化，模型性能均显著下滑；而三者复合扰动下性能进一步创下新低，证明三类扰动针对了相互独立的上下文推理维度。
- **任务难度梯度**：Proxy Chain Completion 难度最高（全模型均值仅 17.19%），表明多跳符号追踪是当前 LLM Agent 的重大瓶颈；Multi-File 修复同样处于低谷（17.86%），反映跨文件多点补丁协同极具挑战性。
- **探索漂移瓶颈**：状态转移热力图证实，性能衰退并非由于智能体拒绝探索，而是因为智能体深陷 $explore \rightarrow explore$ 的无效死循环，无法将获取到的多文件片段收敛为编辑决策。
- **结构脚手架的普遍增益**：RepoAnchor 通过在执行前沉淀 `INSTRUCTION.md` 结构概要，使四大代表性模型在全任务类别上实现普适增益，在 Multi-File 任务上的提升幅度甚至超过了手工提示词。

## 亮点与洞察
- **精巧的扰动控制学**：通过 LibCST 进行语法树级语义保持变换，兼顾了严格的自动化测试保真度（PASS_TO_PASS 与 FAIL_TO_PASS）与表面线索的深度遮蔽，为大模型基准中的「虚假捷径归因」提供了标准诊断范式。
- **直击本质的探索漂移发现**：指出智能体并非「不会读代码」，而是缺乏「组织长程上下文为结构模型」的心智架构。读取 3-5 倍的文件数反而导致编辑决策瘫痪，揭示了单纯增加上下文窗口和探索步数并不能自然带来能力跃迁。
- **解耦探索与编辑的工程启示**：RepoAnchor 证明将无状态的单轨迹决策重构为「结构建图者 + 针对性修复者」的两阶段多智能体协作或流程解耦，是突破软件工程长程推理的低成本有效方案。

## 局限与展望
- **语言生态局限**：目前评测框架依赖 Python 语法树工具（LibCST）及标准动态特性，尚未覆盖具有更复杂构建系统、静态类型依赖与多阶段编译约束的语言生态（如 C/C++、Rust、Java）。
- **任务范式偏保守**：衍生任务仍围绕「修改代码满足单元测试」的问题求解框架展开，未来可扩展至代码审查（Code Review）、仓库级测试用例自主生成及大型架构重构等多样化场景。
- **两阶段调度的累积误差**：RepoAnchor 的二阶段执行高度依赖阶段一生成的 `INSTRUCTION.md` 准确度，若阶段一产生结构幻觉，可能直接误导下游编辑阶段，未来需引入双向反馈校验机制。

## 相关工作与启发
- **vs SWE-Bench / SWE-Bench Verified**: 后者主要通过真实 GitHub issue 检验端到端修复能力，但存在大量单文件、高局部线索的捷径案例；本文通过受控扰动剥离局部捷径，首次隔离出「仓库上下文推理」维度。
- **vs CodeCrash / ReCode 等代码鲁棒性评测**: 现有代码扰动基准主要聚焦于变量重命名、死代码插入等代码混淆与对抗鲁棒性；RepoMirage 将扰动作为诊断探针，重在重塑代码库宏观组织拓扑以探测上下文推理能力。
- **vs Agentless / SWE-agent**: 现有工程探索主要致力于优化单阶段交互接口或简化流程；RepoMirage 证伪了端到端纯搜索策略的泛化性，促使社区转向类似 RepoAnchor 的结构优先（Structure-First）解耦范式。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙运用语义保持扰动作为诊断探针，首次将仓库上下文推理从端到端修复指标中精准解耦。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 8 大前沿专有与开源模型，包含细粒度轨迹状态转移分析、提示词干预及 RepoAnchor 闭环验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严密清晰，动机论证层层递进，形式化定义与实证图表高度一致。
- 价值: ⭐⭐⭐⭐⭐ 为代码智能体评测与架构演进指明了告别表面局部线索、走向显式结构建图的关键方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Toward Interactive Understanding of Code APIs](https://papernotes.org/NeurIPS2026/llm_agent/toward_interactive_understanding_of_code_apis/)
- [\[EMNLP 2026\] MoCA-Agent: A Market-of-Claims Code Agent for Financial and Numerical Reasoning](https://papernotes.org/EMNLP2026/llm_agent/moca_agent_a_market_of_claims_code_agent_for_financial_and_numerical_reasoning/)
- [\[NeurIPS 2026\] From History to State: Constant-Context Skill Learning for LLM Agents](https://papernotes.org/NeurIPS2026/llm_agent/from_history_to_state_constant-context_skill_learning_for_llm_agents/)
- [\[NeurIPS 2026\] 3DCodeBench: Benchmarking Agentic Procedural 3D Modeling Via Code](3dcodebench_benchmarking_agentic_procedural_3d_modeling_via_code.md)
- [\[ICML 2026\] CoDA-Bench: Can Code Agents Handle Data-Intensive Tasks?](../../ICML2026/llm_agent/coda-bench_can_code_agents_handle_data-intensive_tasks.md)

</div>

<!-- RELATED:END -->
