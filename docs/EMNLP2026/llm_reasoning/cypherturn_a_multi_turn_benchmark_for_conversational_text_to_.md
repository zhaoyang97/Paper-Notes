---
title: >-
  [论文解读] CYPHERTURN: A Multi-Turn Benchmark for Conversational Text-to-Cypher Evaluation and the Autonomy Divergence
description: >-
  [EMNLP 2026][Reasoning][知识图谱推理] 提出了首个涵盖 721 个会话、5,927 轮查询的多轮图数据库 Text-to-Cypher 对话基准 CYPHERTURN，通过引导式与全自主双评测协议揭示了模型在多轮会话中的“自主性分流（Autonomy Divergence）”现象与错误级联瓶颈。
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "知识图谱推理"
  - "多轮对话基准"
  - "Text-to-Cypher"
  - "自主智能体评测"
  - "自主性分流"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/cypherturn_a_multi_turn_benchmark_for_conversational_text_to_/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/cypherturn_a_multi_turn_benchmark_for_conversational_text_to_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CYPHERTURN: A Multi-Turn Benchmark for Conversational Text-to-Cypher Evaluation and the Autonomy Divergence

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1186/)  
**代码**: [https://github.com/BarryQ/CypherTurn](https://github.com/BarryQ/CypherTurn)  
**领域**: 大模型推理  
**关键词**: 知识图谱推理, 多轮对话基准, Text-to-Cypher, 自主智能体评测, 自主性分流  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/cypherturn_a_multi_turn_benchmark_for_conversational_text_to_/](https://papernotes.org/EMNLP2026/llm_reasoning/cypherturn_a_multi_turn_benchmark_for_conversational_text_to_/)  

## 一句话总结
提出了首个涵盖 721 个会话、5,927 轮查询的多轮图数据库 Text-to-Cypher 对话基准 CYPHERTURN，通过引导式与全自主双评测协议揭示了模型在多轮会话中的“自主性分流（Autonomy Divergence）”现象与错误级联瓶颈。

## 研究背景与动机
知识图谱与图数据库已成为企业级分析、科学发现和复杂实体关系建模的核心基础设施。随着大语言模型交互能力的增强，基于自然语言直接将用户意图转化为声明式图查询语言 Cypher 的 Text-to-Cypher 技术获得了广泛关注。然而，纵观现有的评测基准，如规模最大的 CypherBench、ZOGRASCOPE 或 SM3-Text-to-Query，无一例外都停留在孤立的单轮（Single-Turn）查询设定下；学术界测试的是模型把一个完全自包含的问题翻译为单条 Cypher 的能力，与实际分析师探索图数据库的真实工作流产生了严重脱节。

在实际业务场景中，复杂分析任务几乎总是以多轮连贯会话展开，后一轮查询深度依赖前一轮返回的结果集。例如分析师首先查询员工人数最多的部门，继而提问“那些团队参与了哪些项目”，再追问“这些项目服务了哪些客户及对应收入”。在这类长程链式依赖中，模型不仅需要跨轮次解析隐式代词指代（如“those”、“their”），还需要在图模式中传递中间实体集合与聚合上下文。更致命的盲区在于，现有单轮基准完全掩盖了“错误级联”的破坏力：一旦模型在某一轮发生语法混淆或路径偏差，错误的预测历史就会直接污染后续所有轮次，导致整场会话迅速溃败。

此前图检索与推理领域尝试过交互式 Agent（如 Think-on-Graph、Reasoning on Graphs）或子问题拆解（如 PankRAG），但它们依然预设了孤立自包含的单一入口，未提供多轮会话的系统化评测规范。为此，亟需构建一个兼具图拓扑特异性、细粒度对话现象标注与自主状态累积的多轮基准。**核心 idea：构建首个包含 7 个拓扑特征图、13 种图原生对话现象及 721 场多轮会话的 CYPHERTURN 基准，设计引导式（Guided）与自主式（Agentic）双评测协议，量化跨轮链式依赖下的错误级联机制与自主性分流现象。**

## 方法详解
CYPHERTURN 评测框架围绕真实多轮图数据分析的链式交互需求展开，建立了一套涵盖拓扑生成、会话现象分类、角色语域仿真及双评测协议的系统。

### 整体框架
CYPHERTURN 整体评测流程涵盖知识图谱构建、多轮链式会话生成与验证，以及双协议对比评测与指标分析。系统合成构建了 7 个具有鲜明图论特征的合成知识图谱，通过 13 种对话现象与 9 种链式模式（Chain Modes）系统化约束多轮查询的依赖逻辑。在评测阶段，模型分别在提供黄金历史的 Guided Protocol 与完全自主维护上下文和动作预算的 Agentic Protocol 下与环境交互。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["7个专用合成图谱拓扑<br/>有向环/双分环/菱形汇聚/层次等"] --> B["13种图原生对话现象与9种链式模式<br/>导航/聚合/过滤/话语上下文依赖"]
    B --> C["10种用户角色与双阶段人工金标审校<br/>多语域仿真 + Neo4j执行校验(κ=0.83)"]
    C --> D["引导式与自主式双评测协议<br/>Guided(Oracle隔离) vs. Agentic(自主累积B=T×m)"]
    D --> E["五动作空间交互与自主性分流诊断<br/>EXECUTE/INSPECT/SEARCH/ASK/SUBMIT + CER分析"]
```

### 关键设计
**1. 拓扑敏感的合成知识图谱矩阵：根除先验知识泄露与覆盖图论核心难题**
现有真实世界知识图谱基准（如基于 Wikidata 的构建）容易被 LLM 预训练阶段的常识记忆所污染，无法精确剥离纯图结构推理能力。CYPHERTURN 全面采用合成实体世界，设计了 7 个代表性图论拓扑结构：Ancient Empire（带稠密数值边属性的有向环拓扑）、Ocean Kingdom（存在多条并发路径的菱形汇聚结构）、Magic Academy（包含学生-教授双重路径的双分环，引入实体消歧难点）、Arcane Archive（带有文献自环引用的递归多跳结构）、Celestial Court（任意深度的行政层级自引用结构）、Stellar Colony（树状科层叠加同级派系横向同盟关系）、Merchant Harbor（基于中心发票节点的交易中枢网络）。每个图谱专门激活属性图遍历中的特定难题，确保所有查询必须严格立足于图本身。

**2. 13 种图原生对话现象与 9 种链式模式：形式化解耦会话依赖与指代消歧**
多轮图查询面临从代词解析到复杂图运算传递的复合挑战。基准定义了 13 种跨越四大类别的对话现象：导航类（EXPAND 单跳扩展、PIVOT 排序遍历、FIRST 取首位遍历）、聚合类（AGG_AVG 平均值、AGG_MAX 最大值、AGG_SUM 求和、COUNT 势基数计算）、过滤类（VALUE_FILTER 数值阈值过滤、MULTI_COND 双条件约束、REFINE 单属性收敛、FILTER 属性存在性过滤）、话语类（CONTRAST 补集查询、TOPIC_SHIFT 话题转移）。在构造层面上，这些现象映射为 9 种链式模式（Chain Modes）。除了第一轮（None）和 TOPIC_SHIFT 为非链式依赖外，其余 7 种模式均将前一轮查询结果作为当前轮次的种子实体集，强制模型显式使用 `WHERE n.name IN $prev` 或 `WITH ... ORDER BY ... LIMIT k MATCH ...` 维持关系延续性。

**3. 10 种用户角色语域与双阶段人工验证机制：消除单调句式并确保数据可信**
真实用户的提问风格高度多样，若采用单一模板容易使模型过拟合于特定句法套路。CYPHERTURN 引入了 10 类用户角色（Persona），涵盖急性子主管（用词短促、命令式）、数据分析师（指定列名、精确排序）、新手用户（大量含糊指代）、非母语者（语法轻微瑕疵但语义可推断）、以及对抗型用户（带有怀疑与挑战口吻）等。所有问答对基于模板由 DeepSeek-V3.2 进行语域润色，并经过两名熟练掌握 Cypher 的专家双盲独立验证，严格审查意图准确性、跨轮代词唯一性及角色自然度。整体标注一致性达到 Cohen's $\kappa = 0.83$，并在 Neo4j 真实引擎上完成可执行性验证，剔除了 2.3% 的不可行候选集。

**4. Guided 与 Agentic 双评测协议：解耦原始生成技能与自主错误管理能力**
为了精准分离模型“写单轮 Cypher 的能力”与“自主排错及历史管理的能力”，设计了双交互协议。Guided Protocol 在每轮向模型提供图模式、完整的金标历史（前序 Golden NL 及 Golden Execution Results）与当前问题，单轮限制 3 次动作，作为性能理论上限。Agentic Protocol 则完全模拟真实部署环境：系统不向 Prompt 注入 Schema，模型共享总预算 $B = T \times m$（$m \in \{3, 5, 10\}$），必须通过五动作空间（`EXECUTE_CYPHER` 执行验证、`INSPECT_SCHEMA` 模式检索、`SEARCH_VALUES` 模糊属性查找、`ASK_USER` 澄清提问、`SUBMIT_ANSWER` 终局提交）自主探索图谱与管理多轮上下文；早期轮次的出错将直接污染历史并向下级联传递。

### 评估基准与实验设计
评测体系在轮次级（Turn-level）与会话级（Session-level）设立了严格的量化指标：
- **执行准确率（Execution Accuracy, EX）**：预测查询 $\hat{q}_t$ 与金标查询 $q_t$ 在图 $G$ 上的执行结果必须完全一致（包含行数据集合与列名匹配）：
  $$\text{EX}_t = \mathbf{1}[\text{exec}(\hat{q}_t, G) = \text{exec}(q_t, G)]$$
- **溯源子图 Jaccard 相似度（PSJS）**：衡量模型模式匹配所绑定的节点集合 $V(\hat{q}_t)$ 与真实集合 $V(q_t)$ 的结构重合度，诊断“找对子图但输错格式”的情况：
  $$\text{PSJS}_t = \frac{|V(\hat{q}_t) \cap V(q_t)|}{|V(\hat{q}_t) \cup V(q_t)|}$$
- **链式错误率（Chain Error Rate, CER）**：刻画错误在会话历史中的级联概率：
  $$\text{CER} = P(\text{EX}_t = 0 \mid \text{EX}_{t-1} = 0)$$
- **会话完全匹配率（Session Exact Match, SEM）**：会话中所有轮次均满足 $\text{EX} = 1$ 时才计为 1，否则为 0。

## 实验关键数据

### 主实验：引导式与自主式双协议对比
评测覆盖了 10 款前沿商业模型、2 款开源小模型及 3 款微调/专用模型。在 Guided 协议下，Claude Opus 4.7 凭借 0.647 EX 领先；但在 Agentic $\times 3$ 协议下，发生明显的头部重排（Gemini-3.1-Flash-Lite 跃居第一），揭示出“自主性分流（Autonomy Divergence）”。

| 模型类别 | 模型名称 | Guided EX | Guided PSJS | Guided CER | Guided SEM | Agentic $\times 3$ EX | Agentic CER | $\Delta\text{EX}$ |
|---|---|---|---|---|---|---|---|---|
| 前沿模型 | Claude Opus 4.7 | 0.647 | 0.846 | 0.434 | 0.046 | 0.402 | 0.712 | -0.245 |
| 前沿模型 | GPT-5.5 | 0.625 | 0.828 | 0.424 | 0.025 | 0.401 | 0.698 | -0.224 |
| 前沿模型 | Kimi-K2.5 | 0.602 | 0.819 | 0.469 | 0.028 | 0.335 | 0.749 | -0.267 |
| 前沿模型 | Gemini-3.1-Flash-Lite | 0.572 | 0.744 | 0.508 | 0.017 | 0.432 | 0.695 | -0.140 |
| 前沿模型 | Qwen3-235B | 0.513 | 0.737 | 0.466 | 0.006 | 0.199 | 0.833 | -0.314 |
| 前沿模型 | GLM-5 | 0.506 | 0.816 | 0.496 | 0.003 | 0.274 | 0.773 | -0.232 |
| 前沿模型 | DeepSeek-V3.2 | 0.506 | 0.729 | 0.474 | 0.004 | 0.204 | 0.835 | -0.302 |
| 前沿模型 | ERNIE-5.0 | 0.468 | 0.676 | 0.575 | 0.003 | 0.295 | 0.830 | -0.173 |
| 前沿模型 | MiMo-V2.5-Pro | 0.460 | 0.752 | 0.531 | 0.003 | 0.250 | 0.781 | -0.210 |
| 前沿模型 | MiniMax-M2.7 | 0.139 | 0.379 | 0.856 | 0.000 | 0.156 | 0.862 | +0.018 |
| 开源小模型 | Llama-3.1-8B | 0.291 | 0.456 | 0.764 | 0.000 | 0.137 | 0.962 | -0.154 |
| 开源小模型 | Gemma-2-9B | 0.281 | 0.475 | 0.742 | 0.000 | 0.136 | 0.948 | -0.145 |
| 专用/微调 | STRuCT-LLM-Novo | 0.526 | 0.763 | 0.506 | 0.015 | 0.333 | 0.766 | -0.193 |
| 专用/微调 | text-to-cypher-gemma | 0.261 | 0.498 | 0.759 | 0.000 | 0.143 | 0.934 | -0.118 |
| 专用/微调 | CypherRI-7B† | 0.013 | 0.283 | 0.989 | 0.000 | 0.001 | 0.999 | -0.012 |

*(注：†CypherRI-7B 因 RL 训练格式标记污染输出导致格式合规失效，不计入全局聚合均值)*

### 消融与深度分析实验
下表汇集了动作预算扩展（Scaling Action Budgets）、受控微调范式对比（Specialization Paradox）以及协议鲁棒性消融（Protocol Robustness）：

| 实验组别 | 模型/配置 | 核心指标 (EX) | 变化趋势与机制说明 |
|---|---|---|---|
| **预算缩放** | Gemini-3.1-FL ($\times 3 \to \times 5 \to \times 10$) | $0.432 \to 0.431 \to 0.430$ | 预算平原：高自律模型固定每轮 2 次动作，增量预算几乎无影响 |
| **预算缩放** | Claude Opus 4.7 ($\times 3 \to \times 5 \to \times 10$) | $0.402 \to 0.429 \to 0.424$ | 在 $\times 5$ 处见顶，并未随预算线性上升 |
| **预算缩放** | Llama-3.1-8B ($\times 3 \to \times 5 \to \times 10$) | $0.137 \to 0.203 \to 0.261$ | 小模型探索预算受限，扩展预算使准确率几乎翻倍 |
| **微调悖论** | Gemma-2-9B (Base) | Guided: 0.281, Agentic: 0.136 | 基座模型保持通用语言与指代理解能力 |
| **微调悖论** | text-to-cypher-gemma (SFT) | Guided: 0.261, Agentic: 0.143 | 单轮 SFT 损伤多轮指代，产生硬编码历史字面值列表的反模式 |
| **微调提升** | QwQ-32B (Base) | Guided: 0.395, Agentic: 0.324 | 基座推理模型 |
| **微调提升** | STRuCT-LLM-Novo (RL+CoT) | Guided: 0.526, Agentic: 0.333 | 结合跨形式 SQL/Cypher 迁移与思维链强化，大幅提升 +13.1 点 |
| **协议消融** | Agentic-PS (持久化 Schema) | Rank $\rho = 0.915$, Top-1: GPT-5.5 (0.463) | 注入持久 Schema 后 Gemini 失去首位，排名总体稳定 |
| **协议消融** | Disclosed-Horizon (显式步数) | Rank $\rho = 0.879$, Top-1: Claude (0.456) | 告知总轮数有利于长程规划模型，Gemini 降至 0.364 |
| **协议消融** | Budget-Encouraging Prompt | Rank $\rho = 0.786$, Top-1: GPT-5.5 (0.399) | 提示词强制耗尽预算导致 6/7 模型掉点，无效重试增加噪声 |

### 关键发现
- **绝对性能瓶颈与全会话正确率近乎归零**：即便是最强前沿模型 Claude Opus 4.7 在黄金引导下 EX 仅有 0.647，全会话全对（SEM）仅 4.6%（721 场仅通过 33 场）。在自主协议下，多数模型在第 9–10 轮的 CER 超过 0.83（DeepSeek-V3.2 与 Qwen3 逼近 1.0），说明多轮图逻辑是当前 LLM 的显著短板。
- **自主性分流（Autonomy Divergence）揭示错误管理是独立维度**：在 Guided 下 Claude Opus 4.7 与 GPT-5.5 稳居前二，但在 Agentic 协议下 Gemini-3.1-Flash-Lite 凭借高度节制的 `INSPECT_SCHEMA` $\to$ `SUBMIT_ANSWER` 两步走模式跃居第一（0.432），而 Qwen3 与 DeepSeek 出现灾难性下滑（$\Delta\text{EX} > -0.30$）。排序反转证明单轮或 Oracle 评测无法代表实际 Agent 部署能力。
- **单轮专用微调的“反噬悖论”**：在 Neo4j 单轮 Text2Cypher 上微调的 text-to-cypher-gemma 在 Guided 评测下（0.261）反而落后于原始基座 Gemma-2-9B（0.281）。分析表明单轮微调强化了“每次查询自包含”的先验，导致模型在多轮交互中粗暴地将前序结果硬编码为字面值列表（如 `WHERE c.name IN ['Aurelium', ...]`），丧失了图关系上下文传递能力。
- **额外预算无法弥补策略缺陷**：将动作倍数由 $\times 3$ 提高到 $\times 10$ 时，前沿模型自我限制在每轮约 2 次动作，无效重试无法定位根本错误；强制消耗预算（Budget-Encouraging）反而因随机搜索引入噪声导致准确率下降。

## 亮点与洞察
- **提出图原生多轮评测与 Autonomy Divergence 概念**：首次指出并实证量化了大模型在“生成代码”与“维持多轮执行上下文/自我排错”之间的能力解耦，为 Agentic Evaluation 建立了极具辨识度的理论抓手。
- **反直觉的极简动作策略胜出**：Gemini-3.1-Flash-Lite 展现出出色的预算韧性，其不滥用 `EXECUTE_CYPHER` 进行投机性验证，而是保持每轮严格的 Schema 探测加单次提交，避免了单轮预算爆炸（如 DeepSeek 在 T4 耗尽 13 步动作触发截断）。
- **SQL 语法污染与思维链冲突**：小模型（如 Llama-3.1-8B）在处理复杂图查询时频繁出现 `WHERE c.prop = (SELECT MAX(...) FROM ...)` 这类 SQL 子查询混入 Cypher 的严重语法混淆，凸显了图领域多轮 CoT 与跨语法对齐训练的不可替代性。

## 局限与展望
- **合成图谱缺乏真实世界脏数据噪音**：7 个知识图谱均为合成生成，缺少真实企业级图数据库中混乱的命名规范、缺失属性和非标准结构，未来需在生产级图系统上进行生态有效性验证。
- **执行准确率对列名匹配过于严苛**：当前 EX 指标要求返回表格不仅行数据完全一致，列名也必须完全吻合。部分语义等价但别名略有差异的查询被严格判为 0 分，未来应探索容忍表面变体的图语义等价指标。
- **纯英文多轮会话**：所有会话均基于英语语域生成，跨语言图查询能力尚未覆盖，特别是在中文等高上下文省略语言中的多轮代词消歧有待扩展。

## 相关工作与启发
- **vs CypherBench / ZOGRASCOPE**: 现有基准全为单轮自包含查询；CYPHERTURN 首次引入多轮会话、隐式代词链式依赖与会话级错误累积评测。
- **vs BIRD-INTERACT / MINT**: 启发于 SQL 和通用工具领域的交互式 Agent 评测，CYPHERTURN 将这一范式深度适配到图遍历与 Cypher 领域，并提出了专门针对图模式传递的 PSJS 与 CER 指标。
- **vs MTGQL**: MTGQL 面向金融图数据库且目标语言为 nGQL；CYPHERTURN 针对业界更主流的 Neo4j Cypher，提供了严密的上下文代词标注与完全自主的 Agentic 评测协议。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次填补了多轮 Text-to-Cypher 与图查询 Agentic 评测的空白，提出极具深度的“自主性分流”概念。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 15 款顶尖/开源/微调模型，跨 7 个图谱、13 种现象、3 种预算扩展及 3 种协议变体，实验数据极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，图文呼应紧密，案例分析生动剖析了模型在多轮对话中的典型错误机制。
- 价值: ⭐⭐⭐⭐⭐ 为大模型在图数据库自然语言交互及自主知识图谱推理方向确立了崭新的基准与严峻的开放挑战。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] MTR-Bench: A Comprehensive Benchmark for Multi-Turn Reasoning Evaluation](../../ACL2026/llm_reasoning/mtr-bench_a_comprehensive_benchmark_for_multi-turn_reasoning_evaluation.md)

</div>

<!-- RELATED:END -->
