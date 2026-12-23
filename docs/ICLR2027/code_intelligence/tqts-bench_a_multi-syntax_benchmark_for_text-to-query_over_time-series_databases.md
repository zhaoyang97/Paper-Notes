---
title: >-
  [论文解读] TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases
description: >-
  [ICLR 2027][代码智能][时间序列数据库] 本文提出面向时间序列数据库（TSDB）的多语法自然语言转查询基准 **TQTS-Bench**，涵盖 97 个真实运行态 TSDB、23 种异构查询语法、22 个应用领域与 6,125 条经双人交叉验证的问答对，系统评测表明当前最强闭源模型 Claude-Opus-5 的执行准确率仅为 48.98%，远低于人类专家的 87.34%。
tags:
  - "ICLR 2027"
  - "代码智能"
  - "时间序列数据库"
  - "Text-to-Query"
  - "多语法基准"
  - "大语言模型评测"
  - "时序查询意图"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases

**会议**: ICLR 2027  
**arXiv**: [2609.34783](https://arxiv.org/abs/2609.34783)  
**OpenReview**: [https://openreview.net/forum?id=OADdTIfM0m](https://openreview.net/forum?id=OADdTIfM0m)  
**代码**: [https://anonymous.4open.science/r/TQTS-Bench-00CD](https://anonymous.4open.science/r/TQTS-Bench-00CD)  
**领域**: 代码智能  
**关键词**: 时间序列数据库, Text-to-Query, 多语法基准, 大语言模型评测, 时序查询意图  
**网页版**: [https://papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/](https://papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/)  

## 一句话总结
本文提出面向时间序列数据库（TSDB）的多语法自然语言转查询基准 **TQTS-Bench**，涵盖 97 个真实运行态 TSDB、23 种异构查询语法、22 个应用领域与 6,125 条经双人交叉验证的问答对，系统评测表明当前最强闭源模型 Claude-Opus-5 的执行准确率仅为 48.98%，远低于人类专家的 87.34%。

## 研究背景与动机
大语言模型（LLM）在关系型数据库（RDB）的自然语言转查询（Text-to-SQL）任务上已取得显著进展，在 Spider 与 BIRD 等基准上不断逼近人类水平。然而在物联网（IoT）、智能运维（AIOps）与云服务监控等高频连续数据场景中，广泛部署的是专门的时间序列数据库（TSDB）。面向 TSDB 的自然语言转查询（TQTS）虽然已有 PromCopilot、TEFD 等初步探索，却缺乏像 Spider 或 BIRD 那样全面、可横向对比的统一评测基准，导致学界难以判断现有 LLM 与 Text-to-SQL 方法在真实时序查询场景中的真实能力边界。

之所以不能简单把关系型数据库基准迁移到 TSDB，根本原因在于两者在语法、领域与意图三个维度上存在结构性鸿沟。首先，关系型数据库共享统一的 SQL 语法体系，不同引擎之间仅存在轻量方言差异；而 TSDB 的查询语法高度异构，例如 InfluxDB 的 Flux 采用管道流式变换，Prometheus 的 PromQL 依赖嵌套函数与区间向量表达式，即便是类 SQL 的 QuestDB 也引入了大量时序专用算子。其次，RDB 基准主要覆盖金融、医疗、教育等通用业务表，极少涉及高频写入、海量标签与长上下文模式（Schema）的 IoT 与云原生监控场景。最后，RDB 查询多聚焦于过滤、排序和普通聚合等时间无关操作，而 TSDB 查询的核心在于窗口重采样、时序变化分析、事件时间定位及多序列关系分析等时间敏感意图。

在此背景下，作者结合 DB-Engines 时序数据库榜单、真实公开数据与领域专家协作，设计了一套人机协同的可视化标注与双人交叉验证工作流，从底层运行态数据库到评测协议全面重构时序查询基准。**核心 idea：构建首个覆盖多语法、全领域与多类时序意图的真实运行态 TSDB 自然语言转查询基准 TQTS-Bench，通过“异构实库实例化 + 九类查询意图驱动 + 双人独立编写与仲裁验证 + 格式无关执行评测”，系统揭示当前 LLM 在语法异构性、时序意图理解与超长模式链接上的核心瓶颈。**

## 方法详解

### 整体框架
TQTS-Bench 的核心任务定义为：给定自然语言问题、数据库模式（Schema）与目标 TSDB 及其场景上下文，生成一条可在目标 TSDB 中直接执行并准确返回所需数据的查询语句。整套基准的构建与评测流程自上而下分为四个核心环节：先从真实数据源筛选并实例化多语法运行态 TSDB 与定制上下文，再从种子问答中提炼统一的九类查询意图体系，随后依托可视化分析工具开展人机协同生成与双人交叉验证产出 6,125 条高质量问答对，最终在适配 TSDB 输出特征的执行准确率（EX）协议下对前沿 LLM 与 Text-to-Query 方法开展多维度评测与诊断分析。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DB-Engines 榜单与公开数据源<br/>427 候选数据集 + 1,405 种子 QA"] --> B["多语法实库构建与上下文定制<br/>筛选 97 个实库 / 23 种语法 / 41.68 GB"]
    A --> C["面向时序分析的九类查询意图体系<br/>4 类时序专属意图 + 5 类通用意图"]
    B --> D["人机协同构建与双人交叉验证流水线<br/>LLM 生成 → 双人独立重写执行 → 仲裁修订"]
    C --> D
    D -->|验证通过 6,125 条 QA| E["适配时序异构输出的执行准确率评测协议<br/>按意图数分级 + 格式归一化 EX 判定"]
    E --> F["前沿 LLM / RDB 与 TSDB 方法评测与错误归因"]
```

### 关键设计

**1. 多语法实库构建与上下文定制：打破“单语法 CSV 模拟”的失真评测**

现有许多 Text-to-Query 数据集仅以静态 CSV 文件分发或绑定单一引擎（如仅限 PromQL 或 Flux），既无法反映真实 TSDB 的执行语义，也难以检验跨语法泛化能力。作者依据 DB-Engines 时序数据库排行榜并兼顾开源可访问性（排除需商业许可的 kdb+ 等引擎），选取了 23 个主流 TSDB 管理系统（如 InfluxDB OSS v2、Prometheus、TimescaleDB、DolphinDB、QuestDB、Apache Druid、TDengine、Apache IoTDB 等），从官网、托管平台与真实业务导出渠道收集了 427 个候选数据集，经人工按数据真实性与模式复杂度严格筛选后保留 97 个代表性数据集，并将其真实导入对应 TSDB 引擎中运行，总数据规模达 41.68 GB，横跨 22 个应用领域。

与关系型数据库统一的表-列结构不同，这 97 个实库涵盖了 7 类截然不同的逻辑模式组织形态：关系表、时间-维度-指标表、带标签时序表、Measurement 组织结构、Metric-Label 序列、设备树（Device Tree）与属性图（Property Graph）。同时，为防止脱离业务背景导致问题失真，作者为每个 TSDB 编写了定制化上下文（例如为 Prometheus 监控库明确基准时间点与 Kubernetes 节点、Pod、Loki、PostgreSQL 等遥测业务背景），使生成与评测都锚定在真实的工程分析需求上。

**2. 面向时序分析的九类查询意图体系：建立跨语法的统一语义抽象**

由于 23 种 TSDB 语法在表达范式上差异巨大（管道流式、嵌套函数式、扩展 SQL 式并存），若直接按语法模板构造题目，极易陷入表面语法拼凑而忽略真实时序分析需求。为此，作者从官方文档、社区论坛与技术博客搜集了 1,405 条种子问答对，联合领域专家系统归纳出 9 类代表性查询意图作为跨引擎的统一语义骨架，其中包含 4 类时间敏感意图（I1 窗口聚合与重采样、I2 时序变化分析、I3 时间定位、I4 多序列关系分析）与 5 类时间无关意图（I5 条件过滤、I6 统计计算、I7 排序与排名、I8 元数据查询、I9 领域知识依赖，如金融领域的 15 分钟 OHLC 价格）。

真实查询往往由单一意图或多种意图复合而成。这种语法无关的意图体系不仅让不同 TSDB 能在同一语义维度上构造复杂组合问题，也为后续按意图组合数量划分题目难度、统计模型在时间推理上的短板提供了细粒度的分析坐标。

**3. 人机协同构建与双人交叉验证流水线：确保大规模多语法问答的语义与执行双正确**

在多语法 TSDB 环境中，“查询能成功执行”远不等于“查询语义正确”，而纯人工从零编写 6,000 余条跨 23 种语法的查询又成本极高。作者为此开发了专用可视化分析标注工具，围绕答案正确性（R1）、问题自然清晰度（R2）与意图及上下文一致性（R3）三项质量原则，构建了两阶段人机协同流程：在生成阶段，向 LLM（如 GPT-5.6-Sol）输入目标意图组合、模式与定制上下文生成候选问题，经标注员审核并润色意图对齐后，再由 LLM 生成候选查询构成待验证问答对。

在验证阶段，每条待验证问答对都会进入严格的双盲交叉验证流程：系统向两名标注员隐藏候选答案与彼此解法，要求两人分别依据问题、模式和上下文在交互编辑器中独立手写并执行查询。仅当两人独立执行结果均与候选答案一致且确认问题可解时，该条目才被接收；凡出现结果分歧、表述模糊或信息缺失，均自动升级至仲裁员（Adjudicator），由仲裁员比对双方查询与执行证据后修订问答并触发下一轮验证或终审定稿。整个过程累计投入超过 600 小时人工、执行 30,774 次查询（平均每条 QA 耗时约 6 分钟、执行 5 次），最终沉淀出 6,125 条高质量问答对。

**4. 适配时序异构输出的执行准确率评测协议：消除格式差异带来的假阴性误判**

在评测设计上，作者从难度分级与结果比对两方面针对 TSDB 特性进行了改造。首先，由于不同语法表达同一逻辑的词元长度差异悬殊（例如 Flux 与 SQL 表达同一窗口逻辑的篇幅相差数倍），传统按金标准查询长度划分难度不再适用，因此改为按问题包含的查询意图数量分级：1–3 个意图为简单（31.72%）、4–5 个为中等（44.33%）、6–9 个为困难（23.95%），直接刻画组合推理复杂度。

其次，沿用并扩展了 Spider 2.0 的执行准确率（Execution Accuracy, EX）思路。在 TSDB 中，两条语义完全等价的查询常因是否调用 `pivot` 等格式重塑算子而返回行列排布不同的结果表，若直接按列集合严格匹配会产生大量假阴性。TQTS-Bench 在 EX 判定中引入了面向时序输出的格式归一化转换策略（Match Policy），在比对金标准列之前先对等价结构做规范化转换，从而在避免引入假阳性的前提下更准确地衡量查询的语义正确性。

## 实验关键数据

### 主实验
作者在 TQTS-Bench 上系统评测了 4 个主流开源 LLM、3 个闭源前沿 LLM、5 个代表性关系型数据库 Text-to-SQL 方法以及 1 个代表性 TSDB 方法 PromCopilot（所有 RDB/TSDB 专用方法统一使用 GPT-4o-mini 作为底座以控制变量），并在随机抽样的 10% 子集上通过同款可视化工具测得人类专家基线（标 `*`）。

| 类别 | 方法 / 模型 | Easy EX (%) | Medium EX (%) | Hard EX (%) | Overall EX (%) |
|------|-------------|-------------|---------------|-------------|----------------|
| 人类基线 | Human performance* | 95.71 | 85.52 | 81.94 | 87.34 |
| 开源模型 | Qwen3.8-Flash | 43.75 | 20.07 | 17.79 | 27.04 |
| 开源模型 | DeepSeek-V4-Pro | 39.89 | 15.87 | 11.79 | 22.51 |
| 开源模型 | GLM-5.3-Flash | 54.30 | 28.88 | 19.15 | 34.61 |
| 开源模型 | Kimi-K3 | 58.26 | 37.24 | 34.08 | 43.15 |
| 闭源模型 | GPT-6-Sol | 62.74 | 40.63 | 35.38 | 46.38 |
| 闭源模型 | **Claude-Opus-5** | 62.79 | **42.91** | **41.92** | **48.98** |
| 闭源模型 | Gemini-3.7-Flash | **63.25** | 37.68 | 32.92 | 44.65 |
| RDB 方法 | DeepEye-SQL | 14.82 | 1.92 | 1.16 | 5.83 |
| RDB 方法 | OpenSearch-SQL | 16.37 | 1.84 | 1.09 | 6.27 |
| RDB 方法 | RSL-SQL | 11.99 | 1.33 | 0.95 | 4.62 |
| RDB 方法 | DAIL-SQL | 1.34 | 0.26 | 0.00 | 0.54 |
| RDB 方法 | DIN-SQL | 12.25 | 2.17 | 1.23 | 5.14 |
| TSDB 方法 | PromCopilot | 1.80 | 0.22 | 0.07 | 0.69 |

### 消融实验
为剥离问题本身难度与异构查询语法的影响，作者在错误分析中筛选出“仅存在语法错误”的失败样本，保持原问题完全不变，将其底层 TSDB 与模式按 BIRD 格式转换为标准关系型数据库（如 SQLite）并人工标注等价 SQL 金标准，测试模型在消除多语法障碍后的表现，并与代表性 RDB 基准横向对比：

| 评测设置 / 基准 | 目标查询语法 | EX (%) | 说明 |
|-----------------|--------------|--------|------|
| Original（纯语法错误子集） | 异构 TSDB 语法 | 0.00 | 原多语法环境下的失败案例 |
| w/ conversion（转为 RDB） | 标准 SQL | 32.21 | 同问题转写为 SQL 后显著回升 |
| BIRD（参考基线） | 标准 SQL | 56.91 | 通用关系型数据库基准 |
| Spider 2.0-lite（参考基线） | 标准 SQL | 22.94 | 企业级复杂关系型数据库基准 |

此外，作者对 DeepSeek-V4-Pro 随机抽样的 600 条样本进行了人工错误归因（单条样本可同时包含多类错误），并单独检验了 PromCopilot 的跨域泛化能力：

| 诊断维度 | 细分类别 | 占比 / EX | 典型表现与诱因 |
|----------|----------|-----------|----------------|
| 错误类型分布 | 查询语法错误 | 75.29% | 结构错误 42.50%（算子顺序错误等）+ 函数/关键字误用 32.79% |
| 错误类型分布 | 意图理解错误 | 61.43% | 时序意图占意图错误的 65.41%（I1–I4 分别为 26.31%/25.19%/7.52%/6.39%） |
| 错误类型分布 | 模式链接错误 | 17.09% | 错例平均 Schema 长达 381k tokens（其余错例仅 115k tokens） |
| TSDB 方法跨域 | PromCopilot（目标域） | 3.03% EX | 仅限云服务与 AIOps 预设场景 |
| TSDB 方法跨域 | PromCopilot（非目标域） | 0.00% EX | 知识图谱与 Prompt 强绑定 Kubernetes/Prometheus |

### 关键发现
- **前沿 LLM 与人类仍存在近 38 个百分点的巨大鸿沟**：综合表现最好的 Claude-Opus-5 总体 EX 仅为 48.98%（在 Medium 和 Hard 难度全面领先，Gemini-3.7-Flash 在 Easy 上略高至 63.25%），开源最强模型 Kimi-K3 为 43.15%，均远落后于人类专家的 87.34%，且随着意图数量增加，模型准确率急剧下滑。
- **现有 RDB 与 TSDB 专用方法几乎全面失效**：在 BIRD 上表现优异的 DeepEye-SQL 跌至 5.83% EX，其余 RDB 方法均低于 6.3%，根本原因在于其 Prompt 与多阶段纠错流程强绑定 SQL 语法（甚至在要求生成 PromQL 时直接输出 SQL）；而针对 Prometheus 设计的 PromCopilot 总体 EX 仅 0.69%，离开云原生/AIOps 目标域后直接归零（0.00%），暴露出极差的跨引擎与跨域泛化性。
- **异构语法缺失是首要瓶颈，而非问题语义不可解**：将纯语法错误样本转为标准 SQL 后，模型 EX 从 0.00% 跃升至 32.21%（甚至高于 Spider 2.0-lite 的 22.94%）。附录案例进一步显示，模型可以正确写出长达 766 个 token 的复杂 SQL，却无法正确写出仅 255 个 token 的等价 Flux 查询，说明预训练语料中非主流 TSDB 语法知识严重匮乏。
- **时序意图理解与超长模式链接构成另外两大障碍**：意图错误中有 65.41% 落在窗口重采样、变化分析等时序专属意图上；而模式链接错误集中爆发在超大规模 Schema 样本（平均 381k tokens vs. 其他错例 115k tokens），叠加长上下文“中间迷失（lost-in-the-middle）”与 tag/field 混淆，导致检索与映射频繁出错。

## 亮点与洞察
- **真实运行态多引擎环境 + 格式归一化 EX 评测**：不同于用静态 CSV 或单一 SQLite 模拟的捷径，作者真正部署了 23 套 TSDB 引擎与 97 个实库（41.68 GB），并针对 `pivot` 等时序结果形态差异设计了转换比对策略，这种“真引擎执行 + 语义等价容错”的评测范式可直接迁移到图数据库（Cypher/Gremlin）或日志检索引擎（KQL/SPL）的 Text-to-Query 基准构建中。
- **语法无关的九类意图抽象与双盲仲裁标注**：先从 1,405 条真实社区种子问答抽取出 4 类时序专属意图与 5 类通用意图，再借助可视化标注界面强制两名标注员盲写验证并引入仲裁员闭环，既解决了跨 23 种语法的难度统一标定问题，又把“能跑通但答错题”的噪声压到最低。
- **极具说服力的“TSDB 转 SQL”控制变量消融**：通过保持问题不变仅将底层数据库转为 SQLite 的对照实验，直接证明了性能塌缩的主因在于异构查询语法掌握不足而非自然语言理解失败，为后续研究指明了检索增强语法文档、多语法微调与跨语法中间表示（IR）等明确突破口。

## 局限与展望
- **基座不对称带来的方法对比偏差**：表 1 中 5 个 RDB 方法与 PromCopilot 均统一采用 GPT-4o-mini 作为底座，而直接评测的开源/闭源模型均为更新一代的前沿模型（如 Claude-Opus-5、GPT-6-Sol、Kimi-K3），缺少“相同前沿底座下的 RDB/TSDB 框架对比”以及 GPT-4o-mini 自身的零样本基线，使得框架本身损耗与底座代差在一定程度上耦合。
- **错误分析仅基于单一弱模型展开**：第 4.3 节的 600 条错误归因和第 4.4 节的语法转换消融均选取了整体得分最低的开源模型之一 DeepSeek-V4-Pro（22.51% EX），虽然能充分暴露失败模式，但最强闭源模型 Claude-Opus-5（48.98% EX）在语法错误、时序意图与超长 Schema 链接上的错误比例分布可能有所不同。
- **未覆盖商业闭源引擎与多轮交互纠错**：因许可限制排除了 kdb+ 等金融高频领域重要商业 TSDB；同时当前评测聚焦单轮生成（含超长上下文从头部截断的设定），尚未系统考察具备执行反馈、文档检索（RAG）与多轮调试能力的 Agent 式 TQTS 方案。
- **改进方向**：后续工作可在 TQTS-Bench 上探索语法无关的时序中间表示（Temporal IR）再编译至目标方言、结合官方语法手册的按需检索增强、面向 7 类非统一 TSDB 模式的专用 Schema Pruning/Linking 模块，以及基于执行器反馈的多轮自我修复 Agent。

## 相关工作与启发
- **vs Spider / BIRD / Spider 2.0**：这三类经典基准推动了关系型数据库 Text-to-SQL 的快速发展，涵盖跨领域泛化、外部知识与企业级复杂工作流，但均建立在统一 SQL 语法与时间无关业务表之上；TQTS-Bench 首次将评测维度拓展到 23 种高度异构的 TSDB 语法、高频时序领域与 4 类时序专属意图，填补了非关系型时序查询的评测空白。
- **vs TEFD / PromCopilot**：二者分别针对 InfluxDB（Flux）与 Prometheus（PromQL，偏重云原生/AIOps）提出了专门的 TSDB 查询基准或方法，但受限于单一语法与特定领域；TQTS-Bench 通过覆盖 23 种语法与 22 个应用领域，暴露出专用方法在跨语法与跨域迁移时的严重退化问题，为构建通用 TQTS 系统提供了更严苛的试金石。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次构建覆盖 23 种异构查询语法与 97 个真实运行态 TSDB 的大规模 Text-to-Query 基准，意图分类与格式归一化评测设计扎实。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖多代前沿开源/闭源 LLM、RDB/TSDB 专用方法与人类基线，配合 600 例细粒度错误归因及 TSDB-to-SQL 消融，若能补齐同底座框架对照与强模型错误分析会更完善。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰、层次分明，三维度差异剖析、标注工具细节与典型错误案例呈现直观易懂。
- 价值: ⭐⭐⭐⭐⭐ 精准切中真实工业场景（IoT/AIOps/云监控）中 LLM 时序数据查询的空白，对多语法代码生成、长上下文模式链接与数据库 Agent 研究具有很高推动价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Database Context Compression for Text-to-SQL on Real-World Large Databases](database_context_compression_for_text-to-sql_on_real-world_large_databases.md)
- [\[ACL 2025\] CoCo-Bench: A Comprehensive Code Benchmark for Multi-task Large Language Model Evaluation](../../ACL2025/code_intelligence/coco-bench_a_comprehensive_code_benchmark_for_multi-task_large_language_model_ev.md)
- [\[ICLR 2027\] DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis](datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis.md)
- [\[ACL 2025\] FEA-Bench: A Benchmark for Evaluating Repository-Level Code Generation for Feature Implementation](../../ACL2025/code_intelligence/feabench_repo_code_gen.md)
- [\[ICLR 2027\] Understanding Scattered Forest Search: A Version-Space Perspective on Multi-Turn Program Correction](understanding_scattered_forest_search_a_version-space_perspective_on_multi-turn_.md)

</div>

<!-- RELATED:END -->
