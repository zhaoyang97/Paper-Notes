---
title: >-
  [论文解读] Workspace-Bench 1.0: Benchmarking AI Agents on Workspace Tasks with Large-Scale File Dependencies
description: >-
  [NeurIPS 2026][智能体评测] 针对真实办公环境中异构文件依赖与版本迭代痛点，本文提出了首个面向工作空间学习的大规模基准 Workspace-Bench，包含 5 种角色环境、74 种文件格式、388 项任务与 7,399 条细粒度规则，揭示了当前顶尖智能体在跨文件血缘与异构推理中的显著性能瓶颈。
tags:
  - "NeurIPS 2026"
  - "智能体评测"
  - "工作空间学习"
  - "大规模文件依赖"
  - "跨文件推理"
  - "版本血缘追踪"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Workspace-Bench 1.0: Benchmarking AI Agents on Workspace Tasks with Large-Scale File Dependencies

**会议**: NeurIPS 2026  
**arXiv**: [2605.03596](https://arxiv.org/abs/2605.03596)  
**OpenReview**: [https://openreview.net/forum?id=j6N0WCi7o1](https://openreview.net/forum?id=j6N0WCi7o1)  
**代码**: [https://github.com/OpenDataBox/Workspace-Bench](https://github.com/OpenDataBox/Workspace-Bench)  
**领域**: LLM Agent  
**关键词**: 智能体评测, 工作空间学习, 大规模文件依赖, 跨文件推理, 版本血缘追踪  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/](https://papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/)  

## 一句话总结
针对真实办公环境中异构文件依赖与版本迭代痛点，本文提出了首个面向工作空间学习的大规模基准 Workspace-Bench，包含 5 种角色环境、74 种文件格式、388 项任务与 7,399 条细粒度规则，揭示了当前顶尖智能体在跨文件血缘与异构推理中的显著性能瓶颈。

## 研究背景与动机
随着基础模型与智能体执行框架的快速迭代，AI 智能体在图形用户界面定位与多轮单点工具调用上已展现出显著能力。然而在企业真实的日常知识工作与专业业务流中，智能体的大规模落地仍面临严峻阻碍——统计显示近半数企业将高昂的推理成本视作核心瓶颈，而在 TheAgentCompany、OfficeBench 等现有基准上，顶尖智能体的任务完成率往往不足 30% 至 47%。其深层症结在于，现存评测基准普遍采用预先打包的独立文件集合或单一扁平的目录结构，将跨文件协同视为副产物，无法反映真实办公环境的复杂拓扑。

在真实的知识工作流中，员工日常接触的数字工作空间并非一尘不染的沙盒，而是经历长期业务演变形成的复杂文件生态系统：跨越数十种文件格式、包含深达数层的嵌套目录、伴随着语义冗余的历史修订版本，并在分散的文档、表格、代码与沟通记录之间交织着大量显式与隐式关联。若要撰写一份跨部门商业企划或完成权限审计，智能体必须具备「工作空间学习」（Workspace Learning）能力，即自主在庞杂文件网络中探索上下文关联、推断版本血缘演进，并聚合结果支撑证据。现存基准在此类端到端发现与依赖推理上面临严重的评测空白。

针对该挑战，本文从字节跳动飞书平台的 154 个真实办公任务场景中抽象出业务逻辑，构建了具备大规模文件依赖特性的全真工作空间基准。**核心 idea：通过构建涵盖 5 类专业角色、74 种异构文件模态与 2 万余个真实互联文件的复杂数字工作空间，围绕 6 大维度定制 388 个由文件依赖图驱动的复杂任务与 7,399 条细粒度评分规则，系统量化 AI 智能体在跨文件检索、上下文推理与版本血缘追踪上的工作空间学习能力。**

## 方法详解

### 整体框架
Workspace-Bench 构建了一个高度拟真且具备进程感知特性的端到端智能体评测基准。整个流程自上而下分为三个核心层次：首先，基于互联网企业 5 类典型岗位生成多样化的目录树并混合填充跨模态文件与衍生关系；其次，从真实办公需求抽象出 388 项具有依赖图标注的任务，并解耦为细粒度二值断言规则；最后，在评测引擎中通过工作空间级与任务级双层并行沙箱执行，配套多策略产物抽取、基于并行 BFS 的环境秒级回滚与判别智能体（Agent-as-a-Judge）打分机制。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["工作空间仿真需求<br/>5类职业角色 + 真实业务流"] --> B["自上而下双阶段工作空间构建<br/>目录骨架生成与真实/衍生数据混合填充"]
    B --> C["依赖驱动的任务定义与规则解耦<br/>388项任务 + 显式依赖图 + 7399条断言规则"]
    C --> D["双层并行沙箱调度与多策略产物抽取<br/>工作空间/任务级并行 + 路径/集中/模糊检索"]
    D --> E["并行BFS增量环境回滚<br/>哈希比对节点差异与秒级状态重置"]
    E --> F["进程感知多维度评估引擎<br/>规则通过率/任务完成率/依赖图F1评估"]
```

### 关键设计

**1. 自上而下双阶段工作空间构建：真实拓扑与异构关联混合仿真**
为打破以往基准依赖扁平、单一风格沙盒的局限，该设计建立了覆盖运营主管、物流主管、产品经理、后端研发和科研人员 5 种典型岗位的工作空间。首先依据角色职责和领域词汇生成最大深度达 8 层的树状工作空间骨架，并注入历史修订、归档目录与命名模糊等结构噪声；随后采用语义爬虫遍历获取 arXiv 论文、GitHub 代码库、技术文档与统计表格等公开真实资源，并利用大语言模型以锚定文件为底座衍生出邮件沟通纪要、设计文档及派生报告。最终由领域专家进行结构一致性与关系审查，整体工作空间沉淀 20,476 个文件（体积超 20GB），覆盖 74 种文件格式（表格占 37.5%、文档占 35.3%、代码及配置占 12.7%），文件平均父级深度为 3.7，逼真还原了真实工作区中的异构多源与版本血缘复杂性。

**2. 依赖驱动的任务定义与规则解耦：细粒度进程可判别体系**
针对以往单一任务成功率无法诊断中间决策（如误用过时版本却产出貌似合理报告）的缺陷，基准从 154 个真实场景中精选出 388 项任务，并强制为每项任务标注最小必要的文件依赖图（平均包含 4.7 个关键文件与 5.1 条依赖边）。评测不采用单模匹配，而是通过智能体流水线配合专家校验，将开放式任务需求解耦为平均每任务 19.1 条可验证的二值断言规则（总计 7,399 条规则）。这些规则严格划分为基础合规规则（占 25.0%，校验命名格式与存储路径）、结果正确规则（占 54.8%，核验数据统计、交叉推断准确性与结论完整度）与过程导向规则（占 20.2%，检验决策轨迹是否遵循了依赖约束），使评测能够同时洞悉智能体的结果交付与中间推理质量。

**3. 双层并行沙箱调度与多策略产物抽取：兼顾吞吐量与捕获召回**
大规模评测面临沙箱状态漂移与输出文件分散的工程挑战。系统构建了双层并行加速架构：在工作空间层并行调度 5 个独立角色容器，在任务层预克隆多份同构镜像沙箱池，将评测吞吐量提升至 5 倍以上。任务结束后，针对智能体可能随意落盘交付产物的问题，框架部署三向并发产物抽取策略：其一是指令级精确路径回传，要求模型在最终回复显式声明产物路径；其二是全局统一副本扫描，强制要求智能体在公共指定目录下存储副本；其三是基于元数据文件名的全沙箱模糊遍历检索。三者去重后汇聚为待检文件清单，确保评测判定绝不因输出路径偏差而发生漏检误判。

**4. 并行BFS增量环境回滚：高效低开销沙箱重置机制**
在多任务复用沙箱环境中，频繁全量销毁和克隆容器会产生极大的 I/O 负担与延迟。为此，评测框架设计了基于最大并发限制 $\text{MaxP}$ 的并行广度优先搜索（BFS）差异重置算法。系统维护标准基准工作空间快照 $S_{Root}$ 与待恢复的受控沙箱 $M_{Root}$。算法自根节点逐层遍历比对：对 $M_{Dir} \setminus S_{Dir}$ 中的多余节点执行删除，对 $S_{Dir} \setminus M_{Dir}$ 中的缺失节点从快照拷贝补充；对二者共存但内容二进制哈希不匹配的已修改节点直接覆盖替换，遇到子目录则动态加入下一层队列 $NextLayer$。这一机制避免了整机镜像重建，实现了秒级的沙箱状态无损复原与高效流转。

## 实验关键数据

### 主实验
实验在具代表性的 Workspace-Bench-Lite（100 项平衡任务子集，评测开销降低约 70%）上评测了 4 种流行智能体框架（DeepAgent、Hermes、OpenClaw、Codex）与 7 款主流大模型基座的组合，评测裁判模型统一采用 Seed-2.0-Lite。

| 智能体框架 (Harness) | 基座模型 (Backbone LLM) | 简单任务 (Easy) | 中等任务 (Medium) | 困难任务 (Hard) | 综合规则通过率 (Total %) | Pass@70 达成率 (%) |
|---|---|---|---|---|---|---|
| DeepAgent | GLM-5.1 | 59.2 | 61.9 | 60.5 | **61.0** | 45.0 |
| Hermes | GLM-5.1 | 73.9 | 57.3 | 52.1 | 57.7 | 40.0 |
| OpenClaw | GLM-5.1 | 65.7 | 56.3 | 56.3 | 57.5 | 46.0 |
| OpenClaw | Qwen-3.6-Plus | 62.0 | 59.6 | 46.3 | 55.6 | 42.0 |
| Codex | GLM-5.1 | 52.7 | 59.3 | 42.7 | 53.1 | 39.0 |
| Hermes | MiniMax-M2.7 | 58.4 | 53.9 | 48.2 | 52.6 | 37.0 |
| Hermes | Qwen-3.6-Plus | 51.8 | 50.4 | 51.3 | 50.9 | 36.0 |
| Hermes | Kimi-2.5 | 61.6 | 49.9 | 42.7 | 49.1 | 31.0 |
| Codex | GPT-5.4 | 42.9 | 51.5 | 43.4 | 47.7 | 28.0 |
| OpenClaw | GPT-5.4 | 50.6 | 52.2 | 37.6 | 47.1 | 33.0 |
| Codex | Kimi-2.5 | 58.0 | 53.5 | 30.9 | 46.9 | 30.0 |
| OpenClaw | Kimi-2.5 | 56.3 | 47.1 | 35.6 | 44.5 | 32.0 |
| Hermes | GPT-5.4 | 60.4 | 46.0 | 35.2 | 44.3 | 28.0 |
| DeepAgent | Gemini-3.1-Pro | 55.9 | 39.0 | 27.1 | 37.2 | 23.0 |
| DeepAgent | Grok-4.3 | 24.5 | 13.6 | 9.7 | 13.8 | 3.0 |
| **人类专家+工具** | **Human + Tools** | **83.1** | **80.5** | **79.2** | **80.7** | **85.0** |

### 消融实验
消融与细粒度分析评估了智能体在 6 类核心工作空间能力维度的 TCR@70 完成率，以及在不同依赖图复杂度梯级下的鲁棒性表现。

| 评估维度 / 任务复杂度 | 依赖边数量 | 平均规则通过率 (%) | 核心能力瓶颈分析 (TCR@70 表现) |
|---|---|---|---|
| 低密度依赖 (Low Edge Density) | 0–2 边 (占比 33.8%) | 51.4 | 工作空间探索 (Workspace Exploration): ~48% (工具执行扎实) |
| 中密度依赖 (Moderate Edge Density) | 3–5 边 (占比 36.9%) | 46.0 | 结果支撑文件利用 (Result-Providing): ~42% (多源初步对齐) |
| 高密度依赖 (High Edge Density) | $\ge 6$ 边 (占比 29.4%) | 35.7 | 语义内容关联理解 (Content Relations): ~35% (上下文断裂) |
| 异构文件理解 (Heterogeneous Files) | 跨 74 种格式协同 | 33.2 | 异构文件解析瓶颈 (多格式解析能力缺失, 降至 ~30%) |
| 版本血缘追踪 (Lineage Tracing) | 历史版本演进识别 | 31.8 | 版本演化认知瓶颈 (易误用陈旧版本，底座模型普遍 <25%) |

### 关键发现
- **复杂任务断崖式下跌与依赖边敏感**：随着任务难度从 Easy 上升到 Hard，所有智能体配置的平均规则通过率从 51.4% 骤降至 35.7%。当任务涉及的依赖图边数超过 6 条时，绝大部分模型由于多文件长程上下文丢失和推导链中断，表现出现严重滑坡。
- **异构多源与版本血缘构成最核心瓶颈**：在 6 大维度中，智能体在基础的工作空间探索与单点结果文件定位上表现尚可，但在「异构文件理解」与「版本血缘追踪」上通过率最低，错误分析表明内容缺失（Missing Content）与推理错误（Reasoning Error）占据失败原因的绝对主导，格式与流程错误占比微乎其微。
- **交互轮次与推理成本不对等**：高交互轮数与巨量 Token 消耗并不等价于高收益。例如 Hermes + GLM-5.1 展现出极高推理效率，以平均不足 30 轮交互即可达成超 55% 准确率；反观 DeepAgent/Hermes 与较弱模型搭配时，频繁陷入无效重试死循环，单任务消耗超过 50 轮交互与 60 万 Token，准确率却徘徊在 30%-40%。
- **人机协同展现稳健韧性**：人类专家借助工具在 Hard 任务上的表现保持在 79.2% 的高位（全任务平均 80.7%），未出现任何断崖式衰减，充分表明人类在挖掘跨文件潜在业务关系与识别版本时态上的本质认知优势。

## 亮点与洞察
- **从孤立文档问答跃迁至工作空间学习**：突破了以往基准直接提供预打包上下文的弊病，首次构建了包含 5 种角色、20,476 个真实文件的复杂工作区，评测智能体在复杂业务网络中自主发现任务与数据关联的全局能力。
- **细粒度解耦的进程感知评测框架**：为 388 项任务手工标注了最小文件依赖图与 7,399 条二值断言规则，同时兼顾产物结果、基础规范与推导过程，使中间决策失误能够被准确定位。
- **可复用的并行沙箱与增量恢复工程方案**：提出的双层并行容器调度搭配并行 BFS 哈希比对环境回滚策略，避免了沙箱测试中频繁镜像克隆带来的巨大 I/O 与时间开销，为大规模长程智能体测试提供了标准化基础设施。

## 局限与展望
- **作者承认的局限**：目前基准仍以静态本地文件系统及文档交互为主，尚未完全囊括即时通讯软件的实时动态消息流推送与跨 SaaS 平台的实时网络交互。
- **深入分析的局限**：评测裁判模型主要依赖 Seed-2.0-Lite 进行 Agent-as-a-Judge 判定，尽管有细粒度规则约束，面对超长复杂报告时仍可能存在一定的语义偏差或裁判模型固有偏见；此外，工作空间生成中的大模型合成数据在极特定专业业务逻辑上仍可能略微缺乏极端案例的多样性。
- **改进方向**：引入更具交互性的实时办公软件协同（如实时多人在线文档编辑与日历并发通知），并探究在智能体框架中融入原生图结构的拓扑记忆索引，以增强跨文件版本演进与时序推理。

## 相关工作与启发
- **vs TheAgentCompany & OfficeBench**: 后者虽然引入了操作系统与办公应用操作，但文件类型大多小于 10-20 种，文件系统结构单一且往往围绕单文件独立完成；Workspace-Bench 覆盖 74 种格式、多角色深层嵌套拓扑，并明确构建了文件依赖图以评估多文件协同与版本血缘。
- **vs SWE-bench**: SWE-bench 聚焦于纯软件工程代码仓库的代码修改与单测验证；Workspace-Bench 则面向涵盖文档、表格、配置、演示稿和研发在内的泛知识工作空间，强调异构数据之间的业务逻辑对齐与跨模态推理。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出并评测工作空间学习与大规模文件依赖，跳脱出孤立工具调用的传统范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 大框架与 7 大基座的 15 种组合，包含人类基线对比、6 大能力维度消融、成本效率与细粒度错误类型分析。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定清晰有力，五阶段工作空间演化理论层层递进，统计图表详实严谨。
- 价值: ⭐⭐⭐⭐⭐ 为推动大模型智能体从单点玩具迈向真实高价值企业办公环境提供了至关重要的基准指南与工程支撑。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Political Neutrality as Balanced Approval: A Large-Scale Human Evaluation of AI Responses](https://papernotes.org/NeurIPS2026/llm_evaluation/political_neutrality_as_balanced_approval_a_large-scale_human_evaluation_of_ai_r/)
- [\[NeurIPS 2026\] WorldCoder-Bench: Benchmarking Physically Grounded 3D World Synthesis](../code_intelligence/worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis.md)
- [\[NeurIPS 2026\] Strategic Decision Support for AI Agents](https://papernotes.org/NeurIPS2026/llm_agent/strategic_decision_support_for_ai_agents/)
- [\[NeurIPS 2026\] RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy](../others/ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy.md)
- [\[NeurIPS 2026\] RT-J: Large-Scale Pretraining of Relational Transformers for Context-Efficient Predictions](https://papernotes.org/NeurIPS2026/graph_learning/rt_j_large_scale_pretraining_of_relational_transformers_for_context_eff/)

</div>

<!-- RELATED:END -->
