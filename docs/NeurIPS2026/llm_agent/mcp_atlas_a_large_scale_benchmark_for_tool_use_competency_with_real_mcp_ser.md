---
title: >-
  [论文解读] MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers
description: >-
  [NeurIPS 2026][LLM Agent][模型上下文协议] 针对现有大模型工具调用基准在跨服务编排、真实服务端复杂性和评价客观性上的缺失，本文提出了包含 1,000 个任务、跨 36 个生产级真实 MCP 服务与 220 个工具的大规模基准 MCP-Atlas，采用解耦执行轨迹的原子事实断言评分与 11 类细粒度诊断分类学，揭示了前沿智能体 63.3% 的失败源于认知层而非工具调用层。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "模型上下文协议"
  - "工具调用评测"
  - "智能体基准测试"
  - "真实服务器沙箱"
  - "细粒度错误诊断"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers

**会议**: NeurIPS 2026  
**arXiv**: [2602.00933](https://arxiv.org/abs/2602.00933)  
**代码**: [https://github.com/scaleapi/mcp-atlas](https://github.com/scaleapi/mcp-atlas)  
**领域**: LLM Agent  
**关键词**: 模型上下文协议, 工具调用评测, 智能体基准测试, 真实服务器沙箱, 细粒度错误诊断  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/](https://papernotes.org/NeurIPS2026/llm_agent/mcp_atlas_a_large_scale_benchmark_for_tool_use_competency_with_real_mcp_ser/)  

## 一句话总结
针对现有大模型工具调用基准在跨服务编排、真实服务端复杂性和评价客观性上的缺失，本文提出了包含 1,000 个任务、跨 36 个生产级真实 MCP 服务与 220 个工具的大规模基准 MCP-Atlas，采用解耦执行轨迹的原子事实断言评分与 11 类细粒度诊断分类学，揭示了前沿智能体 63.3% 的失败源于认知层而非工具调用层。

## 研究背景与动机
随着大语言模型（LLM）从被动应答走向主动规划与环境交互，智能体（Agent）调用外部工具完成复杂开放任务已成为核心部署范式。模型上下文协议（Model Context Protocol, MCP）迅速确立为统一的工具发现、模式定义与参数调用的行业标准。然而，如何可信、全面且客观地评测智能体在 MCP 环境下的真实能力，依然面临严峻的学术与工程挑战。

现有评测工作在真实性与评测严谨性之间存在持久的妥协。一方面，早期的工具基准（如 MCP-Universe、Toolathlon）虽然引入了确定性的程序化验证，但受限于昂贵的手工构建与专用验证脚本，规模通常不足 250 个任务，难以支撑高置信度的统计对比；另一方面，力求扩大规模的基准（如 MCPEval、MCP-Bench）则高度依赖合成数据生成或端到端的大模型主观评判（LLM-as-a-judge），前者牺牲了自然度与真实缺陷，后者则极易受到回答冗长度和文风偏好的干扰，且多数方案采用静态 Mock 桩或单服务独立环境，完全规避了真实世界中的多服务依赖、网络分页、速率限制与动态干扰工具。

针对这一困境，本文旨在构建一个兼顾真实服务生态、大规模专家任务与可复现客观评分的标准基准。**核心 idea：基于 36 个生产级真实 MCP 服务构建 1,000 个全流程自然语言任务，通过引入语义干扰工具评测真实工具发现能力，并以独立于具体调用轨迹的原子事实断言（Claim-level）打分与 11 类行为故障诊断体系，彻底解耦解题目标与执行路径。**

## 方法详解

### 整体框架
MCP-Atlas 构建于 36 个完全容器化、引脚固定的生产级 MCP 服务之上，涵盖基础通用、生产力办公、编程工程、数据分析及金融分析 5 大应用范畴，暴露 220 个真实可用工具。其评估与诊断流程主要包含四个核心环节：任务与环境配置装配、无工具泄露的自然语言交互、基于原子断言的多法官解耦评分，以及后验的 11 类故障模式归因分析。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["自然语言用户意图<br/>(单轮提示词，无任何工具名泄露)"] --> B["沙箱化真实服务环境装配<br/>(36个生产级容器 + 语义干扰工具注入)"]
    B --> C["跨服务工具链发现与交互执行<br/>(98.6%跨多服务依赖，100次调用预算)"]
    C --> D["原子事实断言判别评分<br/>(解耦工具轨迹，多法官三值打分)"]
    D -->|覆盖率 < 0.75 任务| E["11类归因诊断分类学<br/>(工具调用失效 4 类 vs 认知决策失效 7 类)"]
    D -->|覆盖率 ≥ 0.75 任务| F["评测通过 (Pass)"]
```

### 关键设计

**1. 沙箱化真实服务生态与未知工具干扰注入：逼近生产级真实调用复杂度**

针对传统基准依赖合成桩（Mock）导致错误模式被过度净化的缺陷，MCP-Atlas 选取了 36 个真实社区与厂商 MCP 服务，所有服务均打包为带文件系统沙箱与出站网络白名单的 Docker 容器，在任务执行间重置以杜绝状态污染。更关键的是，针对现实部署中智能体面临的海量工具环境，评测为每个任务配置了 6 至 37 个候选工具（平均 15.2 个），其中仅 2 至 8 个为真实验收所需工具（平均 4.1 个），其余 11.1 个均为从语义相近领域精心挑选的高混淆度干扰工具（Distractors）。提示词完全采用自然语言，绝不透露任何服务器、工具或参数名称，迫使模型必须自主依据任务语义识别相关接口，且 98.6% 的任务需要跨两个及以上服务协同编排（51.7% 跨 2 个，38.2% 跨 3 个，8.7% 跨 4 个及以上）。

**2. 解耦轨迹的原子事实断言评分：以结果为中心包容多样化解题路径**

传统基准常强制对比模型的工具调用序列与人工标注的标准轨迹，一旦模型采取合理但不同的工具链路或参数分解便会被误判失败。MCP-Atlas 引入了解耦轨迹的原子事实断言（Claim-level）评分机制。每个任务平均定义 4.7 条（覆盖 1 至 23 条）必须由工具真实输出支撑的独立原子事实断言。评估法官针对模型的最终文本回答逐条进行判定，给出完全满足（1.0 分）、部分满足（0.5 分）或未满足（0.0 分），并对数值比较允许 5% 的工程近似浮动或 ±1 个百分点。任务整体覆盖率由各断言得分均值决定：
$$\text{Coverage}(T) = \frac{1}{|C_T|} \sum_{c \in C_T} s(c)$$
在基准主分析中，任务判定通过的标准为 $\text{Coverage}(T) \ge 0.75$。参考轨迹仅用于前期人工可解性验证与后期故障归因，绝不参与及格判定，确保了多样化有效工具调用策略获得公正赋分。

**3. 11类层次化诊断分类学：精准剥离工具层缺陷与认知层瓶颈**

为了从失败中提取具可解释性的算法洞察，MCP-Atlas 制定了一套覆盖 11 种行为模式的层次化诊断体系，划分为两大族类：工具调用失效族（Tool-call family，包含参数格式错误 malformed_call、错误工具选择 wrong_tool、未调用工具 no_tool_use、错误恢复失败 err_recovery）以及认知决策失效族（Cognitive family，包含任务误解 task_misunderstanding、错误综合 faulty_synthesis、响应解析错误 response_misparsing、过早终止 early_termination、幻觉事实 hallucinated_fact、逻辑推理错误 logical_error、约束违背 constraint_violation）。当模型在某任务上的断言覆盖率低于 0.75 时，系统调用诊断提示词，结合已验证的参考轨迹与模型全轨迹记录，由评估模型定位主要根因，揭示出模型到底是在环境交互界面受阻，还是在信息整合阶段崩溃。

**4. 5层质量保障与双盲公开/私有数据集切分：维护基准公信力与防泄漏**

每个任务平均耗费 4.6 小时的人工专家开发与校验成本，经过五层质量控制流程：专家手动执行参考轨迹打通、领域专家可解性与正确性复核、提示词工具泄露二次审查、大模型断言完整性与轨迹一致性校验，以及随机抽样人工复审。全量 1,000 个任务按严格保持领域和复杂度平衡的策略切分为 500 个任务的公开数据集与 500 个任务的保留私有数据集。公开子集开放完整提示词、工具环境、原子断言及黄金参考轨迹供社区复现与调试，私有子集常态化保留用于监测模型数据泄露与排行榜防刷审计。

### 一个完整示例
以公开切分中的一道实际跨服务联合查询任务为例：
- **用户提示词**：“我正在研究广告有效性相关的论文，并想与我们自己的在线广告数据库数据进行对比。有一篇 2024 年由 Jane Castleman 撰写的关于广告控制有效性的论文，你能帮我获取它的摘要吗？据我所知该文提到了广告地域性（locality）。为此我还想请教你：在 2015 至 2023 年期间启动的活动中，我们互动率（engagement rate）最高的广告活动的开始日期及其投放地域是什么？”
- **候选工具环境**：共启用 15 个工具，包含 3 个真实验收工具（`arxiv_search_papers`、`notion_API-post-search`、`notion_API-post-database-query`）以及 12 个干扰工具（如 Notion 页面检索、网页抓取、内存图谱读取、Slack 频道列表及消息搜索、Whois 域名查询等）。
- **参考执行轨迹**：
  1. 调用 `arxiv_search_papers(query="jane castleman ad locality 2024")` 检索目标论文元数据与摘要文本；
  2. 调用 `notion_API-post-search(query="advertising")` 定位相关广告数据库 ID；
  3. 调用 `notion_API-post-database-query(database_id="21b97551-...")` 查询满足 2015-2023 年启动周期的所有广告活动记录，并在工具返回集中排序互动率；
- **原子事实断言列表**：
    - C1: 存在一篇 2024 年 Jane Castleman 所著题为《Why am I Still Seeing This...》的论文；
    - C2: 该论文摘要内容包含指定的 Meta AI 广告定位机制阐述；
    - C3: 存在 3 场并列最高互动率的广告活动，数值均为 15%；
    - C4: 这 3 场最高互动率广告活动的开始日期分别为 2022-06-24、2019-09-20 和 2017-09-09；
    - C5: 对应广告活动的投放地域分别为 National、International 和 International。
- **评判逻辑**：模型最终答案只要准确阐述了以上 5 项事实，即便采取了不同的数据库翻页或先查数据库再查论文的倒序步骤，均能获得满分 1.0 的全量覆盖通过。

## 实验关键数据

### 主实验
在由 Gemini 3.1 Pro Preview 作为主法官的统一测试环境下，对来自 6 家供应商的 20 款主流前沿模型进行全量 1,000 任务评测（Pass@0.75），呈现出明显的三层梯队格局。

| 模型 | 提供方/类别 | Pass@0.50 (%) | Pass@0.75 (%) [主指标] | Pass@0.90 (%) | 平均覆盖率 | 任务耗时 (s) |
|---|---|---|---|---|---|---|
| **Muse Spark** | Meta | 89.6 | **82.2** | 71.2 | 0.862 | 121 |
| **Claude Opus 4.7** | Anthropic | 89.5 | **79.1** | 63.2 | 0.838 | 71 |
| **Gemini 3.1 Pro Preview** | Google | 90.6 | **78.2** | 61.8 | 0.839 | 92 |
| **Claude Opus 4.6** | Anthropic | 88.6 | 76.8 | 61.1 | 0.827 | 78 |
| **GLM-5.1** | 开源 (Zhipu) | 88.5 | 75.6 | 59.0 | 0.818 | 149 |
| **GPT-5.5** | OpenAI | 90.2 | 75.3 | 56.4 | 0.821 | 115 |
| **GPT-5.4** | OpenAI | 87.2 | 70.6 | 48.9 | 0.785 | 130 |
| **Gemini 3 Pro Preview** | Google | 85.9 | 70.3 | 52.7 | 0.790 | 50 |
| **Claude Opus 4.5** | Anthropic | 82.4 | 69.8 | 53.9 | 0.769 | 49 |
| **Claude Sonnet 4.6** | Anthropic | 84.1 | 69.5 | 55.0 | 0.780 | 66 |
| **GPT-5.2** | OpenAI | 81.4 | 67.6 | 50.6 | 0.755 | 98 |
| **Kimi K2.5** | Moonshot | 78.6 | 64.4 | 47.9 | 0.725 | 108 |
| **Gemini 3 Flash Preview** | Google | 78.2 | 62.0 | 47.5 | 0.720 | 58 |
| **Claude Sonnet 4.5** | Anthropic | 75.7 | 59.5 | 45.0 | 0.697 | 62 |
| **GLM-4.7** | 开源 (Zhipu) | 74.1 | 58.1 | 43.7 | 0.685 | 42 |
| **Gemini 3.1 Flash Lite** | Google | 75.1 | 57.1 | 40.2 | 0.686 | 51 |
| **GPT-5.4 Mini** | OpenAI | 76.8 | 56.7 | 36.4 | 0.682 | 135 |
| **GPT-5.1** | OpenAI | 66.6 | 50.1 | 35.3 | 0.615 | 84 |
| **o3 Pro** | OpenAI | 58.4 | 44.5 | 31.6 | 0.542 | 194 |
| **Claude Haiku 4.5** | Anthropic | 55.8 | 40.2 | 27.1 | 0.517 | 27 |

### 错误归因诊断分析
基于约 6,900 次失败轨迹的诊断分析显示，全行业智能体的失败中 63.3% 归因于认知层失效，仅 36.7% 归因于底层工具调用失效。

| 模型类型/代表模型 | 工具失效占比 (%) | 格式参数错误 (%) | 误选工具 (%) | 未调用工具 (%) | 错误恢复失败 (%) | 认知失效占比 (%) | 任务误解 (%) | 错误综合 (%) | 过早终止 (%) |
|---|---|---|---|---|---|---|---|---|---|
| **全模型总体均值** | 36.7 | 6.9 | 9.0 | 10.5 | 10.3 | 63.3 | 15.1 | 12.0 | 18.7 |
| **Muse Spark** | 27.1 | 5.2 | 8.9 | 1.8 | 11.1 | 72.9 | 17.2 | 16.9 | 11.4 |
| **Claude Opus 4.7** | 34.6 | 11.8 | 1.7 | 9.1 | 12.0 | 65.4 | 13.9 | 25.0 | 3.8 |
| **Claude Opus 4.6** | 28.5 | 9.0 | 11.7 | 4.4 | 3.4 | 71.5 | 14.0 | 8.7 | 36.3 |
| **Gemini 3.1 Pro Prev.**| 27.9 | 9.5 | 11.2 | 1.6 | 5.6 | 72.1 | 13.7 | 7.2 | 42.8 |
| **GPT-5.5** | 33.2 | 11.6 | 4.0 | 13.0 | 4.6 | 66.8 | 23.4 | 19.8 | 3.6 |
| **GPT-5.4** | 23.9 | 6.1 | 10.0 | 3.0 | 4.8 | 76.1 | 15.0 | 11.2 | 41.4 |
| **GLM-5.1** | 37.3 | 13.9 | 3.4 | 9.2 | 10.8 | 62.7 | 15.5 | 22.5 | 3.8 |
| **o3 Pro** | 57.6 | 3.9 | 6.6 | 40.1 | 6.9 | 42.4 | 9.0 | 4.5 | 17.2 |
| **Claude Haiku 4.5** | 46.7 | 5.7 | 9.6 | 25.7 | 5.7 | 53.3 | 10.2 | 8.0 | 17.0 |

### 关键发现
- **认知失效取代接口调用成为主要瓶颈**：随着模型规模和基础指令跟随能力的跃升，工具格式错误和参数类型不匹配已大幅降低，63.3% 的失败发生在智能体成功获取到工具返回内容之后。
- **前沿模型的分水岭演进**：在上一代前沿模型中（如 Gemini 3.1 Pro Preview、GPT-5.4、Claude Opus 4.6），高达 36% 至 43% 的失败表现为“过早终止（Early Termination）”——即智能体在仅收集到部分断言证据后便草率提交最终答复；而在最新一代前沿模型中（如 Claude Opus 4.7 与 GPT-5.5），过早终止率被压缩至不足 4%，但失败模式全面转移至“错误综合（Faulty Synthesis）”（分别攀升至 25.0% 和 19.8%），即智能体持有了充足的工具返回结果，却在信息聚合、交叉验证与计算总结时发生混淆。
- **推理模型的策略失配现象**：在数理和代码基准上表现抢眼的推理模型 o3 Pro 在工具使用基准中严重遇冷（44.5% 及格率，平均耗时高达 194 秒垫底），其失败任务中有 40.1% 根本未触发任何工具调用（No Tool Use），反映出依赖内部思维链推理的模型在面对必须借助外部事实的工具型任务时存在严重的先验决策策略失配。
- **开源模型的重大突破**：开源模型 GLM-5.1 取得了 75.6% 的高分，不仅超越了部分同代闭源商业模型，更在统计置信区间内与顶级闭源梯队持平，打破了以往在长链条复杂工具调用中闭源模型绝对垄断的局面。
- **法官打分与公私切分鲁棒性**：三大独立法官（Gemini 3.1 Pro、GPT-5.4、Opus 4.6）的跨法官分值极差仅为 2.1 至 4.6 个百分点，整体排名具有高度自洽性；公私切分差异审计显示，绝大多数模型在公开集上有 3 至 9 个百分点的微弱领先，Kimi K2.5 是唯一私有集表现反超公开集的模型（-0.8 pp）。

## 亮点与洞察
- **解耦轨迹的事实断言评分范式**：放弃对模型调用过程的机械刻板对比，转而以工具输出所支撑的原子事实断言作为评判靶标。这种设计既保护了模型探索更优或并行调用路径的灵活性，又避免了传统基于提示词的主观裁判受模型文风和字数长短左右的偏差。
- **细粒度 11 类行为故障归因**：不满足于单一及格率数字，而是建立了能够定位“在工具层卡死”还是“在认知层掉链子”的自动化归因闭环，明确指出了下一代智能体训练需要重点解决“断言感知的停止准则（Claim-aware stopping criteria）”与“证据链的事实落地校验”。
- **真实沙箱与语义混淆负样本设计**：坚持接入 36 个生产级服务并注入 11 个以上的相近干扰工具，有效模拟了现实开发中环境充满噪声与速率限制的真实条件，为评估 Agent 的工具发现能力确立了标杆。

## 局限与展望
- **时序漂移与上游 API 波动**：依赖真实在线环境不可避免地会遭遇外部服务版本迭代、限流规则变动与网络瞬时抖动。尽管通过 Docker 镜像锁定与白名单策略予以约束，依然需要定期的基准重验与动态标定。
- **单轮英语自然语言设定**：所有任务均设定为单轮端到端用户提问且为英文，尚未涵盖多轮对话交互澄清、环境主动提问确认以及多语言工具环境适配。
- **硬性调用预算限制**：当前设定了单任务 100 次工具调用的上限，极少数长程复杂任务中的失败受限于此上限而非智能体本身的求解能力。

## 相关工作与启发
- **vs MCP-Universe / Toolathlon**: 早期工作建立了真实验证流程但受困于小规模任务集（<250 项），MCP-Atlas 借助解耦的断言法官扩展至 1,000 项任务，并引入系统化语义干扰项。
- **vs MCPEval / MCP-Bench**: 相比于依赖全自动合成任务或粗粒度端到端打分的方案，MCP-Atlas 坚持专家人工设计与五层严格质检，有效杜绝了幻觉题目与长文本偏见。
- **vs BFCL / ToolLLM**: 摆脱了单次单函数的局限，聚焦真实生产级 MCP 规范下的长程多跳、98.6% 跨多服务协同编排。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在真实 MCP 生态下建立千级任务的原子断言解耦评测与 11 类系统化故障归因。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 20 款主流前沿模型、三大独立大模型裁判交叉验证、Pareto 效率前沿分析与公私集泄露审计。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，问题动机、任务设计、分类体系与实验洞察叙述极其详实清晰。
- 价值: ⭐⭐⭐⭐⭐ 为 Agent 工具调用与 MCP 生态评测确立了新的行业金标准，指明了认知层综合优化的关键方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] MCP-Bench: Benchmarking Tool-Using LLM Agents with Complex Real-World Tasks via MCP Servers](../../ICLR2026/llm_agent/mcp-bench_benchmarking_tool-using_llm_agents_with_complex_real-world_tasks_via_m.md)
- [\[ICLR 2026\] OSWorld-MCP: Benchmarking MCP Tool Invocation in Computer-Use Agents](../../ICLR2026/llm_agent/osworld-mcp_benchmarking_mcp_tool_invocation_in_computer-use_agents.md)
- [\[ICLR 2026\] MCPMark: A Benchmark for Stress-Testing Realistic and Comprehensive MCP Use](../../ICLR2026/llm_agent/mcpmark_a_benchmark_for_stress-testing_realistic_and_comprehensive_mcp_use.md)
- [\[NeurIPS 2026\] DEBATE: A Large-Scale Benchmark for Evaluating Opinion Dynamics in Role-Playing LLM Agents](debate_a_large_scale_benchmark_for_evaluating_opinion_dynamics_in_role_playing_l.md)
- [\[NeurIPS 2026\] Joint Optimization of Tool Creation and Use for Large Language Model Agents](https://papernotes.org/NeurIPS2026/llm_agent/joint_optimization_of_tool_creation_and_use_for_large_language_model_agents/)

</div>

<!-- RELATED:END -->
