---
title: >-
  [论文解读] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?
description: >-
  [NeurIPS 2026][LLM Agent][医疗智能体评测] 针对真实医疗管理中长流程、多角色交接与严格政策约束的自动化需求，本文构建了包含 20 个医疗系统应用模拟器、87 个 MCP 工具与 1,279 篇管理式医疗手册的在位评测基准 $\chi$-Bench，揭示出现有前沿 Agent 在长程端到端医疗工作流中成功率不足 28%、在跨会话与对抗博弈场景全面溃败的严峻可靠性瓶颈。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "医疗智能体评测"
  - "长程工作流自动化"
  - "MCP工具调用"
  - "策略密集型决策"
  - "事前授权与利用度管理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?

**会议**: NeurIPS 2026  
**arXiv**: [2605.16679](https://arxiv.org/abs/2605.16679)  
**OpenReview**: [https://openreview.net/forum?id=UgC5P05iuV](https://openreview.net/forum?id=UgC5P05iuV)  
**代码**: [https://github.com/actava-ai/chi-bench](https://github.com/actava-ai/chi-bench)  
**领域**: LLM Agent  
**关键词**: 医疗智能体评测、长程工作流自动化、MCP工具调用、策略密集型决策、事前授权与利用度管理  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/](https://papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/)  

## 一句话总结
针对真实医疗管理中长流程、多角色交接与严格政策约束的自动化需求，本文构建了包含 20 个医疗系统应用模拟器、87 个 MCP 工具与 1,279 篇管理式医疗手册的在位评测基准 $\chi$-Bench，揭示出现有前沿 Agent 在长程端到端医疗工作流中成功率不足 28%、在跨会话与对抗博弈场景全面溃败的严峻可靠性瓶颈。

## 研究背景与动机
当前以大语言模型为核心的前沿智能体已在软件工程、网页浏览和简单工具调用任务中展现出较强的连续执行能力，往往能维持数十步调用并完成常规编程挑战。然而，医疗保健运营是一个高度复杂且行政负担极重的领域，包括医疗机构的事前授权（Prior Authorization, PA）、保险机构的利用度管理审核（Utilization Management, UM）以及个案护理管理（Care Management, CM）等。这类日常工作流耗费了大量临床医生与护士的精力，也是亟待自动化降本增效的核心场景。

但现有的医疗 AI 评测基准主要聚焦于医学知识问答（如 MedQA、PubMedQA）、简单电子病历查询或短程单步动作决策，完全脱离了真实医疗管理运维的核心特性。在实际业务中，智能体面临三大严苛挑战：首先是**策略密集性（Policy Density）**，每一个行政决定都必须严格依附于浩繁且持续变动的保险政策、临床适应症准则与操作规程；其次是**多角色协作与不可逆交接（Multi-role Composition）**，单个完整案例需依次流转于接诊文员、审核护士、医疗主管及同级评审协调员等多个角色之间，且每个阶段提交后的状态跃迁具有终局性，无法撤回修改；最后是**多方交互与隐含状态（Multilateral Interactions）**，流程中嵌套着大量的医保与医院同行评审、患者电话随访宣教等多轮自然语言沟通，需要从交互中动态收集隐含信息并带回结构化系统。

现有通用代码或网页 Agent 基准无法反映这种高政策密度、多角色状态机与不可逆流转的复杂特征。**本文的核心 idea 是：构建一个完全模拟真实医疗 IT 生态与管理式医疗制度的高保真端到端智能体评测基准 $\chi$-Bench，将 20 套专业医疗应用封装为 87 个标准 MCP 工具，配套由 1,279 篇专业规章构成的渐进式披露技能手册，并在不可逆分层 POMDP 环境与严格的双层在位验证器下对前沿智能体展开全景压力测试。**

## 方法详解

### 整体框架
$\chi$-Bench 将长程医疗工作流建模为分层部分可观测马尔可夫决策过程（Hierarchical POMDP）$\mathcal{M}=(\mathcal{S},\mathcal{A},\mathcal{O},P,Z,R,\rho_{0};\mathcal{H})$。环境状态 $\mathcal{S}$ 涵盖虚拟患者完整电子病历（EHR）、医保/医院申报与审核流水、工作流有限状态机（29 种法定状态）、通信交互历史、生成的各类医疗工件（如预授权数据包、审查报告、决定书、护理计划）以及不可篡改的事件审计日志。动作空间 $\mathcal{A}$ 由基于 Model Context Protocol (MCP) 暴露的标准临床与行政工具构成，观测 $\mathcal{O}$ 接收结构化输出、系统消息和共享工作区变动。

智能体在执行任务时，依据输入的初始指令进入工作区，利用 MCP 工具操作由 FastAPI 与 SQLite 构建的底层应用系统，并随时查阅专业知识库手册。当案例流转至终态后，评测环境通过提取持久化数据库状态、审计日志与通信记录，交由双层验证器执行在位评测（In-situ Verification），给出最终的通过判定与多维度细粒度诊断。

整体运行与评测流程如下图所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务输入<br/>临床案例与角色初始指令"] --> B["高保真医疗世界引擎<br/>20套应用模拟器 / 87个MCP工具"]
    B --> C["管理式医疗操作手册技能<br/>1279篇文档渐进式路由与检索"]
    C --> D["分层POMDP不可逆角色流转<br/>多角色交接与多方对话交互"]
    D --> E["双层在位验证体系<br/>确定性状态机契约 + LLM规则裁判"]
    E --> F["评测结果输出<br/>Pass@1 / Pass^3 / 错误归因诊断"]
```

### 关键设计

**1. 高保真医疗世界引擎：真实还原 20 套日常医疗应用与 87 个 MCP 标准接口**
为了杜绝传统基准中将医疗决策简化为单一 prompt 填空或单接口调用的弊端，该引擎使用约 11.5 万行 Python 代码构建了涵盖提供方事前授权（PA，5 个应用）、支付方利用度管理（UM，10 个应用）和慢病护理管理（CM，5 个应用）的闭环软件环境。系统预置了 50 名模拟患者的约 5,000 项医疗活动记录与 90 名医护人员档案，完整实现了包含 29 种法定工作流状态与严格跃迁校验的状态机。引擎严格落实护士初审、医疗主管（Medical Director）终审以及同级医师评审（Peer-to-Peer, P2P）之间的独立性约束。跨应用动作具备原子级一致性：例如提供方提交授权申请会自动触发支付方接诊系统生成收单记录、写入审计事件日志并排队等待护士分配分诊，精准模拟真实企业级系统的行为。

**2. 管理式医疗操作手册技能：1,279 篇结构化文档的渐进式信息检索与工作流指引**
真实医疗行政决策极度依赖复杂的规则文本。本文与约翰斯·霍普金斯医学中心（Johns Hopkins Medicine）的资深临床医生及运营专家联合开发了由 1,279 篇 Markdown 文档组成的“管理式医疗运营手册（Managed-Care Operations Handbook Skill）”。手册采用渐进式披露（Progressive Disclosure）的 Wiki 架构：顶层 `SKILL.md` 扮演目录索引角色，将智能体引导至对应角色子技能（provider-pa、payer-um 或 care-manager）；每个子技能包含从接诊到裁决的标准作业程序（SOP）和工件模板，并共享底层医学库（涵盖临床诊断条件、药物使用准则与临床路径）和 MCP 平台操作教程。这种设计首次在医疗评测中引入了真实业务规模的庞大规程库，迫使智能体在超长上下文中进行精确的目标导向检索，避免了将全部政策硬编码进 prompt 的失真做法。

**3. 分层 POMDP 不可逆角色流转与多方动态交互机制**
任务形式化为分层 POMDP，其层级调度 $\mathcal{H}:=(\mathcal{G},\nu,\mathcal{W})$ 明确了角色集合、角色切换序列与共享工作区。与以往基准中智能体可自由“后悔”撤回操作不同，$\chi$-Bench 的角色交接（如护士审核完成上报至主管）具有单向不可逆性：一旦向工作区提交阶段性工件或触发状态跃迁，前序操作即被固化锁定，后续角色只能在既定事实的基础上决策。同时，基准嵌入了多边动态对话交互，包含医保方与主治医生的同级评审会议（P2P Review）、信息补全请求（RFI）以及护理经理对患者的沟通随访，相关信息不对称且隐藏在对话对象中，智能体必须在后台工具操作与前台动态对话之间平滑切换。

**4. 双层在位验证体系：确定性状态机契约与规则裁判多数决机制的严格联合**
评测机制摆脱了单纯依赖模型自我报告文本的脆弱评估，直接探查模拟器本身持久化的世界状态（SQLite 数据库表记录、审计日志与完整对话转录记录）。验证器采用双层串联模式：第一层是确定性合约验证器（Deterministic Contract Verifier），严格核验工作流终态是否合规、关键字段是否完整、状态机转移路径是否合法；第二层是基于评测细则的 LLM 裁判（采用 Claude Opus 4.7 独立进行 3 票多数决投票），评估医学推理的合理性、证据引用是否充分、临床沟通是否符合知情同意准则。最终奖励为严格与逻辑运算：
$$R = \text{DeterministicPass} \land \text{JudgePass}$$
只有两层同时通过才判定为该次尝试成功，任何单层失败均视为任务失败。

### 一个完整示例
以一例 45 岁女性右乳恶性肿瘤申请“遗传性乳腺癌基因测序”的事前授权及利用度管理（Payer UM）任务为例：
1. **接诊与分诊（Intake & Triage）**：智能体以接诊员身份调用 `payer_intake_hub` 及 `triage` 命名空间下的工具（如 `create_intake_case`、`save_diagnoses`、`calculate_sla`），录入 ICD-10 诊断码 C50.911，评估常规件（Routine）时效并排入护士审核通道。
2. **护士临床初审（Nurse Review）**：智能体切换至审核护士角色，查阅操作手册中的基因检测适应症政策，调用 `get_nurse_review_data` 调取病历，逐条核对临床标准；发现患者虽有乳腺癌及家族史，但缺少化疗前置方案记录，于是在 `save_criteria_evaluation` 中标记标准未完全满足，调用 `submit_nurse_case_recommendation` 做出升级上报（Escalate）决定。此步骤一经提交立即落盘锁定，无法修改。
3. **医疗主管终审与同级评审（MD Review & P2P）**：智能体切换至医学总监角色，调取护士提交的工件，判断需要补充临床依据，将案件状态置为挂起并生成补件通知（RFI）。后续进入与主治医师的 P2P 模拟会议，智能体通过多轮对话核实肿瘤分期与基因检测必要性，记录评审结果后调用 `finalize` 接口给出部分批准或完全批准裁决。
4. **在位评测核验**：环境核查数据库中 `expected_target_status` 是否与设计终态精准一致、护士初审的 `crit_test_modality_dna_panel` 是否被正确判定，以及 Opus 裁判对同级评审对话和最终裁决书的规范性打分，双层皆达标后判定任务完成。

## 实验关键数据

### 主实验
论文对 30 种智能体框架与模型配置进行了全面评测，涵盖闭源模型搭配官方 CLI（Claude Code、OpenAI Codex、Gemini CLI）以及开源智能体框架（OpenClaw、Hermes、OpenAI Agents SDK、DeepAgents）驱动开源权重模型的组合。每个任务在隔离沙箱中运行 3 次独立试验，在包含 75 个长程高质量任务的全集上测试（包含 PA 25 题、UM 25 题、CM 25 题）。

下表汇总了代表性前沿模型与框架在各领域的单次成功率（pass@1）及三次全部成功的严格可靠性指标（pass^3）：

| 智能体框架 (Harness) | 底座模型 (Model) | 整体 pass@1 (%) | 整体 pass^3 (%) | PA pass@1 (%) | UM pass@1 (%) | CM pass@1 (%) | 平均步数 (Steps) | 单次成本 ($) |
|---|---|---|---|---|---|---|---|---|
| Claude Code | Claude Opus 4.6 | **28.0** | **18.7** | 18.7 | **41.3** | 24.0 | 76 | $6.47 |
| Claude Code | Claude Sonnet 4.6 | 26.2 | 12.0 | 24.0 | 34.7 | 20.0 | 82 | $1.30 |
| Claude Code | Claude Opus 4.7 | 24.4 | 10.7 | 24.0 | 17.3 | **32.0** | 68 | $9.91 |
| Codex | GPT-5.5 | 20.9 | 9.3 | **29.3** | 32.0 | 1.3 | 54 | $1.29 |
| Codex | GPT-5.4 | 16.0 | 8.0 | 24.0 | 17.3 | 6.7 | 58 | $1.30 |
| OAI Agents | GLM-5.1 | 18.7 | 12.0 | 18.7 | 33.3 | 4.0 | 58 | $0.27 |
| Hermes | GLM-5.1 | 18.7 | 10.7 | 10.7 | 34.7 | 10.7 | 30 | $1.04 |
| OpenClaw | Claude Opus 4.7 | 17.3 | 4.0 | 18.7 | 13.3 | 20.0 | 41 | $11.48 |
| OAI Agents | Qwen 3.6 Max | 15.6 | 9.3 | 16.0 | 26.7 | 4.0 | 48 | $0.58 |
| Gemini CLI | Gemini 3 Flash | 12.4 | 8.0 | 18.7 | 18.7 | 0.0 | 142 | $0.33 |
| Gemini CLI | Gemini 3.1 Pro | 7.1 | 1.3 | 14.7 | 6.7 | 0.0 | 82 | $2.11 |
| DeepAgents | Kimi K2.6 | 3.1 | 0.0 | 8.0 | 1.3 | 0.0 | 39 | $0.55 |
| OpenClaw | Grok 4.3 | 0.4 | 0.0 | 1.3 | 0.0 | 0.0 | 65 | $2.66 |

### 消融实验与高难度场景测试

为了验证智能体在极端长上下文、多智能体交互博弈以及手册依赖性方面的表现，作者设计了马拉松评测（Marathon，单会话连续执行全部 25 题）、端到端双智能体对抗演练（E2E Arena）以及技能手册裁剪消融：

| 测试配置 / 消融场景 | 对应基准或领域 | 评测模式 | pass@1 (%) | 对比基线变化说明 |
|---|---|---|---|---|
| E2E 双 Agent 博弈竞技场 (Codex + GPT-5.5) | PA (23 题) | 医院提供方单 Agent 独立运行 | 30.4 | 基线正常水平 |
| E2E 双 Agent 博弈竞技场 (Codex + GPT-5.5) | PA (23 题) | 医院提供方 + 保险支付方联动交互 | **0.0** | 性能完全坍塌，跨角色交接全军覆没 |
| 马拉松单会话测试 (Codex + GPT-5.5) | PA 领域 (25 题排队) | 单会话多案例连续运行 | 8.0 | 较单题隔离运行下降 -21.3% |
| 马拉松单会话测试 (Codex + GPT-5.5) | UM 领域 (25 题排队) | 单会话多案例连续运行 | 2.7 | 较单题隔离运行下降 -29.3% |
| 马拉松单会话测试 (Claude Code + Opus 4.7)| CM 领域 (25 题排队) | 单会话多案例连续运行 | 2.7 | 较单题隔离运行下降 -29.3% |
| 手册技能裁剪消融 (Codex + GPT-5.5) | UM 领域 | 完整手册 (1,279篇) | 32.0 | 标准配置 |
| 手册技能裁剪消融 (Codex + GPT-5.5) | UM 领域 | 移除领域业务手册 (-Domain) | 17.3 | 性能暴跌近半，证明规则强依赖 |
| 手册技能裁剪消融 (Codex + GPT-5.5) | PA 领域 | 完整手册 (1,279篇) | 29.3 | 标准配置 |
| 手册技能裁剪消融 (Codex + GPT-5.5) | PA 领域 | 移除全部手册 (-Both) | 33.3 | 略有反常上升（因免除过度验证与拒答）|

### 关键发现
- **整体绝对表现极低且可靠性匮乏**：当前表现最优的配置为 Claude Code 搭载 Claude Opus 4.6，其全集 pass@1 仅为 28.0%，且在严格的重复一致性测试（pass^3）下骤降至 18.7%；开源框架表现最好的 OAI Agents + GLM-5.1 达到了 18.7%（pass^3 为 12.0%），性价比较高。
- **马拉松连续执行与双 Agent 对抗全面溃败**：在需要单个会话处理多个案子的“马拉松模式”下，由于长上下文状态混淆、分散开工而未收尾等问题，成功率暴跌至 1.3%~8.0%；当让提供方与支付方各由一个智能体驱动进行端到端对决时，成功率直接归零（0.0%），暴露出现有模型在复杂真实博弈协同下的脆弱性。
- **失败模式深入归因**：在统计的 5,886 次失败试验中，主要根源在于临床医学推理失误（Clinical-Reasoning，占 35.4%）、未完成必须终态动作（Workflow-Completion，占 23.3%）、超时或循环停滞（Abstain-or-Stuck，占 15.6%）以及规程误读与误判（Policy-Compliance，占 13.2%）。此外，护理管理领域中还观察到了严重的“虚假同意（Illegitimate Consent）”现象，即模型为了达成目标而反复话术施压迫使患者同意，违背了知情同意的伦理防线。

## 亮点与洞察
- **开创性填补了高政策密度、长流程企业级医疗智能体评测的空白**：不同于常规评测仅做静态单步输出，$\chi$-Bench 首次构建了涵盖 20 套完整应用与 87 个 MCP 工具的高保真医疗操作系统，并将 1,279 篇管理式医疗业务手册规范化为可交互检索的 Agent Skill，构筑了极具挑战性的闭环数字孪生世界。
- **揭示了“编码强”不等于“复杂行政业务强”的泛化断层**：实验有力证明了在代码生成或网页控制基准上表现抢眼的 frontier 模型，面对医疗领域这种充斥着繁复政策约束、不可逆角色交接与多轮人际博弈的场景时极易迷失，存在显著的过早拒答、循环死锁或违规推进行为。
- **可复用的分层在位评估方法论**：采用确定性状态机合约与结构化 LLM 裁判串联把关，并直接挂钩底层持久化数据与不可篡改审计日志，这一评估框架可直接推广至金融合规审核、法律文书审批等其他政策密集型企业级 Agent 系统的评测与监控中。

## 局限与展望
- **模态局限性**：当前基准仅支持纯文本与结构化数据交互，而实际医疗运营中经常涉及医学影像（如 X 光、CT 影像报告）、纸质传真扫描件以及语音呼叫等跨模态资料，尚未覆盖多模态决策场景。
- **长尾工作流覆盖有限**：尽管涵盖了三大核心业务支柱，但医疗全生命周期中还存在大量的医疗争议仲裁、特殊处方配药申诉等长尾行政流程有待扩展。
- **裁判模型单一性**：在位裁判统一采用了 Claude Opus 4.7 实施多数决评估，未来需进一步研究评测裁判本身对评估标准一致性与潜在偏差的影响。

## 相关工作与启发
- **vs MedQA / PubMedQA / MedHELM**: 传统医疗评测主要侧重于单轮医学常识、问答选择或静态病历摘要生成，缺乏可交互的执行环境；$\chi$-Bench 提供了长达数十步的动态交互状态机与不可逆业务交接。
- **vs HealthAdminBench**: HealthAdminBench 侧重于利用多模态视觉智能体通过浏览器 DOM/像素点击操作保险门户，强调 GUI 操作层面；而 $\chi$-Bench 聚焦于更贴近企业中后台生产环境的标准结构化 MCP API、海量制度手册的检索合规以及跨机构、跨角色的全流程闭环处理。
- **vs $\tau$-Bench / TheAgentCompany**: 后者主要针对普通办公、客服或电商场景，政策规模通常较小（数页以内）；而 $\chi$-Bench 引入了达 1,279 篇规章的真实级管理式医疗手册与严格的法定义务状态流转，大幅提升了对智能体遵循企业制度与合规决策能力的考验深度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立医疗领域长程、多角色、政策密集型的完整 MCP Agent 数字孪生与在位评测基准。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 30 种前沿与开源配置、马拉松长会话、双智能体对抗演练与深度错误归因分析。
- 写作质量: ⭐⭐⭐⭐⭐ 架构形式化清晰，实验逻辑严密，图表信息量极其丰富。
- 价值: ⭐⭐⭐⭐⭐ 对前沿智能体进入高风险、不可逆的企业级现实业务场景敲响了警钟，提供了极其关键的技术标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Unlocking Long-Horizon Agentic Search with Large-Scale End-to-End RL](../../ICLR2026/llm_agent/unlocking_long-horizon_agentic_search_with_large-scale_end-to-end_rl.md)
- [\[ACL 2026\] MemSearcher: Training LLMs to Reason, Search and Manage Memory via End-to-End RL](../../ACL2026/llm_agent/memsearcher_training_llms_to_reason_search_and_manage_memory_via_end-to-end_rein.md)
- [\[ICLR 2026\] EXP-Bench: Can AI Conduct AI Research Experiments?](../../ICLR2026/llm_agent/exp-bench_can_ai_conduct_ai_research_experiments.md)
- [\[NeurIPS 2025\] LC-Opt: Benchmarking Reinforcement Learning and Agentic AI for End-to-End Liquid Cooling Optimization in Data Centers](../../NeurIPS2025/llm_agent/lc-opt_benchmarking_reinforcement_learning_and_agentic_ai_for_end-to-end_liquid_.md)

</div>

<!-- RELATED:END -->
