---
title: >-
  [论文解读] BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows
description: >-
  [NeurIPS 2026][LLM Agent][金融评测] 提出了首个涵盖初级投资银行分析师全流程工作的基准 BankerToolBench，联合 502 位资深银行家构建包含 100 道真实多文件复杂任务与细粒度评分量表，并提出多模态可执行评判智能体 Gandalf，揭示出顶尖大模型在实际交付物上客户就绪率仍为 0% 的严峻现实。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "金融评测"
  - "投资银行工作流"
  - "多文件交付物"
  - "Agent-as-a-Judge"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows

**会议**: NeurIPS 2026  
**arXiv**: [2604.11304](https://arxiv.org/abs/2604.11304)  
**OpenReview**: [https://openreview.net/forum?id=lPjj0sxRGD](https://openreview.net/forum?id=lPjj0sxRGD)  
**代码**: [https://github.com/Handshake-AI-Research/bankertoolbench](https://github.com/Handshake-AI-Research/bankertoolbench)  
**领域**: LLM Agent  
**关键词**: LLM Agent, 金融评测, 投资银行工作流, 多文件交付物, Agent-as-a-Judge  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/](https://papernotes.org/NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows/)  

## 一句话总结
提出了首个涵盖初级投资银行分析师全流程工作的基准 BankerToolBench，联合 502 位资深银行家构建包含 100 道真实多文件复杂任务与细粒度评分量表，并提出多模态可执行评判智能体 Gandalf，揭示出顶尖大模型在实际交付物上客户就绪率仍为 0% 的严峻现实。

## 研究背景与动机
大语言模型与自主智能体在近期取得了突飞猛进的进展，但现有的评测基准普遍面临“基准刷分膨胀”（benchmaxxing）的严重危机。主流测试集要么聚焦于学术问答、逻辑推理和代码生成等高度形式化或可轻易验证的简单单步任务，要么即便涉及金融也局限于静态单题问答（如 FinQA、TAT-QA）。这些测试无法反映真实高价值专业知识工作的复杂性。投资银行（Investment Banking）是典型的高薪资、高强度且容错率极低的分析密集型行业，初级投行分析师经常需要每周工作近 100 小时，处理复杂的尽职调查、财务建模（Excel）、商业策划演示（PowerPoint）以及备忘录报告。一旦模型中出现细微的公式错误或跨文件逻辑矛盾，就可能直接葬送百亿美元规模的交易。

现有的跨行业智能体评测（如 GDPVal、APEX-Agents）为了追求覆盖 40 多个职业的广度，严重牺牲了垂直领域的专业深度。在 APEX-Agents 中，投行任务平均仅需人类专家 1.36 小时，且只有 17% 要求输出文件，评测标准平均不足 3 条，完全无法触及实际工作中动态工具调用、非结构化数据核验、多表联动建模及严格排版等核心要求。大模型在这些粗粒度基准上虽能拿到好看的分数，但真正投放到投行业务场景中却几乎无法交付任何具备实际效用的工作成果。

面对这一断层，开发能够真实模拟初级投行分析师日常工作环境、覆盖从模糊业务需求到多文件复合交付物全流程的高保真基准成为行业迫切需求。**本文的核心 idea 是：联合 502 位顶尖投行从业者，严格按照心理测量学 Job Task Analysis 蓝图构建涵盖 100 个端到端投行工作流的基准 BankerToolBench，定义每个任务包含 100+ 条细粒度准则的专业量表，并研发基于代码执行与文件深度解析的 Agent-as-a-Judge 评判器 Gandalf，系统化评测前沿智能体在真实经济决策流程中的可用性边界。**

## 方法详解

### 整体框架
BankerToolBench（BTB）的核心流程模拟了初级投资银行家接受高层业务指令并完成完整项目的全生命周期。输入端由资深投行家提供的真实业务需求 Prompt 与预置虚拟数据室（Data Room，包含离线年报、财务快照、PPT 底稿等）构成；智能体被置于基于 Harbor 框架的强化学习沙箱环境中，配备了标准行业数据检索工具（市场数据平台 MCP、SEC EDGAR 数据库检索 MCP 与企业概况 MCP）以及完整的 Python 数据处理与 Office 文档操作库（LibreOffice、openpyxl、python-pptx、pdfplumber 等）。智能体需要自主规划并调用工具，历经数百步复杂的多轮交互，最终输出包含多标签联动 Excel 财务模型、专业排版 PowerPoint 提案演示文稿及 PDF/Word 备忘录的多文件交付物。在评估端，研究团队研发的评判智能体 Gandalf 解析交付物，结合人类专家针对 6 个维度制定的 100+ 条细粒度评分细则，进行自动化代码化验证并给出精确打分。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["高层业务 Prompt + 虚拟数据室"] --> B["BTB 沙箱环境与专业工具库"]
    B --> C["端到端智能体自主规划与执行"]
    C --> D["多文件复合交付物<br/>Excel模型 + PPT幻灯片 + 报告"]
    D --> E["Gandalf 评判智能体与多维细则量表"]
    E --> F["细粒度加权得分与就绪度评估"]
```

### 关键设计

**1. 严格对齐专业实践的 JTA 任务蓝图设计**
为了避免任务脱离现实业务，BTB 遵循教育与心理测量学规范，先对 322 位具备 1-4 年经验的投行从业者进行了分层工作任务分析（Job Task Analysis, JTA）及 AI 价值调研，并深入访谈了 8 位资深执行董事与董事总经理。由此确立的任务分布严格反映了投行业务的真实价值分布：涵盖兼并收购（M&A，62%）、杠杆收购融资（LevFin，19%）、股权资本市场（ECM，10%）和债务资本市场（DCM，6%）；按工作类型划分为财务建模与情景分析（37%）、估值与定价分析（30%）、客户与营销材料制作（27%）等。每个任务平均需要人类专家花费 5 小时（最高达 21 小时）才能完成，真实反映了极高的经济时间成本与专业复杂度。

**2. 覆盖六大核心维度的百条级细粒度评分量表**
专业金融交付物的优劣高度依赖复杂的隐性知识与格式规范，粗粒度的二元评分无法提供有效的优化反馈。BTB 为每个任务定制了平均达 150 条的原子化二元评分细则（Pass/Fail），赋予每个细则 1（Nice to have）、3（Minor）、5（Major）、10（Critical）四档权重。评分细则覆盖六大维度：
- 技术正确性（Technical Correctness）：核心估值方法与模型完整性，公式逻辑是否准确；
- 客户就绪度与呈现（Client Readiness & Presentation）：格式排版、字体配色及工作表标签规范；
- 指令遵循（Instruction Following）：对交易假设、预设边界与交付形式的依从性；
- 透明度与可审计性（Transparency & Auditability）：数据来源溯源、假设批注及逻辑链展现；
- 内部一致性（Internal Consistency）：同一关键指标在 Excel 各标签页、PPT 幻灯片与 PDF 备忘录之间的交叉勾稽一致性；
- 风险与合规（Risk & Compliance）：交易风险揭示、必要免责声明与监管合规标注。

整个任务得分 $\mathrm{Score}_{t}$ 定义为各通过项权重的加权通过率：
$$\mathrm{Score}_{t} = \frac{\sum_{i} w_{i} p_{i}}{\sum_{i} w_{i}} \times 100$$
其中 $p_{i} \in \{0, 1\}$ 表示第 $i$ 项细则是否通过，$w_{i}$ 为对应预设权重。

**3. 基于代码执行与跨模态解析的 Gandalf 评判智能体**
针对 Office 复杂文件（特别是包含动态计算逻辑的 Excel 和版面嵌套的 PPT）传统文本化 LLM-as-a-Judge 无法评判的问题（简单的序列化会把公式压平成静态数值，破坏审计性），团队开发了基于 OpenHands 构建的专用评判智能体 Gandalf。Gandalf 运行于相同沙箱中，利用 Python 库动态加载交付物，编写针对性测试脚本来检验动态数组公式、数据透视表与敏感性分析表格，并渲染视觉切片检验排版。在 1,356 条人工校验标准集上，Gandalf 与人类银行家共识的一致性达到 88.2%（Cohen's $\kappa = 0.756$），超越了人类评估员之间的互评一致性（84.6%），单任务评测成本仅约 0.50 美元，使大规模全自动复现与强化学习成为可能。

### 完整示例 / 训练策略
以一个杠杆收购（LBO）全流程任务为例：智能体接收高层提示“对目标企业进行杠杆收购回报测算并制作投委会材料”，智能体必须先调用 SEC EDGAR MCP 工具检索目标公司历史 10-K 年报，从经营分部中提取过去三年真实的 EBITDA 与资本开支数据；随后调用市场数据工具获取当前无风险利率与可比交易倍数；紧接着在 Python 中利用 openpyxl 编写动态模型，构建 Sources & Uses 表、三张财务报表联动投影以及不同出资比例下的 IRR 敏感性矩阵；最后利用 python-pptx 制作 5 页演示文稿，并在备忘录中披露监管审批风险。最终 Gandalf 挂载该模型，执行单元测试校验当改变买方借款利率时，债务偿付计划表与净收益变动是否保持动态联动，并交叉比对 PPT 第 3 页的退出倍数与 Excel 敏感性表底稿是否完全一致。

在离线后训练实验中，研究团队利用 BTB 环境作为离线强化学习试验场，冻结 1,600 条交互轨迹，采用 Dr. GRPO 与 DPO 算法，仅以平均量表得分作为单标量奖励对小模型进行优化。过滤掉零方差样本后，使用全批量梯度更新，成功使 Qwen 3 4B 与 32B 模型的基准得分分别提升了 13 倍与 5 倍，证实了该量表奖励信号对下游策略优化的有效可爬坡性（Hill-climbable）。

## 实验关键数据

### 主实验
研究评测了涵盖 OpenAI、Anthropic、Google、xAI 及开源社区共 9 款前沿大模型在 OpenCode 基线框架下的表现。评价指标包括整体量表得分（Score）、严格满足所有 Critical 项的比例（Critical Pass Rate）以及经银行家校准的可用交付物通过率（Pass@1 与 Pass@3，基于 Score $\ge 80$ 阈值）：

| 模型 | 总评分 (Score) | 关键项全通率 (Critical Pass) | 客户就绪率 (Pass@1) | 最佳尝试通过率 (Pass@3) | 工具错误率 (%) |
|---|---|---|---|---|---|
| GPT-5.4 | **58.1 ± 0.6** | **2.0%** | **16.0%** | **28.0%** | **2.3%** |
| GPT-5.2 | 56.1 ± 0.2 | 1.0% | 11.0% | 22.0% | 2.6% |
| Claude Opus 4.6 | 53.2 ± 0.5 | 1.0% | 7.0% | 15.0% | 3.3% |
| Gemini 3.1 Pro Preview | 53.6 ± 0.4 | 1.0% | 8.0% | 17.0% | 5.3% |
| Claude Opus 4.5 | 52.3 ± 0.7 | 1.0% | 5.0% | 12.0% | 4.0% |
| GLM 5 | 46.8 ± 0.8 | 1.0% | 3.0% | 8.0% | 5.6% |
| Qwen 3.5 397B | 42.6 ± 0.9 | 1.0% | 2.0% | 6.0% | 7.0% |
| Grok 4 | 31.4 ± 1.1 | 1.0% | 1.0% | 3.0% | 7.7% |
| Gemini 2.5 Pro | 29.4 ± 1.2 | 0.0% | 0.0% | 1.0% | 12.0% |

### 消融与分析实验
在 20 个独立留出的验证任务上，验证离线强化学习与偏好优化在 BTB 奖励信号下的效果：

| 训练配置 (Qwen 3 系列) | 4B 模型得分 | 4B 提升倍数 | 32B 模型得分 | 32B 提升倍数 |
|---|---|---|---|---|
| Base 初始模型 | 0.01 | 1.0× | 0.03 | 1.0× |
| + DPO 偏好对齐 | 0.11 | 11.0× | 0.14 | 4.7× |
| + Dr. GRPO 策略优化 | **0.13** | **13.0×** | **0.12** | **4.0×** |

在 Agent 脚手架（Harness）与模型搭配的消融分析中（GPT-5.2 与 Claude Opus 4.6），OpenCode、OpenHands 与 Goose 三者在最终产出质量得分上差异微弱（波动在 1 分以内），但 OpenCode 凭借更短的单步反馈与增量修改，将平均单任务运行时间稳定在 701-977 秒，单次成本控制在 1.10-2.00 美元；而 OpenHands 与 Goose 由于陷入臃肿的脚本试错与重复无意义工具检索，运行时间膨胀至 1771 秒，单次运行成本高达 2.32-2.60 美元。

### 关键发现
- **大模型实际可交付率几乎为零**：在 21 位资深银行家对输出物的盲评质检中，0% 的模型产物被判定为“可直接发送给客户（Sendable as-is）”；即使是综合表现最优的 GPT-5.4，也依然在近半数的量表标准上折戟，且有 41% 的关键逻辑错误会导致整笔交易分析失效。
- **不同架构模型的“偏科”互补性**：GPT-5.4 在技术正确性（57%）和内部勾稽一致性（66%）上明显占优；而 Claude Opus 4.6 则在幻灯片视觉版面（Client Readiness 达到 63%）与风险提示合规性上领先。但 Claude 系列模型存在一个系统性致命缺陷——倾向于直接用 Python 将计算好的数值硬编码写死在 Excel 单元格中，缺少公式支持，这在讲究可变参数推演的投行界是不可接受的硬伤。
- **任务难度高度受制于业务严谨度**：所有模型在以展示性为主的股权材料（ECM，平均得分 ~58）与宣讲报告（Teaser/PPT，>53 分）表现较好，但在债务资本市场（DCM，平均仅 34-41 分）、兼并收购模型（Merger Model，平均 35.2 分）及股权结构表（Cap Table，平均 34.4 分）上发生严重溃败。
- **四大典型轨迹失效模式**：深入剖析 GPT-5.4 的失败轨迹发现，41% 归咎于代码与公式生成缺陷（遇报错直接删代码行消极规避）；27% 属于业务推理与金融常识错误（如对亏损企业套用市盈率 P/E、将成本协同计入营收）；18% 为信息检索放弃（反复遭遇 SEC 文件下载报错后直接无视）；13% 属于无中生有硬编造关键财务数据。

## 亮点与洞察
- **从文本问答到“真实多文件交付物”的评测范式跃迁**：BTB 摒弃了仅凭自然语言回复打分的旧套路，将评估对象锚定在真实商业交互的核心载体（联动 Excel、精修 PPT 与研究 Memo），切中了高附加值知识工作自动化的本质。
- **可执行验证器 Gandalf 突破了非可验证领域的自动评估瓶颈**：利用 Agent-as-a-Judge 架构结合底层沙箱工具链，把动态公式解构、数据链路追踪和排版审核转化为自动化测试脚本，为半可验证任务提供了可信且低成本的稠密奖励信号。
- **揭示了“局部能力优秀但整体不可委派”的断层现实**：表明前沿大模型目前处于“部分执行”阶段，单点代码编写或概念解释极强，但在需要数百步工具调用、长程推理与跨文件因果一致性的复杂商业闭环中，微小的错误传播会直接带来系统级失效。

## 局限与展望
- **作者承认的局限**：BTB 评估基于高度标准化的公共数据源（SEC EDGAR 与金融数据库接口），缺乏现实交易中充斥的大量私有非标文档、杂乱数据室与内部模板；评测聚焦于独立任务，未能纳入多层汇报、多次反馈修改循环的团队协作上下文；此外任务偏向美国市场规范，未涵盖其他法域的特殊监管要求。
- **独立观察与思考**：评测目前假定智能体必须以单智能体端到端脚本生成模式完成所有文件。在实际投资银行团队中，通常由分析师分工搭表、校对员对账、VP 审阅。若引入专业化的多智能体流水线（如专用 Modeling Agent + Auditing Agent + Presentation Agent），有望显著降低跨文件数据不一致及公式硬编码的问题。
- **改进方向**：可进一步探索在强化学习训练中将 Gandalf 细则解构为分步过程奖励（Process Reward），引导智能体养成每次写完 Excel 单元格即运行公式依赖树检查的自省习惯。

## 相关工作与启发
- **vs APEX-Agents & GDPVal**: GDPVal 偏重 40+ 职业广度而缺乏深度，APEX-Agents 投行任务平均仅耗时 1.3 小时且大多无需生成文件；BTB 深度聚焦投行核心业务，任务时长达 5-21 小时，单任务配置 150+ 专业评分细则，评测生态效度显著更高。
- **vs FinQA & TAT-QA**: 早期金融基准局限于表格/文本静态问答，缺乏动态工具交互与长程建模；BTB 实现了从原始数据抓取、财务模型推演到商业演示报告的全流程闭环评估。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统构建端到端多文件投行评测基准，提出 Agent-as-a-Judge 可执行评判器，具有开拓性。
- 实验充分度: ⭐⭐⭐⭐⭐ 联合 502 位银行家历时数千小时打磨，横跨 9 款顶尖模型与多种 Agent 脚手架，消融与轨迹定性剖析扎实全面。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，行业调研规范详实，实证数据与案例剖析深入透彻。
- 价值: ⭐⭐⭐⭐⭐ 准确切中 AI 代行高价值专业脑力劳动的现实能力瓶颈，为金融 Agent 研发与评估树立了高标准标杆。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)
- [\[NeurIPS 2026\] HSCO-Bench: An Agent-Driven End-to-End Hardware-Software Co-Design Benchmark for Domain-Specific Accelerators](https://papernotes.org/NeurIPS2026/llm_agent/hsco_bench_an_agent_driven_end_to_end_hardware_software_co_design_benchmark_for/)
- [\[NeurIPS 2026\] OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization](opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt.md)
- [\[ICLR 2026\] Unlocking Long-Horizon Agentic Search with Large-Scale End-to-End RL](../../ICLR2026/llm_agent/unlocking_long-horizon_agentic_search_with_large-scale_end-to-end_rl.md)
- [\[ACL 2026\] MemSearcher: Training LLMs to Reason, Search and Manage Memory via End-to-End RL](../../ACL2026/llm_agent/memsearcher_training_llms_to_reason_search_and_manage_memory_via_end-to-end_rein.md)

</div>

<!-- RELATED:END -->
