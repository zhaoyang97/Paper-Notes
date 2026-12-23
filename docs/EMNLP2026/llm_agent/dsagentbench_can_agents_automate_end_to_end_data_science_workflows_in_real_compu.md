---
title: >-
  [Paper Note] DSAgentBench: Can Agents Automate End-to-End Data-Science Workflows in Real Computer Environments?
description: >-
  [EMNLP 2026][LLM Agent][Data Science] 首个在真实操作系统环境下评估智能体端到端数据科学工作流的基准，覆盖275个多阶段任务与确定性执行评估器，揭示开源模型低于1%与最强闭源仅56.70%的显著能力差距。
tags:
  - EMNLP 2026
  - LLM Agent
  - Computer-Use Agent
  - Data Science
  - OSWorld
date: 2026-11-08
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DSAgentBench: Can Agents Automate End-to-End Data-Science Workflows in Real Computer Environments?

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.107/)  
**代码**: [https://github.com/vis-nlp/DSAgentBench](https://github.com/vis-nlp/DSAgentBench)  
**领域**: LLM Agent  
**关键词**: 数据科学智能体, 计算机使用, 真实操作系统环境, 端到端工作流, 确定性评估器  
**网页版**: [https://papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/](https://papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/)  

## 一句话总结
DSAgentBench 构建了首个基于真实 Ubuntu 操作系统的端到端数据科学智能体评测基准，包含 275 个覆盖完整生命周期的多阶段多工具任务，并通过无特权 GUI 交互与确定性执行评估器证明，当前前沿模型在跨工具编排与系统具身定位上仍面临巨大挑战。

## 研究背景与动机
现实世界中的数据科学绝非孤立的代码生成或单步骤逻辑推理，而是一项贯穿数据获取、探索性数据分析、特征工程、模型构建、验证评估及可视化汇报的长程工作流。数据分析师必须在真实的计算机操作系统中穿梭，熟练协调 Jupyter Notebook、VS Code、终端命令行、浏览器与数据库等异构工具，随时处理非标准文件格式、依赖项冲突、环境报错并根据中间输出动态调整分析策略。然而，现有的数据科学评测基准（如 DS-1000、MLAgentBench、DSBench、DSEval 等）大多局限于无操作系统的沙盒环境或静态单元测试，仅验证代码语法与表面执行结果，完全剥离了文件系统导航、应用级 GUI 操控与跨工具协同的复杂性。

与此同时，以 OSWorld、WebArena 为代表的通用计算机使用（Computer-Use）智能体基准虽然引入了操作系统与图形界面交互，却主要聚焦于常规软件操作（如系统设置、网页填表、简单办公软件点选），缺乏深入的统计推断、数据挖掘与机器学习建模等复杂分析推理要求。这就形成了一个突出的认知与评测盲区：在真实计算环境中，具备视觉语言能力的智能体究竟能否自主完成端到端的数据科学长程任务？

为了填补这一空白，本文拓展了 OSWorld 框架，将其无缝集成到真实 Ubuntu 桌面与数据科学工具链中，并构建了涵盖完整数据科学生命周期的严谨评测体系。**核心 idea：构建首个在真实操作系统环境中评估智能体端到端数据科学工作流的基准 DSAgentBench，通过 275 个真实任务、统一无特权 GUI 动作空间以及覆盖语义、产物与模型性能的确定性执行评估器，全面衡量智能体在真实环境下的跨工具编排与长程分析决策能力。**

## 方法详解

### 整体框架
DSAgentBench 将数据科学任务形式化为在真实操作系统交互下的长程自主决策问题 $\mathcal{T} = \{(C_i, I_i, V_i)\}_{i=1}^N$。其中 $C_i$ 代表预置的操作系统与文件系统初始配置，包括数据集布局、已安装依赖库及待启动应用；$I_i$ 为自然语言任务指令；$V_i$ 为后置执行的确定性 Python 评估函数。智能体在没有特权 API 协助的前提下，接收桌面截图（可附加无障碍树元数据），输出标准的鼠标与键盘原子动作，在最多 15 步交互预算内完成包含代码编写、环境调试与结果产出的端到端工作流。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["自然语言分析任务与初始桌面状态<br/>(1920×1080 截图 / A11y 树)"] --> B["真实数据科学操作系统环境<br/>Jupyter / VS Code / Terminal / SQLite / Web"]
    B --> C["数据科学全生命周期任务套件<br/>275个专家设计任务 / 六大核心阶段"]
    C --> D["无特权统一动作交互空间<br/>鼠标操作 / 键盘输入 / 控制元动作"]
    D --> E["多维度确定性执行评估器<br/>代码执行 / 产物存在 / 数值容差 / 视觉与模型验证"]
    E --> F["任务成功判定与多维度诊断评分<br/>连续分值 [0, 1] 与 Success Rate (≥0.95)"]
```

### 关键设计

**1. 数据科学全生命周期任务套件：覆盖真实分析场景的异构多阶段构建**
针对现有基准仅考察局部代码生成的缺陷，DSAgentBench 深入分析了 100 个高排名 Kaggle 竞赛 Notebook 及实际业务场景，将数据科学完整生命周期解构为六大核心能力阶段：数据获取（Data Acquisition，23 题）、探索性数据分析（EDA，119 题，占比 43.3% 符合行业实际耗时）、特征工程（Feature Engineering，37 题）、模型构建（Modeling，41 题）、评估与部署（Evaluation & Deployment，12 题）以及可视化与报告（Visualization & Reporting，33 题）。任务数据集横跨 GitHub、Kaggle、OpenML、SQLite 与真实网络，涵盖单表/多表 CSV、关系数据库规范化表及多模态数据。任务整体难度显著偏向长程硬核推理（Hard 占比 47.6%，Medium 占比 46.9%），且 56.7% 的任务为多阶段流水线（如“加载→转换→可视化”或“建模→交叉验证→堆叠集成”），要求智能体能够依据各阶段产出的中间状态自适应纠错。所有任务均经过四位专家标注员的双人独立验证流（Creator 撰写与 Verifier 基准实跑核验），初始一致率达 86%，最终达成 100% 达成共识与可复现性。

**2. 真实操作系统交互与无特权统一动作空间：杜绝黑盒 API 作弊**
针对现有评估框架往往依赖特权代码注入或绕过桌面环境的痛点，DSAgentBench 基于 OSWorld 深度拓展，运行在标准的 1920×1080 分辨率 Ubuntu 虚拟机上，预装完整 Python 数据科学生态、VS Code、Jupyter Notebook、Chrome 及 SQLite。智能体与系统的交互被严格限制在统一动作空间 $\mathcal{A}$，完全模拟人类专家的桌面行为：
- **鼠标动作**：包括基于绝对像素坐标的移动（`MOVE_TO`）、拖拽（`DRAG_TO`）、各方向滚动（`SCROLL`）及单双击与右击操作；
- **键盘操作**：支持普通文本键入（`TYPING`）、离散按键（`PRESS`）、系统级快捷键（`HOTKEY`）及按键状态切换（`KEY_DOWN`, `KEY_UP`）；
- **控制元动作**：包含渲染等待（`WAIT`）、成功终止（`DONE`）与主动报错认输（`FAIL`）。
智能体的每一步观测空间支持纯图像截图（Screenshot-only）与混合模式（Screenshot + Accessibility Tree 结构化 UI 树）。由于不存在专用代码注入后门，模型必须自主启动应用、在编辑器中输入缩进正确的代码、在终端中敲击运行命令并直面弹窗警告与语法报错。

**3. 多维度确定性执行评估器：超越表面语法的语义与模型性能核验**
传统单元测试仅判定脚本返回值是否报错，极易放行“代码跑通但分析全错”的伪解。DSAgentBench 为 275 个任务量身打造了严苛的确定性 Python 评估器 $V_i$。在交互序列结束后，评估器自动挂载虚拟机磁盘提取目标产物并执行五步分层校验：
- **脚本有效性验证**：检查指定 Python 脚本是否存在且可在环境里无异常独立执行；
- **文件与产物确认**：验证产出的数据文件（如 `.csv`, `.txt`, `.json`, `.png`）完整生成且非空；
- **数值与语义容差匹配**：针对统计指标、相关系数、回归斜率等解析结果，采用容差阈值（如 $\epsilon = 0.01$）进行鲁棒提取与浮点对齐；
- **模型指标与质检硬门槛**：在分类与回归任务中，直接加载训练得到的模型权重，在保留验证集上核验是否达到目标性能门槛（例如 $F_1 \ge 0.70$ 或准确率达标），确保模型具备实际泛化能力；
- **可视化质量混合裁决**：对图表生成任务，先以规则验证坐标轴标签、标题、图例与数据映射字段，通过硬门槛后才引入独立 VLM（非自评，采用 GPT-4o 评估其他模型，Gemini-2.5-Pro 交叉评估 GPT-4o）进行图像语义对齐打分。
评估器最终输出连续得分 $S \in [0, 1]$，并将 $S \ge 0.95$ 严格定义为任务成功。

## 实验关键数据

### 主实验
论文对 15 种前沿智能体进行了系统评测，涵盖闭源前沿模型、开源桌面智能体以及混合架构。评测对比了纯截图与截图加无障碍树（A11y Tree）两种模式，并设置了 3 位资深人类专家的对照表现。

| 模型 | 观测配置 | 数据获取 (DA) | EDA | 特征工程 (FE) | 建模 (Model) | 可视化 (Vis) | 评估部署 (Eval) | 整体成功率 (%) |
|---|---|---|---|---|---|---|---|---|
| **Human Performance** | 交互环境 | 73.91 | 90.76 | 91.89 | 73.17 | 78.79 | 83.33 | **85.09** |
| Claude-4.6-Sonnet | Screenshot + A11y | 47.82 | 64.88 | 56.75 | 46.34 | 42.42 | 66.67 | **56.70** |
| Claude-4.6-Sonnet | Screenshot-only | 43.48 | 57.98 | 51.35 | 41.46 | 39.39 | 50.00 | **50.55** |
| GPT-5 | Screenshot + A11y | 26.08 | 33.44 | 29.72 | 32.22 | 15.15 | 33.33 | **29.81** |
| GPT-5 | Screenshot-only | 17.39 | 27.41 | 27.03 | 26.83 | 9.09 | 16.67 | **23.63** |
| GPT-4o | Screenshot + A11y | 13.04 | 29.66 | 35.14 | 21.95 | 15.62 | 8.33 | **24.54** |
| GPT-4o | Screenshot-only | 0.00 | 27.06 | 24.24 | 16.67 | 7.14 | 33.33 | **19.34** |
| Gemini-2.5-Pro | Screenshot + A11y | 4.35 | 22.78 | 33.33 | 14.81 | 30.77 | 0.00 | **20.81** |
| OpenAI CUA | Screenshot + A11y | 4.35 | 9.52 | 6.06 | 2.86 | 6.67 | 0.00 | **6.61** |
| Jedi-7B w/ GPT-4o | Screenshot-only | 0.84 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | **0.73** |
| OpenCUA-72B | Screenshot-only | 4.35 | 0.91 | 0.00 | 0.00 | 0.00 | 0.00 | **0.73** |
| UI-Tars-1.5-7B | Screenshot-only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |
| GUI-OWL-7B | Screenshot-only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |

### 消融与错误归因分析
为排查交互预算限制与执行环境对评测结果的影响，论文对交互步数预算以及模型失败根因进行了深度消融与人工抽样归因（基于闭源 604 条与开源 150 条完整交互轨迹）。

| 配置 / 步数预算 (GPT-4o) | 任务成功率 (%) | 平均评分 | 核心结论与说明 |
|---|---|---|---|
| **15 Steps 预算** (默认) | 24.54 | 0.55 | 标准评测配置 |
| **30 Steps 预算** | 25.45 | 0.56 | 预算增加一倍，成功率仅提升 +0.91% |
| **50 Steps 预算** | 25.81 | 0.57 | 预算大幅放宽后提升微弱，证明瓶颈并非步数预算 |
| **Terminal-First 引导消融** | 20.73 (vs 19.34) | - | 提示模型优先使用命令行，提升极有限 (+1.39%) |

| 模型代表 | 界面具身定位失败 (%) | 终端环境错误 (%) | 代码与语法错误 (%) | 业务逻辑与算法失败 (%) |
|---|---|---|---|---|
| **UI-Tars-1.5-7B** (开源) | **98.18** | 1.82 | 0.00 | 0.00 |
| **GUI-OWL-7B** (开源) | **97.09** | 1.09 | 1.45 | 0.36 |
| **OpenAI CUA** | **94.44** | 2.78 | 0.46 | 2.31 |
| **GPT-4o** | **80.00** | 5.64 | 13.33 | 1.03 |
| **Claude-4.6-Sonnet** | 32.77 | 9.24 | **43.70** | **14.29** |
| **GPT-5** | 41.67 | 8.33 | **38.33** | **11.67** |

### 关键发现
- **开源 GUI 智能体在真实科学工作流中几乎全面失效**：UI-Tars、GUI-OWL、OpenCUA 等开源模型成功率在 0% 至 0.73% 之间徘徊，其错误几乎 100% 根源于操作系统具身定位失败（无法精确定位点击坐标、被 VS Code 的次要弹窗阻塞、死循环点选无效按钮）。
- **最强模型距离人类水平仍有明显鸿沟**：最强智能体 Claude-4.6-Sonnet 在 A11y 辅助下达到 56.70%，较人类专家的 85.09% 仍有近 30 个百分点的差距。而当模型跨过定位门槛后（如 Claude 与 GPT-5），失败主因迅速转移至复杂代码编写与严谨统计逻辑推断（如特征泄露、交叉验证配置错误、模型收敛达不到门槛）。
- **多阶段工作流断崖式下跌**：所有模型在单阶段任务上的表现普遍是多阶段任务的 2 到 3 倍（以 Claude-4.6-Sonnet 为例，单阶段达 63.86%，多阶段降至 51.24%；GPT-5 单阶段 39.49%，多阶段仅 22.43%），表明智能体极度欠缺依据中间分析产物进行状态回溯和多步纠错的能力。
- **步数预算并非核心瓶颈**：步数从 15 步扩展至 50 步仅带来约 1% 的边际增益，且多数失败模型在陷入死循环后耗尽预算，无法主动自我修复。

## 亮点与洞察
- **多模态与真实 OS 数据科学闭环**：不仅将数据科学从“文本输入输出代码”拉回到包含 IDE、终端、Jupyter、文件系统与浏览器的真实物理世界，还引入无障碍树元数据，为研究视觉观察与结构化 UI 树的互补机制提供了标杆平台。
- **以产物与模型泛化为准的确定性评估**：评估器不拘泥于模型采取的具体工具或交互路径，而是直接挂载系统检查生成文件、浮点容差数值、图表属性乃至重新加载模型验证实际性能，杜绝了代码作弊与过拟合。
- **明确揭示了从 GUI 操纵到认知推理的双重屏障**：清晰划定了“界面定位能力”与“专业数据科学建模能力”的层级边界，为未来构建兼具系统级自动化与专业领域分析能力的数据科学 Agent 指明了攻坚方向。

## 局限与展望
- **开源模型缺乏 A11y 树支持**：当前评估中所有开源桌面智能体仅支持截图输入，缺乏对无障碍树特征的编码能力，未来需要探索统一的多模态加结构化 UI 联合预训练。
- **环境交互时间成本较高**：每个任务涉及启动虚拟机快照、GUI 渲染延迟及真实的依赖安装与模型训练，大规模评估的时间与算力开销较为昂贵。
- **缺乏多智能体协同机制的系统考察**：当前主要以单 Agent 执行全流程，未来可探索分工明确的团队架构（如数据工程师 Agent + 算法工程师 Agent）在真实 OS 环境下的协作表现。

## 相关工作与启发
- **vs DS-1000 / DSBench / DSEval**: 传统数据科学基准仅测试隔离代码块生成或函数填空，缺乏文件系统、真实工具与环境反馈；DSAgentBench 在真实操作系统中运行，要求完整的跨工具调用与状态管理。
- **vs OSWorld / WebArena**: OSWorld 等基准评测通用桌面软件操作（如系统设置与邮件发送），缺乏深入的统计建模与科学计算逻辑；DSAgentBench 专注于专业级数据科学长程生命周期，对推理与领域分析提出了极高要求。
- **vs DA-CODE / MLAgentBench**: 前者局限于 Notebook 沙盒或受限代码环境，无法访问系统底层、终端与异构应用；DSAgentBench 赋予智能体操作整个计算机桌面生态的完整自由度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个将真实操作系统环境、完整数据科学全生命周期与无特权 GUI 交互深度融合的基准。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 15 款闭源与开源前沿模型，结合人类基线、细粒度生命周期切片、预算消融及轨迹级人工错误归因。
- 写作质量: ⭐⭐⭐⭐⭐ 架构形式化严谨，任务分布与实验呈现详尽透彻，附录给出了完整的 Prompt 与评估范式。
- 价值: ⭐⭐⭐⭐⭐ 为推动大模型智能体从“玩具式代码生成”迈向“真正具备工业级工作流自动化能力的自主数据科学家”提供了奠基性工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](../../NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)
- [\[NeurIPS 2026\] BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows](../../NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows.md)
- [\[NeurIPS 2026\] SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?](../../NeurIPS2026/llm_agent/saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona.md)

</div>

<!-- RELATED:END -->
