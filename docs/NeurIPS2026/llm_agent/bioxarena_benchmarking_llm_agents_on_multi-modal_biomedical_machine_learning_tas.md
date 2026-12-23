---
title: >-
  [论文解读] BioXArena: Benchmarking LLM Agents on Multi-Modal Biomedical Machine Learning Tasks
description: >-
  [NeurIPS 2026][LLM Agent][Biomedical ML] 提出了涵盖 9 个生物医学领域、76 个端到端任务的大模型智能体机器学习代码构建基准 BioXArena，统一评测 18 种智能体-基座配置在真实异构、多模态生物数据上的建模、执行与预测能力。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Biomedical ML"
  - "Multi-Modal"
  - "Code Generation"
  - "Benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# BioXArena: Benchmarking LLM Agents on Multi-Modal Biomedical Machine Learning Tasks

**会议**: NeurIPS 2026  
**arXiv**: [2605.15766](https://arxiv.org/abs/2605.15766)  
**代码**: [https://github.com/BioXArena/BioXArena](https://github.com/BioXArena/BioXArena)  
**领域**: LLM Agent  
**关键词**: LLM Agent, 生物医学机器学习, 多模态基准, 代码生成, 自动化建模  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/](https://papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/)  

## 一句话总结
提出了涵盖 9 个生物医学领域、76 个端到端机器学习任务的智能体评测基准 BioXArena，要求智能体在受控算力与时限内针对异构多模态生物数据编写可运行代码、训练模型并输出测试集预测，深入剖析了 18 种主流智能体与大模型底座的建模质量与执行可靠性瓶颈。

## 研究背景与动机
大语言模型（LLM）驱动的自主智能体正迅速从被动的文献问答转向主动的端到端科学研究，它们具备检查文件、编写与修复代码、调用工具、运行实验及迭代分析等完整行动能力。在机器学习领域，这一趋势尤为显著，智能体已开始接管数据探索、特征工程、模型选择、训练调优以及验证反馈等全生命周期环节。在计算生物学与生物医药等前沿学科中，若能借助自主智能体针对分子、细胞、组织病理、蛋白质以及患者临床队列快速构建精准的预测模型，将极大加速靶点发现与疾病诊疗研发。然而，推动这一进程的核心瓶颈在于缺乏贴合真实科研工作流的标准化基准：不仅要评估生物学先验知识，更要考察智能体能否在有限算力与严苛时间预算下，将高度异构的生物数据转化为具有强泛化能力的预测模型。

现有的生物医学与机器学习智能体评测体系呈现出显著的两极分化。一类是侧重生物学推理与工具编排的问答型基准（如 LAB-Bench、BixBench、BioAgent Bench 及 BiomniBench），这类基准仅要求智能体根据既有知识或文献回答分析问题、编排生信流水线或输出决策轨迹，无需从头构建预测模型并在留出集上做定量评估；另一类是机器学习代码评测基准（如通用竞赛级的 MLE-bench、偏重分子的 AIRS-Bench 以及初步探索的 BioML-bench），但它们在生物领域的覆盖度极窄（通常局限在分子性质或少数单细胞任务），任务规模小、模态单一且高度依赖标准化的 Kaggle 竞赛表格，远落后于真实生物医学中复杂的多源、多模态接口现状。

为了弥合这一鸿沟，迫切需要一个既覆盖真实生物医学数据接口的多源异构性，又严格要求端到端编写代码、自主训练模型并提交隐藏测试集预测的系统化评测基准。**核心 idea：由生信与机器学习专家从一线顶刊与权威数据库联合提炼并标准化 9 大领域 76 个端到端 BioML 任务构建 BioXArena，以隐藏私有标签、统一沙箱环境与对齐的 0-100 生物学感知评价体系，全面度量 18 种智能体框架与 LLM 底座在异构多模态建模、执行稳定性与测试时扩展上的真实效能边界。**

## 方法详解

### 整体框架
BioXArena 将生物医学机器学习评测严格形式化为闭环代码执行与泛化预测任务：针对每一个任务胶囊，智能体接收标准化的任务说明 `description.md`、公开的训练/测试特征资产以及样本提交格式 `sample_submission.csv`；在隔离且无互联网连接的沙箱环境中（统一配置 1 张 NVIDIA A100 GPU、16 核 CPU、96 GB 内存，时限 2 小时），智能体必须自主完成数据预处理、多源/多模态特征融合、模型选型、训练推理，并生成与测试集对齐的 `submission.csv`、元数据 `metrics.json` 及最终代码 `solution.py`；最终由位于沙箱外的独立评分器结合隐藏的私有真实标签进行多维度评分。

整个评测体系涵盖五大核心支撑模块：专家精选的 9 领域标准化任务胶囊库、多模态与多源数据接口规范、自动化沙箱与统一调度执行流水线、生物学感知评测与归一化度量矩阵，以及细粒度执行错误归因与模型族系诊断。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务胶囊输入<br/>公开数据/描述文件/样本提交规范"] --> B["统一沙箱执行与闭环生成<br/>受控 GPU/CPU 资源与 2 小时运行预算"]
    B --> C["智能体代码编写与多轮修复<br/>代码提取/运行时跟踪/报错反馈重试"]
    C --> D["隐藏私有评估器独立评分<br/>保留标签比对/多任务生物学指标"]
    D --> E["生物感知归一化与统一诊断<br/>0-100 综合分/失效应对/族系溯源"]
```

### 关键设计

**1. 涵盖 9 大领域与 46 个多模态任务的专家级基准胶囊库：解决任务覆盖狭窄与数据模态单一痛点**

传统 BioML 基准多直接搬运 Kaggle 或 Polaris 等现成比赛，数据往往被提前清洗为平面表格，丧失了生物医学研究中原始数据的异构特性。BioXArena 联合机器学习与生物学专家，从 GTEx、ENCODE、PDB、TCGA、OpenProblems、ChEMBL 等 40 多个权威原始数据源出发，清洗、切分并封装出 76 个高质量任务胶囊，系统横跨序列（Sequence, 10 项）、单细胞（Single-cell, 10 项）、结构（Structure, 8 项）、网络生物学（Network-biology, 8 项）、化学生物学（Chemical-biology, 8 项）、扰动动力学（Perturbation-dynamics, 8 项）、表型与疾病（Phenotype-disease, 8 项）、医学影像（Imaging, 8 项）以及文本融合（Text-integrated, 8 项）共 9 个子领域。

在数据接口设计上，基准严格定义了多源与多模态标准：67 个任务（88.2%）属于必须联合至少两个数据源/通道的多源（Multi-source）任务；46 个任务（60.5%）属于跨越不同模态家族（涵盖表格、图像、文本，以及 DNA/RNA/蛋白质序列、组学计数矩阵、蛋白质 3D 空间坐标等生物专有模态）的多模态（Multi-modal）任务。全套公开数据达 71.64 GiB，训练集样本中位数达到 9,662，规模是前序基准的 8.6 倍。

**2. 极简执行测试底座 Minimal 与多元智能体评测矩阵：解耦智能体框架与大模型基座影响**

为了科学探究代码智能体的性能来源到底源自“基座 LLM 本身的编码与逻辑能力”还是“复杂的外部工具/反思脚手架”，研究构建了一个极简执行器 Minimal Runner。Minimal 不依赖任何复杂的生物学专用工具链或外部检索，仅包含一个确定性的单轮代码生成与多轮报错修复循环（`Prompt → Code Extraction → Execution → Error Reflection`），在统一提示词下支持任意兼容 OpenAI 接口的模型，并将单任务调用次数上限严格约束为 `MAX_ATTEMPTS=3`。

基于此，评测覆盖了四大体系共 18 种智能体-基座组合：
- 7 种 Minimal 基座：GPT-5.6-sol、Claude Opus 4.6、Gemini-3.1-Pro、GLM-5.1、Qwen3.6-Plus、Gemma-4-31B、DeepSeek-V3.2；
- 7 种前沿通用代码 Harness：OpenCode（搭 GPT-5.6-sol、Opus 4.6）、Codex（搭 GPT-5.6-sol、GPT-6 Astra）、Claude Code（搭 Opus 4.6、Opus 5、Opus 5.5）；
- 2 种生物专用智能体：Biomni（搭配 Claude Sonnet 5，内置专业生信工具与代码动作空间）与 STELLA（搭配 Claude Sonnet 5，多智能体管理-研发-批判协作）；
- 2 种自主机器学习工程智能体：MLEvolve（搭配 Gemini-3.1-Pro，演化代码搜索）与 MLMaster2（搭配 DeepSeek-V4-Pro，分层认知缓存）。

**3. 生物学感知自适应度量与统一归一化评分机制：消除跨任务度量差异与投机预测**

生物医学不同预测任务的目标分布与输出形式极其异构，单一的准确率或均方误差无法真实反映生物意义。BioXArena 为 76 个任务匹配了契合输出特性的自适应指标集合：连续或等级回归采用 Pearson/Spearman 相关系数（包括按靶点/实验分组的内组相关）；多标签或极度不平衡分类采用 Macro-F1、ROC-AUC、Macro ROC-AUC 或 AUPRC；患者生存预测采用 Harrell's C-index；器官与组织分割采用 15 类器官的 Mean Dice；蛋白质空间构型预测采用 TM-score；无标记细胞计数采用允许 10% 误差范围的 Counting Accuracy。

为将所有异构指标聚合至具有可比性的统一排行榜，基准建立了严格的归一化法则：定义在 $[0, 1]$ 范围内的指标保持不变；定义在 $[-1, 1]$ 的 Pearson/Spearman 相关系数通过线性映射转换到 $[0, 1]$：
$$S = \frac{r + 1}{2}$$
所有最终汇报分数均以统一的 $0 \sim 100$ 标度呈现。对于未生成有效提交、运行时超时、输出格式错误或预测值呈现退化常数（导致相关系数无定义）的失败运行，评测强制计为 0 分惩罚，从而在综合得分中兼顾了建模精度与端到端交付的工程可靠性。

**4. 细粒度失败模式归因分类法与信息泄露消融协议：保障评测严密性与真实可解释性**

在端到端复杂科学任务中，智能体的失常往往潜藏在长链路调用中。BioXArena 提出了涵盖六大互斥维度的失效分类法：无提交（No sub.，未超时但未生成提交文件）、超时（Timeout，超过 2 小时截断）、ID/顺序不匹配（ID mm，预测行 ID 缺失或排列错乱）、非数值异常（NaN/Inf）、常量退化（Constant，回归输出恒定值）、格式错误（Format，列名/维度/类型不符）。

针对大模型基准广受诟病的数据污染与记忆作弊风险，研究进一步设计了成对数据源隐蔽（Source-Identity Masking）消融协议。在 10 个信息最丰富、包含显式数据源线索（如数据库名称、样本前缀、注释链接）的任务上进行严格脱敏处理（完全抹除源文字线索并重编码样本 ID，仅保留真实特征分布与切分不变）。实验表明，去标识化前后的平均分分别为 65.62 与 66.47（变化仅 +0.85），有力证明模型主要依赖真实数据特征建模而非靠记忆特定数据源作弊。

## 实验关键数据

### 主实验
在统一受控算力（1× A100 GPU，2 小时预算）下，18 种配置在全部 76 个任务上的综合得分（全任务惩罚分，失败计 0 分）与执行表现如下表所示：

| 配置 (Agent + LLM) | 成功任务数 (OK/76) | 失败任务数 (Fail/76) | 成功任务均分 (Valid Avg) | 全任务综合均分 (Task Avg) | 平均运行时 (分钟) |
|---|---|---|---|---|---|
| Codex + GPT-6 Astra | 76 | 0 | 73.91 | 73.91 | 16.4 |
| Claude Code + Opus 5.5 | 72 | 4 | 77.89 | 73.79 | 28.0 |
| OpenCode + GPT-5.6-sol | 75 | 1 | 69.61 | 68.69 | 18.6 |
| Codex + GPT-5.6-sol | 76 | 0 | 68.67 | 68.67 | 7.7 |
| Claude Code + Opus 5 | 63 | 13 | 79.13 | 65.59 | 70.8 |
| Minimal + GPT-5.6-sol | 75 | 1 | 66.22 | 65.35 | 4.8 |
| Claude Code + Opus 4.6 | 74 | 2 | 66.29 | 64.55 | 45.3 |
| MLEvolve + Gemini-3.1-Pro | 74 | 2 | 64.99 | 63.27 | 120.0 |
| Biomni + Sonnet 5 | 67 | 9 | 69.01 | 60.86 | 13.5 |
| Minimal + GLM-5.1 | 71 | 5 | 64.98 | 60.70 | 25.8 |
| OpenCode + Opus 4.6 | 63 | 13 | 72.82 | 60.38 | 58.3 |
| Minimal + Gemini-3.1-Pro | 73 | 3 | 61.30 | 58.88 | 3.9 |
| Minimal + Opus 4.6 | 67 | 9 | 66.26 | 58.41 | 49.9 |
| STELLA + Sonnet 5 | 60 | 16 | 69.64 | 54.98 | 25.9 |
| Minimal + Qwen3.6-Plus | 76 | 0 | 54.99 | 54.99 | 9.4 |
| MLMaster2 + DeepSeek-V4-Pro | 63 | 13 | 64.57 | 53.53 | 120.0 |
| Minimal + Gemma-4-31B | 60 | 16 | 57.72 | 45.57 | 31.7 |
| Minimal + DeepSeek-V3.2 | 55 | 21 | 55.01 | 39.81 | 8.7 |
| **单任务最佳上限 (Best-per-task)** | **76** | **0** | **79.63** | **79.63** | - |

### 同基座架构消融实验（固定 DeepSeek-V3.2 底座）
为完全剥离底层模型智力差异，研究在 DeepSeek-V3.2 基座上固定测评了 5 种不同智能体框架：

| 框架配置 (全固定 DeepSeek-V3.2) | 成功数 (OK) | 失败数 (Fail) | 主要失败归因 | 成功任务均分 | 全任务综合分 | 平均任务耗时 (分) |
|---|---|---|---|---|---|---|
| MLEvolve (演化代码搜索) | 69 | 7 | 超时 5 / ID不匹配 2 | 63.46 | 57.62 | 120.0 |
| Biomni (生物专用工具环境) | 60 | 16 | 未提交 8 / 超时 8 | 58.80 | 46.42 | 37.2 |
| MLMaster2 (分层认知缓存) | 49 | 27 | 全部超时 27 | 63.50 | 40.93 | 120.0 |
| Minimal (极简修复底座) | 55 | 21 | 未提交 12 / ID不匹配 9 | 55.01 | 39.81 | 8.7 |
| STELLA (多角色协同体) | 49 | 27 | 未提交 18 / 超时 6 / 常量 3 | 55.45 | 35.77 | 52.1 |

### 关键发现
- **通用成熟代码框架胜过专用生信智能体**：Codex (73.91) 与 Claude Code (73.79) 稳居榜首，显著优于生物专业智能体 Biomni (60.86) 与 STELLA (54.98)。这是由于通用代码 Harness 具备极其稳健的工具调用、文件读写与终端沙箱执行循环，而专业生物智能体在面对完整的工程化建模任务时，往往因外部工具库检索冗余或多角色会话膨胀而导致执行失败。
- **执行可靠性对综合得分起决定性作用**：全量 1,368 次运行中，失败率达 10.5%（143 次）。其中“未生成提交”（45.5%）和“超时截断”（37.8%）合占失效总数的 83.2%。例如 Claude Code (Opus 5) 在成功任务上的均分高达 79.13（全场最高建模质量），但因 13 项任务失败导致总分降至 65.59。
- **架构复杂度与长上下文膨胀的代价**：在 DeepSeek-V3.2 同基座消融中，STELLA 表现甚至不如没有任何复杂组件的 Minimal（35.77 vs 39.81）。日志深挖显示，STELLA 的 Manager-Dev-Critic 多轮交互极易击穿 163K 上下文窗口限制（导致 9 次调用报错直接抛出），且有 9 次由于未在规定步骤完成落地便提前退出；MLMaster2 则因为无休止的搜索验证耗尽了 2 小时时限导致 27 项任务超时。
- **领域异质性显著，文本融合与生物结构难度最高**：在 9 大领域中，单细胞分析表现最优（全配置均分 73.0），其次是化学生物学（69.2）；而文本融合任务（46.4）和蛋白质 3D 结构预测（54.7）最具挑战性。在最具挑战性的任务中，基因调控网络推断仅得 22.4 分，器官 3D 分割仅得 23.2 分。
- **时间扩展效应呈现领域分异**：将 MLEvolve 的单任务时限从 2 小时放宽至 12 小时后，化学生物学领域大幅提升 14.7 个百分点（从 63.4 升至 78.1，8 个任务全部提升，bace1 从 2 小时失败修复至 87.0 分）；然而表型疾病领域仅微增 0.5 分，表明简单的搜索时延放大并不能消除基础模型在某些复杂生物模态上的表征缺陷。

## 亮点与洞察
- **构建了当前规模最大、模态最完备的端到端 BioML 代码基准**：打破了过去将生物医学评测局限在“问答查库”或“简单 Kaggle 填空”的现状，真正将数据接入、特征抽取、模型构建与独立泛化测评贯通，为科学自主智能体（AI for Science Agents）提供了试金石。
- **严密的数据源隐蔽消融有力回应了数据污染质疑**：通过对高知名度数据集进行系统性去标识化与特征复核，证明模型在 BioXArena 上的优异成绩源于其实际的算法适配与代码生成逻辑，而非简单的“记忆检索”。
- **揭示了“建模智商”与“工程完工率”的现实权衡**：实验清晰指出，当前学术界热衷设计的多角色协作、庞大工具库与复杂搜索树，如果缺乏极其严密的时限规划与上下文管理，在工业级端到端任务中往往会被极简但鲁棒的工程循环降维打击。

## 局限与展望
- **作者承认的局限**：受算力预算约束，主榜单所有配置仅基于单次独立运行进行统计，尽管对代表性模型开展了 3 次复现的鲁棒性分析，但难以对全矩阵的随机方差完全覆盖；此外受限于两小时预算，主流模型倾向于使用梯度提升树（GBDT）等轻量方案，对大规模 3D 分子图神经网络或基础预训练大模型的微调搜索探索受限。
- **自身发现的局限**：测试集虽然隐藏了标签，但部分传统生物公开数据集的分布特征相对固定；此外，现有沙箱预装的生信与深度学习环境在面对某些冷门工具链时，仍存在偶发依赖冲突。
- **未来改进方向**：引入更具弹性与自适应分配的计算资源预算机制；探索结合长程测试时思维链（Test-Time Compute）与专用生物科学底层虚拟机的全新智能体范式。

## 相关工作与启发
- **vs BioML-bench**: BioML-bench 仅涵盖 4 个领域 24 个任务，多模态任务仅占 29.2%，以 Kaggle 奖牌为评估标准；BioXArena 扩展至 9 个领域 76 个专家级任务，多模态占比超过 60%，并提供统一归一化的 0-100 生物学度量矩阵。
- **vs LAB-Bench / BixBench / BiomniBench**: 这些基准停留在选择题问答、文献检索、生信工具编排或分析决策轨迹判断，不要求智能体端到端编写完整代码训练可执行模型；BioXArena 严格聚焦于代码编写、模型训练与未知样本预测交付。
- **vs MLE-bench**: MLE-bench 侧重于通用 Kaggle 竞赛题目（以图像/表格等通用媒体为主），缺乏蛋白质空间结构、单细胞多组学及基因组序列等高度专用的生物医学复杂接口；BioXArena 深度定制了符合生物医学真实科研场景的接口生态。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立了覆盖 9 大领域、76 个多模态端到端生物医学机器学习代码建模基准，大幅拓展了 AI 智能体的评测前沿。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 18 种智能体-底座配置、同基座严密消融、12小时扩展测试、去标识化防污染实验及全样本失败归因分析，工作扎实厚重。
- 写作质量: ⭐⭐⭐⭐⭐ 组织严整明晰，术语界定严格规范，图表呈现信息密集且极富洞察力。
- 价值: ⭐⭐⭐⭐⭐ 为生命科学与大模型智能体的交叉融合提供了极其珍贵的基石级基础设施与未来架构指南。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] CoMind: Towards Community-Driven Agents for Machine Learning Engineering](../../ICLR2026/llm_agent/comind_towards_community-driven_agents_for_machine_learning_engineering.md)
- [\[NeurIPS 2026\] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks.md)
- [\[NeurIPS 2026\] TerminalWorld: Benchmarking Agents on Real-World Terminal Tasks](terminalworld_benchmarking_agents_on_real-world_terminal_tasks.md)
- [\[NeurIPS 2026\] UniClawBench: A Universal Benchmark for Proactive Agents on Real-World Tasks](uniclawbench_a_universal_benchmark_for_proactive_agents.md)
- [\[NeurIPS 2026\] GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations](groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations.md)

</div>

<!-- RELATED:END -->
