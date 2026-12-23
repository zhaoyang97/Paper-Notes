---
title: >-
  [论文解读] DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis
description: >-
  [ICLR 2027][代码智能][Text-to-Datalog] 本文构建了包含 136 个 Soufflé 方言任务的 Text-to-Datalog 评测基准 DatalogBench，通过变异分析验证的执行预言机系统评测 6 个大语言模型与 2 个编程智能体，发现直接提示最高精确匹配仅 75.7% 且以辅助谓词未声明导致的编译失败为主，而编程智能体虽达 86.8% 并几乎消除编译错误，但在递归推理与辅助谓词分解上仍存在显著语义短板。
tags:
  - "ICLR 2027"
  - "代码智能"
  - "Text-to-Datalog"
  - "程序合成"
  - "声明式逻辑编程"
  - "递归推理"
  - "代码评测基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis

**会议**: ICLR 2027  
**arXiv**: [2609.37233](https://arxiv.org/abs/2609.37233)  
**OpenReview**: [https://openreview.net/forum?id=gQNIsKfOh5](https://openreview.net/forum?id=gQNIsKfOh5)  
**代码**: [https://github.com/ZJU-PL/DatalogBench](https://github.com/ZJU-PL/DatalogBench)  
**领域**: 代码智能  
**关键词**: Text-to-Datalog, 程序合成, 声明式逻辑编程, 递归推理, 代码评测基准  
**网页版**: [https://papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/](https://papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/)  

## 一句话总结
本文构建了包含 136 个 Soufflé 方言任务的 Text-to-Datalog 评测基准 DatalogBench，通过变异分析验证的执行预言机系统评测 6 个大语言模型与 2 个编程智能体，发现直接提示最高精确匹配仅 75.7% 且以辅助谓词未声明导致的编译失败为主，而编程智能体虽达 86.8% 并几乎消除编译错误，但在递归推理与辅助谓词分解上仍存在显著语义短板。

## 研究背景与动机
Datalog 是一种基于无函数 Horn 子句、以最小不动点（least fixed point）为语义的声明式逻辑编程语言，凭借表达力强的递归与可预测语义，广泛应用于静态程序分析（如 Doop、Soufflé、CodeFuse-Query）、网络验证、分布式系统与大规模图分析。然而手写 Datalog 程序门槛极高，开发者必须同时推理递归不动点、关系连接与分层否定（stratified negation）。已有的符号化 Datalog 合成器（如 ALPS、ProSynth、EGS、GenSynth）虽然在小规模程序上能提供较强语义保证，却要求用户以输入输出事实表（正反例）加上规则模板或语言偏置作为规约——在真正需要合成器辅助的场景中，手工构造目标关系的完整事实实例本身就占据了绝大部分工作量。

相比之下，以自然语言问题配合关系模式（schema）作为规约更为直观，大语言模型（LLM）也使直接从文本合成 Datalog 成为可能（例如 LogicLoc 已开始利用 LLM 生成 Soufflé 查询来做代码定位）。但此前学术界缺乏针对 Text-to-Datalog 合成可靠性的系统基准：主流代码生成基准（HumanEval、EvalPlus、SWE-bench）面向命令式语言，错误程序往往仍能运行，测试集强度决定检出率；而 Text-to-SQL 基准（Spider、BIRD、Spider 2.0）则几乎不考察递归查询，也未按参考程序是否发明辅助谓词来切片评测。

要真实评测概率式语言模型能否满足 Datalog 严格的逻辑语义，基准必须同时满足三项语言特性要求：包含递归参考程序并以最小不动点执行结果判分；在规约中故意省略辅助谓词以检验模型的谓词发明（predicate invention）能力；将静态类型/安全/分层检查导致的编译失败与编译通过后的语义错误分开度量。**核心 idea：从真实 Datalog 工程与合成基准中策展并规范化 136 个跨领域 Text-to-Datalog 任务，分离演示实例与经变异分析验证的留出评测变体，并结合声明修复诊断与结构切片，系统揭示 LLM 与编程智能体在编译良构性、递归不动点与谓词分解上的真实能力边界。**

## 方法详解

### 整体框架
DatalogBench 将每个 Text-to-Datalog 任务形式化为六元组 $\tau_i = (q_i, \mathcal{R}_i^{\mathrm{in}}, \mathcal{R}_i^{\mathrm{out}}, d_i, \mathcal{D}_i, \mathcal{T}_i)$，包含自然语言问题、输入输出关系签名、可选关系描述、单个演示实例（用于少样本提示或智能体执行反馈）以及严格隔离的一组留出评测变体。整个工作流由上游四阶段基准构建管线与下游多模式执行评测闭环组成：上游从四个开源 Datalog 工件采集参考程序，经模式规范化、预言机验证与人工规约标注形成 136 个任务与 251 个留出变体；下游在 Soufflé 2.5 引擎上分别评测直接提示（24 个模型×提示组合）与多轮编程智能体，并输出编译通过率、精确匹配率与声明修复诊断指标。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["四类开源 Datalog 工件<br/>Soufflé / EGS / GenSynth / CodeFuse-Query"] --> B["四阶段基准构建与规范化<br/>采集→重命名定型→预言机校验→人工标注"]
    B --> C["留出变体与变异分析验证<br/>251 个留出变体 + 8 类变异算子审计"]
    C --> D["评测输入<br/>问题 + 关系签名/描述 + 可选演示实例"]
    D -->|直接提示| E["24 组 LLM 直接生成"]
    D -->|多轮反馈| F["编程智能体交互<br/>仅在演示实例上获取编译/元组差异反馈"]
    E --> G["Soufflé 2.5 留出执行判分<br/>分离 CP / EX 与声明自动修复 EX†"]
    F --> G
```

### 关键设计

**1. 四阶段基准构建与规范化：消除上游记忆并保证规约确定性**

直接拿开源 Datalog 程序评测 LLM 面临两大隐患：模型可能凭上游原始谓词名背诵代码，且部分程序包含复杂代数数据类型、组件扩展或未充分约束的语义。为此，作者从 Soufflé、EGS、GenSynth 与 CodeFuse-Query（将其 Gödel 查询重写为标准 Soufflé）中收集 287 个候选程序，经去重、剔除复杂类型/非核心扩展及规约审计后保留 136 个任务，覆盖程序分析（47）、图分析（33）、形式化推理（29）与知识发现（27）四个领域，其中 78 个任务含递归（最大强连通分量达 9 个互递归谓词）、59 个引入辅助谓词、34 个含分层否定、22 个含聚合。

规范化阶段对关系名重命名并统一类型纪律（除非涉及算术、聚合或序关系，否则将节点/变量/堆对象统一为 `symbol`，避免无意义的数值序），同时将 JSON 规约、独立 `.dl` 参考程序与输入输出事实目录解耦存储。预言机验证阶段不仅要求所有参考程序在 30 秒内通过 Soufflé 执行并与期望输出完全一致，还通过持续集成检查规则可达性与孤立输出（两项异常均为 0）。最后，人工标注阶段编写无歧义自然语言问题，要求显式点名所有输出关系并使用精确量词，且故意在规约中省略所有辅助谓词，把谓词发明与分解完全留给被测模型；对 15 个依赖非普适领域术语的任务额外附上不泄露程序结构的知识注释。

**2. 留出变体与变异分析验证：防止单实例过拟合并量化预言机判别力**

基于有限输入输出执行判分的最大风险在于“假阳性”——错误程序恰好在简单测试集上输出与参考程序一致，或在交互式反馈下过拟合演示实例。DatalogBench 为每个任务严格分离单个演示实例 $\mathcal{D}_i$ 与平均 1.85 个（共 251 个、范围 1–7 个）留出评测变体 $\mathcal{T}_i$：编程智能体或少样本提示只能看到 $\mathcal{D}_i$，最终所有指标只在候选程序冻结后于 $\mathcal{T}_i$ 上计算。同时保留数据规模的长尾分布（输入/输出元组中位数为 10 和 5，均值达 82 和 1,517），使指针分析与大图可达性等任务在非平凡规模下暴露缺陷。

为定量界定执行预言机的区分能力，作者引入软件测试中的变异分析（mutation analysis）：首先对全部 136 个参考程序施加三类核心语义变异（删除规则、删除体原子、重绑定连接变量），在 1,521 个可编译变异体中留出变体成功区分 1,440 个（原始变异得分 94.7%，较仅用首个变体的 81.9% 提升 12.8 个百分点）；为避免“用筛选变体的算子自测”偏差，又引入否定移除、聚合替换、分组变量修改、比较边界偏移与常量扰动五类新算子，在 800 个可编译变异体中区分 693 个（86.6%）。此外，针对 58 个单变体任务独立生成 499 个新输入复测全部 3,434 个已通过程序，仅检出 6 个真正错误程序（均来自 DeepSeek V4 Flash 非思考模式），证实核心结论稳健。

**3. Soufflé 2.5 留出执行判分与声明修复诊断：解耦机械语法错误与真实语义推理**

在 Datalog 中，一个未声明的辅助谓词、变量类型冲突或违反分层否定的规则都会在静态检查阶段直接被编译器拒绝，程序根本无法到达执行阶段。因此，DatalogBench 将核心指标拆分为编译通过率（CP）与精确匹配率（EX）：设任务 $i$ 的候选程序通过编译为 $C_i=1$，在全部 $m_i$ 个留出变体上均精确匹配期望输出为 $M_i=1$，则

$$\mathrm{CP}(\mathcal{T})=\frac{1}{|\mathcal{T}|}\sum_{i\in\mathcal{T}}C_{i},\qquad \mathrm{EX}(\mathcal{T})=\frac{1}{|\mathcal{T}|}\sum_{i\in\mathcal{T}}M_{i}$$

进一步地，由于 Soufflé 强制要求为每个自定义辅助谓词显式书写带类型的 `.decl` 声明，这一方言约束容易掩盖模型规则本身的逻辑质量。作者设计了诊断指标“声明修复后精确匹配（$\mathrm{EX}^{\dagger}$）”：在不增删改任何一条规则的前提下，仅根据规则体中绑定各变量的已有关系类型自动推导并补全缺失的辅助谓词声明，再重新编译执行。通过对比 EX 与 $\mathrm{EX}^{\dagger}$，能够清晰量化“方言声明疏漏”与“规则语义错误”各自造成的损失。

**4. 多维度评测矩阵与结构切片：隔离提示信息、测试时思考与智能体闭环的影响**

评测覆盖四家厂商的 6 个前沿模型（GPT 5.6 Sol、Claude Opus 5、Gemini 3.8 Flash、DeepSeek V4 Pro 以及同一底层模型开启/关闭思考模式的 DeepSeek V4 FT 与 FNT），在“仅签名 vs 签名+自然语言描述”和“零样本 vs 单输入输出示例”两个维度构成 24 组直接提示实验（每组运行 3 次，采用任务级百分位 Bootstrap 置信区间与双侧符号翻转检验）。同时，评测 Codex CLI（配 GPT 5.6 Sol）与 Claude Code（配 Claude Opus 5）两个编程智能体在仅给关系签名、无示例条件下的 4 轮交互表现：智能体可使用本地文件与 Shell 工具，每轮结束后评测框架在演示实例上运行候选程序并返回编译错误或受限的差异元组样本，直到在演示实例上完全通过或达到轮次上限。最后，按“是否递归”与“参考程序是否使用辅助谓词”交叉切片，并控制程序复杂度协变量进行分层与回归估计，精确定位两类结构挑战的独立影响。

## 实验关键数据

### 主实验

表 1 汇总了 6 个 LLM 在零样本直接提示（3 次运行均值±标准差）及 2 个编程智能体（4 轮交互，仅签名无示例）上的核心结果：

| 模型 / 智能体 | 模式与设置 | CP (%) | EX (%) | EX† (%) | 说明 |
|---|---|---|---|---|---|
| GPT 5.6 Sol | 零样本 · 仅签名 | 74.3 ± 0.7 | 53.2 ± 1.5 | 59.8 | 补全声明可挽回 6.6 点 |
| GPT 5.6 Sol | 零样本 · 含描述 | 75.5 ± 1.7 | 55.4 ± 2.1 | 61.3 | 描述增益有限 |
| Claude Opus 5 | 零样本 · 仅签名 | 85.5 ± 1.1 | 64.2 ± 0.4 | 64.2 | 单示例达直接提示最高 75.7% |
| Claude Opus 5 | 零样本 · 含描述 | 83.8 ± 2.7 | 63.0 ± 2.4 | 63.0 | 声明修复无额外增益 |
| Gemini 3.8 Flash | 零样本 · 仅签名 | **87.5 ± 0.0** | **65.7 ± 1.1** | 69.9 | 零样本下 CP 与 EX 均最高 |
| Gemini 3.8 Flash | 零样本 · 含描述 | **86.3 ± 0.4** | **67.2 ± 2.4** | 69.9 | 零样本最佳整体表现 |
| DeepSeek V4 Pro | 零样本 · 仅签名 | 62.5 ± 2.2 | 45.6 ± 2.5 | 54.7 | 声明修复挽回 9.1 点 |
| DeepSeek V4 FT | 零样本 · 仅签名 | 60.0 ± 1.1 | 45.3 ± 2.6 | 57.1 | 思考模式声明遗漏多，修复后 +11.8 点 |
| DeepSeek V4 FNT | 零样本 · 仅签名 | 67.9 ± 2.2 | 43.4 ± 1.5 | 43.4 | 非思考模式 CP 更高但语义更弱 |
| Codex / GPT 5.6 Sol | 智能体 · 4 轮 · 仅签名 | **99.8 ± 0.4** | 83.1 ± 1.3 | — | 较匹配直接提示 +29.9 点（8 轮 84.6%） |
| CC / Claude Opus 5 | 智能体 · 4 轮 · 仅签名 | 99.3 ± 1.3 | **86.8 ± 2.2** | — | 较匹配直接提示 +22.5 点（8 轮 86.8%） |

作为对照，在偏向符号合成器（直接在首个评测变体上学习并评测，且框架自动补全声明）的协议下，EGS、GenSynth 与 ProSynth 的 EX 最高分别仅达 36.0%、25.4% 与 8.1%。

### 消融实验

表 2 从提示因素、结构切片（是否递归 × 是否含辅助谓词）与智能体增益构成三个维度汇总核心分析数据：

| 分析维度 | 对比配置 / 任务切片 | 关键指标变化 (EX) | 说明 |
|---|---|---|---|
| 提示因素 | 加入 1 个输入输出示例（仅签名 / 含描述） | +6.9 / +5.7 点 | 95% CI 分别为 [3.1, 10.6] 与 [2.3, 9.1]，显著有效 |
| 提示因素 | 仅签名 → 关系自然语言描述 | +1.4 点 | 95% CI [-0.1, 3.0]，p = 0.0879，无统计显著性 |
| 声明修复 | 24 组直接提示整体（EX → EX†） | +5.5 点 | 885 份仅缺辅助谓词声明的程序中有 856 编译通过、534 精确匹配 |
| 结构切片（直接提示） | 递归 (78) vs 非递归 (58) | 23.5%–51.3% vs 67.8%–85.1% | 控制复杂度后分层差距仍达 -27.8 点 |
| 结构切片（直接提示） | 含辅助谓词 (59) vs 无辅助谓词 (77) | 20.9%–53.1% vs 60.2%–75.3% | 控制复杂度后分层差距仍达 -18.1 点 |
| 复合结构（智能体） | 兼具递归与辅助谓词 (47) vs 二者皆无 (46) | Codex 68.8% vs 97.8%；CC 74.5% vs 97.1% | 智能体大幅缩小差距，但复合难题仍远未饱和 |
| 失败转移（智能体） | 编译失败 / 编译但错误（每轮任务数） | Codex: 35.0→0.3 / 28.7→22.7；CC: 19.7→0.3 / 29.0→17.0 | 编译错误近乎清零，残余语义错误高度集中在递归任务（19.0/22.7 与 14.7/17.0） |

### 关键发现
- **直接提示的头号杀手是未完成的谓词发明**：在 9,792 次直接提示评测中，27.2% 编译失败、14.8% 编译通过但语义错误。全部 2,665 例编译失败中，53.7% 源于辅助谓词未声明（37.0%）或定义规则无法定型（16.7%），其次是 Soufflé 方言语法错误（25.8%，如规则头写聚合、用 `not` 替代 `!`）、常量/模式类型错误（12.8%）以及变量安全性与分层违反（5.8%）。
- **示例比关系描述管用，且思考模式易“想得深却忘声明”**：提供单个输入输出示例平均带来约 6 个百分点提升，而自然语言关系描述几乎不增效（+1.4 点不显著）。DeepSeek V4 FT（思考模式）在裸 EX 上仅略高于 FNT，但经声明修复后 $\mathrm{EX}^{\dagger}$ 跃升 11.8 点（57.1% vs 43.4%），说明思考模式更积极地做谓词分解，却更常遗漏 `.decl` 声明。
- **单演示实例反馈存在明显过拟合**：Codex 与 CC 每轮在演示实例上判定为精确通过的候选程序分别有 129.0 与 131.7 个，但留出变体分别拒掉了其中的 16.7 与 15.0 个，直接证明了分离留出变体的必要性。
- **递归并非“没想到”，而是“写不对”**：可解析的候选程序在递归任务上普遍包含递归环，失败根源在于基础情形缺失、归纳步变量绑定错误、无根据假设关系对称性，或混淆内置谓词参数顺序（如 `contains(sub, str)` 颠倒）。

## 亮点与洞察
- **用 `EX†` 精准剥离方言噪声与核心推理能力**：不修改任何规则、仅从绑定关系自动推导缺失 `.decl` 声明的诊断设计非常干净，避免了把 Soufflé 语法细节误判为逻辑推理失败，也让研究者看到不同模型在“分解意愿”上的隐藏差异。
- **以变异分析审计基准本身的判别力**：借鉴软件工程变异测试，用两阶段共 8 类变异算子量化执行预言机的下界（94.7% 与 86.6%），并叠加独立输入生成器复测单变体任务，为执行评测类基准树立了可复用的质量验证范式。
- **揭示神经符号分工的清晰边界**：实验明确展示机械性良构错误（声明、类型、安全检查）几乎可被编译器反馈或确定性检查 100% 消除，而真正需要模型与搜索协同攻关的是递归不动点构造与辅助谓词分解，这一分工思路可直接迁移到 SMT、Lean/Coq 或 SQL 递归查询合成任务中。

## 局限与展望
- **单一 Datalog 方言覆盖**：DatalogBench 仅针对 Soufflé 2.5 方言与执行引擎，未测试结论在 DDlog、Flix、Scallop 等类型与聚合机制不同的 Datalog 变体上的迁移性。
- **执行预言机仍非形式等价证明**：尽管变异得分较高，有限变体仍无法排除等价性以外的漏检（8 类算子未穷尽所有语义错误）；且部分任务规模相对紧凑，尚未覆盖含数百条规则与百万级事实的工业级大型程序分析系统。
- **智能体增益来源未完全解耦**：当前智能体设置同时提供了演示实例执行反馈与持久会话/Shell/文件脚手架，未设立“纯执行反馈无脚手架”消融组，难以拆分反馈信号与工具交互各自的贡献；此外任务均为固定静态规约，未评测多轮澄清用户意图的交互式编程场景。

## 相关工作与启发
- **vs 符号化 Datalog 合成器（ALPS / ProSynth / EGS / GenSynth / Möbius）**：传统方法以输入输出正反例（及元规则或候选空间）为规约，在小规模搜索空间内语义严谨但规约负担重、难以扩展；本文转向自然语言+模式规约，揭示 LLM 可到达许多示例搜索触及不到的任务，但需结合符号检查器兜底良构性与边界正确性。
- **vs Text-to-SQL 基准（Spider / BIRD / Spider 2.0）**：Text-to-SQL 聚焦复杂模式 grounding、连接与聚合，几乎不包含递归查询评测，也不追踪辅助谓词发明；DatalogBench 补齐了递归不动点、分层否定与中间谓词分解这一声明式编程核心维度。
- **vs 命令式代码基准（HumanEval / EvalPlus / SWE-bench）**：命令式代码错例通常仍可执行，依赖测试集强度判别；DatalogBench 既吸纳了 EvalPlus 强调强测试预言机的理念（通过变异分析），又针对声明式语言强静态检查的特点，将编译失败剖析与语义错误严格分离。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首个面向 Text-to-Datalog 的系统执行评测基准，切中递归不动点与谓词发明两个长期被忽略的维度。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 个前沿模型、24 组提示组合、2 个编程智能体、3 个符号基线，以及详尽的变异分析、声明修复与复杂度控制统计检验。
- 写作质量: ⭐⭐⭐⭐⭐ 论述克制严谨，对局限性、潜在污染、统计推断与代表性错误案例的剖析都非常透明扎实。
- 价值: ⭐⭐⭐⭐⭐ 为声明式程序合成与神经符号代码智能体提供了高质量、可复现的评测标准与明确改进方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Database Context Compression for Text-to-SQL on Real-World Large Databases](database_context_compression_for_text-to-sql_on_real-world_large_databases.md)
- [\[ACL 2025\] DynaCode: A Dynamic Complexity-Aware Code Benchmark for Evaluating Large Language Models in Code Generation](../../ACL2025/code_intelligence/dynacode_a_dynamic_complexity-aware_code_benchmark_for_evaluating_large_language.md)
- [\[AAAI 2027\] IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation](../../AAAI2027/code_intelligence/ichart2code_benchmarking_multimodal_large_language_models_for_interactive_chart_.md)
- [\[ACL 2025\] Personality-Guided Code Generation Using Large Language Models](../../ACL2025/code_intelligence/personality_guided_code_gen.md)
- [\[ACL 2025\] CodeReviewQA: The Code Review Comprehension Assessment for Large Language Models](../../ACL2025/code_intelligence/codereviewqa_the_code_review_comprehension_assessment_for_large_language_models.md)

</div>

<!-- RELATED:END -->
