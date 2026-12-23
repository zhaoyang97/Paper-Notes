---
title: >-
  [论文解读] Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch
description: >-
  [ICLR 2027][优化/理论][贝叶斯优化] 本文提出智能体贝叶斯优化（Agentic BO）范式并实现 Sara + lenz 系统，由大语言模型智能体主导搜索策略与动态重构、由模块化 BoTorch 后端提供校准后的概率代理模型与不确定性估计，在无先验合成任务上保持与 Ax 相当的可靠性、在自然语言先验任务上显著超越 Ax 与 LLAMBO，并支持中途无损重构目标与约束。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "贝叶斯优化"
  - "智能体优化"
  - "代理模型增强"
  - "自动化研究"
  - "自然语言先验"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch

**会议**: ICLR 2027  
**arXiv**: [2608.00316](https://arxiv.org/abs/2608.00316)  
**OpenReview**: [https://openreview.net/forum?id=ZIF61XReMF](https://openreview.net/forum?id=ZIF61XReMF)  
**领域**: 优化/理论  
**关键词**: 贝叶斯优化, 智能体优化, 代理模型增强, 自动化研究, 自然语言先验  
**网页版**: [https://papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/](https://papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/)  

## 一句话总结
本文提出智能体贝叶斯优化（Agentic BO）范式并实现 Sara + lenz 系统，由大语言模型智能体主导搜索策略与动态重构、由模块化 BoTorch 后端提供校准后的概率代理模型与不确定性估计，在无先验合成任务上保持与 Ax 相当的可靠性、在自然语言先验任务上显著超越 Ax 与 LLAMBO，并支持中途无损重构目标与约束。

## 研究背景与动机
贝叶斯优化（Bayesian Optimization, BO）是高代价黑盒函数零阶优化的标准范式，其样本效率源于高斯过程（GP）代理模型对目标函数不确定性的显式建模以及采集函数在探索与利用之间的系统权衡。然而，标准 BO 框架（如 Ax、Optuna）在实验开始前就将代理模型、采集函数、搜索边界以及目标与约束的划分全部写死，形成固定的优化策略；即便 TuRBO、$\pi$BO 或近期交互式 BO（IBO-HPC、DynaBO）引入了一定程度的自适应或用户干预，其自适应规则与反馈注入机制仍由人工预先固定。另一方面，领域专家掌握着大量以自然语言、代码、文档和历史日志形式存在的非结构化先验知识，古典 BO 难以通过手工构造核函数来有效吸收这些异构信息。

大语言模型（LLM）具备消费多源上下文并做序列化推理的能力，但现有 LLM 驱动的优化工作陷入了两极分化的困境。一端是 LLM-as-optimizer（如 LLAMBO、OPRO、AgentHPO）及开放式自动化科研智能体（如 AI Scientist、ChemCrow），它们赋予 LLM 广泛的流程控制权与先验利用能力，却完全抛弃了显式的概率代理模型与后验不确定性估计，导致在缺乏明显语义结构或进入精细调优阶段时缺乏系统探索能力，极易停滞甚至不如随机采样。另一端是混合 LLM-BO 方法（如 BORA、LILO、Reasoning BO、LLINBO），它们保留了 GP 代理模型，但仅将 LLM 嵌入固定流水线中的单一环节（如核设计、采集函数选择或候选点打分），介入时机与外围策略依旧锁死，无法根据观测证据或需求变更动态调整搜索边界、采集策略甚至重定义优化问题。

本文的切入角度是借鉴工具使用范式，把「语义推理与策略决策」和「校准概率建模与数值采集」解耦并由智能体居于控制中心。**核心 idea：提出智能体贝叶斯优化（Agentic BO）范式，将单轮采集步骤拓展为元层面的审议决策过程——由 LLM 智能体 Sara 负责问题建模、先验提取、诊断审查与策略动态调整，而模块化 BO 后端 lenz 以原始试验日志为唯一真相源，通过结构化命令行接口提供可随时无损重构的 GP 代理模型与采集引擎。**

## 方法详解

### 整体框架
Agentic BO 将传统 BO 中固定策略的「拟合代理→最大化采集函数→评估」闭环，改写为以智能体为核心的元层面决策循环。每轮高代价黑盒评估之前，智能体可以基于已收集试验数据、当前优化配置、外部自然语言上下文与历史审议轨迹，反复执行零黑盒评估成本的计算动作（探测后端诊断、请求候选建议或持久重构问题配置），最终由智能体自主决定采纳、微调或覆盖代理模型的建议并提交真实评估，或在满足要求时终止实验。论文通过两个核心模块落地这一范式：推理智能体 **Sara** 与基于 GPyTorch/BoTorch 的命令行后端 **lenz**。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["外部上下文与试验数据<br/>自然语言描述 / 新需求 / 历史观测"] --> B["元层面决策循环<br/>审议状态与三类动作选择"]
    B --> C["无损模块化后端 lenz<br/>原始日志驱动的四类 CLI 原语"]
    C -->|probe / propose / reconfigure| B
    B -->|evaluate: 采纳、微调或覆盖候选| D["黑盒评估接口<br/>返回真实观测指标"]
    D -->|追加观测至日志| A
    B -->|stop| E["输出最优可行解 / Pareto 前沿"]
    F["智能体行为规范 Sara<br/>主导权 / 逐轮反思 / 自适应开局"] -.->|系统提示约束审议策略| B
```

### 关键设计

**1. 元层面决策循环：把固定采集规则升级为可审议、可覆盖的双层控制**

经典 BO 的固定策略把「代理模型给出排名建议」和「选定下一个评估点」合并为一次固定的 $\arg\max$ 调用，导致优化器既无法质疑拟合糟糕的代理模型，也无法按阶段改变搜索行为。为此，本文将每次昂贵评估之间的过程建模为受元层面 MDP（metalevel MDP）启发的审议过程：在第 $t$ 次评估后的第 $j$ 步内部审议中，智能体观测状态包含已收集试验数据、当前后端配置、只增不减的外部上下文（新指令可在语义上覆盖旧指令）以及保留的审议与工具调用历史，并从三类动作中选择下一步操作：

$$\mathcal{A} = \mathcal{A}_{\text{comp}} \cup \mathcal{A}_{\text{eval}} \cup \{\text{stop}\}$$

其中计算动作 $\mathcal{A}_{\text{comp}}$ 进一步分为只读探测（`probe`）、持久配置修改（`reconfigure`）与候选生成（`propose`），不消耗黑盒评估预算；只有评估动作 $\mathcal{A}_{\text{eval}}$ 真正调用昂贵黑盒并推进试验计数 $t$。这一抽象在数学上统一了三类范式：若不调用后端即退化为 LLM-as-optimizer；若配置固定且每步直接采纳单次建议即退化为标准 BO；完整的探测、重构与覆盖能力则构成了 Agentic BO。它赋予系统两层额外控制权：元层面可随后端反馈动态编排计算动作序列，评估层面可由智能体结合先验采纳、局部微调或直接覆盖代理模型的建议。

**2. 无损模块化后端 lenz：以原始试验日志为唯一真相源的 CLI 引擎**

要让智能体在运行中途自由修改边界、采集函数甚至目标与约束，后端必须做到「改配置不丢历史数据、接口简洁到单页参考文档即可驱动」。lenz 基于 GPyTorch 和 BoTorch 构建，核心架构原则是将包含原始试验日志、事件日志和可变配置槽的 `Frame` 作为唯一真相源；所有输出指标彼此独立存储，不预先绑定为目标或约束角色，GP 代理模型（默认采用输入归一化、输出标准化与 Matérn 核）作为派生对象按需重建，并通过按研究实例常驻的后台守护进程避免缓存不一致。

在接口设计上，lenz 将全部 BO 原语收敛为四组返回统一 JSON 格式的命令行工具：`create` 用于根据初始上下文实例化搜索空间、目标、约束与默认采集函数；`suggest` / `submit` / `observe` 将「生成候选」与「提交评估」解耦——`suggest` 支持批量 fantasization、指定局部边界 `--bounds` 或围绕当前最优点 `--around` 生成候选而不改动日志，只有 `submit` 标记在途试验、`observe` 写入真实结果；`set-bounds` / `set-acqf` / `set-objectives` / `set-constraints` 支持中途持久修改搜索边界、采集函数（如从 noisy logEI 切到 UCB 或 EHVI）乃至目标与约束的划分；`diagnostics` / `predict` / `score` / `incumbent` / `pareto` / `trials` / `status` 提供只读探测，尤其是 `diagnostics` 返回交叉验证 $R^2$、GP 超参数与各维度敏感度，让智能体能够像 BO 专家一样判断代理模型当前是否可信。

**3. 智能体行为规范 Sara：防止偷懒退化与盲目开局的系统提示设计**

作者将推理 LLM（默认 Claude Opus 4.8，实验亦验证 GPT 5.5 等模型）装入轻量工具框架 `pi`（仅开放 `read` 与 `bash` 工具），通过 `SYSTEM.md` 与 `LENZ_REF.md` 驱动优化循环。早期实测发现，即便拥有完整的 lenz CLI，通用代码智能体仍会出现几类典型退化行为：缺乏明确主导权时会偷懒把一切决定甩给代理模型，退化为普通 BO；在 `bash` 环境下倾向于写脚本批量循环调用 `suggest` 而跳过逐轮反思；即使已有很强的自然语言先验，仍习惯先浪费预算跑 Sobol 预热。

为此，Sara 的系统提示明确规定了五项核心指令：确立「智能体主导、代理模型辅助」的决策定位；要求每个 `suggest → evaluate → observe` 周期都作为独立推理步骤解读结果；采用按先验信号强弱分级的自适应开局策略（强先验直接测具体配置、中等先验先缩边界采样、无先验再做空间填充）；显式禁止典型反模式（盲信低质量后验、把预测值当观测值记录、忽略上下文信号）；以及在每次提交前强制显式陈述当前信念与本次试验的验证目的，既锚定决策又便于事后审计。

### 一个完整示例：神经网络缩放律中途重构
在合成神经网络缩放律（Chinchilla 形式，5 维搜索空间包含学习率、宽度、深度、dropout 与 token 数，输出验证 `logloss` 与计算量 `flops`）实验中，第一阶段用户指令要求在硬约束 $\text{flops} \le 500\text{ PFLOP}$ 下最小化 `logloss`。Sara 先通过 `lenz create` 建立单目标受约束研究，利用 noisy constrained logEI 完成约 20 轮评估并逼近可行最优解。中途用户变更需求，要求在 $\text{flops} \in [200, 700]\text{ PFLOP}$ 区间内刻画完整的损失-计算量 Pareto 前沿。Sara 无需重启或丢弃数据，直接调用 `set-objectives` 将 `flops` 从约束提升为第二个最小化目标，调用 `set-constraints` 将硬上限改为区间约束，并用 `set-acqf` 切换为基于超体积的采集函数；由于 lenz 的原始日志完整保留了前 20 轮的 `logloss` 与 `flops` 观测，新配置立刻复用全部历史数据并迅速恢复 Pareto 前沿。

## 实验关键数据

实验覆盖三类基准：无自然语言先验的合成函数（Branin 2-D、Hartmann 6-D、Constrained Hartmann 6-D、Ackley 10-D/20-D 以及 2–8D 双目标 GP 采样路径）、带自然语言描述的超参数优化基准 LCBench（7-D，3 个数据集）以及 4 个连续流有机化学反应产率优化任务（6-D，Suzuki–Miyaura、Mizoroki–Heck、Buchwald–Hartwig、Grignard）。为防止 LLM 记忆标准测试函数最优解，所有合成基准均做了参数重命名、单位超立方体归一化、每个随机种子独立平移最优点（最高平移各维范围的 1/4），并在随机 token 命名的沙盒中运行。所有指标均取 10 个随机种子的中位数（报告 $q_{25}$–$q_{75}$ 四分位区间）。

### 主实验
下表汇总 Table 3 中各方法在最终简单遗憾（simple regret，越低越好）上的中位数对比，粗体表示该行最优中位数以及双侧 Mann–Whitney 检验（$p \ge 0.05$）下无显著差异的方法（所有 LLM 基线与 Sara 默认使用 Claude Opus 4.8 high，另列 Sara + GPT 5.5 对比）：

| 基准任务 | 维度 / 预算 | Sobol | Ax | LLAMBO | Centaur | Sara (Opus 4.8) | Sara (GPT 5.5) |
|---|---|---|---|---|---|---|---|
| Branin | 2-D / 50 | 1.2241 | 0.0006 | 0.6140 | 0.2328 | 0.0020 | **0.0000** |
| Hartmann-6 | 6-D / 100 | 1.2235 | **0.0116** | 1.0756 | 0.2848 | **0.0114** | **0.0038** |
| Constr. Hartmann-6 | 6-D / 100 | 2.2844 | **0.0118** | 3.0216 | – | **0.0039** | **0.0090** |
| Ackley-10 | 10-D / 150 | 19.3208 | **4.3349** | 17.3726 | 11.7241 | **4.0033** | **3.5395** |
| Ackley-20 | 20-D / 200 | 20.2772 | 6.5389 | 17.7163 | 15.0561 | 7.3978 | **0.7797** |
| Suzuki–Miyaura | 6-D / 40 | 64.1551 | **1.3062** | 38.6083 | 20.4683 | **0.4564** | **0.3365** |
| Mizoroki–Heck | 6-D / 40 | 64.2884 | 2.2505 | 24.5770 | 39.0392 | 0.7301 | **0.1975** |
| Buchwald–Hartwig | 6-D / 40 | 80.6547 | 7.4335 | 38.7766 | 66.8719 | **0.3391** | **0.1564** |
| Grignard | 6-D / 40 | 75.8200 | 7.0111 | 36.6279 | 22.5169 | 1.8336 | **0.0672** |
| LCBench Airlines | 7-D / 80 | 2.2888 | 1.3032 | 1.2149 | 2.7764 | 1.2140 | **1.0007** |
| LCBench Covertype | 7-D / 80 | 10.4014 | **3.6258** | **3.3835** | 9.3576 | **3.4976** | **3.4077** |
| LCBench Dionis | 7-D / 80 | 12.5219 | 3.0078 | 4.9541 | 15.5670 | **2.6046** | **2.4248** |

### 消融实验
论文围绕代理后端价值、自然语言先验、模型能力与推理预算开展了系统消融（主要以曲线图 Fig. 10–13、Fig. 17–20 呈现，关键结论汇总如下）：

| 消融维度 | 对比配置 | 核心观察与影响 |
|---|---|---|
| 代理模型后端（Fig. 10, 19, 20） | Full Sara (`bash + lenz`) vs. `bash-only`（仅保留日志记账，隐藏代理预测/诊断/建议） | 在强耦合函数（Hartmann、Ackley）及 4D–16D 随机 GP 采样路径上，完整后端收敛更稳、跨种子方差更小且随维度升高优势拉大；在近似可分的化学/LCBench 任务上 `bash-only` 可靠坐标下降追平甚至略快，但方差显著增大 |
| 自然语言先验（Fig. 11） | Sara w/ prior vs. Sara w/o prior | 去掉任务描述后，LCBench 与 Mizoroki–Heck 早期遗憾显著变差、最终解也略差，收敛速度退回与 Ax 相近，说明先验直接驱动热启动与区域聚焦 |
| 推理努力程度（Fig. 17） | `off` / `low` / `medium` / `high` | 在 Ackley-10 与 LCBench Dionis 上几乎无差异；在 Mizoroki–Heck 上 `off` 在热启动阶段反而略优，因系统提示已强制每步输出理由，过多额外思考偶尔会过度怀疑强先验而浪费早期预算去探边 |
| 底座模型能力与家族（Fig. 12, 13, 18） | Opus 4.8 vs. Sonnet 4.6 vs. Haiku 4.5；Opus 4.8 vs. GPT 5.5 | Haiku 4.5 在重度依赖 lenz 工具调用的 Ackley-10 上明显掉队，但在先验主导的任务上差距较小；GPT 5.5 在有先验任务与多数最终遗憾指标上更强，但 token 消耗约为 Opus 4.8 的 1.5–2×，且 Opus 4.8 在无先验任务上收敛更快、更省 token |

### 关键发现
- **无先验兜底与有先验加速兼得**：在无先验合成函数上，LLAMBO 与 Centaur 因缺乏校准代理模型频繁不如随机采样，而 Sara 退化到与 Ax 持平甚至在 Ackley-20 上大幅领先；在化学反应任务上，Ax 需要摸索很久、LLAMBO 热启动后早早停滞，只有 Sara 同时做到「靠先验秒定有效反应区间 + 靠 GP 后验精细逼近全局最优」。
- **自然语言先验不仅改变热启动，还重塑全程工具使用模式**：在 Buchwald–Hartwig 轨迹统计（Fig. 8）中，有先验时 Sara 迅速跳过泛化 `suggest`，转而高频使用 `suggest --bounds` 与 `suggest --around` 做局部精炼；无先验时则长期依赖全局代理建议。中段普遍调用 `diagnostics` 审查代理拟合质量，末段用 `incumbent`/`status` 审计收尾。
- **标准合成基准存在预训练泄露隐患**：在 `bash-only` 消融中，即便对最优点做了随机平移、重命名参数并套上随机沙盒，智能体仍从观测模式中直接认出了经典测试函数（Hartmann-6 识别率 4/10、Constrained Hartmann-6 为 3/10、Ackley-10 高达 10/10），随后切换为局部二次拟合等针对性策略加速收敛。在彻底不存在于预训练语料的 12-D/16-D 随机 GP 采样路径上，lenz 代理后端的不可替代性才完全凸显。
- **代码智能体在 `bash-only` 下会自发「重造轮子」**：没有 lenz 时，智能体会自发采用空间填充初始化、坐标下降、局部二次代理拟合，甚至在受约束 Hartmann 上用纯原生 Python `math` 和列表手写完整 GP 与 BO 循环——这从侧面印证了校准代理模型是高能智能体的内在需求，原生提供 lenz 避免了脆弱且耗时的重复造轮子。

## 亮点与洞察
- **以原始试验日志为唯一真相源的后端解耦设计**：lenz 把指标观测与「目标/约束」角色彻底解耦，所有配置变更都只是视图与采集规则的切换而非数据重建。这种「数据不可变、问题定义可变」的架构让中途把约束升级为目标、从单目标切多目标 Pareto 搜索变得零成本，对现实中需求频繁演化的科研与工程调优极具实用价值。
- **将「先验定位」与「后验精炼」的优势无缝拼合**：化学反应实验清晰揭示了纯 BO 与纯 LLM 优化器的互补短板——BO 慢在冷启动、LLM 弱在精细收敛。让智能体掌控高层策略并按需查阅 `diagnostics`（交叉验证 $R^2$ 与维度敏感度）来决定何时信任代理模型，提供了一个可复用到其他科学实验闭环（如材料配方、硬件参数寻优）的通用工具协同范式。
- **揭示 LLM 优化评测的基准识别盲区**：论文通过 `bash-only` 轨迹审计实证指出，哪怕平移最优点和匿名化参数，强 LLM 仍能从函数响应形状认出 Ackley/Hartmann 等经典函数。这一发现提醒社区在评测 LLM 优化器时必须引入随机 GP 样本路径等无法被记忆的动态基准。

## 局限与展望
- **仅限于结构化参数空间**：当前 Sara 与 lenz 假设搜索空间由有界连续、离散序数或类别变量构成，便于直接套用 GP 核函数；对于代码 diff、分子图或开放式设计文档等非结构化搜索空间尚未覆盖，未来需要引入结构化表示学习或结构化核函数来扩展后端。
- **对系统提示与接口表述敏感**：作者明确指出系统提示词的措辞显著影响工具使用质量，且代码模型固有的「省轮次」习惯仍会导致其在 bash 中偶尔批量循环调用 `suggest`，要彻底强制「每轮评估后单步反思」需在框架层而非仅靠提示词约束。
- **运行非确定性与工具使用惯性**：LLM 驱动导致同一种子配置的重复运行轨迹差异较大，且早期形成的工具调用习惯（如偏重 `suggest` 还是 `predict`/`score`）容易惯性延续至全程；另外本文尚未将 token 成本与后端计算成本纳入显式优化目标，未来可基于附录 E 给出的完整元层面 MDP 目标通过强化学习微调专用 Agentic BO 模型。

## 相关工作与启发
- **vs Ax / TuRBO / $\pi$BO / DynaBO（经典与交互式 BO）**：经典与交互式 BO 依托校准 GP 保证了样本效率，但策略更新规则和先验注入形式在运行前即已固定；本文保留 BoTorch 代理底座但把控制权交给 LLM 智能体，使其能消费非结构化文本并在中途自由改写策略与问题定义。
- **vs BORA / LILO / LLINBO / Reasoning BO（混合 LLM-BO）**：这类方法虽结合了 LLM 与 GP，但 LLM 仅固定担任核设计、候选过滤或偏好翻译等单一组件，触发条件仍靠人工启发式；本文让智能体成为控制中心，自主决定何时探测、何时重构、何时覆盖代理建议。
- **vs LLAMBO / OPRO / Centaur（LLM-as-optimizer 与半混合自动科研）**：LLAMBO 直接靠文本表格预测下一点，缺乏校准不确定性导致在精细优化与无先验任务上大幅落后；Centaur 仅在提示词中被动暴露 CMA-ES 内部状态且按固定比例（30%）介入，无法主动探测或重构优化器。Sara 通过结构化 CLI 实现双向、全生命周期的代理协同，在全部三类基准上实现了明显超越。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 清晰定义 Agentic BO 范式与元层面审议抽象，并以无损重构的 CLI 后端将 LLM 决策与 BoTorch 代理深度耦合，定位精准。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖无先验合成、超参优化、化学反应、中途重构及随机 GP 路径，消融覆盖后端、先验、模型能力/家族、推理预算与 token 成本，且主动排查了基准泄露问题。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰、形式化抽象克制准确，系统提示设计、工具调用轨迹与反模式分析坦诚透明。
- 价值: ⭐⭐⭐⭐⭐ `Sara + lenz` 的架构范式直接面向高代价、有领域知识且需求动态演化的真实科研与工程调优场景，具有很高的落地与复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors](hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors.md)
- [\[ICLR 2026\] HeuriGym: An Agentic Benchmark for LLM-Crafted Heuristics in Combinatorial Optimization](../../ICLR2026/optimization/heurigym_an_agentic_benchmark_for_llm-crafted_heuristics_in_combinatorial_optimi.md)
- [\[AAAI 2027\] LIMBO: LLM-Guided Interpretable Mechanism-Calibrated Bayesian Optimization](../../AAAI2027/optimization/limbo_llm-guided_interpretable_mechanism-calibrated_bayesian_optimization.md)
- [\[ICLR 2026\] Combinatorial Bandit Bayesian Optimization for Tensor Outputs](../../ICLR2026/optimization/combinatorial_bandit_bayesian_optimization_for_tensor_outputs.md)
- [\[ICLR 2026\] Symmetry-Aware Bayesian Optimization via Max Kernels](../../ICLR2026/optimization/symmetry-aware_bayesian_optimization_via_max_kernels.md)

</div>

<!-- RELATED:END -->
