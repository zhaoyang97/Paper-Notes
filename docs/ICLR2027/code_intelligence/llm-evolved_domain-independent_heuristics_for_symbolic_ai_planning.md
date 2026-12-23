---
title: >-
  [论文解读] LLM-Evolved Domain-Independent Heuristics for Symbolic AI Planning
description: >-
  [ICLR 2027][代码智能][符号 AI 规划] 本文通过基于 LLM 与 MAP-Elites 的演化代码搜索，首次自动发现超越人工设计 SOTA 的领域无关 C++ 符号规划启发式函数，在未见过的 2023 IPC Learning Track 测试集上解出 368/720 题（超过最强基线 `add` 的 352 题）并覆盖信息量-速度帕累托前沿。
tags:
  - "ICLR 2027"
  - "代码智能"
  - "符号 AI 规划"
  - "领域无关启发式"
  - "LLM 演化搜索"
  - "MAP-Elites"
  - "贪婪最佳优先搜索"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM-Evolved Domain-Independent Heuristics for Symbolic AI Planning

**会议**: ICLR 2027  
**arXiv**: [2605.29649](https://arxiv.org/abs/2605.29649)  
**OpenReview**: [https://openreview.net/forum?id=1UMm9d7raH](https://openreview.net/forum?id=1UMm9d7raH)  
**领域**: 代码智能  
**关键词**: 符号 AI 规划、领域无关启发式、LLM 演化搜索、MAP-Elites、贪婪最佳优先搜索  
**网页版**: [https://papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/](https://papernotes.org/ICLR2027/code_intelligence/llm-evolved_domain-independent_heuristics_for_symbolic_ai_planning/)  

## 一句话总结
本文通过基于 LLM 与 MAP-Elites 的演化代码搜索，首次自动发现超越人工设计 SOTA 的领域无关 C++ 符号规划启发式函数，在未见过的 2023 IPC Learning Track 测试集上解出 368/720 题（超过最强基线 `add` 的 352 题）并覆盖信息量-速度帕累托前沿。

## 研究背景与动机
符号 AI 规划（如物流调度、机器人动作编排与形式化验证）在 PSPACE 完全的状态空间中寻找满足硬正确性保证的动作序列，其实际求解能力几乎完全取决于启发式搜索中的代价估计函数。诸如 FF、LM-cut 和 merge-and-shrink 等经典领域无关启发式，往往需要规划研究者耗费数年进行理论推导与工程调优。近年来，两条技术路线开始改变这一格局：一方面，大语言模型已被证明能够为单个特定规划领域生成高质量启发式或策略；另一方面，以 FunSearch、AlphaEvolve 和 OpenEvolve 为代表的 LLM 演化代码搜索在单问题族算法发现上表现突出。

然而，将 LLM 引入符号规划始终面临两重瓶颈。直接把 LLM 当作规划器在推理时生成计划，既受幻觉困扰又无法提供完备性与可靠性保证，偏离了符号规划离线、低资源、高可信的核心场景；而现有的 LLM 生成启发式或广义规划策略大多局限于特定领域，依赖简单结构或单一问题族，尚未出现能跨任意陌生领域通用并击败人工 SOTA 的领域无关启发式。此外，启发式天然存在「信息量（少扩展状态）与单次评估速度（每秒高吞吐）」的双目标权衡，单标量适应度搜索极易过早收敛到单一风格，丢失有价值的中间变体。

本文选择在成熟的 Scorpion（Fast Downward 扩展）规划器上直接演化确定性 C++ 启发式插件：产出代码可无缝嵌入现有符号搜索框架，天然继承贪婪最佳优先搜索的健全性与完备性。**核心 idea：利用多模型 LLM 驱动的 diff 变异与编译修复，在按「信息量-速度」二维特征划分的多岛 MAP-Elites 档案库中演化 C++ 启发式代码，并以覆盖率与敏捷时间分数的加权混合作为连续适应度信号，从极简 `blind` 种子出发探索跨领域通用的高效启发式。**

## 方法详解

### 整体框架
整个系统构建在开源演化编程代理 OpenEvolve 之上，以 Scorpion 规划器的 C++ 启发式类 `MyHeuristic` 为演化对象，在 3 个独立岛屿上循环执行「生成 → 检查 → 修复 → 评估 → 入库」五步演化。每轮从岛屿的 MAP-Elites 网格中采样父代代码与该岛表现最好的若干个体，连同 Scorpion C++ API 文档一起送入随机采样的生成 LLM 产出 `SEARCH/REPLACE` 代码补丁；随后在最小测试问题上编译试运行，若编译或运行报错则交由修复 LLM 依据诊断日志最多修复 4 次；通过检查的候选程序在 100 道梯度难度的 Autoscale 训练集上以贪婪最佳优先搜索（GBFS）评估，计算混合适应度以及「信息量、评估速度」两个行为特征，最后落入对应网格单元，每格仅保留得分最高的精英个体，并每隔 10 轮在岛屿间迁移最优程序。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["种子 C++ 启发式<br/>blind 或 FF"] --> B["多模型与多岛演化机制<br/>采样父代 + 岛内 Top-3 + API"]
    B --> C["生成与编译修复闭环<br/>LLM 输出 diff 并编译检查"]
    C -->|编译/运行失败 ≤4 次| C
    C -->|通过检查| D["连续混合适应度评估<br/>100 题 Autoscale GBFS"]
    D --> E["二维 MAP-Elites 档案入库<br/>按信息量与速度分格留优"]
    E -->|周期迁移与下一轮| B
```

### 关键设计

**1. 多模型与多岛演化机制：在代码空间维持算法家族的多样性**

如果只在单一演化谱系上贪心迭代，种群很容易被某一类早期占优的启发式（如标准 FF 的微调版）垄断，难以跳出局部最优。本文同时从种群结构与变异算子两层引入多样性：种群层面维护 3 个相互独立的岛屿，每个岛各自拥有一套 $4 \times 4$ 的 MAP-Elites 网格，父代按轮询选岛、岛内均匀采样，且 prompt 只展示同岛历史最优个体，使不同岛屿可以自发演化出风格迥异的算法家族（例如删除松弛系与领域转移图 DTG 系），每隔 10 轮再将各岛最优程序跨岛迁移以交流有效技巧。

变异算子层面，系统不绑定单一模型，而是维护一个由 3 个推理模型（GLM-5.1、Kimi-K2.6、MiMo-v2.5-pro）组成的生成池与修复池，每步均匀随机抽取。不同模型具有不同的编码先验与规划知识偏好，使变异过程本身成为结构多样性的来源。此外，系统将完整的 Scorpion C++ 启发式 API（涵盖 `TaskProxy`、因果图 `CausalGraph`、领域转移图 `DTGFactory`、`RelaxationHeuristic` 与 `AdaptiveQueue` 等）注入系统提示词，并明确要求采用针对性 `SEARCH/REPLACE` diff 迭代修改，同时在提示中声明无需追求可采纳性、应将重预处理放入构造函数以服务 GBFS 的状态排序。

**2. 生成与编译修复闭环：克服低资源 C++ API 的语法与接口障碍**

Scorpion 的 C++ 启发式接口在公开预训练语料中极为稀缺，即便强推理模型在首次生成时也常因类继承、模板参数或指针接口错误而无法通过编译。为此，框架在昂贵的 100 题全量评估之前设置了轻量级「检查-修复」闸门：每个新生成的子代先编译并在一个极小规划实例上试运行，一旦编译失败或运行崩溃，系统立刻切换为修复提示词，将完整报错信息与失败代码发给修复模型执行最小 diff 修补，最多重试 4 次。

这一低成本闭环显著提高了有效采样率：实验统计显示，LLM 集合首次即生成可用程序的比例为 79.1%，经单次修复又可挽回 13.3%，最终耗尽 4 次修复预算仍失败的仅占 2.5%，避免大量有潜力的算法构想因琐碎 C++ 报错被直接丢弃。

**3. 连续混合适应度评估：打破覆盖率指标的阶跃平台期**

传统规划评测以覆盖率（解出题数）为核心指标，但在演化搜索中覆盖率过于粗糙——往往需要启发式质量发生跃升才能多解出一道新题，期间大量渐进式加速或排序改进完全得不到梯度反馈。本文将二值覆盖率与平滑衰减的敏捷分数（agile score）按权重 $\alpha=0.25$ 线性融合，同时奖励「解得更多」与「解得更快」：

$$\mathrm{score}(h) \coloneqq \frac{1}{|P|}\sum_{p \in P}\left(\alpha\,\mathbb{I}[t_h^p \le T_p] + (1-\alpha)\,\mathrm{agile}(t_h^p, T_p)\right)$$

其中 $t_h^p$ 是启发式 $h$ 在题目 $p$ 上的求解耗时，单题时间上限按标准 FF 耗时校准为 $T_p = \max(30\,\mathrm{s},\, 1.3\cdot t_{\textsc{ff}}^p)$（内存上限 8 GB），而敏捷项在 $t_h^p \le 1\,\mathrm{s}$ 时取 1，在 $1 < t_h^p \le T_p$ 区间按 $1 - \frac{\log(t_h^p)}{\log(T_p)}$ 对数平滑衰减，超时则为 0。为了节省算力，训练集每个领域内的 10 道题按 FF 耗时从易到难排列（0.65 s 至 147.63 s），一旦候选启发式在某题失败便立即中止该领域剩余更难题目并记为失败，把计算预算集中留给高潜力候选者。

**4. 二维 MAP-Elites 档案入库：显式保护信息量与速度的权衡前沿**

高信息量启发式通常单步计算昂贵，而极简启发式评估极快但需扩展海量状态；如果用单一适应度池淘汰个体，较慢的高信息量雏形会在尚未优化速度前就被淘汰。系统使用二维 MAP-Elites 网格显式保护这条权衡带，并以已观测到的特征极值动态等距分箱（4×4）。两个行为特征均对未解出题目设计了有界哨兵值，避免指数级任务难度扭曲均值：信息量特征先将每题评估次数按同题 FF 评估次数归一化，失败记为 $10$ 倍 FF 评估数再跨训练集取平均（越低越有信息量）；速度特征则取每秒评估次数在训练集上的均值，失败记为 $0$：

$$\mathrm{evals}(h) = \frac{1}{|P|}\sum_{p \in P} \begin{cases} e_h^p / e_{\textsc{ff}}^p & t_h^p \le T_p \\ 10 & t_h^p > T_p \end{cases}, \qquad \mathrm{speed}(h) = \frac{1}{|P|}\sum_{p \in P} \begin{cases} e_h^p / t_h^p & t_h^p \le T_p \\ 0 & t_h^p > T_p \end{cases}$$

网格保护使得演化过程天然产出覆盖整个帕累托前沿的启发式组合。具体来看，最终涌现出四类代表性程序：`evolved-blind-medium-2` 从零（`blind`）重新演化出 FF 框架并加入变量写冲突惩罚（目标变量双倍权重）、截断型未达成目标惩罚 $\min(h_{\text{add}}(g), h_{\text{FF}})$ 以及基于代数计数器的 $O(1)$ 状态重置；`evolved-ff-none-3` 保持 FF 数值完全不变，但通过目标全达即早停前向探索与侧列表局部重置大幅提速；`evolved-blind-none-3` 与 `evolved-blind-medium-conf` 则完全跳出删除松弛范式，在构造函数中对目标变量的领域转移图（DTG）运行反向 Dijkstra 并结合因果图（CG）前驱数与跨变量前提代价迭代精化，评估期仅做查表，实现了高达约 500K evals/s 的吞吐。

### 损失函数 / 训练策略
训练集由 Autoscale 基准中的 10 个结构多样领域（`tpp`、`barman`、`freecell`、`gripper`、`hiking`、`snake`、`sokoban`、`termes`、`tidybot`、`transport`）各取 10 题共 100 题构成。每轮实验在 16 核 Intel Xeon Gold 6130 CPU 节点上运行 320 次演化迭代，沿两个维度开展系统对照：初始种子（`blind` vs. `FF`）与 LLM 推理力度（`none`、`low`、`medium`，单次调用超时分别设为 300 s、600 s、900 s），每种配置重复 3 次。单次完整演化运行的 API 成本在 `none`、`low`、`medium` 下平均分别约 16 美元、24 美元与 33 美元。

## 实验关键数据

### 主实验
测试集采用与训练集完全不相交的 2023 IPC Learning Track 8 个未见领域（剔除与训练集重叠的 `sokoban` 和 `transport`，保留 `blocksworld`、`childsnack`、`ferry`、`floortile`、`miconic`、`rovers`、`satellite`、`spanner`，共 $8 \times 90 = 720$ 题），统一采用标准 IPC 预算（单题 30 分钟、8 GB 内存）与 GBFS 搜索，对比 Scorpion 中涵盖 5 大流派的 19 个经典领域无关启发式。

| 启发式 | 类别 | 解出题数 (Solved / 720) | 超时 (OOT) | 爆内存 (OOM) | 转换器 OOM (T-OOM) | 说明 |
|--------|------|--------------------------|------------|--------------|---------------------|------|
| **evolved-blind-medium-2** | **本文演化** | **368** | 294 | 10 | 48 | 最佳覆盖率与总耗时，从 `blind` 演化出的改进 FF 变体 |
| **evolved-ff-none-3** | **本文演化** | **352** | 309 | 9 | 50 | 从 `FF` 演化出的提速版，并列第二 |
| `add` | 删除松弛（最强基线） | 352 | 314 | 4 | 50 | 人工设计基线最高覆盖率 |
| `ff` | 删除松弛 | 350 | 318 | 3 | 49 | 经典删除松弛基线 |
| `cg` | 因果图 | 349 | 301 | 20 | 50 | 经典因果图基线 |
| `pdbs` | 抽象 | 348 | 74 | 243 | 48 | 另含 7 例其他失败 |
| `goalcount` | 简单基线 | 334 | 2 | 336 | 48 | 极快但易耗尽内存 |
| `cart-abs` | 抽象 | 334 | 92 | 248 | 46 | 笛卡尔抽象基线 |
| **evolved-blind-none-3** | **本文演化** | **333** | 3 | 335 | 49 | 高速查表型 DTG+CG 启发式 |
| `cea` | 删除松弛 | 331 | 325 | 15 | 49 | 上下文增强加性启发式 |
| `lm-scp` | 路标 | 325 | 335 | 12 | 48 | 饱和代价划分路标启发式 |
| **evolved-blind-medium-conf** | **本文演化** | **306** | 7 | 358 | 49 | 训练分最高（0.64），短时求解极快 |
| `blind` | 简单基线 | 116 | 8 | 550 | 46 | 零引导种子基线 |

### 消融实验
下表汇总了不同推理力度（`none`、`low`、`medium`）下的编译与修复统计，以及种子选择对训练适应度的影响（每种配置 3 次运行，共 18 次主实验运行）。

| 推理力度 / 维度 | 首次编译成功 | 1 次修复成功 | 2-4 次修复成功 | 耗尽 4 次仍失败 | 关键观察 |
|-----------------|--------------|--------------|----------------|-----------------|----------|
| `none` | 1,303 (73.0%) | 266 | 142 | 75 (4.2%) | 首次可用率最低，但可用程序得分分布与高推理相近 |
| `low` | 1,247 | 212 | 51 | 24 | 总调用偏少因约 10% 迭代在推理阶段超时未输出程序 |
| `medium` | 1,411 (83.4%) | 189 | 69 | 22 (1.3%) | 首次可用率提升 10.4 个百分点，失败率降至 1.3% |
| **总计** | **3,961 (79.1%)** | **667 (13.3%)** | **262 (5.2%)** | **121 (2.5%)** | 绝大多数程序一次编译或单次修复即可运行 |

种子对比方面，`blind` 种子 9 次运行的最终训练得分跨度为 0.528–0.606，而 `FF` 种子 9 次运行为 0.543–0.586；9 次 `blind` 运行中有 3 次超过了全部 `FF` 种子运行。在模型贡献方面，三款模型均稳定产出提升个体并进入最终最优谱系：MiMo-v2.5-pro（2,109 次调用、584 次提升、36 次入最终最优谱系、$0.0415/次）、GLM-5.1（2,723 次、691 次提升、36 次入谱系、$0.0636/次）、Kimi-K2.6（2,150 次、599 次提升、31 次入谱系、$0.0824/次）。

### 关键发现
- **极简种子战胜强种子**：从毫无引导信息的 `blind` 出发，虽然不同运行间方差更大，但上限显著高于从强基线 `FF` 出发；最具讽刺意味的是，全场最强的 `evolved-blind-medium-2` 本身就是 FF 的改进变体，说明从多样化中间体中「重新发现并融合」比直接在强基线上做局部修补更容易突破瓶颈。
- **推理力度主要影响编译可靠性而非上限质量**：将推理力度从 `none` 提高到 `medium` 会把零分（编译/运行失败）比例大幅压低，但在非零得分的分布上三档几乎没有差异，说明更多思考 token 主要帮模型写对冷门 C++ API，而非显著提升算法创意的上限。
- **覆盖信息量-速度帕累托前沿与两类失效模式**：在 203 道所有候选启发式共同解出的测试题上（按 FF 归一化取几何平均），本文演化出的启发式覆盖了全部人工基线构成的帕累托前沿。同时 Jaccard 相似度聚类揭示了两类鲜明行为簇：以 `evolved-blind-medium-2` 和 FF 系为代表的「时间受限簇」（OOT 约 294–318、OOM 仅 3–10），以及以 `evolved-blind-none-3`、`evolved-blind-medium-conf` 和 `goalcount` 为代表的「内存受限高速簇」（每秒数十万次评估、OOT 仅 2–7，但 OOM 达 335–358）。

## 亮点与洞察
- **把「演化产物」锚定在确定性白盒 C++ 插件而非在线 LLM 推理**：生成的启发式无需 GPU、无幻觉风险，直接插进 Scorpion/Fast Downward 即可继承符号搜索的健全性与完备性，且单次演化总 API 花费仅 16–33 美元，投入产出比极高。
- **反直觉的「空白种子红利」**：在代码演化搜索中，给强基线当起点反而容易把 LLM 的修改思维锁死在微小工程优化上（如 `evolved-ff-none-3` 只保留了原 FF 值做提速）；从零开始的 `blind` 种子配合 MAP-Elites 迫使种群探索 DTG、因果图与混合松弛等多种路线，反而在重新发现 FF 时带入了跨变量冲突惩罚和 $O(1)$ 代数重置等增量创新。
- **可迁移的「代理时间校准 + 失败早停 + 归一化特征」评估范式**：用基线运行时间动态设定每题预算 $T_p$、在同领域内按难度递增排布并遇错即停、以及用基线评估数归一化 MAP-Elites 坐标，这套设计可直接迁移到 SAT 求解器、组合优化、编译器 Pass 或其他算法启发式的 LLM 演化框架中。

## 局限与展望
- **任务形式与搜索模式受限**：实验仅覆盖带动作代价与否定的有类型 STRIPS 任务，尚未验证 ADL、数值规划或时序规划；同时所有对比都在贪婪最佳优先搜索（GBFS）下进行，对专为最优规划（A*）设计的可采纳基线（如 LM-cut、merge-and-shrink、operator counting）天然不利，且演化出的启发式不具备可采纳性，不能用于最优求解。
- **统计检验力与可复现性风险**：受 API 与集群算力限制，每种配置仅重复 3 次运行；此外演化过程依赖云端闭源/托管 LLM，模型后台更新会影响严格复现，且实验中曾发生一次 API 额度耗尽导致部分 `medium`/`low` 后期迭代迁移至高负载节点，轻微压低了后期对耗时敏感的敏捷分。
- **潜在改进方向**：可将演化目标扩展到多启发式组合、首选动作（preferred operators）生成、甚至搜索算法本身；若想面向最优规划，可在检查阶段加入基于随机状态采样的可采纳性/一致性检验或限制演化在代价划分（cost partitioning）等保下界结构内。

## 相关工作与启发
- **vs LLM-as-Planner 与单领域 LLM 启发式（如 Corrêa et al. 2025; Tuisov et al. 2025）**：前者在推理时调用 LLM 直接出计划或为单个特定领域写 Python/专用启发式，缺乏完备性或跨领域泛化能力；本文演化的是直接嵌入 C++ 规划器的领域无关启发式，在完全未见的 8 个 IPC 领域上超越人工 SOTA。
- **vs 广义规划演化（如 GenePlan, Murray et al. 2026）**：GenePlan 演化直接输出动作序列的 Python 广义规划策略，求解极快但仅适用于存在简洁闭式策略的领域；本文保留符号启发式搜索框架，适用面更广且具备完备性保证。
- **vs 神经启发式（如 GNN/Transformer 规划启发式, Chen et al. 2024; Fritzsche et al. 2026）**：神经启发式通常是黑盒模型、推理依赖 GPU 且跨领域泛化罕见；本文产出人类可读的白盒 C++ 代码，纯 CPU 运行，且如 `evolved-blind-medium-2` 的冲突惩罚与 `evolved-blind-medium-conf` 的因果图前驱加权均具有直接启发人工设计的理论可读性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次用 LLM 演化搜索自动发现超越人工设计 SOTA 的领域无关符号规划启发式，并揭示了空白种子优于强种子的反直觉规律。
- 实验充分度: ⭐⭐⭐⭐☆ 在严格不相交的 720 题 IPC 基准上对比 19 个跨流派基线并首次系统绘制信息量-速度帕累托前沿，但每配置仅 3 次重复且受限于 GBFS 与 STRIPS。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、算法伪代码与完整 C++ 源码公开透明，对配置失误（token 预算截断、API 额度迁移）的诚实披露极具学术规范。
- 价值: ⭐⭐⭐⭐⭐ 以极低 API 成本产出即插即用的确定性 C++ 规划启发式，为「LLM 演化基础算法组件」提供了可复用的工程范式与实证标杆。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] From Assistant to Independent Developer — Are GPTs Ready for Software Development?](../../ICLR2026/code_intelligence/from_assistant_to_independent_developer_are_gpts_ready_for_software_development.md)
- [\[ACL 2026\] KoCo-Bench: Can Large Language Models Leverage Domain Knowledge in Software Development?](../../ACL2026/code_intelligence/koco-bench_can_large_language_models_leverage_domain_knowledge_in_software_devel.md)
- [\[NeurIPS 2026\] P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation](../../NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation.md)
- [\[ICLR 2026\] InnoGym: Benchmarking the Innovation Potential of AI Agents](../../ICLR2026/code_intelligence/innogym_benchmarking_the_innovation_potential_of_ai_agents.md)
- [\[ICLR 2026\] RPG: A Repository Planning Graph for Unified and Scalable Codebase Generation](../../ICLR2026/code_intelligence/rpg_a_repository_planning_graph_for_unified_and_scalable_codebase_generation.md)

</div>

<!-- RELATED:END -->
