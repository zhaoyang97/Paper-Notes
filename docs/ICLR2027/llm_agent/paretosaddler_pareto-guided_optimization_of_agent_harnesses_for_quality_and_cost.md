---
title: >-
  [论文解读] ParetoSaddler: Pareto-Guided Optimization of Agent Harnesses for Quality and Cost
description: >-
  [ICLR 2027][LLM Agent][智能体框架优化] ParetoSaddler 在分阶段智能体框架（harness）优化中将探索期的帕累托晋级与最终部署偏好选择解耦，并结合重复执行与贝叶斯自助法筛选，在 ClawMark 与 GAIA2 上同时大幅提升任务质量并降低 token 成本（甚至在质量上反超纯质量优化基线）。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "智能体框架优化"
  - "多目标优化"
  - "帕累托前沿"
  - "贝叶斯自助法"
  - "成本优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ParetoSaddler: Pareto-Guided Optimization of Agent Harnesses for Quality and Cost

**会议**: ICLR 2027  
**arXiv**: [2611.02079](https://arxiv.org/abs/2611.02079)  
**OpenReview**: [https://openreview.net/forum?id=pp7E0STAAK](https://openreview.net/forum?id=pp7E0STAAK)  
**代码**: [https://aka.ms/ParetoSaddler-website](https://aka.ms/ParetoSaddler-website)  
**领域**: LLM Agent  
**关键词**: 智能体框架优化, 多目标优化, 帕累托前沿, 贝叶斯自助法, 成本优化  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/](https://papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/)  

## 一句话总结
ParetoSaddler 在分阶段智能体框架（harness）优化中将探索期的帕累托晋级与最终部署偏好选择解耦，并结合重复执行与贝叶斯自助法筛选，在 ClawMark 与 GAIA2 上同时大幅提升任务质量并降低 token 成本（甚至在质量上反超纯质量优化基线）。

## 研究背景与动机
大语言模型智能体的实际能力不仅取决于底层模型权重，还高度依赖外围的 harness——即提示词、工具定义、中间件与控制逻辑。在不改动模型参数的前提下，自动框架优化（Automatic Harness Optimization, AHO）通过外部优化器诊断执行轨迹并迭代修补 harness，已经展现出显著的性能提升。然而，现有 AHO 方法（如 AutoSaddler、Meta-Harness）大多只面向任务质量做单目标优化；真实部署场景却必须同时权衡回答质量与 LLM token 成本，而且不同业务可能要求固定权衡、带质量下限的成本最小化，或事后在帕累托前沿上灵活挑点。

把 AHO 推广到质量–成本联合优化时，采用「局部初筛→全量开发集评估」分阶段策略的系统会遭遇两个交织的难题。其一是**中间晋级与最终部署目标的错配**：长程智能体的成本往往与任务进度强耦合，某些 harness 之所以便宜只是因为任务过早失败终止；当一个补丁修复了这类缺陷、让智能体完成更多推理与环境交互时，它会先推高成本。如果在局部初筛阶段就直接套用最终部署偏好（如严格要求降本），这类作为「踏脚石」的中间更新会被提前淘汰，后续补丁也就失去了在更高能力基线上压缩冗余开销的机会。其二是**随机执行噪声**：长程智能体在相同任务上多次运行的方差很大（作者在 ClawMark 开发集上测得单任务质量变异系数达 18.8%、成本达 25.6%），仅凭单次运行或简单均值比较容易把偶然波动误判为有效改进。

本文的切入点在于区分「优化过程中值得保留探索的方向」与「最终值得上线部署的方案」。**核心 idea：在分阶段 AHO 中将局部候选晋级与最终部署选择彻底解耦——每轮通过重复执行采集质量–成本联合证据，用贝叶斯自助法帕累托支持度晋级在质量或成本任一维度有可靠进展的候选并沉淀到开发集归档池中，直到优化预算耗尽后再按部署偏好统一选出最终 harness。**

## 方法详解

### 整体框架
ParetoSaddler 面向离线分阶段 AHO 设定，在固定底层任务模型 $m$ 的前提下，围绕训练集、开发集与测试集迭代演化 harness。每一轮迭代中，优化器从当前父代 harness 出发，在训练小批量上执行多次 rollout 以采集轨迹与质量–成本观测，据此诊断失败模式或低效行为并生成候选补丁；随后在同一套评估协议下对父代与候选进行重复执行对比，通过贝叶斯自助法计算帕累托晋级支持度；只有统计支持度达到阈值的候选才会进入昂贵的全量开发集评估，并更新保留候选池与经验帕累托前沿，指导下一轮演化；待全部预算耗尽后，才依据最终部署偏好从开发集评估池中选出单个 harness 或整个前沿集合。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["父代 Harness + 训练小批量"] --> B["重复执行与双目标证据采集<br/>每任务 R 次 rollout，诊断并生成候选补丁"]
    B --> C["贝叶斯自助法帕累托晋级<br/>Dirichlet 重加权检验质量或成本单向增益"]
    C -->|支持度 >= γ| D["开发集归档与部署偏好延迟选择<br/>全量开发集评估，更新池 V 与前沿 A"]
    C -->|支持度 < γ| E["保持评估池不变并记录反思状态"]
    D --> E
    E -->|预算未耗尽：以 V, A, π 软引导下轮演化| B
    D -->|预算耗尽：按部署偏好 π 最终决策| F["输出最终 Harness 或帕累托前沿"]
```

### 关键设计

**1. 重复执行与双目标证据采集：消除单次轨迹盲区并统一冷启动成本核算**

针对长程智能体执行高度随机、单次成功或失败轨迹难以暴露稳定规律的痛点，ParetoSaddler 在局部筛选和开发集评估阶段均对每个任务执行 $R$ 次独立 rollout（实验中 $R=3$），同步记录每条轨迹的归一化质量分与按固定价目表核算的美元成本。成本核算区分新输入、缓存命中输入与输出三类 token，并采用冷启动归一化约定——将每次任务首次有效模型调用中报告的缓存输入按新输入单价计费，避免已有缓存状态人为压低首轮成本。

当补丁生成与初筛共享同一训练小批量时（如基于 AutoSaddler 的实例化），父代的 $R$ 次执行直接复用作诊断证据，不产生额外父代开销。相比单次运行，重复轨迹能同时提供三类关键诊断信号：跨运行反复出现的持久性缺陷、同任务上时成时败的不稳定行为对照，以及全部成功但开销悬殊的效率对照（例如某次运行额外派生了多个子智能体导致成本翻倍），从而让优化器在任务已拿满分时也能识别并压缩冗余路径。

**2. 贝叶斯自助法帕累托晋级：在不确定性下放行任一维度的可靠踏脚石**

为避免过早套用部署偏好而误杀关键中间补丁，同时克服简单均值门控易被极端单任务波动欺骗的问题，ParetoSaddler 用无参数贝叶斯自助法（Bayesian bootstrap）量化候选相对父代的质量–成本变化不确定性。具体而言，在 $J=10{,}000$ 次独立抽样中，对每个筛选任务及父代/候选各自抽取连续的 $\operatorname{Dirichlet}(\mathbf{1}_R)$ 权重，并将同一权重同步施加到该次执行的配对质量与成本上，以任务等权平均得到重加权后的质量差 $\Delta Q_t^{(j)}$ 与相对成本变化 $\Delta C_t^{(j)}$。单次抽样支持晋级的条件定义为：

$$
E_t^{(j)} = \bigl[\Delta Q_t^{(j)} > 0 \land \Delta C_t^{(j)} \le \epsilon_C\bigr] \;\lor\; \bigl[\Delta C_t^{(j)} < 0 \land \Delta Q_t^{(j)} \ge -\epsilon_Q\bigr]
$$

最终晋级支持度为 $\widehat{p}_t = \frac{1}{J}\sum_{j=1}^J \mathbf{1}\{E_t^{(j)}\}$，当且仅当 $\widehat{p}_t \ge \gamma$（默认 $\gamma=0.7$）时晋级候选。其中 $\epsilon_Q=0.1$ 允许小幅局部质量回撤以换取显著降本，而成本宽容度设为 $\epsilon_C=+\infty$——作者明确指出，修复过早终止往往伴随难以预估的合理成本上升，不应对质量提升方向设置硬性成本上限。这种设计不增加任何 LLM 调用，就能把「单任务质量暴跌凑出的伪降本」可靠滤除，同时放行真正有统计支撑的提质或降本踏脚石。

**3. 开发集归档与部署偏好延迟选择：软引导搜索过程、预算耗尽后再硬约束拍板**

获得晋级的候选会进入全量开发集执行 $R$ 次重复评估，并加入全局开发集评估池 $\mathcal{V}_{t+1}$，同时刷新经验帕累托前沿 $\mathcal{A}_{t+1}$。关键在于，系统保留所有经过开发集评估的候选（包括暂时被支配或未满足部署约束的中间版本），而不是只留下当前最优单点。

在后续演化中（以 AutoSaddler 的 EvoDAG 反思与候选准备为例），评估池 $\mathcal{V}_{t+1}$、帕累托前沿 $\mathcal{A}_{t+1}$ 以及部署偏好 $\pi$ 共同以「软引导」方式影响下一轮父代准备与补丁方向，允许从归档成员迁移局部有效机制或回滚无补偿退化，但不会把暂时越界的候选彻底踢出搜索空间。只有当全部优化预算耗尽后，系统才将 $\pi$ 作为硬规则施加到最终的 $\mathcal{V}$ 上，统一支持加权标量化、带质量下限的成本最小化（如 PS-MinCost）或完整帕累托前沿输出（如 PS-Pareto）。

### 一个完整示例
以 ClawMark 上 PS-Pareto 的第 12 轮候选 `I-12` 与 PS-MinCost 的第 11 轮候选 `I-11` 为例，可以直观看到两类机制如何协同工作：

- **贝叶斯筛除伪降本（`I-12`）**：在 3 个训练任务各跑 3 次后，`I-12` 的小批量平均质量从 90.74% 降至 85.19%（$-5.55$ 个百分点，仍在 $\epsilon_Q=10$ 个百分点的容忍范围内），平均成本从 \$1.230 降至 \$1.142（$-7.19\%$）。若用简单均值门控，`I-12` 会顺利晋级；但拆开看 3 个任务，降本几乎全部来自 `Research assistant 4` 上质量暴跌 44.33 个百分点带来的提前失败，其余两个任务反而变贵了。贝叶斯自助法重加权后给出的支持度仅为 $0.55 < 0.70$，直接拦截了 `I-12`；事后开发集复验也证实它比父代质量低 2.80 分且贵 10.66%。
- **帕累托门控保住踏脚石（`I-11`）**：在质量受限成本最小化（PS-MinCost）任务中，第 11 轮前搜索触及了与局部降本门控相同的成本瓶颈。`I-11` 将小批量质量从 83.65% 提到 87.62%，但成本上升了 10.5%。若局部直接套用 MinCost 门控，`I-11` 会被拒绝，搜索就此停滞；ParetoSaddler 因其质量维度存在可靠提升而放行进入开发集，最终演化出更低成本且更高质量的 `I-14` 与 `I-16`。

## 实验关键数据

实验在两个领域不重叠切分（domain-disjoint）的长程智能体基准上进行：**ClawMark**（92 个带 stage-0 评分标准的办公协作任务，测试集含电商、记者、法务 22 个未见场景，OpenClaw + GPT-5.4 high）与 **GAIA2**（动态异步环境，测试集含 3 个未见 Universe 共 300 题，默认 ReAct harness + GPT-5.5 medium）。外部优化器统一为 GitHub Copilot SDK + GPT-5.5 xhigh，每题 $R=3$ 次测试重复。

### 主实验
下表汇总了开发集选出的各方法代表点在未见领域测试集上的均值与标准差（质量为 %，成本为美元/任务；上标 $Q$/$C$ 分别表示帕累托前沿上的质量端点与成本端点）：

| 方法 | ClawMark 质量 ↑ | ClawMark 成本 ↓ | GAIA2 质量 ↑ | GAIA2 成本 ↓ |
|------|-----------------|-----------------|--------------|--------------|
| Default Agent | 70.86 ± 2.29 | 1.17 ± 0.17 | 56.22 ± 1.07 | 0.78 ± 0.08 |
| AS-Quality（纯质量基线） | 73.86 ± 3.54 | 1.24 ± 0.04 | 57.33 ± 0.67 | 0.61 ± 0.03 |
| MH-MinCost | 70.02 ± 2.35 | 1.16 ± 0.05 | 39.78 ± 0.96 | 0.62 ± 0.03 |
| MH-Pareto$^C$ | 70.50 ± 3.92 | 0.97 ± 0.05 | 55.44 ± 1.50 | 0.80 ± 0.01 |
| MH-Pareto$^Q$ | 73.25 ± 5.88 | 1.06 ± 0.06 | 54.33 ± 2.03 | 0.83 ± 0.04 |
| **PS-MinCost** | 75.16 ± 2.44 | **0.82 ± 0.07** | 56.11 ± 1.71 | **0.44 ± 0.01** |
| **PS-Pareto$^C$** | 79.60 ± 2.43 | 0.92 ± 0.08 | 62.11 ± 2.46 | 0.47 ± 0.00 |
| **PS-Pareto$^Q$** | **81.35 ± 3.11** | 1.01 ± 0.02 | **62.89 ± 2.14** | 0.45 ± 0.02 |

### 消融实验
在 ClawMark 的 PS-Pareto 配置下，作者分别对「单次执行 vs 三次重复执行」以及「均值门控 vs 贝叶斯自助法门控」做了端到端受控消融（结果均为未见测试集均值 ± 标准差）：

| 消融配置 | 端点 | ClawMark 质量 ↑ | ClawMark 成本 ↓ | 说明 |
|----------|------|-----------------|-----------------|------|
| Single-run ($R=1$) | $C$ / $Q$ | 76.95 ± 5.50 / 75.71 ± 2.10 | 0.95 ± 0.06 / 0.97 ± 0.05 | 单次运行缺少方差对照与稳健筛查 |
| Mean screening ($R=3$) | $C$ / $Q$ | 76.86 ± 5.41 / 76.53 ± 2.12 | 1.09 ± 0.09 / 1.15 ± 0.04 | 均值门控易放行单任务失衡的伪增益 |
| **Full PS-Pareto ($R=3$, Bayesian)** | **$C$ / $Q$** | **79.60 ± 2.43 / 81.35 ± 3.11** | **0.92 ± 0.08 / 1.01 ± 0.02** | 两端点在质量与成本上均全面占优 |

此外，在 PS-MinCost 的门控对比中，帕累托门控共晋级 11 个候选，而直接用 MinCost 局部门控仅晋级 3 个候选并过早卡死在局部成本下界；对阈值 $\gamma$ 的回顾性敏感性分析表明 $\gamma=0.7$ 在两个基准上均处于局部稳定区间；在 GAIA2 上补做的第二次完整独立优化（Run 2）同样稳定取得 61.44%–62.22% 质量与 \$0.44–\$0.46 成本，验证了收益可复现。

### 关键发现
- **联合优化反而显著反超纯质量优化**：PS-Pareto$^Q$ 在 ClawMark 和 GAIA2 上分别比纯质量优化基线 AS-Quality 高出 7.49 和 5.56 个百分点，同时成本更低（\$1.01 vs \$1.24；\$0.45 vs \$0.61）。作者通过案例（ClawMark `I-7`、GAIA2 `I-9` 与 `I-17`）揭示了原因：当局部小批量质量已经饱和（100% 满分）时，纯质量门控无法再放行任何补丁，而成本信号仍能把「紧凑检索、批量查询、有界探索、及时终止」这类工程改进送入开发集，最终在更难的开发与测试任务上同时兑现更高质量。
- **无分阶段评估的基线在相同甚至更高预算下表现更弱**：即便给 Meta-Harness 分配了 1.22×–1.37× 的最大任务执行预算，其在两个基准上的质量与成本仍全面落后于 ParetoSaddler（MH-MinCost 在 GAIA2 上质量甚至跌至 39.78%）。
- **优化器侧开销更高但换来更优部署收益**：在 GAIA2 上，PS-Pareto 每生成一个补丁的优化器估计成本为 \$9.62（对比 AS-Quality 的 \$6.01 与 MH-Pareto 的 \$5.42），但离线一次投入换来了测试期单任务 42.3% 的持续降本与 6.67 个百分点的质量提升。

## 亮点与洞察
- **「局部质量饱和时，成本是最好的额外梯度信号」**：这是全文最让人眼前一亮的发现。在小批量训练题上智能体很容易拿满分，此时单目标质量优化陷入停滞；引入成本目标后，冗余工具调用、全量 schema 读取与无效等待都能触发有效晋级，而这些更干净的执行控制逻辑在复杂测试题上天然减少上下文污染与步数耗尽，进而反哺质量。
- **轻量且零额外 LLM 开销的贝叶斯自助法筛查**：在 $R=3$ 这样极小的重复次数下，连续 $\operatorname{Dirichlet}(\mathbf{1}_R)$ 重加权既保留了单次运行内质量与成本的配对相关性，又避免了离散重采样在小样本下的退化，用纯 CPU 算力（$J=10{,}000$ 次抽样）有效挡住了由个别任务崩盘伪装出的均值降本。
- **方法与底层 AHO 引擎解耦，迁移成本低**：ParetoSaddler 本质上是套在分阶段 AHO 外层的「重复评估 + 统计帕累托晋级 + 归档延迟选择」协议，可以直接迁移到其他多目标智能体优化场景（例如把成本替换为延迟、工具调用次数或安全合规分）。

## 局限与展望
- **评估成本与样本不确定性的双重局限**：作者坦言 $R=3$ 次重复虽然显著改善了优化结果，但仍可能漏掉低概率长尾失败，且当前贝叶斯自助法只刻画了固定小批量任务上的「执行随机性」，没有刻画「任务抽样本身带来的方差」；同时 $R=3$ vs $R=1$ 的消融并未在等计算预算下隔离边际收益。
- **未评测安全与隐私，且仅覆盖 ClawMark 初始阶段**：实验限于 ClawMark stage-0 评分任务与 GAIA2 模拟环境，未涉及多阶段长周期适应，也未考察降本补丁是否可能引入安全、公平性或隐私合规风险（附录中甚至观察到 PS-MinCost 某条 hook 提示引用了未实现的工具名）。
- **改进方向**：一是结合自适应预算分配（如动态决定哪些临近阈值 $\gamma$ 的候选需要追加 rollout，或联合优化任务采样）；二是探索在局部晋级层引入面向实例级突破或新行为多样性的门控（甚至结合轨迹级 LLM 裁判），避免把只在单个难题上突破的补丁埋没在均值聚合中。

## 相关工作与启发
- **vs AutoSaddler**：AutoSaddler 提出了基于轨迹诊断与 EvoDAG 的分阶段离线 harness 学习框架，但仅优化任务质量；ParetoSaddler 直接实例化在其之上，引入重复执行、贝叶斯帕累托晋级与双目标归档，解决了质量饱和停滞和成本盲区问题。
- **vs Meta-Harness**：Meta-Harness 不做分阶段初筛，而是把每个候选直接在完整搜索集上评估，导致每次迭代开销高、可探索迭代轮数少；ParetoSaddler 借助低成本小批量统计初筛，在更少任务执行总预算下探索了更多补丁并显著领先。
- **vs 经典多目标优化与噪声进化（PAES / SPEA2 / 多目标化）**：本文把进化计算中「搜索引导目标不必等同于最终选择目标（multi-objectivization）」的思想落地到了昂贵的长程 LLM 智能体轨迹优化中，并用贝叶斯自助法适配了 $R=3$ 极小样本噪声评估的现实约束。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 清晰指出分阶段多目标 AHO 中「探索晋级 vs 部署选择」的错配，并用简洁的贝叶斯帕累托门控解决，洞察扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 领域不重叠双基准、多维度受控消融（门控/重复次数/均值 vs 贝叶斯）、独立复现实验及完整轨迹附录极为详尽。
- 写作质量: ⭐⭐⭐⭐⭐ 问题抽象精准、动机与案例呼应紧密、对统计局限与因果归因的边界表述非常克制诚实。
- 价值: ⭐⭐⭐⭐⭐ 对实际生产环境中「既要提效又要控本」的 LLM 智能体工程优化具有直接可落地的指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] RRSI: Regularized Recursive Self-Improvement of Agent Harnesses](rrsi_regularized_recursive_self-improvement_of_agent_harnesses.md)
- [\[ICML 2026\] Towards Pareto-Optimal Tool-Integrated Agents with Pareto Ranking Policy Optimization](../../ICML2026/llm_agent/towards_pareto-optimal_tool-integrated_agents_with_pareto_ranking_policy_optimiz.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](../../NeurIPS2026/llm_agent/phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[AAAI 2026\] Verification-Guided Context Optimization for Tool Calling via Hierarchical LLMs-as-editors](../../AAAI2026/llm_agent/verification-guided_context_optimization_for_tool_calling_via_hierarchical_llms-.md)

</div>

<!-- RELATED:END -->
