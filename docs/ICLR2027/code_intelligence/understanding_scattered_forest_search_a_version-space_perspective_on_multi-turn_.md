---
title: >-
  [论文解读] Understanding Scattered Forest Search: A Version-Space Perspective on Multi-Turn Program Correction
description: >-
  [ICLR 2027][代码智能][多轮程序修复] 本文借用学习理论中的版本空间框架剖析多轮程序修复方法 Scattered Forest Search（SFS），证明其在有限预算下的搜索行为更接近“固定初始程序、迭代优化修复指令”的宽度优先范式（IRRI）而非深度优先的链式自修正（Line），进而表明无需复杂 MCTS 结构的 IRRI 即可取得与 SFS 相当的 Pass@k 表现且推理开销更低。
tags:
  - "ICLR 2027"
  - "代码智能"
  - "多轮程序修复"
  - "版本空间"
  - "测试时扩展"
  - "蒙特卡洛树搜索"
  - "修复指令优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/code_intelligence/understanding_scattered_forest_search_a_version-space_perspective_on_multi-turn_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/code_intelligence/understanding_scattered_forest_search_a_version-space_perspective_on_multi-turn_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Understanding Scattered Forest Search: A Version-Space Perspective on Multi-Turn Program Correction

**会议**: ICLR 2027  
**arXiv**: [2604.23989](https://arxiv.org/abs/2604.23989)  
**OpenReview**: [https://openreview.net/forum?id=4VMmxO5eLl](https://openreview.net/forum?id=4VMmxO5eLl)  
**领域**: 代码智能  
**关键词**: 多轮程序修复, 版本空间, 测试时扩展, 蒙特卡洛树搜索, 修复指令优化  
**网页版**: [https://papernotes.org/ICLR2027/code_intelligence/understanding_scattered_forest_search_a_version-space_perspective_on_multi-turn_/](https://papernotes.org/ICLR2027/code_intelligence/understanding_scattered_forest_search_a_version-space_perspective_on_multi-turn_/)  

## 一句话总结
本文借用学习理论中的版本空间框架剖析多轮程序修复方法 Scattered Forest Search（SFS），证明其在有限预算下的搜索行为更接近“固定初始程序、迭代优化修复指令”的宽度优先范式（IRRI）而非深度优先的链式自修正（Line），进而表明无需复杂 MCTS 结构的 IRRI 即可取得与 SFS 相当的 Pass@k 表现且推理开销更低。

## 研究背景与动机
在 LLM 测试时计算（test-time compute）扩展研究中，多轮程序修复是一类极具代表性的任务：模型根据自然语言题目生成初始代码，并利用自生成验证测试用例的执行反馈反复修改程序。主流方法包括 Best-of-N（BoN）并行采样、链式自修正（如 Self-Refine、Reflexion）以及基于树搜索的框架（如 LATS）。尽管这些方法都能通过增加采样次数提高 Pass@k，但 Light et al. (2025) 指出它们常陷入高度相似的局部候选，对解空间的探索严重不足。为此，Light et al. 提出了基于蒙特卡洛树搜索（MCTS）的 Scattered Forest Search（SFS），融合了多初始种子（Foresting）、动态提示扰动（Scattering）与跨分支经验共享（Scouting），在多轮程序修复上取得了 SOTA 效果。

然而，SFS 把 MCTS 树搜索与多种文本优化组件捆绑在一起，外界并不清楚究竟是哪部分机制在驱动性能提升，也不清楚其真实搜索过程如何演化。如果性能增益主要来自深层树搜索，那么复杂的树状态管理就不可或缺；反之，如果 MCTS 在实际有限步数内主要在浅层做宽度探索，那么保留树搜索不仅增加实现复杂度，还会带来额外的 LLM 调用与 token 开销。在缺乏理论工具的情况下，研究者很难拆解不同修正范式的本质差异，也难以判断是否存在更简洁、等价的替代算法。

本文选择从经典学习理论中的版本空间（version space，Mitchell, 1977）切入：由于每轮修复提示中真正变化的只有“待修复程序”与“修复指令”这对二元组，整个多轮修复过程可以形式化为利用验证失败样本不断剪枝假设空间的候选消除过程。**核心 idea：构造纯深度演进的 Line 与纯宽度演进的 IRRI 作为两个极端基准，在统一的版本空间理论框架下将 SFS 定位为二者的中间态，从理论上证明并从实验上验证 SFS 在实际短步数预算内高度贴近 IRRI，从而用更简单的 IRRI 复现 SFS 的测试时扩展效果。**

## 方法详解

### 整体框架
本文面向黑盒程序生成任务：给定提示 $p$，模型无法接触真实测试集 $D_{\text{gt}}$，只能自生成验证测试集 $D_{\text{val}}$ 并在最多 $k$ 次程序生成预算内产出通过 $D_{\text{gt}}$ 的程序。作者首先将“待修复程序 × 修复指令”的笛卡尔积定义为假设空间，把每轮验证失败视为观测约束；接着定义深度方向的链式自修正（Line）与宽度方向的修复指令迭代优化（IRRI）两个参照方法；最后把 SFS 建模为二者的中间形态，推导出三者在假设空间单调收缩性、真假设保留性与非空概率下界上的理论性质，并在含假阴性验证测试的松弛假设下验证结论稳健性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["题目提示 p 与自生成验证集 D_val"] --> B["版本空间建模<br/>H = C × R，失败用例剪枝"]
    B --> C["深度与宽度双端基准<br/>Line（深度改代码）vs IRRI（宽度改指令）"]
    C --> D["SFS 的中间态刻画与鲁棒性扩展<br/>深度分布衰减模型 + 假阴性概率健壮性"]
    D -->|短步数内宽度优先占优| E["简化替代：IRRI 达成相近修复过程"]
```

### 关键设计

**1. 版本空间建模：将多轮程序修复抽象为候选消除过程**

要比较架构迥异的修复方法（单链、森林、MCTS），必须找到一个不依赖具体搜索树实现的统一刻画对象。作者注意到，每轮调用 LLM 修改代码时，提示中真正随时间变化的只有“当前待修复程序 $c$”和“所施加的修复指令 $r$”。因此，论文将假设空间定义为程序空间与修复指令空间的乘积 $H = C \times R$，将满足题目规范的程序-指令对记为真假设空间 $H^\star$，并将验证集 $D_{\text{val}}$ 上暴露出的失败测试用例视为观测 $e$。与某程序 $c$ 关联且同观测 $e$ 一致的候选集合记为 $H_c(e)$，由此可以追踪截至第 $t$ 步仍存活的版本空间 $\mathcal{V}_t$ 以及对应的真假设集合 $\mathcal{T}_t$。

在这一抽象下，不同方法的核心差异瞬间清晰：当第 $t$ 步的修复目标 $c_t$ 是**已知程序**（即此前已出现过）时，新观测 $e_t$ 会对 $\mathcal{V}_{t-1}$ 中属于 $c_t$ 的切片做交集剪枝，从而使版本空间收缩（$\mathcal{V}_t \subseteq \mathcal{V}_{t-1}$）；但若 $c_t$ 是**未知的新程序**，其对应的假设切片 $H_{c_t}(e_t)$ 会被并入存活空间，导致版本空间膨胀（$\mathcal{V}_t \supseteq \mathcal{V}_{t-1}$）。在“真假设与所有验证观测一致”的健壮性前提（Assumption 1）下，一旦真假设进入空间就不会被误删，这为后续分析三类方法的收敛效率奠定了数学基础。

**2. 深度与宽度双端基准（Line 与 IRRI）：剥离程序探索与指令探索的耦合**

为了解耦 SFS 中的多种机制，作者设计了两个方向完全正交的基准算法。深度方向的 **Line** 从单个初始程序 $c_1$ 出发，每步针对最新生成的程序 $c_t$ 生成修复指令 $r_t$ 并产出 $c_{t+1}$，其目标程序不断变化。论文用指数模型 $q_t^{\text{old}} = 1 - \exp(-\tau t)$ 刻画第 $t$ 步抽到已知程序的概率，证明了 Line 在前 $t$ 步全程保持版本空间单调非增的概率存在严格上界 $1 - \delta_{\text{Line}} = \exp(-A_\tau(1 - e^{-\tau(t-1)}))$（其中 $A_\tau = e^{-2\tau}/(1-e^{-\tau})$），且随着步数增加该上界单调下降。同时，即便 $t \to \infty$，Line 保证版本空间非空的概率下界也无法收敛到 1，说明纯深度修正既难稳定收紧候选，也受限于初始单链的覆盖率。

与之相对，宽度方向的 **IRRI（Iterative Refinement of Repair Instructions）** 完全去掉了 MCTS，先生成 $n$ 个固定的初始程序集合 $C_{\text{init}}$，随后只在这些固定初始程序上循环：每步结合共享经验 $I_t$ 生成 $m$ 条修复指令，应用到当前初始程序得到修正版本 $c_{\text{ref}}$，再根据 $D_{\text{val}}$ 的执行结果把成败教训蒸馏进 $I_{t+1}$。因为修复目标始终落在已知的 $C_{\text{init}}$ 内，定理 2 证明 IRRI 的版本空间**确定性地单调非增**（$\mathcal{V}_t \subseteq \mathcal{V}_{t-1}$），且真假设始终保留；更关键的是，其非空概率下界为 $1 - (1 - q^{\text{IRRI}})^N$，随初始程序数 $N$ 增大直接收敛到 1。换言之，IRRI 把 Foresting 与 Scouting 保留下来，却用简单的“固定根集合 + 迭代指令反馈”替代了整套树搜索。

**3. SFS 的中间态刻画与鲁棒性扩展：揭示短步数下的“类 IRRI”行为**

SFS 既有多初始种子 $C_{\text{init}}$，又允许 MCTS 选择深度 $k \ge 1$ 的派生节点继续修改，因此天然处于 IRRI 与 Line 之间。作者用多根森林 $S_t$ 与节点深度函数建模 SFS：深度 0 的节点全部属于已知集合 $C_{\text{init}}$（故已知概率恒为 1），而 MCTS 在搜索早期偏重宽度、后期才转向深度，于是将第 $t$ 步选中深度 0 节点的概率建模为衰减曲线 $q_t^{\text{dep}}(0) = \exp(-\gamma(t-1))$。在此基础上，定理 3 给出了 SFS 在前 $t$ 步全程保持版本空间单调非增的概率下界：

$$
1 - \delta_{\text{SFS}} = \exp\left(-\gamma \frac{t(t-1)}{2}\right)
$$

与 Line 只能给出很小的“上界”不同，SFS 拥有一个在步数 $t$ 较小时相当可观的“下界”，说明在常见的有限测试时预算下，SFS 大概率一直在深度 0 节点附近做近似单调收缩——行为本质上非常接近 IRRI。此外，考虑到 LLM 自生成的验证测试 $D_{\text{val}}$ 并非绝对可靠，作者还实测了验证测试的假阴性率（约 12.5%–32.3%），并将 Assumption 1 推广为概率健壮性（Assumption 5，单步假阴性上界 $\rho$）。在松弛假设下（定理 4–6），真假设保留从确定性变为以不低于 $(1-\rho)^{|\mathcal{N}|}$ 的概率成立，但三者之间的相对关系（IRRI 确定单调收缩、SFS 短步数近似 IRRI、Line 难以单调收缩）依然保持不变。

### 一个完整示例
以论文附录 I 中的木板计数问题（判断动态增删木板后能否拼出特定图形）为例，展示 IRRI 如何通过共享经验 $I_t$ 在 3 轮内逐步收紧修复指令的版本空间：
- **第 1 轮尝试**：模型直接重写判断函数 `can_build` 来追踪成对与成四组的数量，但未能通过验证测试。反馈模块将与具体代码解耦的通用教训写入共享信息：计数必须准确反映每次事件后的状态、逻辑需对动态更新鲁棒、需检查边界情况。
- **第 2 轮尝试**：在共享信息引导下，模型为 `-x` 删除操作增加了非负保护，但依然失败。系统据此追加两条更聚焦的教训：判定函数需覆盖所有可能的木板组合，且计数机制本身必须对照题目需求核验——这实际上把“只改判定函数”与“只加非负保护”两类无效方向从候选空间中排除。
- **第 3 轮尝试**：累积的共享信息引导模型避开已证伪的局部修补，直击根因——在增删木板时检查该长度计数是否跨过阈值 2 和 4，并同步更新成对与成四组计数。据此生成的具体修复指令一次修复成功。

## 实验关键数据

### 主实验
作者首先在 4 个代码基准（HumanEval、MBPP、APPS、CodeContests）上使用 `gpt-4o-mini` 运行 SFS（5 个初始程序 + 最多 11 步修复，共 16 次程序生成预算），统计搜索树最大深度与首次命中正确程序的深度分布，并拟合 Line（$t=15$）与 SFS（$t=11$）的单调非增概率界。

| 数据集 | SFS Pass@1 | SFS Pass@16 | 首次正确在 Depth=0 | 首次正确在 Depth=1 | 首次正确在 Depth $\ge$ 2 | SFS 单调下界 $1-\delta_{\text{SFS}}$ | Line 单调上界 $1-\delta_{\text{Line}}$ |
|--------|------------|-------------|--------------------|--------------------|--------------------------|--------------------------------------|---------------------------------------|
| HumanEval | 88.13% | 95.00% | 93.38% | 6.62% | 0.00% | 0.4791 | $9.325 \times 10^{-3}$ |
| MBPP | 77.58% | 86.65% | 91.57% | 7.27% | 1.16% | 0.1115 | $9.134 \times 10^{-3}$ |
| APPS | 25.00% | 39.50% | 75.32% | 24.68% | 0.00% | 0.3651 | $2.442 \times 10^{-3}$ |
| CodeContests | 7.88% | 18.79% | 58.07% | 41.93% | 0.00% | 0.5508 | $1.607 \times 10^{-3}$ |

在最大深度统计中，虽然 APPS 与 CodeContests 分别有 31.00% 和 25.45% 的任务展开到了深度 $\ge 2$，但**真正首次找到正确解的位置几乎全部落在深度 0 或深度 1**（四个数据集上深度 $\ge 2$ 仅 MBPP 占 1.16%，其余均为 0.00%）。在 Pass@k 扩展曲线上（涵盖 `gpt-4o-mini`、`gpt-4.1-mini`、`Llama-3.1-8B-Instruct`、`Llama-3.2-3B-Instruct` 以及 HumanEval、MBPP、APPS、CodeContests、Leetcode），IRRI 与 SFS 的表现始终紧咬，在 CodeContests 上两者的平均性能差距不超过 2%，且整体优于或持平 BoN、Line 与 Tree（LATS）。

### 消融实验
为验证去掉 MCTS 后的实际计算收益，论文在多模型与多数据集上统计了包含所有辅助调用（生成修复指令、更新共享信息）在内的平均 LLM 调用次数、输出 token 数与总 token 数（5 次运行均值）：

| 模型 / 数据集 | 方法 | 平均 LLM 调用次数 | 平均输出 Token | 平均总 Token | 说明 |
|---------------|------|-------------------|----------------|--------------|------|
| `gpt-4o-mini` / APPS | SFS | 30.95 | 8,228 | 56,348 | 含 MCTS 与多组件开销 |
| `gpt-4o-mini` / APPS | IRRI | **29.64** | **7,792** | **52,900** | 总 token 降约 6.1% |
| `gpt-4o-mini` / HumanEval | SFS | 15.47 | 3,356 | 20,714 | 含全部辅助调用 |
| `gpt-4o-mini` / HumanEval | IRRI | **14.04** | **3,009** | **18,290** | 总 token 降约 11.7% |
| `gpt-4.1-mini` / MBPP | SFS | 9.51 | 2,186 | 11,078 | 含全部辅助调用 |
| `gpt-4.1-mini` / MBPP | IRRI | **8.24** | **1,826** | **8,986** | 总 token 降约 18.9% |
| `Llama-3.1-8B-Instruct` / HumanEval | SFS | 19.79 | 5,140 | 27,037 | 开源 8B 模型 |
| `Llama-3.1-8B-Instruct` / HumanEval | IRRI | **18.02** | **4,907** | **23,286** | 总 token 降约 13.9% |
| `Llama-3.2-3B-Instruct` / HumanEval | SFS | 24.49 | 8,181 | 36,797 | 开源 3B 模型 |
| `Llama-3.2-3B-Instruct` / HumanEval | IRRI | **23.02** | **6,281** | **31,806** | 总 token 降约 13.6% |

在按累计 token 用量为横轴的推理扩展曲线（附录 H.3）中，SFS 与 IRRI 在小预算下与既有方法持平，随 token 预算增加展现出更强的扩展斜率，且二者几乎重合。

### 关键发现
- **SFS 的成功几乎不依赖深层树搜索**：在 16 次生成预算内，即使在最难的 CodeContests 上，所有解出的题目都出自深度 0（58.07%）或深度 1（41.93%），深度 $\ge 2$ 的贡献为 0%。这直接印证了定理 3 的预测：有限步数下 SFS 主要是在固定根程序上做宽度扩展。
- **单调非增的版本空间对应更高的修复指令多样性**：使用 `all-MiniLM-L6-v2` 计算不同步骤修复指令的余弦相似度热力图发现，在 HumanEval 和 MBPP 上（Llama-3.1-8B 与 Llama-3.2-3B），IRRI 与 SFS 的步间相似度明显低于 Line，说明稳定收缩假设空间有助于抑制在同一错误上原地打转，促使模型探索更多样的修复方向。
- **IRRI 在所有测试配置下均比 SFS 更省算力**：在全部 9 组模型-数据集组合中，IRRI 的 LLM 调用次数、输出 token 与总 token 全面低于 SFS（总 token 节省约 6%–19%），同时维持了与 SFS 相当的 Pass@k。
- **自生成验证测试的假阴性不可忽视但未颠覆理论**：实测假阴性率在 12.5%–32.3% 之间，表明理想健壮性假设并非严格成立，但放宽为概率健壮性后版本空间的核心对比结论依然稳固。

## 亮点与洞察
- **用经典版本空间重塑推理时搜索的分析视角**：把“程序 × 修复指令”的乘积作为假设空间，将链式修正、宽度指令优化与 MCTS 放进同一套单调性与非空性定理中比较，清晰揭示了“为什么换新程序会撑大假设空间、固定初始程序反而利于剪枝”。
- **“减法式”算法洞察**：论文最让人眼前一亮的结论不是发明更复杂的搜索树，而是证明了 SFS 复杂框架里真正起主导作用的是多初始种子 + 跨轮修复指令经验共享（即 IRRI），而 MCTS 的深层展开在常规预算下几乎没有带来实质收益。
- **可迁移的宽度优先反思范式**：这一思路可直接迁移到其他具备可执行验证器或外在反馈的任务（如形式化证明修复、SQL/工具调用纠错、自动化科研代码调试）——先生成多样化初始候选并固定根集合，再把算力集中在跨尝试蒸馏“失败教训”来迭代改写修改指令，而非盲目在单条轨迹上无限加深。

## 局限与展望
- **预算规模局限于短步数（16 次生成）**：所有主实验均在总预算 $k=16$（5 个初始程序 + 11 步修复）下进行，正如定理 3 所暗示，当步数 $t$ 非常大、复杂竞赛题确实需要多步接力式重构代码时，SFS 的深度探索是否会反超 IRRI 仍有待更大预算实验验证。
- **验证测试质量仍是瓶颈**：实验表明自生成测试集存在最高约 32.3% 的假阴性率，会误杀本已正确的候选解；结合更可靠的测试生成过滤机制或外部形式化验证器，有望同时提升 IRRI 与 SFS 的上限。
- **理论模型依赖经验参数化假设**：分析中用 $q_t^{\text{old}} = 1 - e^{-\tau t}$ 和 $q_t^{\text{dep}}(0) = e^{-\gamma(t-1)}$ 近似 LLM 与 MCTS 的动态行为，并假设不同程序的可实现性相互独立，这些简化模型在强推理模型（如 o1/R1 类长思维链模型）或高度相关的代码变体上可能存在偏差。
- **缺少主实验 Pass@k 的精确数值表与代码开源链接**：正文与附录的推理扩展结果主要以折线图呈现，未给出各方法在各基准上的精确 Pass@k 数值对照表，也未提供官方代码仓库，一定程度上影响读者复现与细粒度对比。

## 相关工作与启发
- **vs Scattered Forest Search (SFS, Light et al., 2025)**：SFS 首次结合 MCTS、Foresting、Scattering 与 Scouting 取得多轮程序修复 SOTA，但缺乏机理分析；本文用版本空间理论剖析 SFS，指出其在短步数下本质上近似宽度优先的 IRRI，并在保持相近 Pass@k 的前提下以更低实现复杂度和更少 token 开销替代了 MCTS。
- **vs Self-Refine / Reflexion (Madaan et al., 2023; Shinn et al., 2023)**：这类链式自修正方法对应本文的 Line 范式，沿深度方向连续修改上一轮输出；本文从理论上证明其版本空间难以单调收缩且修复指令更易陷入高相似度重复，解释了为何它们在测试时扩展上弱于多初始种子加共享反思的宽度方法。
- **vs Yang et al. (2025) 自修正概率扩展理论**：前者从概率视角分析单链自修正为何能提升性能，本文则引入学习理论的版本空间视角，将分析对象拓展到带树搜索与指令反馈的复杂多轮程序修复框架，并建立了假设空间收缩性与修复多样性之间的联系。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 用经典版本空间理论统一刻画链式修正、宽度指令优化与 MCTS 搜索的视角很新颖，对复杂 SOTA 方法做“去魅”并提炼出更简替代方案颇具启发性。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 5 个代码基准与 4 个闭源/开源模型，补充了树深度统计、参数拟合、多样性热力图、假阴性混淆矩阵与 token 成本表，但缺乏大预算（如 $k \ge 64$）验证且主扩展结果以图为主、缺少汇总数值表。
- 写作质量: ⭐⭐⭐⭐☆ 问题动机、理论推导与实验验证环环相扣，附录证明与案例详实；少量公式符号在正文略密集，但整体脉络清晰。
- 价值: ⭐⭐⭐⭐☆ 对测试时计算与代码智能体设计有直接指导意义——在有限预算下优先做好初始多样性与跨轮反思指令优化，往往比堆砌复杂树搜索更划算。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Murphy: Feedback-Aware GRPO with Retrospective Credit Assignment for Multi-Turn Code Generation](../../NeurIPS2026/code_intelligence/murphy_feedback-aware_grpo_with_retrospective_credit_assignment_for_multi-turn_c.md)
- [\[ACL 2026\] MARS2: Scaling Multi-Agent Tree Search via Reinforcement Learning for Code Generation](../../ACL2026/code_intelligence/mars2_scaling_multi-agent_tree_search_via_reinforcement_learning_for_code_genera.md)
- [\[ACL 2025\] SHARE: An SLM-based Hierarchical Action CorREction Assistant for Text-to-SQL](../../ACL2025/code_intelligence/share_text_to_sql_correction.md)
- [\[ICLR 2027\] TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases](tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases.md)
- [\[ICLR 2026\] A Problem-Oriented Perspective and Anchor Verification for Code Optimization](../../ICLR2026/code_intelligence/a_problem-oriented_perspective_and_anchor_verification_for_code_optimization.md)

</div>

<!-- RELATED:END -->
