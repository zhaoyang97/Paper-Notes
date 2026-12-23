---
title: >-
  [论文解读] Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games
description: >-
  [ICLR 2027][强化学习][鲁棒 POMDP] 本文首次在多项式时间内证明了具有 $(s,a)$-矩形多胞体不确定集的鲁棒 POMDP（RPOMDP）与部分可观测随机博弈（POSG）在一般 $\omega$-正则目标下的双向语义等价性，从而系统刻画了 RMDP、单边与双边 RPOMDP 在四类求解问题上的完整计算复杂度版图。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "鲁棒 POMDP"
  - "ω-正则目标"
  - "部分可观测随机博弈"
  - "计算复杂度"
  - "奇偶博弈"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games

**会议**: ICLR 2027  
**arXiv**: [2608.24986](https://arxiv.org/abs/2608.24986)  
**OpenReview**: [https://openreview.net/forum?id=PMq14jTY5H](https://openreview.net/forum?id=PMq14jTY5H)  
**领域**: 强化学习  
**关键词**: 鲁棒 POMDP, ω-正则目标, 部分可观测随机博弈, 计算复杂度, 奇偶博弈  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/](https://papernotes.org/ICLR2027/reinforcement_learning/solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto/)  

## 一句话总结
本文首次在多项式时间内证明了具有 $(s,a)$-矩形多胞体不确定集的鲁棒 POMDP（RPOMDP）与部分可观测随机博弈（POSG）在一般 $\omega$-正则目标下的双向语义等价性，从而系统刻画了 RMDP、单边与双边 RPOMDP 在四类求解问题上的完整计算复杂度版图。

## 研究背景与动机
在序列决策与形式化验证中，部分可观测马尔可夫决策过程（POMDP）虽能建模状态观测不完全，但传统求解算法通常假定状态转移概率精确已知。在实际系统里，转移概率往往由有限数据估计得到，天然带有模型误差；为此，鲁棒 MDP（RMDP）与鲁棒 POMDP（RPOMDP）允许转移概率在某个不确定集合内对抗性变化。然而，现有关于 RMDP/RPOMDP 的算法研究（如折扣累计奖励或长期平均奖励）绝大多数局限于数值奖励目标，难以表达自动驾驶“安全到达（reach-avoid）”或机器人“长期稳定（stability）”等安全攸关的逻辑正确性规范。这类规范在形式化方法中由线性时序逻辑（LTL）乃至更一般的 $\omega$-正则目标（统一表示为奇偶条件）来刻画。

尽管针对奖励目标，已有工作（如 Chatterjee et al., 2024; Bovy et al., 2024）指出可以从 R(PO)MDP 单向归约到随机博弈或 POSG，但围绕 $\omega$-正则目标的理论图景却极度匮乏：已有文献要么对不确定集施加严格限制（如仅考虑区间 MDP），要么只讨论概率为 1 或极限必然满足的定性问题且缺乏紧致复杂度界，针对 RPOMDP 的 $\omega$-正则求解甚至尚属空白。更关键的技术障碍在于双向等价性并不对称：在交替控制 POSG（ac-POSG）中，极小化玩家（min-player）在决策前能先看到极大化玩家（max-player）动作引发的后继状态观测，而在 RPOMDP 中，环境在智能体选定动作后必须立即从当前状态-动作对的不确定多胞体中给出转移分布，中间没有额外的观测步。这种“信息时序差”使得反向归约（从 POSG 到 RPOMDP）看似难以成立，也阻碍了直接将 POSG 丰富的下界与不可判定性结果迁移至 RPOMDP。

本文瞄准 $(s,a)$-矩形多胞体不确定集（涵盖区间模型与 $L^1$ 不确定集）下的通用 $\omega$-正则目标，突破单向归约的局限，从语义层面对齐 RPOMDP 与 ac-POSG 两种模型。**核心 idea：通过正向顶点展开与反向“Pre-min 虚拟状态插桩 + 多胞体折叠”两步构造，并配合将环境分解处方编译为普通观测策略的 gadget，建立 RPOMDP 与标准 POSG 在必然、几乎必然、极限必然与定量四类 $\omega$-正则分析上的多项式时间双向等价，从而一次性导出 RMDP、单边 RPOMDP 与双边 RPOMDP 的完整复杂度上下界。**

## 方法详解

### 整体框架
本文研究的对象是动态不确定性语义下的 $(s,a)$-矩形多胞体 RPOMDP，即对每个状态-动作对 $(s,a)$，不确定集 $P(s,a)$ 由显式给定的有限顶点集 $V_{s,a}$ 的凸包构成，且智能体与环境各自只观测到自身观测函数映射出的历史。所有 $\omega$-正则目标统一通过状态优先级函数 $p: S \to \{0,1,\dots,d\}$ 的奇偶（Parity）目标刻画：一条轨迹获胜当且仅当无限次访问的最小优先级为偶数。整体技术路线由两条相反方向的归约和一层策略语义编译器共同构成闭环：正向将 RPOMDP 线性归约为交替控制 POSG（ac-POSG）以导入上界与算法；反向通过插入虚拟状态对齐观测时序，再将极小化状态折叠为多胞体不确定集以导入下界与不可判定性；最后通过处方编译与广播嵌入，将本文带“分解处方”的 ac-POSG 与经典文献（Chatterjee et al., 2013）中的普通 POSG 无损衔接。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["(s,a)-矩形多胞体 RPOMDP"] --> B["RPOMDP 到 ac-POSG 归约<br/>状态-动作对展开为 min 状态"]
    B --> C["分解处方到普通策略的编译<br/>k 阶段填充 gadget / 类常量嵌入"]
    C --> D["经典普通 POSG 复杂度结果<br/>上界 / 下界 / 不可判定性"]
    D -->|反向迁移下界| E["Pre-min 变换消除信息差<br/>在 min 状态前插入虚拟 max 状态"]
    E --> F["Pre-min POSG 到 RPOMDP 折叠<br/>min 动作分布合并为多胞体顶点"]
    F --> G["RPOMDP / 1s RPOMDP / RMDP<br/>完整 ω-正则复杂度版图"]
```

### 关键设计

**1. RPOMDP 到 ac-POSG 归约：将多胞体不确定性显式拆解为双人交替博弈**

为了把 RPOMDP 中“智能体选动作、环境选多胞体内任意凸组合”的单步交互映射到标准博弈模型，作者构造了规模呈线性增长的交替控制 POSG（ac-POSG）。具体而言，极大化状态集直接复用原 RPOMDP 状态集 $S$，极小化状态集则由所有有效状态-动作对 $(s,a)$ 组成；当极大化玩家在状态 $s$ 选择动作 $a$ 时，博弈以概率 1 确定性转移到极小化状态 $(s,a)$，而极小化玩家在该状态的有效动作集恰好是局部不确定多胞体 $P(s,a)$ 的顶点集 $V_{s,a}$，选择顶点 $v \in V_{s,a}$ 后即按分布 $v$ 转移至下一极大化状态。

这一设计的巧妙之处在于用随机化极小化策略精确刻画了连续多胞体：极小化玩家在顶点集上按概率分布 $\lambda \in \Delta(V_{s,a})$ 随机混合，所诱导的下一步转移分布恰为重心 $\sum_{v \in V_{s,a}} \lambda(v) v \in P(s,a)$，从而覆盖整个凸包。同时，两个玩家在 $(s,a)$ 处继承 $s$ 的观测与优先级 $p(s)$，这使得任意轨迹的优先级序列仅作相邻重复，不改变无限次出现优先级的下极限（$\liminf$）。作者在附录 B 中通过对有限前缀柱集（cylinder sets）的数学归纳证明了两侧诱导测度与博弈值严格相等：

$$\operatorname{Val}_{\mathcal{M}}(W) = \operatorname{Val}_{\mathcal{G}}(W')$$

因此必然、几乎必然、极限必然与定量四类 $\omega$-正则分析均在显式顶点表示下实现线性时间归约（Theorem 3.1）。

**2. Pre-min 变换消除信息差：用虚拟状态与强制动作对齐双方观测时序**

反向归约（从 ac-POSG 到 RPOMDP）的核心难点在于信息时序不对称：在 ac-POSG 中，极大化玩家执行动作后，博弈按概率转移到某个极小化状态 $t$，极小化玩家先看到 $\mathcal{Z}_{\mathsf{min}}(t)$ 再出招；而 RPOMDP 的环境必须在智能体出动作后立刻针对当前状态给出转移分布，无法在动作与转移之间“多看一步观测”。如果直接把极小化动作塞进极大化状态的不确定集，环境就会丢失原博弈中极小化玩家对后继状态的观测信息。

作者通过引入中间模型 Pre-min 变换博弈 $\mathcal{G}'$ 化解了这一矛盾：在每个极小化状态 $s \in S_{\mathsf{min}}$ 之前插入一个全新的虚拟极大化状态 $d_s$，将原极大化转移 $\delta(s_1, a_1)(s_2)$ 重定向至 $d_{s_2}$，并规定 $d_s$ 仅有唯一有效动作 $\top$ 以概率 1 确定性进入 $s$。关键细节在于观测与优先级复制：虚拟状态 $d_s$ 向双方暴露原状态 $s$ 观测的新鲜副本（$o^{\dagger}_{\mathcal{Z}_{\mathsf{max}}(s)}$ 与 $o^{\#}_{\mathcal{Z}_{\mathsf{min}}(s)}$），且赋予相同优先级 $p'(d_s)=p(s)$。如此一来，每轮博弈都呈现 $S_{\mathsf{max}} \to D \to S_{\mathsf{min}}$ 的固定节拍，极大化玩家在 $d_s$ 处别无选择（其他动作均导向极大化必败吸收态），极小化玩家也未获得超越原状态 $s$ 的新信息，却在进入 $s$ 之前就已于 $d_s$ 处提前获知了观测副本。作者证明该线性时间变换严格保持支持轨迹、概率测度、博弈值及记忆类别（Lemma 3.2）。

**3. Pre-min POSG 到 RPOMDP 折叠：将极小化状态吸收为虚拟状态的不确定多胞体**

完成 Pre-min 变换后，所有极小化状态 $s \in S_{\mathsf{min}}$ 都只被唯一的虚拟极大化状态 $d_s$ 经强制动作 $\top$ 确定性指向，且极小化玩家在 $s$ 的全部作用就是从动作集 $A_{\mathsf{min}}(s)$ 中做随机选择，从而诱导转移分布 $\sum_{a} \alpha_a \delta'(s,a)$。这与 RPOMDP 环境在状态-动作对 $(d_s, \top)$ 上从凸多胞体中挑选分布的机制完全同构。

据此，第二步归约直接删去所有极小化状态，只保留状态集 $S_{\mathfrak{R}} = S_{\mathsf{max}} \cup D$ 与动作集 $A_{\mathsf{max}} \cup \{\top\}$：在原极大化状态 $(s,a)$ 处，不确定集退化为单点集合 $\{\delta'(s,a)\}$（环境无决策自由度，忠实复现原极大化转移）；在虚拟状态 $(d_s, \top)$ 处，不确定集被定义为顶点集 $V_{d_s, \top} = \{\delta'(s, a') : a' \in A_{\mathsf{min}}(s)\}$ 生成的凸多胞体。由于环境在 $d_s$ 处已经观测到 $s$ 的观测副本，环境策略与原极小化策略在观测历史上形成一一对应，优先级函数直接限制到 $S_{\mathfrak{R}}$ 亦不改变奇偶获胜条件。由此，两步组合在多项式（实为线性）时间内完成了从 ac-POSG 到 RPOMDP 的价值与四类分析等价归约（Lemma 3.3、Theorem 3.4）。

**4. 分解处方到普通策略的编译：弥合环境策略与经典 POSG 的表达力鸿沟**

上述双向归约中隐藏着一个极易被忽视的语义差异：在 RPOMDP 中，即便环境只看到观测 $o$，它给出的完整转移赋值仍需为观测类 $S_{\mathsf{min}}(o)$ 中每个兼容状态指定各自的局部多胞体分布，这在 ac-POSG 中对应于“分解处方（factored prescription）”，即按观测历史为同一观测类内的不同极小化状态分别指派不同的动作分布；而经典文献（Chatterjee et al., 2013）研究的普通 POSG 极小化策略只能对整个观测类输出单一动作分布。作者通过反例（Example 2）证明，当观测类大小大于 1 时，分解处方的表达力严格强于普通策略，不能直接套用经典结论。

为打通上下界，作者设计了双向桥接机制（Appendix A）：为导入**上界**，Lemma A.3 构造了一个多项式规模的“编译博弈” $\mathcal{G}^c$，把每个极小化状态 $t$ 展开为 $k = \max_o |S_{\mathsf{min}}(o)|$ 个串行选择阶段（与强制极大化虚拟步 $\top$ 交替）。第 $i$ 阶段让普通极小化策略依次声明“若真实状态是该类第 $i$ 个状态时要出什么动作”，仅当阶段号匹配真实状态索引 $j(t)$ 时才把所选动作写入状态寄存器 $\beta$，并在末端的出口状态 $D(t,\beta)$ 经由统一填充动作 $b_0$ 触发原转移 $\delta(t,\beta)$；对尺寸不足 $k$ 的观测类强制填充 $b_0$ 至统一长度 $k$，防止极大化玩家从步数反推观测类大小。该编译将状态数控制在 $O(n + km(b+1))$ 且严格保持策略记忆数。为导入**下界**，Lemma A.4 指出任何普通 POSG 策略都可通过零开销广播嵌入为“类常量处方”子类，且当极小化玩家完全可观测（$k=1$，对应单边 RPOMDP 与 RMDP）时两类策略天然重合，从而使经典 POSG 的全套复杂度上下界无损落地。

### 一个完整示例
以论文中的 Example 2 与编译 gadget（Example 1）为例，可以直观看到“分解处方 vs. 普通策略”的鸿沟及编译机制如何消弭它。设一个博弈的初始极大化状态 $s_0$ 只有唯一动作 $a$，以各 $1/2$ 的概率转移到两个共享同一观测 $o$ 的极小化状态 $t_1, t_2$，极小化动作集为 $\{L, R\}$：在 $t_1$ 中出 $L$ 进获胜态 $\mathsf{good}$、出 $R$ 进失败态 $\mathsf{bad}$；而在 $t_2$ 中正好相反，出 $L$ 进 $\mathsf{bad}$、出 $R$ 进 $\mathsf{good}$。若极小化玩家只能使用普通观测策略 $\widehat{\pi}(oh)=(q, 1-q)$，无论 $q$ 取何值，在 $t_1$ 和 $t_2$ 上的失误都会相互抵消，极大化玩家获胜概率恒为 $\frac{1}{2}(q \cdot 1 + (1-q)\cdot 0) + \frac{1}{2}(q \cdot 0 + (1-q)\cdot 1) = \frac{1}{2}$；但若允许分解处方，极小化玩家可为 $t_1$ 指派 $R$、为 $t_2$ 指派 $L$，将极大化胜率直接压到 $0$。

当在编译博弈 $\mathcal{G}^c$ 中模拟这一分解处方（设全局最大观测类大小 $k=3$，而当前观测类 $S_{\mathsf{min}}(o)=\{t_1, t_2\}$ 仅有 $k_o=2$ 个状态）时，若真实轨迹走到了 $t_2$，系统会依次经过 3 个固定长度的阶段：阶段 1 询问对应 $t_1$ 的动作（在 $t_2$ 分支上被丢弃，寄存器仍为 $\bot$）；阶段 2 询问对应 $t_2$ 的动作（例如以 $0.3$ 选 $L$、$0.7$ 选 $R$）并写入寄存器 $\beta$；阶段 3 因该类只有 2 个状态而强制执行填充动作 $b_0$，最终在出口状态 $D(t_2, \beta)$ 按 $b_0$ 触发真实的 $\delta(t_2, \beta)$ 转移，从而在普通策略语义下精确复现了分解处方的全部能力。

## 实验关键数据
本文是一篇纯理论计算复杂度研究，不包含经验性基准测试；其核心实证与产出体现在由双向归约导出的完整复杂度分类表（对应原论文 Table 1）以及各归约/编译步骤的规模与语义保持分析。

### 主实验
下表汇总了本文通过 RPOMDP $\leftrightarrow$ POSG 双向等价关系，从经典 POSG 理论（Chatterjee et al., 2013; Chatterjee et al., 2004）系统导出的计算复杂度结果（`-c` 表示完全性，其余为上界；覆盖全可观测的 RMDP、仅智能体部分可观测的单边 1s RPOMDP 以及双边部分可观测的 RPOMDP）：

| 分析类型 | 目标类型 | RMDP | 1s RPOMDP | RPOMDP |
|---|---|---|---|---|
| 必然获胜 (Sure) | Safe / Reach | Linear-time | EXPTIME-c | EXPTIME-c |
| 必然获胜 (Sure) | Büchi / co-Büchi | Quad-time | EXPTIME-c | EXPTIME-c |
| 必然获胜 (Sure) | 一般 $\omega$-regular | $\text{NP} \cap \text{coNP}$ | EXPTIME-c | EXPTIME-c |
| 几乎必然 (Almost Sure) | Safe | Linear-time | EXPTIME-c | EXPTIME-c |
| 几乎必然 (Almost Sure) | Reach | Linear-time | EXPTIME-c | Open |
| 几乎必然 (Almost Sure) | Büchi | Quad-time | EXPTIME-c | Open |
| 几乎必然 (Almost Sure) | co-Büchi | Quad-time | Undecidable | Undecidable |
| 几乎必然 (Almost Sure) | 一般 $\omega$-regular | $\text{NP} \cap \text{coNP}$ | Undecidable | Undecidable |
| 极限必然 (Limit Sure) | Safe | Linear-time | EXPTIME-c | EXPTIME-c |
| 极限必然 (Limit Sure) | Reach | Linear-time | Undecidable | Undecidable |
| 极限必然 (Limit Sure) | Büchi / co-Büchi | Quad-time | Undecidable | Undecidable |
| 极限必然 (Limit Sure) | 一般 $\omega$-regular | $\text{NP} \cap \text{coNP}$ | Undecidable | Undecidable |
| 定量分析 (Quantitative) | Safe / Reach / Büchi / co-Büchi / $\omega$-regular | $\text{NP} \cap \text{coNP}$ | Undecidable | Undecidable |

### 消融实验
下表从结构上对比本文完整归约链条中各核心变换的计算开销、记忆保持性质以及策略空间语义差异（对应 Theorem 3.1、Lemma 3.2、Lemma 3.3、Lemma A.2–A.4 与 Example 2）：

| 变换 / 语义配置 | 模型规模开销 | 记忆类别保持 | 关键理论说明 |
|---|---|---|---|
| RPOMDP $\to$ ac-POSG (Thm. 3.1) | 线性时间 / 线性规模（相对显式顶点数） | 严格保持 | 多胞体顶点转为 min 动作，值与四类分析严格等价 |
| ac-POSG $\to$ Pre-min POSG (Lem. 3.2) | 线性时间，$O(|\mathcal{G}|)$ | 严格保持 | 插入虚拟 max 状态 $d_s$ 消除观测时序差 |
| Pre-min POSG $\to$ RPOMDP (Lem. 3.3) | 线性时间，$O(|\mathcal{G}'|)$ | 严格保持 | 将 min 状态折叠进 $P(d_s, \top)$ 多胞体 |
| 分解处方编译 $\mathcal{G} \to \mathcal{G}^c$ (Lem. A.2/A.3) | 多项式，$O(n + km(b+1))$ 状态 | 记忆状态数不变 | $k$ 阶段填充 gadget；$k=1$（1s RPOMDP/RMDP）时零开销 |
| 去掉编译直接用普通策略 (Ex. 2) | 零开销（仅等价于类常量处方） | 保持 | 表达力严格更弱：Example 2 中博弈值从 $0$ 偏离至 $1/2$ |

### 关键发现
- **部分可观测性是复杂度跃迁的分水岭**：一旦智能体变为部分可观测（从 RMDP 到 1s RPOMDP），哪怕仅考虑简单的 Safe/Reach 必然获胜，复杂度就从多项式时间直接跳升至 EXPTIME-complete；而几乎必然 co-Büchi、极限必然 Reach 以及全部定量分析均立即变为不可判定（Undecidable）。
- **仅剩两个公开难题**：整个四类分析 $\times$ 五类目标 $\times$ 三种可观测性组合的 60 个条目中，除双边 RPOMDP 的几乎必然 Reachability 与几乎必然 Büchi 仍为 Open（直接对应经典 POSG 中的著名开放问题）外，其余 58 个条目的复杂度或不可判定性均已完整定位。
- **RMDP 的统一复杂性刻画**：作为双边全可观测特例，本文顺带给出了一般多胞体 RMDP 在四类 $\omega$-正则分析上的完整复杂度表（定量分析全部落入 $\text{NP} \cap \text{coNP}$，定性分析按目标复杂度分别为线性、二次或 $\text{NP} \cap \text{coNP}$），显著推广了以往仅针对区间 MDP 或缺少紧致界的成果。
- **记忆需求的无损迁移**：不仅博弈值与判定问题等价，本文的所有归约与编译构造都严格保持无记忆、有限记忆和无限记忆策略类别，这意味着 POSG 中关于策略记忆下界与有限状态控制器（FSC）存在性的结论可直接搬运到 RPOMDP。

## 亮点与洞察
- **“Pre-min 虚拟插桩”优雅化解反向归约的信息时序障碍**：在 ac-POSG 到 RPOMDP 的反向归约中，极小化玩家“先看后继观测再动作”似乎比 RPOMDP 环境“立刻选多胞体”更强；作者通过插入带观测副本的虚拟极大化状态，用线性开销把信息提前一步暴露给环境，同时不增加任何一方的策略能力，这是整篇论文最令人拍案的构造。
- **正视并严密修补“分解处方 vs. 普通策略”的语义缝隙**：很多模型归约论文容易忽略部分可观测下环境转移赋值在观测类内的状态区分能力；本文不仅用极简反例（Example 2）指出了这一严格表达力鸿沟，还用固定长度 $k$ 阶段填充 gadget（避免步数泄露观测类基数）完成了多项式编译，保证了向经典 POSG 上下界迁移的绝对严谨性。
- **可迁移的模型对齐思路**：将“状态依赖的连续凸多胞体选择”等价为“有限顶点上的随机化博弈动作”，以及用“固定长度填充串行展开”将观测类内并行处方编译为单步普通策略的技巧，可以直接迁移到其他带多胞体不确定性的多智能体博弈、鲁棒随机自动机验证或安全强化学习策略综合问题中。

## 局限与展望
- **依赖 $(s,a)$-矩形性与显式顶点多胞体表示**：作者明确指出，本文结论建立在 $(s,a)$-矩形且每个局部不确定集由显式顶点列表给出的假设之上。若不确定集以线性不等式（H-表示）给出，顶点数量可能随状态数呈指数爆炸，从而使本文“相对显式顶点规模的线性/多项式时间”在实际编码下不再是多项式；此外，非矩形（如跨状态耦合）或非多胞体（如 KL 散度、Wasserstein 球）不确定集尚未覆盖。
- **动态不确定性假设下的结果边界**：本文采用动态（每步可重选转移矩阵）不确定性语义，而现实中许多鲁棒控制问题面对的是静态（固定但未知的单一 POMDP）不确定性；静态语义下环境能力更弱，其与 POSG 的关系及复杂度版图仍需另行研究。
- **缺乏面向实际求解的算法实验与近似启发式**：作为纯理论复杂度论文，本文给出了大量 EXPTIME-complete 乃至不可判定结果，但并未探讨如何基于归约将现有 POSG 近似求解器或有限记忆控制器（FSC）优化算法落地到具体 RPOMDP 基准任务上。未来工作既可在理论上尝试放宽矩形性与多胞体假设，也可在算法上研究固定记忆预算下的可判定近似求解。

## 相关工作与启发
- **vs Chatterjee et al. (2024) / Bovy et al. (2024)**：前两者分别建立了 RMDP 到随机博弈（折扣/平均奖励）以及 RPOMDP 到 POSG（期望累计/折扣奖励）的单向归约；本文一方面将目标拓展到更一般的 $\omega$-正则逻辑规范，另一方面首次给出了技术上更难的反向归约（POSG $\to$ RPOMDP）与处方编译，从而不仅能借用算法上界，还能严格证明下界与不可判定性。
- **vs Chatterjee et al. (2008) / Asadi et al. (2026b)**：以往研究鲁棒模型上 $\omega$-正则目标的工作要么局限于结构受限的区间 MDP，要么仅在全可观测 RMDP 上研究概率 1 或极限必然满足而缺乏完整复杂度分类；本文一步到位覆盖了一般多胞体不确定集、双边部分可观测性以及全部四类（必然、几乎必然、极限必然、定量）分析问题。
- **vs Chatterjee et al. (2013)**：该经典综述奠定了普通部分可观测随机奇偶博弈的复杂度基础；本文通过分解处方编译与广播嵌入证明了 RPOMDP 与之在复杂性上的精确等价，相当于把十余年形式化方法在 POSG 上的理论积累整体“嫁接”到了鲁棒决策领域。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立 $(s,a)$-矩形多胞体 RPOMDP 与 POSG 在 $\omega$-正则目标下的多项式双向等价，Pre-min 变换与处方编译构造极具巧思。
- 实验充分度: ⭐⭐⭐⭐☆ 作为纯理论复杂度论文，没有经验实验，但附录给出了完备严谨的柱集测度归纳、价值保持与记忆保持证明，理论结果覆盖 60 项细分情形。
- 写作质量: ⭐⭐⭐⭐⭐ 形式化定义清晰自洽，配有直观图示（Figure 1–4）与极简反例（Example 1–2）解释核心语义陷阱，可读性很高。
- 价值: ⭐⭐⭐⭐⭐ 为安全攸关的鲁棒部分可观测决策与形式化验证补齐了基础计算复杂度版图，具有长远的参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Revealing POMDPs: Qualitative and Quantitative Analysis for Parity Objectives](../../AAAI2026/reinforcement_learning/revealing_pomdps_qualitative_and_quantitative_analysis_for_parity_objectives.md)
- [\[NeurIPS 2025\] Robust Adversarial Reinforcement Learning in Stochastic Games via Sequence Modeling](../../NeurIPS2025/reinforcement_learning/robust_adversarial_reinforcement_learning_in_stochastic_games_via_sequence_model.md)
- [\[ICLR 2026\] PAMDP: Interact to Persona Alignment via a Partially Observable Markov Decision Process](../../ICLR2026/reinforcement_learning/pamdp_interact_to_persona_alignment_via_a_partially_observable_markov_decision_p.md)
- [\[ICML 2025\] PIGDreamer: Privileged Information Guided World Models for Safe Partially Observable RL](../../ICML2025/reinforcement_learning/pigdreamer_privileged_information_guided_world_models_for_safe_partially_observa.md)
- [\[ICML 2025\] Solving Zero-Sum Convex Markov Games](../../ICML2025/reinforcement_learning/solving_zero-sum_convex_markov_games.md)

</div>

<!-- RELATED:END -->
