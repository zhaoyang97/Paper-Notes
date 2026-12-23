---
title: >-
  [论文解读] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy
description: >-
  [ICLR 2027][优化/理论][次模最大化] 本文提出首个在严格可行查询模型下解决一般拟阵约束对抗次模老虎机问题的多项式时间算法，通过「平衡分数交换」压缩泊松基游走的指数级交换策略混合并配合可行留一估计器，获得 $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ 的期望 $(1-1/e)$-遗憾。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "次模最大化"
  - "拟阵约束"
  - "对抗多臂老虎机"
  - "泊松基游走"
  - "平衡分数交换"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy

**会议**: ICLR 2027  
**arXiv**: [2608.24627](https://arxiv.org/abs/2608.24627)  
**OpenReview**: [https://openreview.net/forum?id=on0XUoz5mO](https://openreview.net/forum?id=on0XUoz5mO)  
**领域**: 优化/理论  
**关键词**: 次模最大化, 拟阵约束, 对抗多臂老虎机, 泊松基游走, 平衡分数交换  
**网页版**: [https://papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/](https://papernotes.org/ICLR2027/optimization/bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc/)  

## 一句话总结
本文提出首个在严格可行查询模型下解决一般拟阵约束对抗次模老虎机问题的多项式时间算法，通过「平衡分数交换」压缩泊松基游走的指数级交换策略混合并配合可行留一估计器，获得 $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ 的期望 $(1-1/e)$-遗憾。

## 研究背景与动机
在推荐系统组合、社交网络影响力最大化与传感器布设等场景中，决策者需要在拟阵（matroid）可行域约束下反复选择一组具有边际收益递减性质的元素，并在每轮仅观测到所选可行集合的标量回报（全老虎机反馈）。离线场景下，连续贪心配合多线性延拓（Vondrák, 2008; Călinescu et al., 2011）、非盲目局部搜索以及近期 Ganz Rozenman et al. (2026) 提出的非齐次泊松基游走（GKSS 算法）均能在多项式时间内达到最优的 $1-1/e$ 近似比。然而，将这些离线算法推广到**严格可行查询**的对抗老虎机设置时，现有路线几乎全部失效：标准多线性延拓方法需要查询不在拟阵独立集内的辅助子集，Zhang et al. (2019) 更证明一般拟阵下不存在支撑在可行集上且对任意次模函数都无偏的随机舍入方案，因而此前只能退而求其次放宽反馈模型（允许查询不可行集但得零回报），或者局限在均匀拟阵、划分拟阵（Streeter & Golovin, 2008; Wan et al., 2023）以及受限的凹松弛目标函数上。Wan et al. (2023) 甚至猜想一般拟阵下的严格可行对抗老虎机可能无法达到次线性 $(1-1/e)$-遗憾。

这一难题的核心矛盾在于可行性与在线可学习性之间的冲突。Ganz Rozenman et al. (2026) 的泊松基游走全程仅通过单元素可行交换在基之间转移，天然避开了不可行查询与舍入障碍；但将其在线化时，传统的序列元学习模板（为每一步配一个固定动作域的无遗憾优化器）却行不通——因为在泊松游走的任意到达时刻，可行交换集合以及由 Brualdi 匹配诱导的最优交换规则都依赖于当前随机状态基 $A$，不存在跨轮固定的单步最优交换对。若直接把每个事后最优基 $O$ 对应的完整状态相关交换策略 $\pi_O$ 视为上下文老虎机（如 Exp4）的一个策略，虽能给出信息论层面的次线性遗憾，但拟阵基数量是指数级的，维护策略分布需要指数时间与空间。

本文的切入角度是剖析泊松基游走的微分不等式分析，发现分析过程根本不需要知道某次交换源自哪一个具体基的 Brualdi 策略，只需要该策略混合诱导出的两个边际分布：删除元素在当前基上均匀分布，插入元素服从单个分数基 $x_t \in P(\mathcal{M})$ 归一化后的分布。**核心 idea：用单个多项式维度的分数基 $x_t$ 替代指数级策略混合，在每个游走状态通过二分图传输流构造「平衡分数交换」复现所需边际分布，将累积泊松亏空线性化为拟阵基多面体上的在线线性优化问题，并结合严格可行的留一（leave-one-out）单查询估计器与熵镜像下降完成多项式时间求解。**

## 方法详解

### 整体框架
算法（Poisson Balanced-Exchange Bandit）在每一轮 $t$ 维护一个位于收缩拟阵基多面体 $K_\delta \subset P(\mathcal{M})$ 内的分数基 $x_t$。每轮开始时，算法在不触发任何价值查询的条件下，先利用独立性预言机与内部随机性模拟一条带上限截断的非齐次泊松基游走轨迹：从固定起始基 $A_0$ 出发，在每个泊松到达时刻，基于当前基 $A$ 与 $x_t$ 求解平衡分数交换并采样一步可行单元素交换。随后算法以概率 $1-\gamma$ 直接执行轨迹终点基进行利用，以概率 $\gamma$ 均匀抽取轨迹上的某一次事件，利用可行留一估计器做一次严格可行的价值查询以无偏估计累积插入损失，最后通过指数权重更新与精确熵投影将 $x_t$ 更新为 $x_{t+1}$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["当前轮分数基 x_t ∈ K_δ<br/>起始基 A_0，采样事件数 M_t"] -->|M_t > L 溢出| OF["执行 A_0，置 L_hat_t = 0"]
    S -->|M_t ≤ L| WALK["一般交换分布泊松基游走<br/>按强度 k/s 采样到达时间"]
    WALK --> BFE["平衡分数交换压缩策略<br/>二分图传输流求 Q_A^{x_t} 并单步交换"]
    BFE -->|概率 1-γ 利用| EXP["执行终点基 A_{t,M_t}<br/>观测回报，不更新"]
    BFE -->|概率 γ 探索| LOO["可行留一单查询估计器<br/>抽事件 J_t，以 1/2 概率查 R+j 或 R"]
    LOO --> OMD["收缩基多面体上的熵镜像下降<br/>重要性加权 L_hat_t → 指数权重与精确熵投影"]
    OMD --> NEXT["下一轮分数基 x_{t+1} ∈ K_δ"]
```

### 关键设计

**1. 一般交换分布泊松基游走：把在线近似误差局部化为可累积的交换亏空**

离线 GKSS 算法在每个泊松到达时刻需要查阅完整的目标函数 $f$ 来计算最大权基，从而确保每步交换的期望梯度增益不低于任意比较基 $O$ 的局部基准。在线学习者在选择交换前看不到 $f_t$，无法逐点满足该局部条件。本文首先将泊松基游走推广到任意可测的可行交换分布 $p_s(\cdot \mid A)$，并用路径分解与泊松事件求和恒等式（强度 $k/s$ 与时间因子 $s$ 恰好抵消）重新推导了终态期望收益的下界。

具体而言，设时间 $\tau$ 处单步交换 $(i,j)$ 的留一交换增益为 $G_f(A,\tau;i,j) = \mathbb{E}_{R\sim\tau(A-i)}[f(R+j)-f(R+i)]$，它恰好满足多线性延拓的精确跳变等式 $F(\tau\mathbf{1}_{A-i+j})-F(\tau\mathbf{1}_A)=\tau G_f(A,\tau;i,j)$，且由次模性主导原梯度增益 $\partial_j F(\tau\mathbf{1}_A)-\partial_i F(\tau\mathbf{1}_A)$。结合折扣权重 $w(s) = s e^{-(1-s)}$ 与局部基准 $\zeta_{f,O}(A,s)$，定理 3.5 证明终态基的期望收益满足：

$$\mathbb{E}[f(A(1))] \ge (1-\varepsilon)\left(1-\frac{1}{e}\right)f(O) - \mathbb{E}\left[\sum_{J=1}^{M} w(\tau_J)\bigl(\zeta_{f,O}(A(\tau_J-),\tau_J) - G_f(A(\tau_J-),\tau_J;e_J)\bigr)\right]$$

这一界将离线近似证明与在线误差彻底解耦：只要在线算法能控制所有泊松事件上的折扣亏空期望之和，就能自动将其转化为 $(1-1/e)$-近似遗憾。同时算法用事件数上限 $L = \lceil 2e(\mu+\log T)\rceil$ 截断泊松过程，使每轮计算量最坏情况多项式，而溢出概率按 $2^{-L}$ 指数衰减，对总遗憾仅贡献 $O(1)$。

**2. 平衡分数交换压缩策略：用多项式维分数基与传输流替代指数级策略混合**

若用 Exp4 维护所有基策略 $\pi_O$ 的混合分布 $W_t$，其空间与时间均为指数级。本文的核心观察是：对于任意当前基 $A$，将各比较基的 Brualdi 双射按 $W_t$ 混合后，泊松分析只依赖该分布的两个边际——删除元素在 $A$ 上均匀分布（每个元素概率 $1/k$），插入元素按 $x_t/k$ 分布，其中 $x_t = \sum_{O\in\mathcal{B}} W_t(O)\mathbf{1}_O \in P(\mathcal{M})$ 是一个仅 $n$ 维的分数基。

为此，作者定义了给定当前基 $A$ 与分数基 $x \in P(\mathcal{M})$ 时的**平衡分数交换**矩阵 $Q_A^x \ge 0$：它仅支撑在满足 $A-i+j\in\mathcal{B}$ 的可行交换对上，且满足行和 $\sum_{j\in\mathcal{U}} Q_A^x(i,j)=1$（对所有 $i\in A$）以及列和 $\sum_{i\in A} Q_A^x(i,j)=x_j$（对所有 $j\in\mathcal{U}$）。利用基多面体的凸组合分解与 Brualdi 强基交换定理，作者证明对任意 $A$ 和 $x\in P(\mathcal{M})$ 该矩阵必然存在；更重要的是，实际计算时根本不需要显式分解 $x$，只需在含 $k+n$ 个非终端节点、至多 $kn$ 条可行交换边的二分图上求解一次可行流/传输问题即可在预言机多项式时间内构造出 $Q_A^x$。按 $q_A^x = Q_A^x/k$ 采样交换后，删除项的梯度 $\partial_i F(\tau\mathbf{1}_A)$ 在与局部基准相减时精确抵消，再利用次模性可将单步期望亏空线性化为仅依赖插入损失 $\ell_{f,A,\tau,x}(j) = 1 - \frac{1}{x_j}\sum_{i\in A} Q_A^x(i,j)I_f(A,\tau;i,j)$ 的内积上界：

$$\zeta_{f,O}(A,\tau) - \mathbb{E}_{(i,j)\sim q_A^x}[G_f(A,\tau;i,j)] \le \frac{1}{k}\left\langle x - \mathbf{1}_O, \ell_{f,A,\tau,x} \right\rangle$$

这一步把原本随状态变化、动作集不固定的组合交换学习，严密归约为了固定可行域 $P(\mathcal{M})$ 上的在线线性优化问题。

**3. 可行留一单查询估计器：用一次严格可行查询无偏估计线性插入损失**

在线性化后，算法需要估计插入边际 $I_f(A,\tau;i,j) = \mathbb{E}_{R\sim\tau(A-i)}[f(R+j)-f(R)]$ 对应的损失 $1-I_f$。若照搬原始多线性梯度 $\partial_j F(\tau\mathbf{1}_A)$ 进行采样，随机子集 $S\sim \tau A$ 可能包含待删元素 $i$，导致查询 $S+j$ 违反拟阵独立性约束。留一采样直接从 $A-i$ 中以概率 $\tau$ 独立抽样得到 $R\sim \tau(A-i)$：由于 $R \subseteq A-i \subseteq A$ 且 $(i,j)$ 是可行交换（即 $A-i+j \in \mathcal{B}$），因此 $R$ 与 $R+j \subseteq A-i+j$ 二者均保证是拟阵独立集。

为在单轮内仅使用**一次**可行价值查询，探索轮（以概率 $\gamma$ 触发）先均匀随机抽取轨迹上的一个事件 $J_t \in \{1,\dots,M_t\}$，得到 $(A,\tau,i,j)$ 并采样 $R\sim\tau(A-i)$，随后抛一枚均匀硬币 $C_t \sim \text{Bernoulli}(1/2)$：正面则查询 $S_t = R+j$ 并令 $z_t = 2(1-f_t(R+j))$，反面则查询 $S_t = R$ 并令 $z_t = 2f_t(R)$。由此构造的一稀疏重要性加权估计器为：

$$\widehat{L}_t = \frac{M_t}{\gamma}\frac{w(\tau)z_t}{x_{t,j}} e_j$$

该估计器满足三项关键性质：始终严格可行且每轮仅一次查询；$z_t \in [0,2]$ 非负有界且条件期望精确等于 $1-I_{f_t}(A,\tau;i,j)$，使 $\widehat{L}_t$ 成为聚合损失 $L_t = \frac{\mathbf{1}\{M_t\le L\}}{k}\sum_{J=1}^{M_t} w(\tau_{t,J})\ell_{t,J}$ 的条件无偏估计；配合 $q_A^{x_t}$ 的插入边际 $x_{t,j}/k$，其加权二阶矩中的 $x_{t,j}$ 与分母精确相消，将方差压低到 $4n(\mu^2+\mu)/(k\gamma)$，避免了对规模高达 $O(kn)$ 的交换对数目的依赖。

**4. 收缩基多面体上的熵镜像下降：控制重要性权重与在线线性遗憾**

为防止重要性权重 $1/x_{t,j}$ 在多面体边界发散，算法先为每个元素 $u\in\mathcal{U}$ 选取一个包含 $u$ 的基 $B^{(u)}$，构造严格正的内点 $x^\circ = \frac{1}{n}\sum_{u}\mathbf{1}_{B^{(u)}}$（满足 $x_u^\circ \ge 1/n$），再将基多面体收缩为 $K_\delta = (1-\delta)P(\mathcal{M}) + \delta x^\circ$，确保每维 $x_{t,u} \ge \delta/n$ 且任意比较基 $O$ 都有收缩代表 $u_O^\delta = (1-\delta)\mathbf{1}_O + \delta x^\circ \in K_\delta$。

拿到非负一稀疏估计 $\widehat{L}_t$ 后，算法以负熵势函数 $\Phi(x)=\sum_u (x_u\log x_u - x_u)$ 执行在线镜像下降：先做逐坐标指数权重更新 $\widetilde{x}_{t+1,u} = x_{t,u}\exp(-\eta\widehat{L}_{t,u})$，再通过严格凸可分离优化做精确 Bregman 熵投影 $x_{t+1} \in \arg\min_{x\in K_\delta} D_\Phi(x,\widetilde{x}_{t+1})$。依据 Suehiro et al. (2012) 的结果，收缩拟阵基多面体上的精确熵投影在实数算术模型下可在预言机多项式时间内完成。初始散度 $D_\Phi(u_O^\delta, x^\circ) \le k\log n$，与上述加权二阶矩结合后，恰在最优平衡点产出 $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ 的总遗憾。

### 损失函数 / 训练策略
本工作为在线学习理论算法，无离线梯度训练过程；在线决策更新采用负熵在线镜像下降（OMD）。当满足非退化条件 $n(\mu^2+\mu)\log(en) < T$ 时，算法按如下超参数运行（其中 $\mu = k\log T$）：
- 泊松起始时间 $\varepsilon = 1/T$，事件截断上限 $L = \lceil 2e(\mu + \log T)\rceil$，收缩系数 $\delta = \min\{1/2, 1/(\mu T)\}$；
- 探索概率 $\gamma = \left(\frac{n(\mu^2+\mu)\log(en)}{T}\right)^{1/3}$，学习率 $\eta = \sqrt{\frac{k^2\gamma\log(en)}{2n(\mu^2+\mu)T}}$。
当 $n(\mu^2+\mu)\log(en) \ge T$ 时，直接固定输出任意基即可满足同一遗憾界。

## 实验关键数据

> 说明：本文为纯理论算法论文，不包含数值模拟或实证实验；下表整理了论文与现有代表性工作的理论界对比，以及定理 5.11 遗憾分解的各项主导阶分析。

### 主实验

| 方法 | 反馈模型 | 拟阵约束类型 | 近似比 $\alpha$ | 期望 $\alpha$-遗憾上界 | 计算复杂度 |
|------|----------|--------------|-----------------|------------------------|------------|
| Streeter & Golovin (2008) | 严格可行对抗全老虎机 | 均匀拟阵（基数约束） | $1-1/e$ | $O(T^{2/3})$ | 多项式 |
| Streeter et al. (2009) | 严格可行对抗全老虎机 | 分配 / 划分拟阵 | $1-1/e$ | $O(T^{4/5})$ | 多项式 |
| Zhang et al. (2019) | 响应式老虎机（允许不可行查询） | 一般拟阵 | $1-1/e$ | $O(T^{8/9})$ | 多项式 |
| Wan et al. (2023) | 严格可行对抗全老虎机 | 划分拟阵 | $1-1/e$ | $\widetilde{O}(T^{2/3})$ | 多项式 |
| Nie et al. (2025) ($k_{\text{sub}}=1$) | 严格可行随机全老虎机 | 一般拟阵 | $1/2$ | $\widetilde{O}(n^{1/3}k T^{2/3})$ | 多项式 |
| **本文 (Algorithm 2)** | **严格可行对抗全老虎机** | **一般拟阵** | **$1-1/e$** | **$\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$** | **预言机多项式** |

### 消融实验

| 遗憾来源 / 分析项 | 显式上界（定理 5.11） | 代入最优参数后的量级 | 说明 |
|--------------------|------------------------|----------------------|------|
| 探索轮直接损失 | $\gamma T$ | $\bigl[n(\mu^2+\mu)\log(en)\bigr]^{1/3}T^{2/3}$ | 探索概率 $\gamma$ 与方差项共同主导最终 $T^{2/3}$ 阶 |
| 熵镜像下降在线线性遗憾 | $\frac{k\log(en)}{\eta} + \frac{2\eta n(\mu^2+\mu)T}{k\gamma}$ | $2\sqrt{2}\bigl[n(\mu^2+\mu)\log(en)\bigr]^{1/3}T^{2/3}$ | 插入边际 $x_{t,j}/k$ 抵消逆权重，方差只依赖 $n/k$ |
| 多面体收缩偏差 | $\delta \mu T$ | $\le 1$ | 取 $\delta \le 1/(\mu T)$ 压至常数阶 |
| 泊松起点截断误差 | $\varepsilon \alpha \sum_t f_t(O^\star) \le \varepsilon T$ | $\le 1$ | 取 $\varepsilon = 1/T$ 使 $(1-e^{-(1-\varepsilon)})$ 逼近 $1-1/e$ |
| 泊松事件数溢出误差 | $(1+\mu)T\cdot \mathbb{P}(M\ge L)$ | $O(1)$ | 取 $L = \lceil 2e(\mu+\log T)\rceil$ 得 $\mathbb{P}(M\ge L)\le 2^{-L}$ |

### 关键发现
- **主导瓶颈来自探索-方差权衡**：在 $\mu = k\log T$ 下，多面体收缩误差、起始时间截断误差与泊松溢出误差均被压制到 $O(1)$，真正决定 $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ 遗憾的是探索代价 $\gamma T$ 与 OMD 局部范数方差项 $\eta n\mu^2 T/(k\gamma)$ 的平衡。
- **边际抵消带来的维度收益**：因为平衡分数交换将插入元素的边际分布精确固定为 $x_{t,j}/k$，熵正则化的二阶矩 $\sum_u x_{t,u}\widehat{L}_{t,u}^2$ 得以抵消 $1/x_{t,j}$，使遗憾对元素规模的依赖保持在 $n^{1/3}$，而非交换空间大小 $(kn)^{1/3}$。
- **对 $T$ 的阶数匹配特例最优结果**：即使从均匀拟阵/划分拟阵推广至任意一般拟阵，时间维度上的遗憾阶仍保持在 $T^{2/3}$，显著优于响应式模型下的 $O(T^{8/9})$，并且反驳了 Wan et al. (2023) 关于一般拟阵可能无法获得次线性 $(1-1/e)$-遗憾的猜想。

## 亮点与洞察
- **用「平衡分数交换」实现指数级上下文策略的精确无损压缩**：将泊松基游走的在线化先抽象为 Exp4 策略学习，再敏锐地发现分析仅依赖删除与插入边际而非具体策略身份，从而把指数规模的分布 $W_t$ 压缩为 $n$ 维分数基 $x_t$。这种「先从信息论视角看清充分统计量，再用组合网络流在多项式时间内复现边际」的思路极具美感。
- **留一采样同时打通可行性与精确跳变恒等式**：相比直接采样多线性延拓梯度会因包含待删元素 $i$ 而破坏独立性，留一增益 $G_f(A,\tau;i,j)$ 不仅天然保证 $R$ 与 $R+j$ 全部可行，还严格等于多线性延拓的单步跳变且主导原梯度，做到了一举三得。
- **可迁移的设计范式**：对于其他具备状态相关局部交换/游走结构的组合优化问题（如拟阵交、图匹配或连续时间局部搜索的在线版本），只要离线分析能写作「局部基准与当前步增益的差」且仅依赖动作边际，都可以借鉴「网络流边际实现 + 线性化 + 留一单查询估计」的框架将其在线化。

## 局限与展望
- **依赖已知时域 $T$ 与遗忘型对手假设**：定理 5.11 的参数（$\varepsilon, \gamma, \delta, \eta, L$）显式依赖总轮数 $T$，且比较基 $O^\star$ 固定要求对手是遗忘型（oblivious）的；如何推广到自适应对手以及借助 doubling trick 实现无需预知 $T$ 的任意时间版本值得进一步研究。
- **预言机复杂度虽多项式但常数与单轮开销较高**：每轮需在 $O(k\log T)$ 次泊松事件中各解一次 $O(k+n)$ 节点的传输流（每次构造支持图需至多 $kn$ 次独立性预言机调用），并且每轮需调用 Suehiro et al. (2012) 在收缩拟阵基多面体上做**精确**熵投影；文中在实数算术模型下未计入投影数值误差，也缺少实证实验来评估实际运行速度与经验遗憾。
- **遗憾对 $n,k,T$ 的最优性与高概率界**：当前结论是期望意义下的 $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ 遗憾，是否能给出高概率遗憾界，或针对一般拟阵证明匹配的下界（特别是 $k$ 与 $T$ 的最优指数，以及能否在不牺牲严格可行性的前提下在随机设置中突破 $T^{2/3}$）仍是开放问题。

## 相关工作与启发
- **vs Ganz Rozenman et al. (2026) (GKSS)**：他们提出离线非齐次泊松基游走以单元素交换实现 $1-1/e$ 近似，但每步需观测完整函数求最大权基；本文将其推广为一般交换分布并显式保留折扣亏空项，再通过平衡分数交换与留一估计器完成全老虎机在线化。
- **vs Zhang et al. (2019)**：他们证明一般拟阵下不存在通用的可行无偏多线性舍入，因而放宽到允许查询不可行集的响应式老虎机并得 $O(T^{8/9})$ 遗憾；本文绕开了多线性舍入路线，利用泊松基游走全程停留在基上的特性，在严格可行查询模型下反而拿到更优的 $\widetilde{O}(n^{1/3}k^{2/3}T^{2/3})$ 遗憾。
- **vs Wan et al. (2023)**：他们借助乘积形式可行延拓仅解决了划分拟阵下的严格可行对抗老虎机并猜想一般拟阵难以达到次线性遗憾；本文不依赖任何乘积结构或凹松弛，彻底解决一般拟阵并否证了该猜想。
- **vs Niazadeh et al. (2023) / Streeter & Golovin (2008)**：经典的离线转在线框架为每个贪心步骤分配固定动作集的线性优化器，无法处理泊松游走中随当前基 $A$ 变化的可行交换集与 Brualdi 匹配；本文通过将分数基 $x_t$ 作为共享的压缩策略参数，打破了固定动作域的限制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在严格可行查询模型下解决一般拟阵对抗次模老虎机问题并否证前人猜想，平衡分数交换与留一估计器设计极具原创性。
- 实验充分度: ⭐⭐⭐☆☆ 纯理论论文，定理与引理证明严密完整，但完全没有数值实验或合成基准验证实际常数开销。
- 写作质量: ⭐⭐⭐⭐⭐ 动机演进清晰（从传统框架失效→Exp4 信息论思路→平衡分数交换压缩→留一估计），证明结构紧凑易读。
- 价值: ⭐⭐⭐⭐⭐ 填补了组合老虎机与在线次模优化领域的长期核心空白，为状态相关组合随机游走的在线学习提供了范式级工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] A Unified Approach to Submodular Maximization Under Noise](../../NeurIPS2025/optimization/a_unified_approach_to_submodular_maximization_under_noise.md)
- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[ICLR 2027\] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation](encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat.md)
- [\[NeurIPS 2025\] Online Two-Stage Submodular Maximization](../../NeurIPS2025/optimization/online_two-stage_submodular_maximization.md)
- [\[ICLR 2027\] Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining](curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra.md)

</div>

<!-- RELATED:END -->
