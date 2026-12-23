---
title: >-
  [论文解读] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm
description: >-
  [ICLR 2027][强化学习][上下文排队老虎机] 本文针对上下文排队老虎机（CQB）提出了任意时刻、无需已知时间范围的算法 WISE，在更弱的容量松弛条件且无需特征协方差最小特征值下界的前提下，实现了速率最优的 $\widetilde{\mathcal{O}}(t^{-1/2})$ 队列长度遗憾，并给出了首个刻画容量松弛退化效应的极小极大下界。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "上下文排队老虎机"
  - "逻辑斯蒂老虎机"
  - "队列长度遗憾"
  - "任意时刻最优算法"
  - "容量松弛"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm

**会议**: ICLR 2027  
**arXiv**: [2610.06006](https://arxiv.org/abs/2610.06006)  
**OpenReview**: [https://openreview.net/forum?id=ZZ2jyq4qFC](https://openreview.net/forum?id=ZZ2jyq4qFC)  
**领域**: 强化学习  
**关键词**: 上下文排队老虎机, 逻辑斯蒂老虎机, 队列长度遗憾, 任意时刻最优算法, 容量松弛  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/](https://papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/)  

## 一句话总结
本文针对上下文排队老虎机（CQB）提出了任意时刻、无需已知时间范围的算法 WISE，在更弱的容量松弛条件且无需特征协方差最小特征值下界的前提下，实现了速率最优的 $\widetilde{\mathcal{O}}(t^{-1/2})$ 队列长度遗憾，并给出了首个刻画容量松弛退化效应的极小极大下界。

## 研究背景与动机
在云计算集群、客服调度与大语言模型（LLM）推理路由等排队系统中，任务往往携带异质上下文特征，其在不同服务器上的服务成功率既依赖任务本身也依赖服务器能力，且事前未知、只能通过在线调度后的服务反馈逐步估计。上下文排队老虎机（Contextual Queueing Bandits, CQB）将这一过程建模为带逻辑斯蒂服务率模型的在线调度问题，用队列长度遗憾 $R_t = \mathbb{E}[Q(t) - Q^*(t)]$ 衡量学习者队列相对已知真实服务率的 Oracle 的期望超额积压。早期 CQB 工作（如 CQB-Opt、CQB-$\epsilon$、ACQB 与 CQB-$\eta$-2）虽然已经给出了随时间衰减的遗憾上界，但存在三个根本局限：要么衰减速率次优（仅 $\widetilde{\mathcal{O}}(t^{-1/4})$），要么必须预先知道固定的总时间步 $T$ 才能达到 $\widetilde{\mathcal{O}}(t^{-1/2})$；同时所有已有结论都依赖强假设——逐上下文松弛（context-wise slack，即对任意单个上下文，最优服务率都必须严格大于到达率 $\lambda$ 一个统一正间隔）以及特征协方差矩阵的最小特征值严格为正。

这两个强假设在实际系统中极易失效。现实中系统只要整体有效服务能力大于平均到达负载即可稳定（即经典排队论中的流量强度 $\rho < 1$），完全可能存在少量“难任务”其最优服务率低于到达率 $\lambda$，此时即便做出最优调度，单步队列长度期望漂移仍可能为正；另一方面，当相似任务的特征集中在低维子空间时，协方差矩阵的最小特征值会退化为零，使依赖随机探索建立全局一致估计误差界的方法直接失效。此外，在线推理和云服务长期持续运行，算法必须在未知终止时间且未知系统松弛度 $\epsilon$ 的情况下保持任意时刻（anytime）稳定且速率最优。

本文从两个方向同时破局：在排队稳定性分析上，用衡量等待任务所需期望服务次数的「工作量势能」替代原始队列长度，从而仅凭平均意义下的容量松弛就获得一致负漂移；在在线学习机制上，放弃依赖协方差下界的随机探索，转而借助椭圆势能计数控制高不确定性决策的发生次数。**核心 idea：提出带随机轮次置信区间交集与淘汰机制的最宽区间选择算法 WISE，将大服务率偏差直接绑定到宽置信区间选择，配合工作量势能漂移与空队列后新任务到达的不确定性追踪，在容量松弛且无协方差下界条件下实现任意时刻 $\widetilde{\mathcal{O}}(t^{-1/2})$ 速率最优队列长度遗憾。**

## 方法详解

### 整体框架
系统维护一个单队列与 $K$ 台服务器，每轮若队列非空，调度器从当前等待任务集合 $\mathcal{X}_t$ 与服务器集合 $[K]$ 中选择一个配对 $(x_t, k_t)$ 执行服务，服务成功（任务离队）服从逻辑斯蒂模型 $p(x,k)=\mu(\langle \boldsymbol{\phi}(x,k), \boldsymbol{\theta}^* \rangle)$，随后以概率 $\lambda$ 到达一个上下文为 $X_t \sim \mathcal{D}$ 的新任务。WISE 算法在每个非空轮次中依次完成四步闭环：先按随机偏移的倍增轮次边界维护正则化逻辑斯蒂 MLE 与嵌套交集的置信区间，再淘汰不可能最优的任务-服务器配对，接着在候选集中选择置信区间最宽的配对执行服务，最后用观测到的离队反馈更新设计矩阵与参数估计。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前等待队列 X_t 与历史观测"] --> B["工作量势能与容量松弛建模<br/>以 1/p*(x) 衡量期望服务次数"]
    B --> C["随机轮次置信区间交集<br/>轮次内单调收缩、跨轮次重置"]
    C --> D["淘汰与最宽区间选择<br/>保留候选集 Z_t 并选最大宽度"]
    D --> E["执行调度与参数更新<br/>观测离队 D(t) 更新 MLE 与 V_t"]
    E -->|结合空队列到达与椭圆势能计数| F["控制 E[g_t] 与任意时刻队列遗憾 R_t"]
```

### 关键设计

**1. 工作量势能与容量松弛建模：用期望服务次数替代原始队列长度**

当系统仅满足容量松弛 $\epsilon := 1 - \lambda \mathbb{E}_{X \sim \mathcal{D}}[1/p^*(X)] > 0$ 时，允许存在 $p^*(x) < \lambda$ 的慢任务，因此原始队列长度 $Q(t)$ 在某些轮次即使由最优服务器服务也会出现正漂移，导致传统基于 $Q(t)$ 负漂移的证明直接崩溃。为此，本文引入归一化工作量势能（workload potential），按每个等待任务在其最优服务器上所需的期望服务次数加权求和：

$$W(t) = \underline{p} \sum_{x \in \mathcal{X}_t} \frac{1}{p^*(x)}$$

其中 $\underline{p} = \mu(-S)$ 为服务率下界，满足 $\underline{p} Q(t) \le W(t)$，因此控制 $W(t)$ 即可直接控制队列长度。妙处在于无论当前选中什么上下文，在最优服务器上执行一次服务都会固定消除 $\underline{p}$ 的期望工作量，由此得到任意非空轮次的期望工作量漂移上界：

$$\mathbb{E}[W(t+1) - W(t) \mid \mathcal{F}_t] \le -\epsilon \underline{p} + g_t$$

这里 $g_t = \mu(\langle \boldsymbol{\phi}_t^*, \boldsymbol{\theta}^* \rangle) - \mu(\langle \boldsymbol{\phi}_t, \boldsymbol{\theta}^* \rangle)$ 为离队率偏差。只要离队率偏差小于 $\epsilon \underline{p}$，工作量就具有与具体任务上下文无关的一致负漂移，彻底摆脱了逐上下文松弛假设。

**2. 随机轮次置信区间交集：保证单调性的同时隔离失效区间**

为了在没有协方差下界的情况下把历史学习进度传导到当前轮次，分析需要满足两个条件：一是每个任务-服务器配对的置信区间宽度随时间非增，二是新到达任务出现高不确定性的概率 $z_i(r)$ 随时间单调递减。WISE 在每个轮次（epoch）内，将当前正则化逻辑斯蒂 MLE 构造的置信区间 $\mathcal{I}_i(x,k)$ 与本轮次此前所有区间依次取交集，从而天然保证区间嵌套与宽度单调不增；若某次偶然估计失效导致交集为空，则把区间冻结为上一次非空交集的中点直至本轮次结束，继续保持嵌套性质。

然而，如果从头到尾一直取交集，一旦早期某个低概率事件导致置信区间未覆盖真值，错误就会永久污染后续所有决策。WISE 通过倍增划分轮次并在轮次边界重启交集来解决这一问题（参数估计 $\widehat{\boldsymbol{\theta}}_t$ 与设计矩阵 $\mathbf{V}_t$ 仍跨轮次保留全部历史样本）。同时，算法在初始化时采样一次随机偏移 $U_0 \sim \text{Unif}(0,1)$ 并令轮次边界为 $\tau_m = \lceil 2^{m-1+U_0} \rceil$；这个看似微小的随机化非常关键，它确保对任意目标时刻 $t$，轮次恰好在 $t$ 之前很短窗口内发生重置的概率足够小，从而支撑任意时刻的高概率分析。

**3. 淘汰与最宽区间选择：将服务偏差绑定到可计数的宽区间探索**

在每个非空轮次，WISE 首先基于交集后的上下界 $[\underline{p}_t(x,k), \overline{p}_t(x,k)]$ 执行淘汰，仅保留上界不低于当前队列中最大下界的候选配对集合 $\mathcal{Z}_t$；随后在 $\mathcal{Z}_t$ 中选择区间宽度 $w_t(x,k) = \overline{p}_t(x,k) - \underline{p}_t(x,k)$ 最大的配对 $(x_t, k_t)$ 执行服务。在置信区间有效的前提下，最优配对必然留在 $\mathcal{Z}_t$ 中，因此所选配对的离队率偏差严格受限于所选区间宽度的两倍，即 $g_t \le 2w_t$。

这一选择规则同时服务于「粗粒度稳定」与「细粒度学习」两层分析。一方面，结合椭圆势能计数（elliptical potential count），任何长度为 $\ell$ 的时间窗内选中宽区间（$w_i > r$）的次数上限仅为 $\frac{d\beta_{t_2}^2}{2r^2}\log(1+\ell/(d\kappa))$，完全不需要特征协方差的最小特征值下界，从而配合工作量负漂移证明队列不会长期不空。另一方面，当队列清空后新到达一个任务时，该任务在下一轮独自在队，只要它存在任一宽度大于 $r$ 的候选服务器，最宽区间选择就必定触发一次宽度大于 $r$ 的观测；这使得算法能够直接通过空队列后的到达事件，结合工作量差分与区间嵌套，把到达分布 $\mathcal{D}$ 下的不确定性概率 $z_i(r)$ 压缩到 $\widetilde{\mathcal{O}}(t^{-1/2})$，再经由三段式耦合分解（远期、中期、近期）导出任意时刻队列长度遗憾上界。

### 损失函数 / 训练策略
WISE 在每轮非空服务后，通过求解带 $L_2$ 正则化的约束逻辑斯蒂极大似然估计更新参数 $\widehat{\boldsymbol{\theta}}_t \in \mathcal{B} = \{\boldsymbol{\theta} \in \mathbb{R}^d : \|\boldsymbol{\theta}\|_2 \le S\}$：

$$\widehat{\boldsymbol{\theta}}_t = \arg\min_{\boldsymbol{\theta} \in \mathcal{B}} \left\{ \sum_{i=1}^{t} \left[-D(i)\log\mu(\langle \boldsymbol{\phi}_i, \boldsymbol{\theta} \rangle) - (1-D(i))\log(1-\mu(\langle \boldsymbol{\phi}_i, \boldsymbol{\theta} \rangle))\right] + \frac{\|\boldsymbol{\theta}\|_2^2}{2} \right\}$$

设计矩阵按 $\mathbf{V}_t = \kappa \mathbf{I} + \sum_{i=1}^{t} \boldsymbol{\phi}_i \boldsymbol{\phi}_i^\top$ 增量更新（空队列轮次保持 $\mathbf{V}_t$ 与 $\widehat{\boldsymbol{\theta}}_t$ 不变），置信半径设为 $\beta_t = (\kappa/2)\sqrt{d\log(1 + t/(d\kappa)) + 4\log(t+1)} + \sqrt{\kappa}S$，其中 $\kappa^{-1} = \dot{\mu}(-S) = \dot{\mu}(S)$。整个算法无需输入总时间步 $T$，也无需知道容量松弛参数 $\epsilon$。

## 实验关键数据

### 主实验
论文的核心成果由理论界（定理 6、7、8）与 9 组仿真基准实验共同构成。下表先对比 WISE 与已有代表性 CQB 算法的理论保证与假设条件：

| 算法 | 所需松弛假设 | 需协方差下界 | 无需已知时间范围 $T$ | 队列长度遗憾上界 |
|------|--------------|--------------|----------------------|------------------|
| CQB-Opt / CQB-$\epsilon$ (Bae et al., 2026a) | 逐上下文松弛 | 是 | 否 | $\widetilde{\mathcal{O}}(t^{-1/4})$ |
| ACQB (Bae et al., 2026b) | 逐上下文松弛 | 是 | 是 | $\widetilde{\mathcal{O}}(t^{-1/4})$ |
| CQB-$\eta$-2 (Bae & Lee, 2026a) | 逐上下文松弛 | 是 | 否 | $\widetilde{\mathcal{O}}(t^{-1/2})$ |
| **WISE (本文)** | **容量松弛（更弱）** | **否** | **是** | **$\widetilde{\mathcal{O}}(\epsilon^{-9/2}\underline{p}^{-4} d \sqrt{\lambda / t})$** |

在极小极大下界方面，定理 7 将已有时间衰减下界 $\Omega(\lambda t^{-1/2})$ 改进为 $\Omega(\min\{\lambda, \min\{d, \log K\}\sqrt{\lambda/t}\})$，显式刻画了到达率 $\lambda$、特征维度 $d$ 与服务器数 $K$ 的依赖；定理 8 进一步证明了面向小容量松弛的新下界 $\Omega(\min\{\epsilon^{-2}, \min\{d, \log K\}/(\epsilon^2 \sqrt{t})\})$，量化了服务错误持续 $\Theta(\epsilon^{-2})$ 轮带来的学习难度放大。

### 消融实验
论文在 $d=5, K=10, \lambda=0.6, T=2000, S=10, \beta=100, \mathbf{V}_0=5\mathbf{I}_5$ 的设定下，构建了 3 种归一化容量松弛（$\epsilon \in \{0.05, 0.10, 0.15\}$）$\times$ 3 种上下文分布（慢任务比例 $q = \mathbb{P}_{X\sim\mathcal{D}}(p^*(X)<\lambda) \in \{0, 0.15, 0.50\}$）共 9 个仿真场景（每场景 10 次重复运行，对比 7 个基线：CQB-Opt、CQB-$\epsilon$、CQB-$\eta$-2、ACQB、Q-UCB、Q-ThS 与 Random），评估不同松弛度与逐上下文松弛违背程度下的表现：

| 实验维度 / 场景配置 | 慢任务区间与特征 | WISE 核心表现（原文统计） | 说明 |
|---------------------|------------------|---------------------------|------|
| 全部 9 组设置（$q \in \{0, 0.15, 0.50\} \times \epsilon \in \{0.05, 0.10, 0.15\}$） | 统一固定 $\lambda \mathbb{E}[1/p^*(X)] = 1-\epsilon$ | 1–2000 轮平均队列长度遗憾在 **5/9 场景排名第 1**、其余 **4/9 场景排名第 2** | 兼顾早期收敛速度与渐近稳定性 |
| 后期收敛窗口（1500–2000 轮） | 覆盖逐上下文松弛成立（$q=0$）与严重违背（$q=0.50$） | 在全部 **9/9 场景** 中平均遗憾均 **低于 1** | 即使半数任务 $p^*(x)<\lambda$ 仍迅速逼近 Oracle |
| 慢任务违背强度对比（$q=0 \to 0.15 \to 0.50$） | $q=0.15$ 低区间 $[0.57, 0.59]$；$q=0.50$ 低区间 $[0.54, 0.58]$ | 随 $q$ 增大与 $\epsilon$ 减小，队列波动增大但 WISE 仍保持小遗憾 | 验证容量松弛理论对慢任务分布的稳健性 |

### 关键发现
- **去除逐上下文松弛后依然稳定收敛**：在 $q=0.15$ 和 $q=0.50$ 这两类大量任务服务率低于到达率 $\lambda=0.6$ 的场景中，传统理论前提完全失效，但 WISE 依托消除与最宽区间探索仍在 1500–2000 轮将平均队列长度遗憾压低到 1 以下。
- **容量松弛 $\epsilon$ 对遗憾的放大效应显著**：当 $\epsilon$ 从 $0.15$ 降至 $0.05$ 时，服务失误造成的额外积压在队列中滞留时间按 $\Theta(\epsilon^{-2})$ 拉长，与定理 8 给出的 $\epsilon^{-2}$ 下界定性一致。
- **无需针对时间范围调参的实用优势**：与需要预先按固定 $T$ 划分探索阶段的 CQB-$\eta$-2（如前 $0.3T$ 强制随机探索）或依赖固定 $T^{-1/2}$ 探索概率的 CQB-$\epsilon$ 不同，WISE 在整个 2000 轮过程中自然过渡，在多数场景下取得了最低或次低的整体平均遗憾。

## 亮点与洞察
- **工作量势能与椭圆势能计数的有机结合**：用 $W(t)=\underline{p}\sum 1/p^*(x)$ 替代 $Q(t)$ 解决了平均负载稳定但局部正漂移的难题，同时用椭圆势能计数替代协方差最小特征值下界，使高维低秩上下文分布下的排队学习首次拥有严格保证。
- **利用「空队列后单任务到达」打破队列状态相关性**：在 CQB 中，当前队内等待任务依赖历史调度决策，无法像标准上下文老虎机（如 BLCE）那样直接对当前候选集套用 i.i.d. 上下文独立性；本文巧妙地只追踪空队列后新到达任务的独立性，并通过区间的单调嵌套与忙期长度上界将其回溯绑定到任意时刻 $t$ 的选中任务，这是整篇证明最精妙的“啊哈”时刻。
- **随机偏移倍增轮次重置机制**：通过引入单次采样的 $U_0 \sim \text{Unif}(0,1)$ 设定轮次边界 $\tau_m = \lceil 2^{m-1+U_0} \rceil$，既保留了区间交集带来的单调性，又以极低代价消除了固定边界附近发生重置导致任意时刻界失效的风险，这一技巧可直接迁移到其他需要嵌套置信区间的任意时刻在线学习与安全优化问题中。

## 局限与展望
- **上界与下界在 $\epsilon$ 依赖上仍存在间隙**：定理 6 给出的上界对归一化容量松弛的依赖为 $\epsilon^{-9/2}$，而定理 8 的下界为 $\epsilon^{-2}$，二者之间仍有 $\epsilon^{-5/2}$ 的理论差距，且上界中 $\underline{p}^{-4}$ 与曲率常数 $\kappa$ 在极端低服务率或大参数范数 $S$ 时可能较大。
- **计算开销与实用化空间**：算法在每个非空轮次都需要对当前队内所有任务-服务器配对沿本轮次历史区间做交集并求解约束逻辑斯蒂 MLE，在大规模高并发队列（$|\mathcal{X}_t|$ 与 $K$ 很大）或超长轮次中计算成本较高；结合在线二阶近似（如 Faury et al., 2022）或懒更新策略是值得探索的工程改进方向。
- **实验规模与数据来源较单一**：目前实验仅在合成数据（$d=5, K=10, T=2000$）上开展，且所有上下文算法统一使用了固定半径 $\beta=100$ 而非理论公式 $\beta_t$，同时未在真实 LLM 路由或云任务日志上验证非平稳到达与多服务器并行服务场景。

## 相关工作与启发
- **vs CQB-$\eta$-2 (Bae & Lee, 2026a)**：两者都达到了时间步上速率最优的 $\widetilde{\mathcal{O}}(t^{-1/2})$ 队列长度遗憾，但 CQB-$\eta$-2 必须预先知道时间范围 $T$ 以安排强制探索阶段，且依赖逐上下文松弛与协方差最小特征值下界；本文 WISE 实现了任意时刻免时间范围运行并同时移除了这两项强假设。
- **vs ACQB (Bae et al., 2026b)**：ACQB 是首个任意时刻 CQB 算法，但仅能保证次优的 $\widetilde{\mathcal{O}}(t^{-1/4})$ 衰减速率且依赖强假设；WISE 将任意时刻速率推进到最优的 $\widetilde{\mathcal{O}}(t^{-1/2})$，并用消除+最宽区间选择取代了基于后验采样加随机轮询的探索方式。
- **vs BLCE (Yu & Oh, 2026)**：BLCE 在标准上下文老虎机中也采用消除后选最大不确定性的策略，但其分析直接依赖每轮候选集来自独立同分布上下文；本文揭示了该论证在排队系统中因队列状态历史耦合而失效的原因，并通过空队列到达回溯与工作量势能成功将其扩展到排队动态环境。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 同时在任意时刻速率最优、弱化到容量松弛、去除协方差下界与补全 $\epsilon^{-2}$ 下界四个维度取得实质突破。
- 实验充分度: ⭐⭐⭐☆☆ 合成实验覆盖了 9 组关键松弛/违背场景与 7 个基线，但缺少更大规模与真实系统工作负载测试，且原文未给出逐场景完整数值表。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、挑战与核心证明直觉（第 3 节）层层递进，数学严谨且可读性很强。
- 价值: ⭐⭐⭐⭐☆ 为上下文排队老虎机建立了接近完备的理论基准，其工作量势能与空队列回溯分析思路对在线调度与 LLM 路由理论有很高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)
- [\[ICLR 2027\] Revealing After Overwriting: An Exponential POMDP OPE Lower Bound under History-Dependent Logging](revealing_after_overwriting_an_exponential_pomdp_ope_lower_bound_under_history-d.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ICLR 2027\] Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead](near-optimal_reinforcement_learning_with_multi-step_transition_lookahead.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)

</div>

<!-- RELATED:END -->
