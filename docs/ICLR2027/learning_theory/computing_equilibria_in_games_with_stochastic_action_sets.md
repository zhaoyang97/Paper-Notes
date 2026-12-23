---
title: >-
  [论文解读] Computing Equilibria in Games with Stochastic Action Sets
description: >-
  [ICLR 2027][学习理论][随机动作集博弈] 本文提出随机动作集博弈（GSAS），在玩家动作可用性相互独立的假设下证明了两人零和 GSAS 的近似纳什均衡可用规模仅 $O(|A_i|)$ 的紧凑权重向量表示，并设计了基于排序遗憾最小化的 CAT-FTPL 与鲁棒随机逼近（RSA）两阶段算法，在仅需采样访问的条件下以多项式复杂度求解大规模（$350\times 350$）博弈的近似均衡。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "随机动作集博弈"
  - "纳什均衡"
  - "紧凑策略表示"
  - "排序遗憾"
  - "CAT-FTPL"
  - "随机逼近"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Computing Equilibria in Games with Stochastic Action Sets

**会议**: ICLR 2027  
**arXiv**: [2602.16234](https://arxiv.org/abs/2602.16234)  
**OpenReview**: [https://openreview.net/forum?id=pQ2RUGx1FY](https://openreview.net/forum?id=pQ2RUGx1FY)  
**领域**: 学习理论  
**关键词**: 随机动作集博弈, 纳什均衡, 紧凑策略表示, 排序遗憾, CAT-FTPL, 随机逼近  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/](https://papernotes.org/ICLR2027/learning_theory/computing_equilibria_in_games_with_stochastic_action_sets/)  

## 一句话总结
本文提出随机动作集博弈（GSAS），在玩家动作可用性相互独立的假设下证明了两人零和 GSAS 的近似纳什均衡可用规模仅 $O(|A_i|)$ 的紧凑权重向量表示，并设计了基于排序遗憾最小化的 CAT-FTPL 与鲁棒随机逼近（RSA）两阶段算法，在仅需采样访问的条件下以多项式复杂度求解大规模（$350\times 350$）博弈的近似均衡。

## 研究背景与动机
经典博弈论与博弈中的在线学习通常默认每个玩家在每一轮都能访问自己的全部动作集合。但在现实多智能体系统中，外生随机约束往往会动态限制可用动作——例如交易员受市场规则限制只能交易部分期权，舰船受天气或民用船只影响无法进入部分巡逻区域。为了形式化这类场景，作者定义了随机动作集博弈（Game with Stochastic Action Sets, GSAS）：给定底层标准型博弈 $\mathcal{G}_{\mathrm{orig}}$，每轮自然从分布 $\rho$ 采样各玩家的可用动作子集 $S_i \subseteq A_i$，每个玩家仅观测自身可用子集 $S_i$ 并从中选择动作。

在 GSAS 中求解纳什均衡（NE）面临表示与计算的双重瓶颈。一方面，由于部分动作会随机缺席，GSAS 的均衡结构可能与原博弈 $\mathcal{G}_{\mathrm{orig}}$ 截然不同；若按贝叶斯博弈把可用子集视为私有类型，策略就是从子集集合 $\mathcal{S}_i$ 到动作分布的映射，最坏情况下需要指数级 $O(2^{|A_i|})$ 空间来描述，连「写出一个均衡」都难以实现。另一方面，传统两人零和博弈中「无外部遗憾学习的时间平均收敛到 NE」的经典联系在 GSAS 中直接失效——对手与自身的比较动作在某些轮次根本不可用，即便采用休眠老虎机中的休眠外部遗憾或更强的休眠内部遗憾，作者也构造反例证明其仍无法保证收敛到 NE；而展开为序列型线性规划（LP）或调用贝叶斯博弈求解器（如 multi-scale MWU）则必须依赖类型数 $K \le 2^{|A_i|}-1$，在动作规模稍大时便发生指数级爆炸。

本文的切入点在于利用「玩家间动作可用性相互独立」这一结构性假设：此时玩家期望收益仅取决于各玩家的边际动作分布而非庞大的条件策略表。**核心 idea：将 GSAS 均衡求解等价归约到可实现边际空间，证明任意可实现边际都可用 $|A_i|$ 维 Luce 型权重向量近似实现，先通过 CAT-FTPL 最小化排序遗憾（ranking regret）得到收敛至均衡的经验边际，再用鲁棒随机逼近（RSA）从历史迭代中直接恢复紧凑均衡策略向量。**

## 方法详解

### 整体框架
本文针对两人零和 GSAS（2p0s-GSAS），在最一般的「仅采样访问 $\rho$」设定下构建了一套端到端的紧凑近似均衡求解流程。输入是底层两人零和博弈的收益访问接口与动作可用集采样器 $S_i^t \sim \rho_i$，输出是每个玩家维度仅为 $|A_i|$ 的紧凑概率权重向量 $\tilde{w}_i \in \Delta(A_i)$；部署时，玩家观测到任意可用子集 $S_i$ 后，只需在 $O(|A_i|)$ 时间内按 $\tilde{w}_i$ 在 $S_i$ 上归一化采样即可执行近似均衡策略。整体流程分为「理论表示归约」「在线排序遗憾学习」和「紧凑向量恢复」三个衔接环节。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：2p0s-GSAS 收益接口<br/>与动作子集采样器 ρ"] --> B["可实现边际与 Luce 紧凑表示<br/>将指数级策略空间归约到 |Ai| 维权重"]
    B --> C["CAT-FTPL 排序遗憾最小化<br/>Gumbel 扰动选动作 + 几何重采样估损失"]
    C -->|输出时间平均经验边际 μ̃| D["鲁棒随机逼近（RSA）恢复紧凑向量<br/>二次正则化梯度更新 + 后半段后缀平均"]
    D --> E["输出：紧凑均衡权重 w̃<br/>在线 O(|Ai|) 归一化执行 ε-NE"]
```

### 关键设计

**1. 可实现边际与 Luce 紧凑表示：将指数级条件策略空间压缩到 $|A_i|$ 维向量**

在一般 GSAS 中，玩家策略 $\pi_i: \mathcal{S}_i \to \Delta(A_i)$ 的定义域大小可达 $2^{|A_i|}-1$。作者首先利用动作可用性在玩家间相互独立（Assumption 3.3，即 $\rho(S)=\prod_i \rho_i(S_i)$）的性质，将玩家期望收益改写为仅依赖各玩家边际动作分布 $\mu_i(a_i)=\mathbb{P}[a_i;\rho_i,\pi_i]$ 的多线性函数，从而证明：策略组合 $\pi$ 是 $\epsilon$-NE 当且仅当其诱导的可实现边际 $\mu \in M_1 \times \dots \times M_n$ 在可实现边际凸集 $M_i$ 上满足近似均衡条件（Proposition 4.2），且在 2p0s-GSAS 中极小极大定理成立（Proposition 4.3）。

然而，仅有边际分布 $\mu_i$ 并不能直接告诉玩家面对某个具体子集 $S_i$ 时该如何出牌。为此，作者借助 Menon–Schneider 矩阵缩放定理（Theorem B.1），对任意可实现边际 $\mu_i \in M_i$ 施加极小的全支撑扰动并做行列对角缩放，证明了 Theorem 4.5：对任意 $\delta \in (0,1)$，总存在维度仅为 $|A_i|$ 的单纯形向量 $w_i \in \Delta(A_i)$，按 Luce 选择规则定义策略：

$$\pi_i'(a_i \mid S_i) := \frac{w_i(a_i)\mathbb{1}\{a_i \in S_i\}}{\sum_{a_i' \in A_i} w_i(a_i')\mathbb{1}\{a_i' \in S_i\}}$$

其诱导的边际分布 $\mu_i'$ 与原边际 $\mu_i$ 的全变差距离满足 $d_{\mathrm{TV}}(\mu_i, \mu_i') < \delta$。作者还在 Appendix D 中进一步证明了该表示的比特复杂度（bit-compactness）：独立性假设下每个玩家仅需 $O(|A_i|\log(|A_i|/\epsilon))$ 比特即可表示 $\epsilon$-NE；反之，若去掉玩家间独立性假设，借助 Gilbert–Varshamov 编码下界与计数论证可证一般 2p0s-GSAS 不存在多项式比特的近似均衡表示（Theorem D.5）。这从理论上确立了独立性假设的必要性，也把 GSAS 均衡表示与扩展型博弈的 Kuhn 定理形成直接类比。

**2. CAT-FTPL 排序遗憾最小化：在仅采样访问下以 $O(\sqrt{|A_i|T\log|A_i|})$ 速率收敛到均衡边际**

在 GSAS 中，常规外部遗憾甚至休眠外部遗憾、休眠内部遗憾都不足以保证收敛到 NE（作者在 Appendix B.8 给出了 3 动作单人反例与 $3\times 2$ 零和博弈交替策略反例）。为此，作者采用排序遗憾（ranking regret），将玩家实际策略与事后最优的动作全序排序策略 $\pi_i^{\tau_i}$（在任意可用子集 $S_i$ 中始终选排名最高者）做对比，并在 Proposition 5.3 中证明：在 2p0s-GSAS 中，时间平均边际 $(\bar{\mu}_1^T, \bar{\mu}_2^T)$ 的鞍点残差（SPR）恰好等于双方排序遗憾均值之和 $(R_{T,1}^{\mathrm{rank}} + R_{T,2}^{\mathrm{rank}})/T$。

为了在未知 $\rho_i$、仅能采样 $S_i \sim \rho_i$ 的条件下最小化排序遗憾，作者设计了 CAT-FTPL（Algorithm 1）。在每轮 $t$，算法仅维护一个 $|A_i|$ 维累积估计损失向量 $\widehat{L}_i^{t-1}$，对每个动作加入独立标准 Gumbel 扰动后在当前可用子集 $S_i^t$ 上取最小者——由 Gumbel-max 恒等式，这等价于以 $e^{-\eta_i \widehat{L}_i^{t-1}(a_i)}$ 为权重的 softmax 条件策略，隐式诱导随机排序却无需维护 $|A_i|!$ 个排序权重。对于未观测到的动作可用概率 $q(a_i)=\Pr(a_i \in S_i)$，算法结合几何重采样（Geometric Resampling）与隐式探索偏置 $\gamma_i$：对每个当前可用的动作 $a_i \in S_i^t$，反复独立采样辅助集合 $\widetilde{S}_{i,t,k} \sim \rho_i$ 与伯努利停止变量 $B_{i,t,k}(a_i) \sim \operatorname{Bernoulli}(\gamma_i/(1+\gamma_i))$，记录首次命中或停止的步数 $H_{i,t}(a_i)$，并构造损失估计 $\widehat{\ell}_{i,t}(a_i) = \ell_{i,t}(a_i) H_{i,t}(a_i)/(1+\gamma_i)$。该估计自带单侧指数矩控制，使算法在 $\eta_i=\gamma_i=\sqrt{\log|A_i|/(|A_i|T)}$ 时取得期望路径排序遗憾 $\mathbb{E}[R_{T,i}^{\mathrm{rank}}] \le 8\sqrt{|A_i|T\log|A_i|}$（Theorem 5.5），并借助正部控制与马尔可夫不等式推出联合高概率上尾界（Proposition 5.6）。

**3. 鲁棒随机逼近（RSA）恢复紧凑向量：从经验边际提取可执行的 $\epsilon$-NE 权重**

CAT-FTPL 产出的时间平均经验边际 $\tilde{\mu}_i^T = \frac{1}{T}\sum_{t=1}^T \pi_i^t(\cdot \mid S_i^t)$ 虽然在 SPR 上收敛到均衡，但不能直接作为紧凑策略执行。为将 $\tilde{\mu}_i^T$ 还原为 Luce 权重向量 $w_i$，作者观察到：令 $w_i \propto \exp(\theta_i)$，定义凸势函数 $\Phi(\theta) = \mathbb{E}_{S_i \sim \rho_i}[\log \sum_{a \in S_i} e^{\theta(a)}]$，其梯度 $\nabla\Phi(\theta)$ 恰好就是权重 $w_i=\operatorname{softmax}(\theta)$ 所诱导的边际分布 $\hat{\mu}_i(w_i)$，且 $\nabla\Phi$ 是 1-Lipschitz 连续的。于是求解 $\hat{\mu}_i(w_i) = \mu_i^*$ 等价于最小化凸目标 $f(\theta) = \Phi(\theta) - \langle \mu_i^*, \theta \rangle$。

基于此，作者先给出在线随机逼近版本（Algorithm 2），在步长满足 Robbins–Monro 条件时证明诱导边际几乎必然收敛到 $\mu_i^*$（Proposition 5.7）。为了获得有限时间收敛界，作者进一步提出带二次正则与后缀平均的鲁棒随机逼近算法（Algorithm 3，RSA）：引入强凸正则项 $\frac{\lambda}{2}\|\theta\|_2^2$（$\lambda=T^{-1/2}$），采用递减步长 $\eta_t = 2/(\lambda(t+1))$ 执行随机梯度更新，并对后半段迭代 $t=\lfloor T/2 \rfloor + 1, \dots, T$ 做加权后缀平均得到 $\tilde{\theta}_i$，最终输出 $\tilde{w}_i = \operatorname{softmax}(\tilde{\theta}_i)$。将 CAT-FTPL 与 RSA 的误差界通过 Cauchy–Schwarz 与 SPR 的 $\ell_1$-Lipschitz 性质串联，作者证明了 Theorem 5.8：以至少 $1-p$ 的概率，恢复出的紧凑策略满足：

$$\operatorname{SPR}(\hat{\mu}_1(\tilde{w}_1), \hat{\mu}_2(\tilde{w}_2))^2 \le O\left(\frac{1}{p\sqrt{T}} + \frac{1}{p^2 T}\right)$$

其中 $O(\cdot)$ 隐藏关于 $|A_i|$ 的多项式因子（精确依赖为 $d(1+\log d)/(p\sqrt{T}) + d\log d/(p^2 T)$），从而在多项式时间与采样复杂度内完成了从无模型采样到可执行紧凑近似均衡的闭环。

### 一个完整示例
以论文 Example 4.6 的变形剪刀石头布（RPS）为例：底层博弈中玩家 1 出 Paper 时胜负收益减半（$\pm 0.5$，其余为 $\pm 1$）；玩家 1 以各 $0.5$ 概率面对可用子集 $S_{11}=\{\mathbf{R},\mathbf{P},\mathbf{S}\}$ 或 $S_{12}=\{\mathbf{P},\mathbf{S}\}$，玩家 2 以各 $0.5$ 概率面对 $S_{21}=\{\mathbf{R},\mathbf{S}\}$ 或 $S_{22}=\{\mathbf{P},\mathbf{S}\}$。该博弈的一个纳什均衡诱导的边际分布为 $\mu_1^* = (\frac{1}{4}, \frac{1}{2}, \frac{1}{4})$ 与 $\mu_2^* = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$，双方期望收益为 $0$。

按本文两阶段流程求解：首先运行 CAT-FTPL，在每轮采样 $S_i^t$ 上按 Gumbel 扰动累积估计损失选动作并用几何重采样更新损失，时间平均经验边际 $(\tilde{\mu}_1^T, \tilde{\mu}_2^T)$ 逐步逼近 $(\mu_1^*, \mu_2^*)$；接着将其输入 Algorithm 3（RSA），通过匹配梯度 $\nabla\Phi(\theta_i)$ 与 $\tilde{\mu}_i^T$，最终恢复出紧凑权重向量 $w_1^* = (\frac{1}{2}, \frac{1}{3}, \frac{1}{6})$ 与 $w_2^* = (\frac{2}{5}, \frac{2}{5}, \frac{1}{5})$（见 Appendix C.3 的 Figure 7）。验证可知，玩家 1 拿到 $S_{12}=\{\mathbf{P},\mathbf{S}\}$ 时只需按 $(\frac{1}{3}, \frac{1}{6})$ 归一化为 $(\frac{2}{3}, \frac{1}{3})$ 出牌，整体诱导出的边际恰好等于 $\mu_1^*$ 且双方期望收益仍为 $0$，构成精确纳什均衡。

## 实验关键数据

### 主实验
作者在 2021 款 MacBook Pro（Apple M1 Pro 8 核，32 GB RAM）上评估了 CAT-FTPL 与两类基准方法在随机 2p0s-GSAS（每个动作独立以 $[0.3,0.5]$ 概率可用）上的可扩展性，统一设定 360 秒墙钟时间预算（对应 Figure 1 与 Appendix C.4 的 Figure 8）：

| 求解方法 | 所需 $\rho$ 访问权限 | 360 秒预算内可求解最大规模 | 关键运行数据 / 复杂度说明 |
|---|---|---|---|
| Gurobi LP（序列型展开） | 需完整已知 $\rho$ | $11 \times 11$ | $11\times 11$ 对应 $13{,}313$ 变量与 $126{,}904{,}320$ 非零元，平均耗时 $\approx 293\text{ s}$（未计建模时间） |
| Multi-scale MWU（贝叶斯博弈求解器） | 采样访问 + 需已知类型数 $K$ | $6 \times 6$（$\epsilon=0.3$） | $7\times 7$ 平均需 $609\text{ s}$；单步复杂度线性依赖类型数 $K = 2^n - 1$ |
| **CAT-FTPL（本文）** | **仅采样访问 $\rho$** | **$350 \times 350$**（$\operatorname{SPR} \le 0.05$） | 运行时间随动作数呈多项式增长，彻底避免 $2^n$ 指数爆炸 |

### 消融实验
由于本文是理论与算法驱动的工作，作者围绕五类不同结构的 2p0s-GSAS 基准，系统检验了 CAT-FTPL 排序遗憾与 RSA 紧凑向量恢复两阶段的收敛行为（Figure 2、Figure 3 及 Appendix C.2.2 的 Figure 4–6，实验中 Algorithm 3 采用 $\lambda = 0.1/\sqrt{T}$ 以加速收敛）：

| 实验博弈基准 | 动作规模 | 动作可用性结构 | 评估指标与重复次数 | 实验观察结果 |
|---|---|---|---|---|
| Random Biased Support (RBS) | $100 \times 100$ | 前 2 动作常可用，其余独立以 $[0.01, 0.02]$ 概率可用 | 排序遗憾（$T=80{,}000$）、SPR（$T=100{,}000$ / $120{,}000$，100 次重复） | 实际 $R_{T,i}^{\mathrm{rank}}$ 远低于 Theorem 5.5/Prop. 5.6 理论界；CAT-FTPL 边际与 RSA 紧凑向量 $w_i^T$ 均收敛至低 SPR |
| Checkerboard Matching Pennies | $100 \times 100$ | 玩家 1 始终有所有偶数动作 + 随机 1 个奇数动作；玩家 2 全可用 | 同上（100 次重复） | 验证非均匀强对抗结构下排序遗憾次线性增长，RSA 恢复的 $w_i^T$ 有效逼近 $\epsilon$-NE |
| Biased RPS & Biased MP | $50 \times 50$ | 玩家 1 仅在少数大支撑子集间随机切换；玩家 2 全可用 | 排序遗憾（$T=800{,}000$，20 次）、SPR（100 次） | 与大规模基准一致，CAT-FTPL 与 Algorithm 3 的 SPR 曲线平滑下降并符合 Theorem 5.8 趋势 |
| 变形 RPS（Example 4.6） | $3 \times 3$ | 双方各 2 个可用子集，等概率采样 | 权重收敛验证（Figure 7） | Algorithm 3 学习到的权重精确收敛至解析解 $w_1^*=(\frac{1}{2},\frac{1}{3},\frac{1}{6})$ 与 $w_2^*=(\frac{2}{5},\frac{2}{5},\frac{1}{5})$ |

### 关键发现
- **指数级可扩展性差距**：序列型 LP 的变量数与约束矩阵维度均为 $2^n + n 2^{n-1} + 1$，即使使用商业求解器 Gurobi 也在 $n=11$ 处触顶；而面向通用贝叶斯博弈的 multi-scale MWU 无法利用 GSAS 子集间的共享动作结构，在 $n=7$ 即超出 360 秒预算。CAT-FTPL 仅维护 $|A_i|$ 维状态，在同等时间内可解到 $350\times 350$。
- **理论界保守但经验收敛快**：在 $100\times 100$ 的 RBS 与 Checkerboard MP 中，CAT-FTPL 实测排序遗憾显著低于 $8\sqrt{|A_i|T\log|A_i|}$ 理论最坏上界；尽管 Theorem 5.8 的有限时间 $\operatorname{SPR}^2 = O(1/(p\sqrt{T}))$ 界受限于 $\ell_2\to\ell_1$ 放缩而偏松，实测中 RSA 恢复出的紧凑向量 $w_i^T$ 仍能快速达到极低 SPR。
- **正则系数调优效应**：实验中将 Algorithm 3 的正则参数从理论值 $\lambda=T^{-1/2}$ 调小为 $\lambda=0.1/\sqrt{T}$ 后，紧凑向量的收敛速度显著提升，同时作者通过在固定 $T=120{,}000$ 的 CAT-FTPL 输出边际上单独运行 Algorithm 3，将第二阶段的恢复误差与第一阶段的学习误差清晰隔离。

## 亮点与洞察
- **从矩阵缩放引出 GSAS 的「Kuhn 定理」**：作者将策略可实现性转化为非负矩阵给定行列和的缩放问题（Menon–Schneider 定理），证明了 Luce 比例归一化向量足以以任意精度近似任意可实现均衡边际。同时配合 Gilbert–Varshamov 编码下界证明去掉玩家独立性后比特紧凑表示根本不存在，正反两面把问题边界刻画得非常透彻。
- **用反例厘清休眠遗憾与博弈均衡的鸿沟**：论文明确指出休眠老虎机中常用的休眠外部遗憾与休眠内部遗憾在博弈里都不足以导出纳什均衡，并给出极其简洁的反例，从而自然确立排序遗憾的核心地位，避免了对现有休眠老虎机算法的盲目套用。
- **两阶段解耦 + 势函数梯度视角的紧凑策略提取**：CAT-FTPL 负责在样本访问下无偏/低偏地逼近均衡边际，而 RSA 将「从边际反推 Luce 权重」漂亮地刻画为最小化凸势函数 $\Phi(\theta) - \langle \tilde{\mu}_i, \theta \rangle$，使该后处理模块可无缝迁移到任何能输出目标边际分布的在线学习或随机选择模型问题中。

## 局限与展望
- **玩家间独立性假设较强**：整个可实现边际归约与紧凑表示都建立在 $\rho(S)=\prod_i \rho_i(S_i)$ 之上；现实中（如共享网络拥塞、共同天气灾害）不同玩家的动作可用性往往高度相关，尽管一般相关情况已被证明无多项式比特紧凑表示，但发掘具有结构化相关性（如低秩或图结构）的可解子类仍待探索。
- **有限时间收敛速率与采样开销仍有提升空间**：Theorem 5.8 中 RSA 带来的 $\operatorname{SPR} = O(T^{-1/4})$ 收敛率明显慢于 CAT-FTPL 自身的 $O(T^{-1/2})$，作者也坦言界较松；此外，CAT-FTPL 每轮对每个可用动作都要执行几何重采样，当某些动作可用概率极低时采样开销会显著增大，且超参 $\eta_i,\gamma_i$ 依赖时间范围 $T$，设计无参数且免几何重采样的排序遗憾算法是重要后续方向。
- **仅覆盖单步标准型两人零和博弈**：向一般和博弈（如相关均衡 / 粗相关均衡）、扩展型博弈与马尔可夫博弈（随机博弈）的推广在本文仅列为未来工作；实验部分也主要集中在合成构造的矩阵博弈上，尚缺乏真实多智能体场景测试。

## 相关工作与启发
- **vs 贝叶斯博弈求解器（Harsanyi 1968; Peng & Rubinstein 2024; Dagan et al. 2024）**：将可用子集当作私有类型即可把 GSAS 归约为贝叶斯博弈，但现有贝叶斯博弈算法要么要求显式已知先验 $\rho$ 并展开为指数级序列型 LP，要么运行时间线性依赖类型数 $K \le 2^{|A_i|}-1$。本文利用 GSAS 中不同类型共享底层动作与收益矩阵的特殊结构，将复杂度从类型数降至动作数 $|A_i|$ 的多项式级别。
- **vs 休眠老虎机与随机动作 MDP（Kleinberg et al. 2010; Neu & Valko 2014; Boutilier et al. 2018）**：休眠老虎机（如 SleepingCat）与随机动作集 MDP 主要解决单智能体或对抗损失下的遗憾最小化与规划问题，而本文把排序遗憾、几何重采样与隐式探索整合进多智能体零和博弈，进一步解决了单智能体设定下不存在的「均衡表示紧凑性」与「从平均边际恢复可执行策略」两大核心难题。
- **vs 指数动作集博弈学习（Panageas et al. 2023; Farina et al. 2022）**：拥塞博弈与多面体博弈的在线学习侧重在原博弈的组合结构上推导紧的遗憾界，求得的仍是原博弈的均衡；而 GSAS 的外生可用性扰动会彻底改变均衡集合本身，本文同时刻画了新均衡的紧凑表示理论与计算流程。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统形式化 GSAS 并给出正反两面的紧凑表示定理、排序遗憾归约与两阶段求解算法，理论拼图完整。
- 实验充分度: ⭐⭐⭐⭐☆ 在 $350\times 350$ 规模上验证了相对 LP 与贝叶斯求解器的数量级可扩展性优势，覆盖多类构造基准，但缺少真实应用场景与不同 SA 变体的消融对比。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机清晰，小例子（Example 3.5、4.6）与反例设计极为直观，主文与附录证明组织严谨流畅。
- 价值: ⭐⭐⭐⭐☆ 为动态受限动作空间下的多智能体均衡计算奠定了扎实的理论与算法基础，对后续一般和与序贯 GSAS 研究有很强启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Online Decision Making with Generative Action Sets](../../ICLR2026/learning_theory/online_decision_making_with_generative_action_sets.md)
- [\[ICLR 2026\] Differentially Private Equilibrium Finding in Polymatrix Games](../../ICLR2026/learning_theory/differentially_private_equilibrium_finding_in_polymatrix_games.md)
- [\[ICLR 2026\] Computing Equilibrium beyond Unilateral Deviation](../../ICLR2026/learning_theory/computing_equilibrium_beyond_unilateral_deviation.md)
- [\[ICLR 2026\] Expressive Power of Implicit Models: Rich Equilibria and Test-Time Scaling](../../ICLR2026/learning_theory/expressive_power_of_implicit_models_rich_equilibria_and_test-time_scaling.md)
- [\[ICLR 2026\] Testing Most Influential Sets](../../ICLR2026/learning_theory/testing_most_influential_sets.md)

</div>

<!-- RELATED:END -->
