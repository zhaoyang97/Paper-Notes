---
title: >-
  [论文解读] Independent Reinforcement Learning in Discounted Markov Games
description: >-
  [ICLR 2027][强化学习][独立强化学习] 本文在完全去中心化（radically uncoupled）的折扣一般和马尔可夫博弈中，一方面在「PPAD 的指数时间假设（ETH for PPAD）」下证明了不存在多项式时间算法能计算逆多项式精度的稀疏近似粗相关均衡（CCE），另一方面提出了首个无需博弈结构假设、具拟多项式时间与样本复杂度保证的分层乐观在线镜像下降（Layered OOMD）算法（覆盖全反馈与轨迹级部分反馈）。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "独立强化学习"
  - "折扣马尔可夫博弈"
  - "粗相关均衡"
  - "乐观在线镜像下降"
  - "计算复杂性下界"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Independent Reinforcement Learning in Discounted Markov Games

**会议**: ICLR 2027  
**arXiv**: [2609.00504](https://arxiv.org/abs/2609.00504)  
**OpenReview**: [https://openreview.net/forum?id=vgtizm0RIC](https://openreview.net/forum?id=vgtizm0RIC)  
**领域**: 强化学习  
**关键词**: 独立强化学习, 折扣马尔可夫博弈, 粗相关均衡, 乐观在线镜像下降, 计算复杂性下界  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/](https://papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/)  

## 一句话总结
本文在完全去中心化（radically uncoupled）的折扣一般和马尔可夫博弈中，一方面在「PPAD 的指数时间假设（ETH for PPAD）」下证明了不存在多项式时间算法能计算逆多项式精度的稀疏近似粗相关均衡（CCE），另一方面提出了首个无需博弈结构假设、具拟多项式时间与样本复杂度保证的分层乐观在线镜像下降（Layered OOMD）算法（覆盖全反馈与轨迹级部分反馈）。

## 研究背景与动机
在多智能体强化学习（MARL）中，马尔可夫博弈（Markov Games）是刻画多方动态交互的标准数学模型。现实的大规模去中心化系统受限于通信带宽、延迟和隐私，往往要求智能体执行**完全独立学习（radically uncoupled / independent learning）**：每个智能体只能观测自身的局部反馈，既不知道对手的策略、损失与价值函数，也不能共享随机比特、通信或依赖相关性装置。在静态正则形式博弈中，无悔学习自然导向粗相关均衡（CCE）；但在一般和马尔可夫博弈中，由于单边偏离不仅改变即时收益，还会改变后续状态与历史的占据分布，且该分布会随对手策略的持续更新而动态漂移，常规无悔论证无法直接迁移。

现有针对一般和马尔可夫博弈的正向理论结果大多绕开了完全独立在线学习的难题。例如，V-learning 系列方法虽然在采样阶段去中心化，但其输出的均衡策略需要对学习历史做后处理并在执行时采样共享历史索引，且学习过程本身没有在线遗憾保证；SPoCMAR 等方法也依赖共享随机比特且仅针对马尔可夫偏离。与之最接近的 Erez et al. (2025) 仅处理了有限时域、马尔可夫偏离以及动作不影响状态转移的受限场景。另一方面，已有复杂性理论表明：计算平稳马尔可夫 CCE 或有限时域无悔独立学习均面临 $\mathsf{PPAD}$ 难解性障碍。因此，在无结构限制、动作影响转移的折扣一般和马尔可夫博弈中，能否存在（拟）高效的完全独立学习算法来逼近对抗**历史依赖（非马尔可夫）偏离**的 CCE，以及它的计算复杂性极限究竟在哪里，仍是悬而未决的核心问题。

本文的切入角度是同时从算法上界与计算下界两个方向封闭这一问题：利用折扣因子带来的几何衰减，将无限或长时域折扣博弈截断到有效对数长度 $L_\varepsilon = O(\log(1/\varepsilon))$ 上，并设计跨层时间尺度分离的独立更新动态来压制未知历史权重的漂移。**核心 idea：提出采用平滑熵正则化与逐层递增学习率的分层乐观在线镜像下降（Layered OOMD）及其分块部分反馈变体，通过截断转移原则在折扣一般和马尔可夫博弈中实现首个拟多项式时间与样本复杂度的 CCE 收敛保证，并借由二矩阵博弈归约证明该拟多项式上界在 ETH for PPAD 下已基本最优。**

## 方法详解

### 整体框架
本文构建了一套「先解有限时域无折扣博弈、再向折扣博弈转移、最后匹配计算下界」的完整理论与算法框架。面对目标精度 $\varepsilon$ 与折扣因子 $\gamma \in (0,1)$，算法首先按截断阈值 $L_\varepsilon = \min\{\bar{H}, \lceil \log(\frac{2}{(1-\gamma)\varepsilon}) / \log(1/\gamma) \rceil\}$ 构造 $L_\varepsilon$ 步截断折扣博弈 $G_{\gamma,\bar{H}}^{[L_\varepsilon]}$（每层代价按 $\gamma^{h-1}$ 折算）。在截断博弈上，所有智能体完全独立地运行自博弈更新：若为全反馈（每轮观测精确 $Q$ 函数），直接运行分层乐观在线镜像下降（Algorithm 1）；若为仅观测自身轨迹的部分反馈，则运行带探索下界与分块轨迹估计的 Blocked Layered OOMD（Algorithm 2）。训练结束后，对截断步长之后的层统一拼接均匀参考策略 $\bm{\pi}^{L_\varepsilon,\mathrm{ref}}$，得到原折扣博弈上的稀疏经验分布 $\widehat{\Pi}$ 作为 $\varepsilon$-近似折扣 CCE。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：折扣一般和马尔可夫博弈<br/>折扣因子 γ 与目标精度 ε"] --> B["折扣截断与转移原则<br/>构造 L_ε 步截断博弈，尾项误差 ≤ ε/2"]
    B -->|全反馈：观测精确 Q| C["分层乐观在线镜像下降<br/>平滑熵正则 + 逐层递增步长"]
    B -->|部分反馈：仅观测自身轨迹| D["分块估计与探索下界<br/>限制单纯形 Δ_i^ζ + 每块 B 轮估计 Q̂"]
    C --> E["策略尾段扩展<br/>L_ε 步后拼接均匀参考策略"]
    D --> E
    E --> F["输出：稀疏经验分布<br/>ε-近似折扣 CCE（拟多项式复杂度）"]
```

### 关键设计

**1. 折扣截断与转移原则：把指数依赖压缩为拟多项式复杂度**

在无限时域折扣博弈中，非平稳历史依赖策略包含无穷多条决策规则，无法由有限输出算法直接表示，而退而求其次寻找平稳均衡已被证明是 $\mathsf{PPAD}$-hard。本文利用折扣因子的几何衰减特性，将原博弈 $G_{\gamma,\bar{H}}$（涵盖有限时域 $\bar{H}<\infty$ 与无限时域 $\bar{H}=\infty$）截断为前 $L$ 层的等价有限时域博弈 $G_{\gamma,\bar{H}}^{[L]}$，第 $h$ 步代价定义为 $c_h^i(s,\bm{a}) = \gamma^{h-1}\ell_h^i(s,\bm{a})$。由于第 $L$ 层之后的累积折扣尾项严格满足

$$\tau_{L,\bar{H}}(\gamma) := \sum_{h=L+1}^{\bar{H}} \gamma^{h-1} \leq \frac{\gamma^L}{1-\gamma},$$

只需取 $L_\varepsilon = \min\{\bar{H}, \lceil \frac{\log(2/((1-\gamma)\varepsilon))}{\log(1/\gamma)} \rceil\} = O(\log(1/\varepsilon))$，即可保证截断尾项不超过 $\varepsilon/2$。Theorem 3（转移原则）证明：只要在截断博弈上得到的 $L_\varepsilon$ 步乘积马尔可夫策略序列达到 $\varepsilon_{\mathrm{alg}}$ 的历史依赖外部遗憾，将其在 $L_\varepsilon$ 步后用任意固定均匀策略 $\bm{\pi}^{L_\varepsilon,\mathrm{ref}}$ 延拓，就能在原折扣博弈上以 $\varepsilon_{\mathrm{alg}} + \tau_{L_\varepsilon,\bar{H}}(\gamma)$ 的误差构成近似折扣 CCE。正因为有限时域遗憾界对时域的指数依赖仅作用在 $L_\varepsilon = O(\log(1/\varepsilon))$ 上，最终在任意固定 $\gamma < 1$ 下，算法的时间与样本复杂度均从关于原始时域的指数级骤降为关于 $1/\varepsilon$ 的拟多项式级。

**2. 分层乐观在线镜像下降：用平滑熵与时间尺度分离压制未知历史权重漂移**

在有限时域马尔可夫博弈中，通过加权价值差分解（Lemma 12），对抗任意历史依赖偏离 $\mu^i \in \Pi_i^{\mathrm{gen}}$ 的总遗憾可精确写为各层局部加权遗憾之和，其中第 $h$ 层的权重为偏离策略与当前对手策略共同诱导的历史占据分布 $d_{t,h}^{i,\mu}(\tau_h)$。这些权重对智能体既未知又随轮次漂移，构成马尔可夫博弈独立学习的核心障碍。

Algorithm 1 在每个 $(i,h,s)$ 处独立执行两步乐观镜像下降（先用上一轮 $Q_{t-1,h}^i$ 预估出当前执行策略 $x_{t,h}^{i,s}$，观测本轮 $Q_{t,h}^i$ 后再更新隐藏迭代点 $\widetilde{x}_{t,h}^{i,s}$），并引入两项关键机制协同工作。第一项是带平移参数 $\lambda_i = 1/|A_i|$ 的**平滑负熵正则项**：

$$\Psi_i(x) := \sum_{a \in A_i} (x(a) + \lambda_i)\log(x(a) + \lambda_i), \quad D_i(x,y) = \sum_{a \in A_i} (x(a)+\lambda_i)\log\frac{x(a)+\lambda_i}{y(a)+\lambda_i}.$$

与标准负熵不同，平移项使 Bregman 散度在整个概率单纯形 $\Delta(A_i)$ 上严格有界（上界 $B_i = O(\log(|A_i|+1))$）且对 $L_1$ 范数强凸，从而既允许与任意纯策略或历史依赖策略做无偏比较，又保证了单步策略变化满足 Lipschitz 稳定性：$\|\pi_{t+1,h}^i(\cdot|s) - \pi_{t,h}^i(\cdot|s)\|_1 \leq 3\rho_i H \eta_h$。第二项是**逐层递增的学习率调度**：

$$\alpha_h := \frac{3(H-h)+1}{3H+1}, \qquad \eta_h := \eta_0 T^{-\alpha_h}, \qquad h \in [H].$$

由于第 $h$ 层的历史占据权重仅受前 $h-1$ 层策略变化的影响（其总变差 $\mathrm{TV}_{i,h}^\mu \leq 3m\bar{\rho}HT\sum_{\ell < h}\eta_\ell$），让浅层使用更小步长保持缓慢演化、深层使用更大步长快速适应，就在时域维度上建立起嵌套的时间尺度分离；再配合乐观更新把学习代价从 $Q$ 值量级压缩为相邻两轮 $Q$ 值差分平方（$\|Q_t - Q_{t-1}\|_\infty^2 \propto \eta_H^2$），各误差项在求和后精准配平为 $O(T^{(3H-2)/(3H+1)})$，由此得到 $O(T^{-3/(3H+1)})$ 的平均遗憾收敛率（Theorem 1）。

**3. 分块估计与探索下界：在仅观测自身轨迹的部分反馈下保持收敛保证**

在部分反馈设置中，智能体无法观测精确的 $Q_{t,h}^i(s,a_i)$，只能看到自己经历的状态、动作和标量代价轨迹。若每轮都更新策略，采样噪声会破坏乐观更新所依赖的相邻轮次平稳性；同时某些状态-动作对可能极少被访问，导致估计方差爆炸。

Algorithm 2（Blocked Layered OOMD）通过两处改动将全反馈机制无损推广到轨迹反馈。其一，将镜像下降的约束域从完整单纯形收紧为带探索下界的受限单纯形 $\Delta_i^\zeta := \{x \in \Delta(A_i) : x(a_i) \geq \zeta/|A_i|\}$，其中 $\zeta_\varepsilon = \varepsilon/(8H^2)$；在 $(\kappa, \zeta_\varepsilon)$-可达性条件（Definition 7，即任意满足该下界的策略都能以至少 $\kappa$ 的概率访问每个状态）下，所有状态-动作对都能获得足够高的访问频率，而比较任意历史依赖偏离时只需将其与均匀分布混合，引入的偏差至多为 $2\zeta H^2 \leq \varepsilon/4$。其二，采用分块更新：将总轮数划分为 $K$ 个块，每个块内所有智能体冻结当前策略并独立运行 $B$ 个回合，用样本均值构造无偏的蒙特卡洛尾代价估计 $\widehat{Q}_{k,h}^i(s,a_i)$，再在块末执行一次乐观镜像下降更新。当块长 $B_\varepsilon = \lceil \frac{8 A_{\max}}{\kappa \zeta_\varepsilon}(n_\varepsilon + u_\varepsilon) \rceil$ 时，高概率下所有块与状态-动作对的 $Q$ 估计误差一致不超过 $\xi_\varepsilon$，从而在保持关于时域相同的指数结构 $(3H+1)/3$ 下，仅增加多项式级别的样本开销即可输出高概率 $\varepsilon$-近似 CCE（Theorem 2 与 Corollary 2）。

**4. 折扣稀疏 CCE 的计算下界：通过二矩阵博弈归约锚定拟多项式复杂度极限**

为了说明上述拟多项式上界并非算法设计松弛所致，本文第 5 节定义了 $(T,\varepsilon)\text{-}\mathsf{DiscSparseMarkovCCE}_\gamma^{\mathrm{gen}}$ 搜索问题（放宽了在线与独立性要求，甚至允许中心化算法输出长度为 $T$ 的乘积马尔可夫策略列表），并证明了它在「ETH for PPAD」假设下不存在多项式时间算法（Theorem 5 与 Corollary 3）。

归约链条包含两步多项式时间构造：首先，利用 Lemma 1（借鉴 Foster et al., 2023）将任意 $n \times n$ 双人一般和二矩阵博弈 $\widehat{M}$ 编码为时域 $H = \Theta(\log n)$ 的有限时域马尔可夫博弈 $F_H(\widehat{M})$，使得其稀疏 CCE 可在多项式时间内恢复 $\widehat{M}$ 的近似纳什均衡；其次，利用 Lemma 2 在第 $H$ 步之后拼接零代价吸收状态并附加折扣因子 $\gamma$，构造出无限时域折扣马尔可夫博弈 $\widetilde{F}_{H,\gamma}(\widehat{M})$，使得任何 $\varepsilon$-近似折扣 CCE 截断至前 $H$ 层后即为 $F_H(\widehat{M})$ 的 $(\varepsilon/\gamma^{H-1})$-近似 CCE。由于 $H = \Theta(\log n)$，放大因子 $\gamma^{-H+1}$ 仅是 $n$ 的多项式，因此选取足够大的逆多项式精度 $N^{-K}$ 即可压制该放大因子，从而若存在多项式时间求解稀疏折扣 CCE 的算法，就能在多项式时间内求得 Rubinstein (2016) 困难实例的 $\varepsilon_\star$-近似纳什均衡，与 ETH for PPAD 下的 $n^{\log^{1-o(1)} n}$ 时间下界矛盾。

### 损失函数 / 训练策略
本文算法属于无参数模型的表格型在线学习动态，核心更新规则为带平滑负熵 Bregman 散度的双步乐观镜像下降：

$$x_{t,h}^{i,s} = \operatorname*{argmin}_{x \in \mathcal{X}_i}\left\{\eta_h \langle \widetilde{Q}_{t-1,h}^i(s,\cdot), x \rangle + D_i(x, \widetilde{x}_{t-1,h}^{i,s})\right\}, \quad \widetilde{x}_{t,h}^{i,s} = \operatorname*{argmin}_{x \in \mathcal{X}_i}\left\{\eta_h \langle \widetilde{Q}_{t,h}^i(s,\cdot), x \rangle + D_i(x, \widetilde{x}_{t-1,h}^{i,s})\right\},$$

其中全反馈下 $\mathcal{X}_i = \Delta(A_i)$、$\widetilde{Q} = Q$；部分反馈下 $\mathcal{X}_i = \Delta_i^\zeta$、$\widetilde{Q} = \widehat{Q}$ 且下标 $t$ 替换为块索引 $k$。关键超参数设置遵循理论推导：平滑系数 $\lambda_i = 1/|A_i|$，第 $h$ 层步长 $\eta_h = \eta_0 T^{-(3(H-h)+1)/(3H+1)}$（分块版本将 $T$ 换为 $K$），部分反馈的探索下界 $\zeta_\varepsilon = \varepsilon/(8H^2)$，截断有效时域 $L_\varepsilon = \min\{\bar{H}, \lceil \log(2/((1-\gamma)\varepsilon))/\log(1/\gamma) \rceil\}$。

## 实验关键数据

### 主实验
本文以理论结果为核心，并配套开展了两组数值实验以验证定理结论（原论文未以表格列出具体终点数值，而是通过收敛曲线 Figure 1 与 Figure 2 展示 CCE 间隙与价值误差的持续下降趋势）。下表汇总本文的核心理论复杂度上/下界与主要代表工作的对比：

| 场景 / 方法 | 信息结构 | 偏离策略类 | 转移依赖动作 | 复杂度 / 收敛保证 |
|---|---|---|---|---|
| V-learning (Jin et al., 2023) | 去中心化（需共享历史索引后处理） | 非马尔可夫 | 是 | 多项式样本（无在线遗憾保证） |
| SPoCMAR (Daskalakis et al., 2023) | 去中心化（需共享随机比特） | 马尔可夫 | 是 | 多项式样本与计算时间 |
| Erez et al. (2025) | 完全独立（radically uncoupled） | 马尔可夫 | 否（仅影响损失） | 有限时域亚线性遗憾 |
| 本文 Algorithm 1（全反馈） | 完全独立（无共享随机比特） | 历史依赖（非马尔可夫） | 是 | 有限时域 $O(T^{-3/(3H+1)})$；折扣博弈拟多项式 $T_\varepsilon \leq \mathrm{poly}(m, A_{\log}, L_\varepsilon, 1/\varepsilon)^{O(L_\varepsilon)}$ |
| 本文 Algorithm 2（部分反馈） | 完全独立（仅自身轨迹） | 历史依赖（非马尔可夫） | 是 | $(\kappa,\zeta)$-可达下高概率拟多项式样本 $N_{\varepsilon,\bar{H},\delta}$（同指数阶 $O(L_\varepsilon)$ 附多项式采样开销） |
| 本文 Theorem 5 / Corollary 3 | 允许中心化输出稀疏列表 | 历史依赖（非马尔可夫） | 是 | ETH for PPAD 下，对任意固定 $\gamma \in (0,1)\cap\mathbb{Q}$，无多项式时间算法求解 $(N^C, N^{-K})$-稀疏折扣 CCE |

### 消融实验
本文未设置传统深度学习式的模块消融表，而是通过 4 个标准有限时域一般和马尔可夫博弈（覆盖不同玩家数、时域长度与博弈结构）以及 1 个具有闭式鞍点解的无限时域折扣线性二次（LQ）零和博弈，对全反馈、部分反馈与折扣截断近似分别进行了验证，实验配置与观察结果如下：

| 实验基准 | 博弈结构（玩家 / 动作 / 时域） | 反馈模式与关键超参 | 评测指标与实验现象 |
|---|---|---|---|
| Markov Battle-of-the-Sexes Chain | $m=2, |A_i|=2, H=2$（$\kappa=0.05$） | 全反馈：$T=1000, \eta_0=0.5$；部分反馈：$K=1000, B=500, \zeta=0.05, \eta_0=0.1$（20 次独立运行） | 两种反馈下历史依赖 CCE Gap 均单调快速下降，方差带随块数收窄 |
| Routing / Congestion Game | $m=2, |A_i|=2, H=3$（$\kappa=0.05$） | 同上 | 存在拥堵负外部性，Algorithm 1 与 Algorithm 2 的 CCE Gap 均稳定收敛 |
| Three-Player Public-Goods Game | $m=3, |A_i|=2, H=2$（$\kappa=0.05$） | 同上 | 扩展至 3 玩家一般和场景，两种反馈下 CCE Gap 均持续降低 |
| Transition-Trap Game | $m=2, |A_i|=2, H=3$（$\kappa=0.05$） | 同上 | 动作直接触发高风险状态转移陷阱，分层步长成功稳定学习并降低 CCE Gap |
| Discounted LQ Zero-Sum Benchmark | $m=2$, 2 状态, 连续动作离散为 9 格点, $\gamma=0.90$ | Algorithm 1 + 截断时域 $H=20, T=1000, \eta_0=1.0$ | 相对闭式无限时域鞍点值 $J_0^\star(s_0)$ 的均值误差 $\mathrm{Err}_{T'}$ 迅速下降，验证了 Corollary 1 的截断近似有效性 |

### 关键发现
- 在全部 4 个有限时域一般和博弈（包括动作显著改变状态转移的 Transition-Trap 与多玩家 Public-Goods 博弈）中，Algorithm 1（每 50 轮评估一次）与 Algorithm 2（每 50 块即 25,000 轮评估一次，取 20 次运行均值与 $\pm 1$ 标准差）均展现出平滑且一致的 CCE Gap 下降曲线，直观印证了 Theorems 1 和 2 的收敛结论。
- 部分反馈由于需要在每个块内冻结策略采样 $B=500$ 个回合来压低蒙特卡洛 $Q$ 估计方差，所需总交互回合数（$5\times 10^5$）显著高于全反馈（$1000$），但随着块数增加，其收敛趋势与全反馈版本高度一致且跨种子标准差可控。
- 在无限时域折扣 LQ 零和基准（$\gamma=0.90$）上，仅使用 $H=20$ 的有限截断长度运行 Layered OOMD，所得策略的平均价值便迅速逼近通过 Bellman-Isaacs 方程求得的闭式无限时域鞍点值，说明折扣截断转移原则在实践上能以较小的有效时域实现高精度逼近。

## 亮点与洞察
- **上下界闭合的完整视角**：论文不仅给出了完全独立学习在折扣一般和马尔可夫博弈中的首个拟多项式时间与样本复杂度算法，还紧接着证明了在 ETH for PPAD 下不存在多项式时间算法，从正反两面确立了「拟多项式复杂度基本就是完全独立折扣 CCE 学习的固有极限」这一深刻结论。
- **跨层时间尺度分离的步长设计**：不同于传统在线学习中随时间轮次递增步长以遗忘早期高方差估计的做法，本文让步长沿着博弈层数 $h$ 递增（浅层慢、深层快），直击马尔可夫博弈中「浅层策略抖动放大深层历史权重漂移」的本质痛点，且平滑负熵正则项在不牺牲无偏比较的前提下为该稳定性分析提供了干净的 Bregman 有界直径。
- **解耦的折扣转移原则**：Theorem 3 将「有限时域无悔学习」与「无限/长时域折扣近似」彻底解耦，只依赖截断尾项的几何衰减 $\gamma^L/(1-\gamma)$，不绑定具体反馈模型；任何未来在有限时域上改进指数常数的独立学习算法，都可以直接套用这一转移框架获得更紧的折扣博弈拟多项式界。

## 局限与展望
- **上下界之间仍存在定量间隙**：作者明确指出，虽然上界是拟多项式（指数依赖 $O(\log(1/\varepsilon))$）而下界排除了多项式时间，但两者在具体指数阶数上仍未完全紧致，精确刻画稀疏折扣 CCE 的紧复杂度仍是开放问题。
- **部分反馈依赖全局可达性假设与极长块采样**：Algorithm 2 的收敛保证需要 $(\kappa,\zeta_\varepsilon)$-可达性条件（所有状态在带探索下界的策略下都被以至少 $\kappa$ 概率访问），在状态空间大、存在稀疏可达分支的实际 MARL 环境中较难满足；此外，表格型逐 $(s,a)$ 计数估计与高块长 $B_\varepsilon$ 也限制了算法直接扩展到高维或连续状态空间。
- **面向马尔可夫偏离与弱协调机制的边界尚待探索**：本文针对最强的历史依赖（非马尔可夫）偏离给出了下界与拟多项式上界；若将偏离策略类限制为马尔可夫策略，或者允许比共享随机比特更弱的信息交互机制，是否能突破拟多项式壁垒实现多项式时间独立在线学习，是值得进一步研究的方向。

## 相关工作与启发
- **vs Foster et al. (2023)**：他们证明了无折扣有限时域一般和马尔可夫博弈中计算稀疏 CCE（及独立无悔学习）的 $\mathsf{PPAD}$ 难解性；本文将其归约推广到固定折扣因子 $\gamma \in (0,1)\cap\mathbb{Q}$ 的无限与有限时域折扣博弈（通过拼接零代价吸收态与 $\gamma^{-H+1}$ 误差放缩），并补上了正向的拟多项式独立学习算法。
- **vs Erez et al. (2025)**：他们同样研究完全独立自博弈，但仅处理有限时域、对抗马尔可夫偏离，且要求智能体动作只影响损失而不影响状态转移；本文放开了动作对状态转移的耦合限制，将偏离类升级为任意历史依赖策略，并覆盖了折扣无限时域与部分反馈情形。
- **vs V-learning (Jin et al., 2023) & SPoCMAR (Daskalakis et al., 2023)**：这两类方法虽实现了多项式样本/计算复杂度，但分别依赖执行时的共享历史索引后处理或学习期的共享随机比特，且不提供独立乘积策略序列的在线遗憾保证；本文严格遵守完全独立（radically uncoupled）信息约束，以拟多项式复杂度换取了零通信、零共享随机性与在线遗憾保证。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在无结构限制的折扣一般和马尔可夫博弈中同时给出完全独立学习的拟多项式上界与 ETH for PPAD 下的非多项式下界。
- 实验充分度: ⭐⭐⭐☆☆ 作为纯理论论文，配套的 4 个有限时域博弈与 1 个闭式 LQ 基准清晰验证了定理趋势，但未报告具体量化表或与其他基线的数值对比。
- 写作质量: ⭐⭐⭐⭐☆ 定义严谨、证明脉络（特别是主文中的三步证明概要）层次分明，唯一小瑕疵是少量符号排版偶有笔误（如 Corollary 2 中的 $\bar{L}$）。
- 价值: ⭐⭐⭐⭐⭐ 为去中心化 MARL 的理论边界立下了清晰的里程碑，分层步长与平滑熵稳定化技巧对后续多智能体在线优化极具启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Normal-Form Correlation in Markov Games](normal-form_correlation_in_markov_games.md)
- [\[ICLR 2027\] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)
- [\[ICML 2025\] Solving Zero-Sum Convex Markov Games](../../ICML2025/reinforcement_learning/solving_zero-sum_convex_markov_games.md)
- [\[ICML 2026\] Bilevel Optimization over Saddle Points of Zero-Sum Markov Games](../../ICML2026/reinforcement_learning/bilevel_optimization_over_saddle_points_of_zero-sum_markov_games.md)
- [\[ICLR 2027\] Mastering Atari 2600 Games With Discovered Options](mastering_atari_2600_games_with_discovered_options.md)

</div>

<!-- RELATED:END -->
