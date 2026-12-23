---
title: >-
  [论文解读] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory
description: >-
  [ICLR 2027][学习理论][带记忆线性赌博机] 针对动作历史通过已知矩阵映射改变奖励参数的带记忆线性与广义线性赌博机，本文提出将乐观奖励估计、Bellman 折扣规划与行列式加倍稀有切换结合的 RSM-LinUCB 与 RSM-GLMUCB，首次将记忆长度 $M$ 从 $\sqrt{T}$ 统计项中完全解耦为加性代价 $\widetilde{O}(dRS(M+1)+\sigma d\sqrt{T})$ 并给出匹配的极小极大下界。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "带记忆线性赌博机"
  - "内生非平稳性"
  - "Bellman 规划"
  - "稀有切换"
  - "极小极大遗憾界"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory

**会议**: ICLR 2027  
**arXiv**: [2610.05659](https://arxiv.org/abs/2610.05659)  
**OpenReview**: [https://openreview.net/forum?id=dxNgY9vhAt](https://openreview.net/forum?id=dxNgY9vhAt)  
**领域**: 学习理论  
**关键词**: 带记忆线性赌博机, 内生非平稳性, Bellman 规划, 稀有切换, 极小极大遗憾界  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/](https://papernotes.org/ICLR2027/learning_theory/bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory/)  

## 一句话总结
针对动作历史通过已知矩阵映射改变奖励参数的带记忆线性与广义线性赌博机，本文提出将乐观奖励估计、Bellman 折扣规划与行列式加倍稀有切换结合的 RSM-LinUCB 与 RSM-GLMUCB，首次将记忆长度 $M$ 从 $\sqrt{T}$ 统计项中完全解耦为加性代价 $\widetilde{O}(dRS(M+1)+\sigma d\sqrt{T})$ 并给出匹配的极小极大下界。

## 研究背景与动机
在 LLM 推理服务的 KV 缓存刷新、模型或适配器路由、推荐系统疲劳效应以及参考价格动态定价等序贯决策场景中，环境并非外生变化，而是由学习者自身最近采取的动作直接改写后续奖励结构，即内生非平稳性（endogenous nonstationarity）。带记忆线性赌博机（LBM）用最近 $M$ 步动作组成的记忆状态通过一个已知矩阵映射 $A(s_t)$ 去变换固定未知奖励参数 $\theta^\star$，来形式化这类问题。此前代表性工作（如 Clerici et al. 的 OFUL-memory 以及 Ann et al. 的改进版与 GLBM-SCB）都将时间域切分为固定长度的批次，在每个批次开头一次性规划一整段动作序列，并靠前 $M$ 步清零上一批次遗留的历史。这种固定分批范式导致已知最好的遗憾上界仍为 $\widetilde{O}(RS\sqrt{dMT} + \sigma\max\{1,S\}\sqrt{d\max\{d,R^2\}T})$，记忆长度 $M$ 与时间步 $T$ 乘法耦合在 $\sqrt{MT}$ 中，统计主项还夹杂了算子范数 $R$ 与参数范数 $S$ 的额外多项式因子，且学界一直缺乏刻画记忆代价的极小极大下界。

这一瓶颈背后的核心矛盾在于探索更新与历史惯性之间的拉扯：如果频繁根据新反馈更新策略，每次切换策略都会继承旧策略留下的不利记忆状态，反复付出过渡期代价；如果为了规避过渡期而拉长固定批次，又会拖慢信息利用速度，把 $M$ 和 $T$ 锁死在同一项里。同时，单看赌博机视角会因短视忽略当前动作对未来 $M$ 步记忆状态的塑形作用而遭受线性遗憾，而直接套用表格型强化学习算法（如 UCRL2）又无法共享参数 $\theta^\star$，导致遗憾随记忆长度 $M$ 呈指数爆炸 $n^{M+1/2}$。

本文的切入点是把 LBM 拆解为“赌博机式学习 + 强化学习式规划”的混合结构：最近 $M$ 个动作构成的状态空间具有完全已知的确定性转移，未知的只有共享奖励参数。**核心 idea：用线性或广义线性置信集构造乐观即时奖励，在记忆状态空间上求解无限时域折扣 Bellman 方程做非短视规划，并用信息矩阵行列式加倍的稀有切换准则把策略更新次数压到 $\widetilde{O}(d)$，从而借有限记忆值跨度将记忆误差与 $\sqrt{T}$ 统计估计误差彻底分离。**

## 方法详解

### 整体框架
本文面向两类问题设计了统一框架：针对线性奖励（LBM）的 RSM-LinUCB，以及针对正则指数族广义线性奖励（GLBM）的 RSM-GLMUCB。算法以回合（episode）推进：每个回合开始时冻结当前参数估计与置信集，先构造全状态-动作空间上的乐观奖励函数，再在已知且确定性的记忆状态转移上求解折扣 Bellman 值函数并固化策略；回合内每步只需做单步贪心动作选择，同时持续把新观测累积进信息矩阵，直到信息矩阵行列式相对回合起点翻倍时才触发重规划。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前记忆状态 s_t<br/>与历史观测"] --> B["回合内冻结的乐观奖励估计<br/>岭回归 / 嵌套 MLE 置信集"]
    B --> C["记忆状态空间 Bellman 规划<br/>求解折扣值函数 J_k(s)"]
    C --> D["单步贪心选择动作 a_t<br/>观测噪声奖励 y_t 并转移至 s_{t+1}"]
    D --> E["更新信息矩阵 V_t (与 H_t)"]
    E -->|行列式未翻倍，沿用当前策略| D
    E -->|行列式翻倍，触发稀有切换| B
```

### 关键设计

**1. 回合内冻结的乐观奖励估计：用有效特征共享参数并控制置信扩张**

在 LBM 中，期望奖励写为 $\langle a_t, A(s_t)\theta^\star\rangle$，只要把已知记忆映射吸收到有效特征 $\phi(s,a)=A(s)^\top a$ 中，所有记忆状态下的奖励就都共享同一个未知参数 $\theta^\star$，无需像表格 RL 那样按状态分别估计。在每个回合 $k$ 起点 $\tau_k$，RSM-LinUCB 冻结岭回归估计 $\overline{\theta}_k$ 和信息矩阵 $\overline{V}_k$，构造裁剪到合法奖励区间 $[-RS,RS]$ 内的乐观即时奖励：

$$
u_k(s,a) = \Pi_{[-RS,RS]}\!\left(\phi(s,a)^\top \overline{\theta}_k + \overline{\beta}_k \|\phi(s,a)\|_{\overline{V}_k^{-1}}\right)
$$

之所以在回合内冻结估计量而非每步刷新，是因为行列式未翻倍期间，冻结矩阵带来的置信半径放大至多是常数倍 $\sqrt{2}$，却换来了整段回合内策略的稳定性。

**2. 记忆状态空间 Bellman 规划：以折扣值函数替代固定批次序列搜索**

旧方法在批次起点一次性挑出整段动作序列并强行用前 $M$ 步清零记忆，本质上是在绕开记忆状态转移。本文直接把最近 $M$ 个动作 $s_t=(a_{t-M},\dots,a_{t-1})$ 视为确定性 MDP 状态，在冻结的乐观奖励 $u_k$ 上定义折扣因子 $\gamma=1-1/T$ 的无限时域最优值函数 $J_k(s)=\sup \sum_{j=0}^\infty \gamma^j u_k(\bar{s}_j,\bar{a}_j)$。每轮决策时，算法只需按 Bellman 最优性做单步动作选择：

$$
a_t \in \arg\max_{a\in\mathcal{A}} \left\{ u_k(s_t, a) + \gamma J_k(f(s_t, a)) \right\}
$$

这样选出的动作天然兼顾即时乐观收益与新记忆状态 $f(s_t,a)$ 的长期价值。更关键的是，无论两个初始记忆状态相差多大，只要施加同一段长度为 $M$ 的动作序列，它们在第 $M$ 步后就会完全重合，因此任意有界奖励对应的最优折扣值函数跨度满足 $\operatorname{span}(J_q)\le 2RSM$。借助这一有限记忆值跨度引理，作者推导出 Bellman 中心遗憾分解，将总遗憾干净地拆成两部分：每个回合边界最多付出 $2RSM$ 的状态衔接误差，加上轨迹上的累计单步乐观估计误差。在实际计算 $J_k$ 时，小规模离散状态可用折扣 Howard 策略迭代（附录证明迭代 $\lceil 2T\log T\rceil$ 步即保持同阶遗憾）；连续动作空间可用周期序列投影梯度上升；而在缓存等结构化场景中，作者利用高斯随机方向或有限顶点外逼近把椭球置信奖赏转化为若干线性目标，再配合树背包动态规划或排序实现高效求解，仅在统计项引入 $\widetilde{O}(\sqrt{d})$ 额外因子而不破坏记忆项的加性结构。

**3. 行列式加倍稀有切换：把策略切换次数压到对数阶以解耦 $M$ 与 $T$**

固定分批算法之所以逃不掉 $\sqrt{MT}$ 耦合，是因为批次数量会随 $T$ 多项式增长，进而不断放大每次切换的记忆清零损失。RSM-LinUCB 引入行列式触发的稀有切换：回合内每观测到一条反馈就实时更新信息矩阵 $V_t = V_{t-1}+\phi(s_t,a_t)\phi(s_t,a_t)^\top$，但只有当 $\det(V_t)\ge 2\det(\overline{V}_k)$ 时才结束当前回合、重新估计参数并重新做 Bellman 规划。

这一自适应触发机制把总回合数 $K$ 严格压在 $O(d\log(1+TR^2/(\lambda d)))$ 内。代回 Bellman 遗憾分解后，所有回合边界的记忆过渡误差总和仅为 $2(K+2)RSM = \widetilde{O}(dRSM)$，彻底摆脱了对 $\sqrt{T}$ 的乘法依赖；同时配合正则化 $\lambda \le d\sigma^2/S^2$，统计主项收紧为干净的 $\widetilde{O}(\sigma d\sqrt{T})$，消除了前人界中多余的 $R$ 和 $S$ 多项式因子。

**4. 面向广义线性奖励的双矩阵稀有切换（RSM-GLMUCB）：在非线性曲率下保持分离**

当奖励服从正则指数族、期望为 $\mu(\phi(s,a)^\top\theta^\star)$ 时，链接函数的斜率 $\mu'$ 依赖未知参数，岭回归不再适用。RSM-GLMUCB 改用极大似然估计构建逐回合取交集的嵌套似然比置信集 $\mathcal{C}_k$，保证不确定性随回合单调不增，并用 $\max_{\theta\in\mathcal{C}_k}\mu(\phi(s,a)^\top\theta)$ 作为乐观奖励继续套用相同的 Bellman 规划。

为处理参数相关的局部曲率，算法同时维护两个信息矩阵：无权重的 $V_t$ 记录所有特征，加权矩阵 $H_t$ 则仅在当前特征的置信预测宽度满足 $\rho\omega_k(\phi(s_t,a_t))\le 1$ 时以估计斜率 $\mu'(\phi(s_t,a_t)^\top\overline{\theta}_k)$ 加权累加（否则权重置零）。只要 $V_t$ 或 $H_t$ 任意一个行列式翻倍就触发重规划。这一设计避免了前人 GLBM-SCB 需要单独预热阶段（特征覆盖不足时可能退化为线性遗憾）的缺陷，在保持加性记忆项 $\widetilde{O}(d(M+1)\Delta_\mu)$ 和最优统计主项 $\widetilde{O}(d\sqrt{vU_\mu T})$ 的同时，将曲率识别误差收紧为与 $M$、$T$ 无关的 $\widetilde{O}(d^2\kappa v\rho^2\Delta_\mu)$。

### 损失函数 / 训练策略
本工作为在线序贯决策算法，无离线神经网络训练。LBM 中参数估计采用带正则项 $\lambda\in(0, d\sigma^2/S^2]$ 的岭回归，置信半径取 $\overline{\beta}_k=\sqrt{\lambda}S+\sigma\sqrt{2\log(1/\delta)+d\log(1+\tau_k R^2/(\lambda d))}$，折扣因子设为 $\gamma=1-1/T$。GLBM 中在每回合起点最小化缩放负对数似然 $\mathcal{L}_{\tau_k-1}(\theta)=\sum_{j=1}^{\tau_k-1}[b(\phi(s_j,a_j)^\top\theta)-y_j\phi(s_j,a_j)^\top\theta]$ 求解约束 MLE（$\|\theta\|_2\le S$），并以似然比阈值 $vc_T(\delta)$ 构造嵌套置信集，双矩阵正则项分别满足 $\lambda_1\le\kappa vd/S^2$ 与 $\lambda_2\le vd/S^2$。

## 实验关键数据

### 主实验
论文的核心贡献以理论遗憾界为主，并辅以合成环境与两类 LLM 服务缓存半合成基准的数值验证（数值曲线见原文 Figure 1 与 Figure 2，正文与附录给出了汇总降幅及理论界对比）。

| 任务 / 设定 | 对比维度 / 指标 | 本文方法 | 之前最优基线 | 相对改进 |
|---|---|---|---|---|
| LBM 理论遗憾界 | 高概率上界 vs 下界 | $\widetilde{O}(dRSM + \sigma d\sqrt{T})$（匹配下界 $\widetilde{\Omega}$） | $\widetilde{O}(RS\sqrt{dMT} + \sigma\max\{1,S\}\sqrt{d\max\{d,R^2\}T})$（OFUL-memory 改进版） | 记忆项从 $\sqrt{MT}$ 降为加性 $M$，统计项去 $R,S$ |
| GLBM 理论遗憾界 | 高概率上界 vs 下界 | $\widetilde{O}(dM\Delta_\mu + \sigma d\sqrt{T} + d^2\kappa v\rho^2\Delta_\mu)$ | $\widetilde{O}(\tau_w + \Delta_\mu\sqrt{MT} + C_\mu\sigma d\sqrt{T} + \Gamma_\mu d^2\kappa v\rho^2\Delta_\mu)$（GLBM-SCB） | 消除预热项 $\tau_w$ 与 $\sqrt{MT}$，曲率项去 $M,T$ 依赖 |
| 合成切换延迟 LBM（$d=10, T=10^6$） | 累计伪遗憾 | RSM-LinUCB | OFUL（原版/改进版）、GLBM-SCB、Myopic LinUCB | 至少降低 61% |
| 合成加性记忆 LBM（连续动作，$T=10^6$） | 累计伪遗憾 | RSM-LinUCB（周期投影梯度规划） | 同上四类基线 | 较最优基线降低约 52.7% |
| KV 缓存刷新（Mooncake，$K=855, d=864, T=10^5$） | 累计伪遗憾 | RSM-LinUCB（树背包 DP 加速） | OFUL（原版/改进版）、GLBM-SCB、Myopic LinUCB | 至少降低 20% |
| 语义缓存刷新（vCache/SemBenchmark，$K=64, T=10^6$） | 累计伪遗憾 | RSM-GLMUCB（顶点外逼近+排序） | GLBM-SCB、GLB-OMD | 至少降低 46% |

### 消融实验
论文未采用传统的“移除模块”式消融表，而是通过跨参数敏感性扫描与机制对照来验证理论预测（汇总自第 6 节及附录 C）：

| 实验配置 / 扫描维度 | 测试范围 | 观测行为与理论印证 |
|---|---|---|
| 切换延迟合成实验扫描 $M$ | $M\in\{100, 200, \dots, 1000\}$ | RSM-LinUCB 在所有 $M$ 下遗憾最低，增长呈温和加性趋势，基线因 $\sqrt{MT}$ 耦合快速恶化 |
| 合成实验扫描 $R, S$ | $R, S\in\{10, 20, \dots, 100\}$ | RSM-LinUCB 对 $R, S$ 增大的鲁棒性显著强于基线，印证统计主项摆脱了对 $R, S$ 的多项式依赖 |
| 非短视规划 vs 短视基线 | Myopic LinUCB 对照 | 短视方法忽视动作对未来 $M$ 步记忆状态的塑形，在切换延迟与缓存任务中迅速产生线性或大幅偏高的遗憾 |
| KV 缓存扫描保留窗口 $M$ | $M\in\{30, 60, 90, 120, 150, 180\}$ | RSM-LinUCB 在全窗口范围内均值遗憾最低；$M$ 较大时因更多高价值前缀常驻，遗憾增速反而放缓 |
| 语义缓存扫描保留窗口 $M$ | $M\in\{10, 20, 24, 30, 40, 50\}$ | 在指数分布服务时长（倒数链接函数 $\mu(z)=1/(1-z)$）下，RSM-GLMUCB 全程优于 GLBM-SCB 与 GLB-OMD |

### 关键发现
- 记忆长度 $M$ 的代价本质上是加性的而非与 $\sqrt{T}$ 耦合：理论上下界共同证明了 $\Theta(dRS(M+1))$ 是识别需要特定历史才能激活的奖励坐标的固有探索代价，与后续 $\sigma d\sqrt{T}$ 统计估计误差相互独立。
- 自适应行列式触发相比固定分批优势巨大：在切换动作后必须连续重复 $M$ 步才产生非零奖励的硬实例上，固定分批方法频繁重置历史，而 RSM-LinUCB 将累计遗憾压低了 61% 以上。
- 在连续动作加性记忆（附录 C.3）以及高维离散缓存（$d=864$ 的 KV 缓存与 $d=65$ 的语义缓存）上，用结构化近似规划替代精确 Howard 策略迭代，既保证可计算性又保留了加性记忆优势。

## 亮点与洞察
- **跨范式的“学习-规划”解耦视角**：作者敏锐地看到 LBM 的转移已知且确定、仅奖励共享未知参数，于是用线性赌博机管统计估计、用 RL 的 Bellman 方程管长期记忆后果，既避免短视线性遗憾又避开表格 RL 的 $n^M$ 维度灾难。
- **极简而锋利的有限记忆值跨度引理**：任意两个初始记忆状态只要执行同一段 $M$ 步动作就会完全对齐，直接导出 $\operatorname{span}(J_q)\le 2RSM$；这一两行直觉与行列式加倍的 $O(d\log T)$ 回合数相乘，立刻将前人遗留的 $\sqrt{MT}$ 耦合斩断为加性 $dRSM$。
- **极小极大下界的硬实例构造**：构造出“必须连续选同一坐标方向 $M$ 轮才能看到非零奖励”的记忆矩阵，直观解释了为何探索 $d$ 个候选方向至少需要 $\Omega(dM)$ 轮、从而必然付出 $\Omega(dRSM)$ 的记忆代价，使上下界在所有关键参数上严丝合缝。
- **贴合真实系统接口的缓存建模**：将 LLM KV 缓存的软固定 TTL 和语义缓存的正确服务等待时长分别自然地映射为 LBM 与倒数链接 GLBM，且仅依赖聚合命中统计而非请求级日志，为在线学习与推理系统内存管理架起了可迁移的桥梁。

## 局限与展望
- **GLBM 曲率项仍存在上下界缺口**：Theorem 5.1 给出的曲率识别项 $\widetilde{O}(d^2\kappa v\rho^2\Delta_\mu)$ 依赖最坏情况逆斜率 $\kappa$，而 Theorem 5.2 的下界尚未证明该项是否必要，作者也明确将其列为后续开放问题。
- **精确 Bellman 规划的计算复杂度**：在一般无特殊结构的大规模记忆状态空间 $\mathcal{S}=\mathcal{A}^M$ 上，Howard 策略迭代无法直接扩展，实际落地依赖问题特有的近似规划器（如树背包 DP、排序或投影梯度上升），其中连续空间的周期梯度上升缺乏全局最优收敛保证。
- **已知且确定性的固定长度记忆假设**：理论要求记忆长度 $M$ 与矩阵映射 $A(\cdot)$ 完全先验已知且转移确定；现实系统中缓存驱逐策略（如 LRU/LFU）、请求到达波动或未知衰减窗口往往引入随机或未知记忆动态，扩展到未知或随机记忆转移是值得探索的方向。
- **数值汇报颗粒度有限**：正文与附录主要以曲线图和最低百分比降幅呈现结果，未列出各基线在不同 $M, R, S$ 下的精确数值表，不便直接做跨论文数值复用。

## 相关工作与启发
- **vs OFUL-memory（Clerici et al. 2023；Ann et al. 2026 改进版）**：二者把时间域切为固定长度批次，在每批开头选定整段周期动作并用前 $M$ 步清零历史，导致遗憾界出现 $T^{3/4}$ 或 $\sqrt{dMT}$ 耦合且统计项含多余的 $R, S$ 因子；本文用 Bellman 折扣规划替代固定分批、用行列式加倍替代预设批次边界，将记忆代价降为加性 $\widetilde{O}(dRSM)$ 且支持任意有界矩阵映射 $A(\cdot)$。
- **vs GLBM-SCB（Ann et al. 2026）**：GLBM-SCB 针对广义线性带记忆赌博机设计，包含一个在特征覆盖不足时可能无法停止的预热阶段 $\tau_w$，且其记忆项和曲率项均耦合 $M, T$；本文的 RSM-GLMUCB 通过嵌套似然比置信集与双信息矩阵稀有切换彻底省去预热阶段，将记忆项解耦为加性并去掉曲率项对 $M, T$ 的依赖。
- **vs UCRL2 等表格强化学习算法（Jaksch et al. 2010）**：直接把 $M$ 步历史当普通 MDP 状态求解会导致遗憾随 $M$ 指数增长 $n^{M+1/2}\sqrt{T}$；本文利用所有状态共享线性/广义线性奖励参数 $\theta^\star$ 以及转移已知的结构，彻底消除对动作集大小 $n$ 的依赖。
- **vs 经典外生非平稳赌博机（滑动窗口 / 遗忘因子 / 变点检测）**：外生方法假设环境参数独立于动作自行漂移，靠丢弃旧样本追踪变化；本文针对动作自身引发的内生非平稳性，保留全部历史观测估计不变的底层参数 $\theta^\star$，转而通过规划掌控状态演变。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在带记忆（广义）线性赌博机中打通赌博机估计与 RL Bellman 规划，给出加性记忆上界与匹配极小极大下界，解决了领域核心开放问题。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖切换延迟与加性记忆两类合成环境及 Mooncake KV 缓存、vCache 语义缓存两项真实 LLM 系统场景，但正文缺少汇总精确数值表格且未对比更多近似规划消融。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、定理与引理层层递进，从有限记忆值跨度到 Bellman 遗憾分解的直觉交代得极为透彻，附录工程细节详实。
- 价值: ⭐⭐⭐⭐⭐ 理论上确立了带记忆赌博机的极小极大最优阶，方法上为 LLM KV/语义缓存及内生非平稳在线决策提供了兼顾理论保证与结构化加速的通用范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)
- [\[ICLR 2027\] Optimal VC Dimension of Contrastive Learning With Margin](optimal_vc_dimension_of_contrastive_learning_with_margin.md)
- [\[ICML 2025\] Near Optimal Best Arm Identification for Clustered Bandits](../../ICML2025/learning_theory/near_optimal_best_arm_identification_for_clustered_bandits.md)
- [\[ICLR 2026\] A Near-Optimal Best-of-Both-Worlds Algorithm for Federated Bandits](../../ICLR2026/learning_theory/a_near-optimal_best-of-both-worlds_algorithm_for_federated_bandits.md)
- [\[ICLR 2027\] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity](arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi.md)

</div>

<!-- RELATED:END -->
