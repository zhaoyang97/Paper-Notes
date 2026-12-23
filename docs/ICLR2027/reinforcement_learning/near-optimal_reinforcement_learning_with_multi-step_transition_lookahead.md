---
title: >-
  [论文解读] Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead
description: >-
  [ICLR 2027][强化学习][转移前瞻] 本文证明了多步转移前瞻（$\ell \ge 2$）下的精确规划在任意固定折扣因子下均为 NP-hard，随后提出一种基于采样字典与在线反向归纳的两阶段随机多项式时间近似方案（RPTAS），并将其扩展至未知转移（遗憾界 $\widetilde{O}_\ell(\sqrt{|\mathcal{S}||\mathcal{A}|T/(1-\gamma)} + |\mathcal{S}|^2|\mathcal{A}|/(1-\gamma)^2)$）与带噪前瞻场景，在风电储能控制基准上显著超越 BOLA 与 MPC。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "转移前瞻"
  - "强化学习规划"
  - "随机多项式时间近似方案"
  - "遗憾最小化"
  - "噪声预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead

**会议**: ICLR 2027  
**arXiv**: [2609.11807](https://arxiv.org/abs/2609.11807)  
**OpenReview**: [https://openreview.net/forum?id=IfWqfjO4eJ](https://openreview.net/forum?id=IfWqfjO4eJ)  
**领域**: 强化学习  
**关键词**: 转移前瞻, 强化学习规划, 随机多项式时间近似方案, 遗憾最小化, 噪声预测  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/](https://papernotes.org/ICLR2027/reinforcement_learning/near-optimal_reinforcement_learning_with_multi-step_transition_lookahead/)  

## 一句话总结
本文证明了多步转移前瞻（$\ell \ge 2$）下的精确规划在任意固定折扣因子下均为 NP-hard，随后提出一种基于采样字典与在线反向归纳的两阶段随机多项式时间近似方案（RPTAS），并将其扩展至未知转移（遗憾界 $\widetilde{O}_\ell(\sqrt{|\mathcal{S}||\mathcal{A}|T/(1-\gamma)} + |\mathcal{S}|^2|\mathcal{A}|/(1-\gamma)^2)$）与带噪前瞻场景，在风电储能控制基准上显著超越 BOLA 与 MPC。

## 研究背景与动机
在经典平稳马尔可夫决策过程（MDP）中，智能体只能依据当前状态做决策；但在电网调度、协同导航、高保真世界模型等真实场景中，决策前往往能观测到未来若干步的状态转移预测，即 $\ell$ 步转移前瞻（transition look-ahead）。直观上，提前看见未来 $\ell$ 步的转移表能显著抬升最优回报，然而这一额外信息将增广状态空间膨胀为 $\mathcal{S} \times \Omega^\ell$（其中单步转移表空间 $|\Omega| = |\mathcal{S}|^{|\mathcal{S}||\mathcal{A}|}$）。此前 Pla et al. (2026a) 证明，当 $\ell \ge 2$ 时精确规划是 NP-hard 的；为绕开这一复杂度壁垒，Lu et al. (2025) 提出的 BOLA 退而采用「分块承诺」协议——观测一次 $\ell$ 步预测后连续执行整块动作再重新规划，从而把问题强行压回单步前瞻，却牺牲了滑动窗口下逐步修正决策的能力，存在严格次优性。

这一领域由此留有两个悬而未决的核心问题：其一，Pla et al. (2026a) 的 NP-hard 归约依赖折扣因子 $\gamma$ 指数级趋近于 1，导致尚不清楚难解性究竟源于超大有效视界 $(1-\gamma)^{-1}$ 还是多步前瞻本身；其二，若退一步只求近似最优，经典稀疏采样（Kearns et al., 2002）的复杂度仍随有效视界指数爆炸，而传统样本均值近似（SAA）既难以在固定 $\ell$ 下获得关于 $(1-\gamma)^{-1}$ 的多项式复杂度，又无法保证离线求出的策略对部署时遇到的任意未见前瞻窗口一致有效。

本文正面攻克这两个问题：先通过给等待动作赋精确保值奖励，证明对任意固定有理折扣因子 $\gamma \in (0,1)$ 精确规划仍为 NP-hard；继而抓住「前瞻窗口在 $\ell$ 步之后会被完全移出」的结构性质，在多项式时间内构造全局一致的近似最优策略。**核心 idea：离线用仅含多项式张采样转移表的有限字典构造代理 MDP 并运行值迭代，在线对任意实际观测到的 $\ell$ 步窗口做 $\ell$ 步反向归纳并直接衔接字典终端价值，在不枚举 $\Omega^\ell$ 的前提下实现对全体增广状态的一致 $\varepsilon V_{\max}$-近似。**

## 方法详解

### 整体框架
在 $\ell$ 步转移前瞻设定下，智能体于时刻 $t$ 观测当前状态 $s \in \mathcal{S}$ 与前瞻窗口 $c = (\theta_0, \ldots, \theta_{\ell-1}) \in \Omega^\ell$，目标是输出高回报动作 $\pi_D(s,c)$。本文的规划框架 RPTAS 将计算拆分为离线与在线两阶段，并在未知转移场景下由外层的倍增周期学习框架 RPTAS-Learn 驱动：离线阶段从转移表分布采样规模为 $N$ 的有限字典并在缩减后的代理状态空间 $\mathcal{D}_N = \mathcal{S} \times [N]^\ell$ 上执行 $K$ 轮值迭代；在线阶段针对任意实际观测窗口，利用「$\ell$ 步后旧窗口全部滑出」的特性执行 $\ell$ 步反向动态规划，将终端状态无缝接入离线价值表 $V^K$ 并贪心选出当前单步动作，随后随窗口滑动逐步重规划。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：MDP 模型或历史观测表<br/>与当前前瞻窗口"] --> B["经验模型与倍增周期更新<br/>未知转移时按 2^q 步重估"]
    B --> C["离线字典代理 MDP 值迭代<br/>采样 N 张转移表并在 S×[N]^l 迭代 K 轮"]
    C --> D["在线 l 步反向归纳衔接<br/>以 V^K 为终端价值倒推当前窗口 Q 值"]
    D -->|仅执行首步动作并滑动窗口| E["噪声前瞻后验核扩展<br/>确定性后继替换为贝叶斯后验均值"]
    E --> F["输出：一致近似最优动作<br/>或次线性遗憾在线策略"]
```

### 关键设计

**1. 固定折扣因子下的精确规划 NP-hard 归约：证明难解性不依赖超大有效视界**

在给出近似算法前，本文先排除了「$\gamma$ 远离 1 时存在精确多项式算法」的可能（Theorem 1）。作者沿用从正则图独立集经期望最大值子集问题（Mehta et al., 2020）到 $\ell$-DVDP 的归约：智能体在根节点 $s_0$ 可反复选择 $\mathsf{wait}$ 刷新随机候选顶点组，或选择 $\mathsf{go}$ 经延迟链进入选择状态 $s_1$ 并收获该组的最大收益。

此前 Pla et al. (2026a) 令 $\mathsf{wait}$ 奖励为 0，若 $\gamma$ 不指数级趋近 1，等待的折扣损耗会让智能体过早提交次优子集，导致归约失效。本文的关键改动是直接令阈值 $T := \gamma^{\ell+1} U$，并给 $\mathsf{wait}$ 赋予精确奖励 $b := (1-\gamma)T$，使得无限等待的价值恰好满足 $(1-\gamma)T + \gamma T = T$。如此一来，在 NO 实例中任何策略价值都不超过 $T$，而在 YES 实例中等待最优独立集出现可获得严格高于 $T$ 的收益，从而对任意固定有理 $\gamma \in (0,1)$ 与 $\ell \ge 2$ 确立了 NP-hard 性。

**2. 离线字典代理 MDP 值迭代：把指数级增广空间压到多项式规模**

精确枚举增广状态空间 $\mathcal{S} \times \Omega^\ell$ 需要 $|\mathcal{S}|^{1 + \ell|\mathcal{S}||\mathcal{A}|}$ 的代价，完全不可行。Algorithm 1（RPTAS-offline）的做法是独立同分布采样 $N$ 张转移表 $\Theta^1, \ldots, \Theta^N \sim L$ 构成经验分布 $\widehat{L}_N$，并把状态空间限制在仅由字典索引组成的有限代理空间 $\mathcal{D}_N = \mathcal{S} \times [N]^\ell$ 上，其中 $(s, i_0, \ldots, i_{\ell-1})$ 表示当前处于 $s$ 且未来 $\ell$ 步依次使用字典中的第 $i_0, \ldots, i_{\ell-1}$ 张表。在代理 MDP 中执行 $K$ 轮值迭代（从 $V^0 = 0$ 起）：

$$V^{k+1}(s, i_0, \ldots, i_{\ell-1}) \leftarrow \max_{a \in \mathcal{A}} \left\{ r(s,a) + \frac{\gamma}{N} \sum_{j=1}^N V^k\bigl(\Theta^{i_0}(s,a), i_1, \ldots, i_{\ell-1}, j\bigr) \right\}$$

为什么只需多项式规模的 $N$ 就能保证对所有窗口一致逼近？理论分析的核心洞察在于：函数类 $\mathcal{F} = \{\Theta \mapsto V_\ell^\star(u, \theta_{1:\ell-1}, \Theta)\}$ 的基数虽为 $|\mathcal{S}||\Omega|^{\ell-1}$，但其对数 $\log|\mathcal{F}| = (1 + (\ell-1)|\mathcal{S}||\mathcal{A}|)\log|\mathcal{S}|$ 是关于 $|\mathcal{S}|, |\mathcal{A}|$ 的多项式。结合 Hoeffding 不等式与一致界，取 $N = \widetilde{O}\bigl(\frac{\ell|\mathcal{S}||\mathcal{A}|}{\varepsilon^2(1-\gamma)^4}\bigr)$ 与 $K = \widetilde{O}\bigl(\frac{1}{1-\gamma}\bigr)$，即可保证经验固定点 $\widehat{V}^\star$ 与真实最优值 $V_\ell^\star$ 一致接近，且其在字典窗口上的限制恰好等于代理 MDP 的最优值 $V_N^\star$。同时，每轮迭代先预计算末位索引均值 $\mathrm{Mean}_v$，可将单轮复杂度从 $O(|\mathcal{S}||\mathcal{A}|N^{\ell+1})$ 降至 $O(|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$。

**3. 在线 $\ell$ 步反向归纳衔接：无损泛化到任意未见前瞻窗口**

部署时智能体实际观测到的前瞻窗口 $c = (\theta_0, \ldots, \theta_{\ell-1}) \in \Omega^\ell$ 几乎不可能恰好落在离线字典里，因此无法直接查表 $V^K$。Algorithm 2（RPTAS-online）利用了转移前瞻特有的滑窗结构：经过 $\ell$ 步转移后，当前观测窗口中的全部 $\ell$ 张表都会被移出，取而代之的新表均由经验分布 $\widehat{L}_N$ 生成，此时增广状态必然落回字典空间 $\mathcal{D}_N$。

于是算法以 $U_{\ell,c}^{V^K}(u, i_0, \ldots, i_{\ell-1}) := V^K(u, i_0, \ldots, i_{\ell-1})$ 为终端边界，从 $m = \ell-1$ 倒推至 $m = 1$ 求解一个 $\ell$ 步闭环动态规划：

$$U_{m,c}^{V^K}(u, i_0, \ldots, i_{m-1}) := \max_{a \in \mathcal{A}} \left\{ r(u,a) + \frac{\gamma}{N} \sum_{i_m=1}^N U_{m+1,c}^{V^K}\bigl(\theta_m(u,a), i_0, \ldots, i_m\bigr) \right\}$$

最后一步结合 $\theta_0$ 计算根节点各动作的代理 Q 值 $\widetilde{Q}_{V^K}(s,c,a)$ 并只执行最优首步动作，下一时刻随窗口滑动重新调用该过程。该设计的精妙之处在于：首先，每层最大化都条件于该步已揭示的新表，真正刻画了未来自适应重规划（闭环），而非像 BOLA 那样提前锁死开环动作块；其次，若终端传入精确代理值 $V_N^\star$，反向归纳所得动作得分与全空间经验最优动作值 $\widehat{Q}^\star(s,c,a)$ 严格相等（Lemma 7），且终端迭代误差会按 $\gamma^\ell$ 衰减，从而在固定 $\ell$ 下以多项式查询代价 $O(\ell|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$ 实现全体 $(s,c) \in \mathcal{S} \times \Omega^\ell$ 上的一致 $\varepsilon V_{\max}$-近似（Theorem 2）。

**4. 经验模型与倍增周期更新：面向未知转移的免探索遗憾最小化**

当真实转移核 $P$ 未知时，Algorithm 3（RPTAS-Learn）观察到完美前瞻的一个关键结构红利：每时刻揭示的完整转移表 $\Theta_t$ 会为**所有**状态-动作对 $(s,a)$ 同时提供一个独立样本（无论该对是否被访问），因此学习 $P$ 无需主动探索。算法仅在倍增时刻 $M \in \{1, 2, 4, \ldots\}$ 利用此前全部历史表构造经验转移核 $\widehat{P}_M$ 及其乘积分布 $\widehat{L}_M = \bigotimes_{s,a}\widehat{P}_M(\cdot \mid s,a)$，再调用 RPTAS-offline 重建规模为 $N_M = \lceil M/(1-\gamma)^3 \rceil$、迭代 $K_M = \lceil \frac{1}{1-\gamma}\log\frac{M^2}{1-\gamma} \rceil$ 的字典规划器，周期内策略保持不变，全程仅需 $O(\log T)$ 次重算。

在 $\gamma$-遗憾 $\operatorname{Reg}(T) := \sum_{t=0}^{T-1}[(1-\gamma)V_\ell^\star(X_t) - r_t]$ 下，分析的主要难点在于 $\widehat{L}_M$ 是各行经验分布的乘积而非完整表的经验分布。作者通过对各行样本独立重配对导出 Bernstein 型方差界、结合乘积分布 KL 散度与折扣方差吸收论证（Theorem 3），得到与经典折扣 RL 主项量级相当的高概率遗憾界 $\widetilde{O}_\ell\bigl(\sqrt{\frac{|\mathcal{S}||\mathcal{A}|T}{1-\gamma}} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{(1-\gamma)^2}\bigr)$。

**5. 噪声前瞻后验核扩展：从完美预测走向现实带噪预测**

真实应用中的预测往往带有噪声。附录 C 在局部噪声信道模型 $I(\cdot \mid s,a,s')$ 下扩展了全部算法：在规划阶段，只需将离线迭代与在线反向归纳中的确定性后继 $\theta(s,a)$ 全部替换为条件于噪声观测的后验转移均值 $\sum_{s'} \widetilde{P}(s' \mid s,a,\widetilde{\theta}(s,a))(\cdot)$，即可保持相同的 $\varepsilon V_{\max}$-近似保证（Theorem 4），计算量仅增加一个 $|\mathcal{S}|$ 因子。在未知动态且带噪前瞻的在线学习中，由于不再能直接观测真实转移表，作者构造基于访问计数 $n_M(s,a,z)$ 的乐观探索奖励并配合双条件倍增更新，进一步证明了 $\widetilde{O}_\ell\bigl(\frac{\sqrt{|\mathcal{S}|^3|\mathcal{A}|T}}{1-\gamma} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{1-\gamma}\bigr)$ 的次线性遗憾界（Theorem 5）。

## 实验关键数据

### 主实验
论文在 Lu et al. (2025) 的风电储能控制基准上评估了噪声前瞻下的 RPTAS：环境包含 $2{,}100$ 个状态（100 个离散电价-风电偏差外生状态 $\times$ 21 个电池荷电状态）、9 个充放电动作、折扣因子 $\gamma = 0.95$，评估期 $T = 3{,}000$ 步（初始电量 5 kWh），预测相对噪声 $\sigma \in \{0, 0.05, \ldots, 1.0\}$（10 个公共随机种子，报告相对无预测基线的累计成本降幅 $\mathrm{CR}_A = C_{\mathrm{NP}} - C_A$）。原论文结果以折线图（Figure 1）呈现，未提供逐点数值表；下表汇总各方法的核心配置与实证表现结论，具体曲线数值请以原文 Figure 1 为准。

| 控制器 | 前瞻利用方式 | 终端价值建模 | 预测处理 | 核心实证对比（$\ell \in \{1,2,3\}$，10 种子均值） |
|---|---|---|---|---|
| **RPTAS（本文）** | 每步滑动重规划（闭环） | 字典索引价值表 $V^K$（$N=8$） | 贝叶斯后验核（4,000 历史原子） | 在各前瞻深度与噪声水平下实现最高成本降幅，显著优于既有算法 |
| **BOLA-Bayes** | 分块承诺 $\ell+1$ 步动作 | 仅依赖物理状态的 $J_{\ell,\sigma}(e,x)$（$N_2=8$） | 同上贝叶斯后验核 | 与 RPTAS 共享相同后验信息，但受限于分块承诺与非窗口条件终端值，表现明显落后 |
| **MPC** | 每步滑动重规划（闭环） | 零终端价值 | 确定性等价点预测 | 通过每步重规划隔离出分块承诺的损失，但缺少窗口外终端价值估计，仍显著弱于 RPTAS |
| **BOLA** | 分块承诺 $\ell+1$ 步动作 | 零终端价值 | 确定性等价点预测 | Lu et al. (2025) 原始风电控制器，在高噪声下退化最明显 |
| **Classical MDP ($\ell=0$)** | 无前瞻 | 标准值迭代（基于 $\widehat{P}_{\mathrm{exo}}$） | 无预测 | 红色虚线基准，用于区分正确外生转移建模与静态无预测基线（灰色零线） |

### 理论复杂度与遗憾分析对比
由于本文属于理论主导并辅以单基准数值验证的工作，未设置模块化消融表；下表汇总本文核心理论保证与代表性基线/扩展场景的复杂度对比：

| 设定 / 方法 | 目标保证 | 计算 / 存储复杂度（固定 $\ell$） | 样本 / 遗憾界 |
|---|---|---|---|
| **精确规划（Theorem 1）** | 精确最优（任意固定有理 $\gamma \in (0,1), \ell \ge 2$） | NP-hard（增广空间 $|\mathcal{S}||\mathcal{S}|^{\ell|\mathcal{S}||\mathcal{A}|}$） | — |
| **稀疏采样（Kearns et al., 2002）** | 近似最优 | 随 $(1-\gamma)^{-1}$ 指数增长 | — |
| **RPTAS 完美前瞻（Theorem 2）** | 一致 $\varepsilon V_{\max}$-最优（全 $\mathcal{S} \times \Omega^\ell$） | 预处理 $O(K|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$，单步查询 $O(\ell|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$，均为多项式 | $N = \widetilde{O}\bigl(\frac{\ell|\mathcal{S}||\mathcal{A}|}{\varepsilon^2(1-\gamma)^4}\bigr)$ |
| **RPTAS 噪声前瞻（Theorem 4）** | 一致 $\varepsilon V_{\max}$-最优（相对最优噪声策略） | 预处理与查询均多一个 $|\mathcal{S}|$ 因子，存储不变 | $N$ 与完美前瞻同阶 |
| **RPTAS-Learn 完美前瞻（Theorem 3）** | 未知转移 $\gamma$-遗憾 | 仅 $O(\log T)$ 次倍增更新，更新与查询均为多项式 | $\widetilde{O}_\ell\bigl(\sqrt{\frac{|\mathcal{S}||\mathcal{A}|T}{1-\gamma}} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{(1-\gamma)^2}\bigr)$ |
| **乐观字典学习·噪声前瞻（Theorem 5）** | 未知转移与未知噪声信道 $\gamma$-遗憾 | 按 $t$ 与上下文计数双条件倍增更新，多项式代价 | $\widetilde{O}_\ell\bigl(\frac{\sqrt{|\mathcal{S}|^3|\mathcal{A}|T}}{1-\gamma} + \frac{|\mathcal{S}|^2|\mathcal{A}|}{1-\gamma}\bigr)$ |

### 关键发现
- **每步重规划与窗口外终端价值缺一不可**：MPC 相对 BOLA 隔离了「取消分块承诺、改为每步重规划」的收益，而 RPTAS 相对 MPC 的显著优势证明，仅靠有限视界重规划仍不足够——必须通过字典价值函数对预测窗口之后的长期价值进行精确衔接。
- **极小字典规模在实践中即可奏效**：尽管最坏情况理论界要求 $N = \widetilde{O}(\ell|\mathcal{S}||\mathcal{A}| / (\varepsilon^2(1-\gamma)^4))$，但在 2,100 状态的风电储能基准上，仅取 $N = 8$ 个后验核字典样本并配合固定种子，RPTAS 就已大幅超越 BOLA-Bayes 和 MPC。
- **贝叶斯后验核有效缓解预测噪声**：随着噪声水平 $\sigma$ 从 $0$ 升至 $1.0$，基于确定性等价点预测的方法容易被误差误导，而基于历史原子构造后验核的 RPTAS 能将高噪声预测平滑退化回先验动态，保持更稳健的成本降幅。

## 亮点与洞察
- **用「$\ell$ 步滑窗清零」打通离线有限字典与在线任意窗口**：离线仅在 $\mathcal{S} \times [N]^\ell$ 求解代理 MDP，在线靠 $\ell$ 步反向归纳把任意未见观测窗口平滑映射到字典终端价值，这一设计既绕开了 $\Omega^\ell$ 的组合爆炸，又严格等价于全空间经验 Bellman 固定点（Lemma 7）。
- **函数类基数取对数破局指数级增广空间**：虽然转移表空间 $|\Omega| = |\mathcal{S}|^{|\mathcal{S}||\mathcal{A}|}$ 是指数级的，但统一集中界只依赖 $\log|\mathcal{F}| = O(\ell|\mathcal{S}||\mathcal{A}|\log|\mathcal{S}|)$，使字典大小 $N$ 保持多项式级，这是整个 RPTAS 成立的数学支点。
- **精准保值等待奖励简化固定折扣硬度证明**：令 $r(s_0, \mathsf{wait}) = (1-\gamma)\gamma^{\ell+1}U$ 使等待动作不产生额外折扣损耗，用极简构造彻底消除 Pla et al. (2026a) 对 $\gamma \to 1$ 的依赖，这一技巧可迁移到其他折扣 MDP 复杂度下界证明中。
- **可迁移至世界模型与预测增强控制**：字典终端价值 + 有限步闭环反向规划的范式天然契合「短期高置信预测 + 长期值函数引导」的架构，可直接启发结合学习世界模型的模型预测控制（MPC）与预测增强决策算法。

## 局限与展望
- **对前瞻深度 $\ell$ 仍呈指数依赖**：离线存储 $O(|\mathcal{S}|N^\ell)$ 与在线查询 $O(\ell|\mathcal{S}|(|\mathcal{A}|+1)N^\ell)$ 仅在 $\ell$ 固定时为多项式；当 $\ell$ 较大时，$N^\ell$ 的指数开销会迅速成为瓶颈。
- **表格型设定与局部独立噪声假设**：理论保证局限于有限表格 MDP、各状态-动作对独立转移表以及跨时间/跨条目独立的局部噪声信道，尚未覆盖连续高维状态、时间相关或存在系统偏差的现实预测器。
- **实验广度与方差统计有限**：数值实验仅在单个风电储能基准（$\ell \le 3$）上开展，正文未给出关键数值表或字典大小 $N$ 的敏感性消融，且误差带仅反映 10 个预测噪声种子的方差，未计入离线字典采样本身的随机性（固定 seed 0）。
- **后续改进方向**：可探索结合函数逼近或低秩结构压缩字典索引空间 $[N]^\ell$，以缓解对 $\ell$ 的指数依赖；并将理论推广至带时序相关误差与部分可观测的连续世界模型预测。

## 相关工作与启发
- **vs Pla et al. (2026a)**：前作证明了 $\ell \ge 2$ 时完美转移前瞻精确规划是 NP-hard 的，但依赖 $\gamma$ 指数趋近于 1 且未给出有效近似算法；本文将其硬度强化至任意固定有理 $\gamma \in (0,1)$，同时给出了固定 $\ell$ 下的首个 RPTAS 与在线遗憾算法。
- **vs BOLA / BOLA-Bayes (Lu et al., 2025)**：BOLA 通过「观测一次、执行整块 $\ell+1$ 步动作」强行退化为单步前瞻以规避计算难题，且终端价值仅条件于物理状态；本文保留真正的每步滑动窗口闭环重规划，并用字典窗口索引的终端价值表完整利用前瞻信息，在对方提出的风电基准上取得显著优势。
- **vs Sparse Sampling (Kearns et al., 2002)**：稀疏采样同样用采样树近似规划，但其复杂度随有效视界 $(1-\gamma)^{-1}$ 指数增长；本文通过离线值迭代汇总长期回报，使复杂度仅关于 $(1-\gamma)^{-1}$ 呈多项式依赖（代价是关于前瞻深度 $\ell$ 呈指数依赖）。
- **vs Algorithms with Predictions / Exogenous MDPs (Li et al., 2024; Pla et al., 2026b)**：外生上下文与预测增强控制多关注单步揭示或特定线性系统；本文在一般表格 MDP 中系统刻画了多步转移前瞻的计算复杂性与统计学习极限。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 同时彻底澄清固定折扣下的 NP-hard 边界，并首创「离线字典代理 MDP + 在线 $\ell$ 步反向归纳」的 RPTAS，理论框架干净优雅。
- 实验充分度: ⭐⭐⭐☆☆ 在风电储能基准上与 BOLA-Bayes/MPC 对比清晰且设计严谨，但仅覆盖单一环境、未提供数值表及 $N$ 的消融实验。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、复杂度边界、核心引理直觉与附录证明层次分明，从完美前瞻到未知动态与噪声前瞻层层递进。
- 价值: ⭐⭐⭐⭐☆ 为预测增强强化学习与多步前瞻规划奠定了坚实的算法与理论基石，对世界模型驱动的滚动规划具有直接方法论启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Near-Optimal Second-Order Guarantees for Model-Based Adversarial Imitation Learning](../../ICLR2026/reinforcement_learning/near-optimal_second-order_guarantees_for_model-based_adversarial_imitation_learn.md)
- [\[ICLR 2027\] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)
- [\[NeurIPS 2025\] Near-Optimal Quantum Algorithms for Computing (Coarse) Correlated Equilibria of General-Sum Games](../../NeurIPS2025/reinforcement_learning/near-optimal_quantum_algorithms_for_computing_coarse_correlated_equilibria_of_ge.md)
- [\[NeurIPS 2025\] A Near-optimal, Scalable and Parallelizable Framework for Stochastic Bandits Robust to Adversarial Corruptions and Beyond](../../NeurIPS2025/reinforcement_learning/a_nearoptimal_scalable_and_parallelizable_framework_for_stoc.md)
- [\[ICLR 2027\] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm](learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_.md)

</div>

<!-- RELATED:END -->
