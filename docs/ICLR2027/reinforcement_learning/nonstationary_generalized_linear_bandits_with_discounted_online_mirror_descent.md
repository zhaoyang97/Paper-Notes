---
title: >-
  [论文解读] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent
description: >-
  [ICLR 2027][强化学习][非平稳广义线性老虎机] 本文提出面向非平稳广义线性老虎机（GLB）的折扣在线镜像下降算法 DOMD-GLB，首次在每轮仅需 $\mathcal{O}(d^3)$ 计算与 $\mathcal{O}(d^2)$ 内存（与轮次 $t$ 无关）的单遍更新下，在漂移与分段平稳环境中分别达到 $\widetilde{\mathcal{O}}(c_{\mu}^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ 与 $\widetilde{\mathcal{O}}(c_{\mu}^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ 动态遗憾界。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "非平稳广义线性老虎机"
  - "折扣在线镜像下降"
  - "动态遗憾界"
  - "置信集"
  - "常数时间更新"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent

**会议**: ICLR 2027  
**arXiv**: [2605.25590](https://arxiv.org/abs/2605.25590)  
**OpenReview**: [https://openreview.net/forum?id=qw8TdVXsvc](https://openreview.net/forum?id=qw8TdVXsvc)  
**领域**: 强化学习  
**关键词**: 非平稳广义线性老虎机, 折扣在线镜像下降, 动态遗憾界, 置信集, 常数时间更新  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/](https://papernotes.org/ICLR2027/reinforcement_learning/nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent/)  

## 一句话总结
本文提出面向非平稳广义线性老虎机（GLB）的折扣在线镜像下降算法 DOMD-GLB，首次在每轮仅需 $\mathcal{O}(d^3)$ 计算与 $\mathcal{O}(d^2)$ 内存（与轮次 $t$ 无关）的单遍更新下，在漂移与分段平稳环境中分别达到 $\widetilde{\mathcal{O}}(c_{\mu}^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ 与 $\widetilde{\mathcal{O}}(c_{\mu}^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ 动态遗憾界。

## 研究背景与动机
非平稳广义线性老虎机（Nonstationary GLB）用于刻画奖励均值通过非线性连接函数 $\mu(x_t^\top \theta_t^\star)$ 决定、且潜在参数 $\theta_t^\star$ 与可行动作集 $\mathcal{X}_t$ 均随时间演化的序贯决策问题，涵盖线性、伯努利与二项奖励等推荐系统与动态定价场景。现有方法几乎全部建立在极大似然估计（MLE）之上，通过滑动窗口、重启（如 RestartGLB、MASTER + GLM-UCB）或指数加权/折扣（如 D-GLUCB、BVD-GLM-UCB、SC-D-GLUCB、SCB-WeightUCB）应对环境变化。然而，MLE 需要在每一轮重新访问并优化历史观测，导致每轮计算与存储开销随时间 $t$、窗口长度 $\tau = \mathcal{O}(T^{2/3})$ 或重启周期增长；更棘手的是，多篇代表工作还依赖难以在多项式时间内求解的非凸投影步骤。

另一方面，平稳 GLB 领域的最新进展（如 GLB-OMD）表明，在线镜像下降（OMD）能以单遍更新实现与时间 $t$ 无关的常数开销，同时保持与最优 MLE 相当的统计精度。但把平稳 OMD 直接搬到非平稳折扣场景面临三重本质障碍：其一，平稳场景下累加的海森矩阵不再适用于需要遗忘过期曲率的折扣递推，必须重新构造与之匹配的预更新折扣几何；其二，平稳 OMD 依赖混合损失（mix-loss）构造非负上鞅并套用 Ville 不等式得到任意时刻集中界，而折扣递推 $S_{t+1} = \gamma S_t + Z_t$ 破坏了上鞅性质，令原有集中分析彻底失效；其三，由于参考参数 $\theta_t^\star$ 随时间变化，DOMD 分析中会出现发生在损失空间中的额外漂移项 $\ell_s(\theta_t^\star) - \ell_s(\theta_s^\star)$，无法像加权 MLE 那样直接拆成显式参数偏差。

本文针对上述统计效率与计算效率的脱节，设计了一套原生面向遗忘机制的折扣在线镜像下降框架与配套理论工具。**核心 idea：用按轮老化的预更新折扣曲率矩阵 $A_t$ 定义单遍二次代理 OMD 更新，以 $\mathcal{O}(1)$（关于 $t$）开销替代全局加权 MLE 与非凸投影，并通过固定时刻条件 Jensen 集中界与损失空间漂移分析建立无 $1/c_\mu$ 显式依赖的置信半径。**

## 方法详解

### 整体框架
DOMD-GLB 在每一轮 $t \in [T]$ 仅维护当前参数估计 $\theta_t \in \Theta$ 与折扣曲率矩阵 $H_t \in \mathbb{R}^{d \times d}$，不保存任何历史样本。每轮开始时，算法先将上一轮的曲率矩阵按折扣因子 $\gamma$ 老化一步得到预更新矩阵 $A_t$，再结合不含 $1/c_\mu$ 因子且无需漂移预算先验的 UCB 准则选择动作 $x_t$；观测奖励 $r_t$ 后，以当前负对数似然的局部二次代理在 $A_t$ 几何下做单步凸优化更新 $\theta_{t+1}$，并用新估计处的二阶曲率递推得到 $H_{t+1}$。整套流程无需针对漂移或分段平稳环境切换算法结构，并由折扣混合损失与损失空间漂移分析提供高概率置信集保障。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["当前状态 (θ_t, H_t)<br/>与时变动作集 X_t"] --> A["预更新折扣曲率矩阵<br/>A_t = γH_t + (1-γ)λI_d"]
    A --> B["无漂移先验的 UCB 动作选择<br/>选出最优探索-利用动作 x_t"]
    B -->|观测奖励 r_t| C["二阶局部代理 DOMD 更新<br/>单步凸优化得 θ_{t+1} 与 H_{t+1}"]
    C --> D["折扣混合损失与损失空间漂移分析<br/>认证 θ_{t+1}^* ∈ C_{t+1}(δ) 并校准 β_{t+1}(δ)"]
    D -->|进入下一轮 t+1| In
```

### 关键设计

**1. 预更新折扣曲率矩阵：为单遍更新构造正确的指数遗忘几何**

在平稳 OMD 中，历史二阶曲率直接累加，所有过往观测对局部几何权重相同；但在非平稳环境下，旧样本对应过时参数，必须随时间指数衰减。本文维护的后更新折扣曲率矩阵为 $H_t = \lambda I_d + \sum_{s=1}^{t-1} \gamma^{t-1-s} \nabla^2 \ell_s(\theta_{s+1})$，并在第 $t$ 轮更新前先构造预更新矩阵：

$$A_t := \gamma H_t + (1 - \gamma)\lambda I_d = \lambda I_d + \sum_{s=1}^{t-1} \gamma^{t-s} \nabla^2 \ell_s(\theta_{s+1})$$

使用 $A_t$ 而非 $H_t$ 作为近端正则几何是折扣场景的关键细节：它保证第 $s$ 轮的历史曲率在进入第 $t$ 轮更新时恰好携带 $\gamma^{t-s}$ 而非 $\gamma^{t-1-s}$ 的权重，同时保留了满秩正则项 $\lambda I_d$。更新完参数后，算法只需一步秩一更新 $H_{t+1} = A_t + \nabla^2 \ell_t(\theta_{t+1})$ 即可推进曲率矩阵，使整个估计器完全递归化。

**2. 无漂移先验的 UCB 动作选择：兼顾可实现性与无 $1/c_\mu$ 爆炸的探索奖励**

理论推导出的完整置信集 $\mathcal{C}_t(\delta) = \{\theta \in \mathbb{R}^d : \|\theta - \theta_t\|_{H_t} \le \beta_t(\delta) + \iota \mathcal{V}_t\}$ 包含未知的非平稳漂移项 $\mathcal{V}_t$，若直接对整个置信集执行标准乐观探索（OFU）则无法实现。DOMD-GLB 因此采用只依赖可计算统计半径 $\beta_t(\delta)$ 的 UCB 规则：

$$x_t \in \mathop{\mathrm{argmax}}_{x \in \mathcal{X}_t} \left\{ x^\top \theta_t + \beta_t(\delta)\|x\|_{H_t^{-1}} \right\}$$

其中 $\beta_t(\delta)$ 不含可能随参数范数上界 $S$ 指数级放大的 $1/c_\mu$ 因子，避免了类似 SCB-PW-WeightUCB 因探索奖励含 $c_\mu^{-1/2}$ 而导致的过度保守行为；未知的漂移项 $\iota \mathcal{V}_t$ 则仅进入遗憾分析而非算法执行，使同一规则无需区分环境属于渐变漂移还是分段突变即可直接运行。

**3. 二阶局部代理 DOMD 更新：以常数开销替代全局加权 MLE 与非凸投影**

针对传统折扣 MLE 每轮重扫历史数据且常需非凸投影的痛点，算法对当前轮负对数似然 $\ell_t(\theta) = (m(x_t^\top \theta) - r_t x_t^\top \theta)/g(\tau)$ 构造保留二阶曲率的局部二次代理 $\widetilde{\ell}_t(\theta)$，并在参数球 $\Theta = \{\theta : \|\theta\|_2 \le S\}$ 上求解单步带约束凸二次规划：

$$\theta_{t+1} \in \mathop{\mathrm{argmin}}_{\theta \in \Theta} \left\{ \langle \nabla \ell_t(\theta_t), \theta - \theta_t \rangle + \frac{1}{2}\|\theta - \theta_t\|_{\nabla^2 \ell_t(\theta_t) + \eta^{-1} A_t}^2 \right\}, \quad \eta := 1 + RS$$

相较于纯一阶线性化，保留当前海森项 $\nabla^2 \ell_t(\theta_t)$ 能准确捕捉 GLM 的局部非线性曲率（在有界奖励 $[0, R]$ 下自动满足自协调性 $|\mu''(z)| \le R\mu'(z)$）；相较于全局加权 MLE，该步仅依赖当前样本与 $(\theta_t, H_t)$，每轮仅需 $\mathcal{O}(d^3)$ 计算与 $\mathcal{O}(d^2)$ 内存，彻底消除了对时间 $t$ 的依赖与非凸投影瓶颈。

**4. 折扣混合损失与损失空间漂移分析：打通非平稳 DOMD 置信界证明**

为证明定理 5 的高概率置信集 $\Pr[\forall t \ge 2, \theta_t^\star \in \mathcal{C}_t(\delta)] \ge 1-\delta$，作者首先将 $\|\theta_t - \theta_t^\star\|_{H_t}^2$ 归约为折扣逆遗憾，并在引入高斯先验混合损失 $m_s(\Pi_s)$（$\Pi_s = \mathcal{N}(\theta_s, \alpha A_s^{-1})$，$\alpha = 3\eta/2$）后将其拆为三项：集中项、混合损失间隔项与损失漂移项。针对集中项因折扣递推不再构成上鞅的问题，作者固定时刻 $t$，利用权值 $w_{s,t} = \gamma^{t-1-s} \in (0,1]$ 的凹性与条件 Jensen 不等式证明 $\mathbb{E}[e^{\sum_{s=1}^{t-1} w_{s,t} Z_s}] \le 1$，再结合 Markov 不等式与按 $\delta_t = 6\delta/(\pi^2 t^2)$ 对 $t$ 取并集界，绕过了 Ville 不等式的失效。针对损失漂移项 $\sum_{s=1}^{t-1} \gamma^{t-1-s}(\ell_s(\theta_t^\star) - \ell_s(\theta_s^\star))$，作者在损失空间将其拆为光滑性控制的确定性部分与外生漂移下可预测的随机噪声部分，经折扣 Hoeffding-Chernoff 界与 Young 不等式统一收束到折扣变化量 $\mathcal{V}_t = \sum_{p=1}^{t-1} \gamma^{(t-1-p)/2}\sqrt{(1-\gamma^p)/(1-\gamma)}\|\theta_{p+1}^\star - \theta_p^\star\|_2$，从而在不引入 $1/c_\mu$ 的情况下完成置信界刻画。

### 损失函数 / 训练策略
单轮损失为规范指数族负对数似然 $\ell_t(\theta) = (m(x_t^\top \theta) - r_t x_t^\top \theta)/g(\tau)$，其中 $\mu(z) = m'(z)$ 满足 $c_\mu \le \mu'(z) \le k_\mu$，奖励满足 $r_t \in [0, R]$，动作满足 $\|x\|_2 \le 1$。关键超参数按理论设定：步长参数 $\eta = 1 + RS$，混合损失协方差缩放 $\alpha = 3\eta/2$，正则化系数 $\lambda = \max\{6\eta R k_\mu S / g(\tau),\, 32\alpha d R^2 / 7,\, c_\mu / g(\tau)\}$。为确保折扣因子 $\gamma$ 在任意非平稳强度下均满足可行区间 $\gamma \in [1/T, 1)$，本文显式引入截断（clipped）调参：漂移环境下取 $\gamma = 1 - \min\{1 - 1/T, \max\{1/T, \sqrt{\sqrt{k_\mu} P_T / (dT)}\}\}$；分段平稳环境下取 $\gamma = 1 - \min\{1 - 1/T, \max\{1/T, (\Gamma_T \sqrt{c_\mu} / (k_\mu d T))^{2/3}\}\}$。

## 实验关键数据

### 主实验
下表汇总论文表 1 中 DOMD-GLB 与主流非平稳 GLB 方法的理论动态遗憾、每轮计算量及内存复杂度对比（仅报告对 $t$ 的依赖；SC 表示额外假设自协调性，Varying 表示支持时变动作集，Fixed 表示固定动作集，Fixed$^*$ 表示原结果针对固定动作集但分析可直接推广至时变动作集）：

| 环境 | 方法 | 算法类型 | 核心假设 | 动态遗憾界 | 每轮计算量 | 内存开销 |
|------|------|----------|----------|------------|------------|----------|
| 漂移 | RestartGLB (Zhao et al., 2020) | Restart + MLE | Sub-Gaussian + Fixed$^*$ | $\widetilde{\mathcal{O}}(c_\mu^{-1}d^{2/3}P_T^{1/3}T^{2/3})^\ddagger$ | $\mathcal{O}(T^{2/3})$ | $\mathcal{O}(T^{2/3})$ |
| 漂移 | BVD-GLM-UCB (Faury et al., 2021) | Discount + MLE | Bounded + Varying | $\widetilde{\mathcal{O}}(c_\mu^{-1}d^{9/10}P_T^{1/5}T^{4/5})$ | 无多项式时间保证 | $\mathcal{O}(t)$ |
| 漂移 | MASTER + GLM-UCB (Wei & Luo, 2021) | Restart + MLE | Bounded + Fixed | $\widetilde{\mathcal{O}}(c_\mu^{-1}d P_T^{1/3}T^{2/3})$ | 无多项式时间保证 | $\mathcal{O}(t\log t)$ |
| 漂移 | GLB-WeightUCB (Wang et al., 2023) | Discount + MLE | Sub-Gaussian + Fixed$^*$ | $\widetilde{\mathcal{O}}(c_\mu^{-3/4}d^{3/4}P_T^{1/4}T^{3/4})$ | 无多项式时间保证 | $\mathcal{O}(t)$ |
| 漂移 | SCB-WeightUCB (Wang et al., 2023) | Discount + MLE | Bounded + SC + Fixed$^*$ | $\widetilde{\mathcal{O}}(c_\mu^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ | 无多项式时间保证 | $\mathcal{O}(t)$ |
| 漂移 | **DOMD-GLB (本文, 定理 6)** | **Discount + OMD** | **Bounded + Varying** | **$\widetilde{\mathcal{O}}(c_\mu^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$** | **$\mathcal{O}(1)$** | **$\mathcal{O}(1)$** |
| 分段平稳 | D-GLUCB (Russac et al., 2020) | Discount + MLE | Bounded + Varying | $\widetilde{\mathcal{O}}(c_\mu^{-1}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ | 无多项式时间保证 | $\mathcal{O}(t)$ |
| 分段平稳 | MASTER + GLM-UCB (Wei & Luo, 2021) | Restart + MLE | Bounded + Fixed | $\widetilde{\mathcal{O}}(c_\mu^{-1}d\sqrt{\Gamma_T T})$ | 无多项式时间保证 | $\mathcal{O}(t\log t)$ |
| 分段平稳 | SC-D-GLUCB (Russac et al., 2021) | Discount + MLE | Bounded + SC + Varying | $\widetilde{\mathcal{O}}(c_\mu^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ | $\mathcal{O}(t)$ | $\mathcal{O}(t)$ |
| 分段平稳 | SCB-PW-WeightUCB (Wang et al., 2023) | Discount + MLE | Bounded + SC + Fixed$^*$ | $\widetilde{\mathcal{O}}(d^{2/3}\Gamma_T^{1/3}T^{2/3})$ | 无多项式时间保证 | $\mathcal{O}(t)$ |
| 分段平稳 | **DOMD-GLB (本文, 定理 7)** | **Discount + OMD** | **Bounded + Varying** | **$\widetilde{\mathcal{O}}(c_\mu^{-1/3}d^{2/3}\Gamma_T^{1/3}T^{2/3})$** | **$\mathcal{O}(1)$** | **$\mathcal{O}(1)$** |

> 注：$\ddagger$ 表示 RestartGLB 原分析存在技术缺陷，后续修正（Zhao & Zhang, 2021）仅在线性老虎机下给出 $\widetilde{\mathcal{O}}(d^{7/8}P_T^{1/4}T^{3/4})$，尚未给出修正后的 GLB 保证。

### 消融实验
原文第 5 节通过伯努利逻辑老虎机（$T=5000, d=5, N=30$，20 个随机种子，所有方法理论置信半径统一缩放 $1/5$）在 $S \in \{1.0, 3.0\}$ 下对比累计动态遗憾与每轮耗时（原文以图 1 曲线呈现，未附原始数值表），同时在定理 6 与定理 7 中给出了显式截断 $\gamma$ 后的三区间遗憾行为分析：

| 分析维度 | 配置 / 区间 | 理论或实验表现 | 说明 |
|----------|-------------|----------------|------|
| 漂移数值实验（图 1） | $\theta_t^\star$ 沿半径 $S \in \{1.0, 3.0\}$ 圆周旋转一周（$P_T \le 2S\pi$） | DOMD-GLB 累计遗憾最低，且每轮耗时恒定 | 对比 GLB-OMD、RestartGLB、MASTER+GLM-UCB、BVD-GLM-UCB、SCB-WeightUCB；非凸投影基线用投影梯度下降近似 |
| 分段平稳数值实验（图 1） | $t = T/2$ 处发生一次符号翻转 $\theta \leftarrow -\theta$（$\Gamma_T = 1$） | DOMD-GLB 累计遗憾与耗时均优于所有基线 | 对比 GLB-OMD、D-GLUCB、MASTER+GLM-UCB、SC-D-GLUCB、SCB-PW-WeightUCB |
| 漂移三区间遗憾（定理 6） | 小 / 中 / 大 $P_T$ 区间 | $\widetilde{\mathcal{O}}(\frac{k_\mu}{\sqrt{c_\mu}}d\sqrt{T})$ / $\widetilde{\mathcal{O}}(\frac{k_\mu^{9/8}}{\sqrt{c_\mu}}d^{3/4}P_T^{1/4}T^{3/4})$ / $\widetilde{\mathcal{O}}(\frac{k_\mu^{3/2}}{\sqrt{c_\mu}}P_T)$ | 显式截断 $\gamma \in [1/T, 1)$ 保证全参数区间均严格合法 |
| 分段平稳三区间遗憾（定理 7） | 小 / 中 / 大 $\Gamma_T$ 区间 | $\widetilde{\mathcal{O}}(\frac{k_\mu}{\sqrt{c_\mu}}d\sqrt{T})$ / $\widetilde{\mathcal{O}}(\frac{k_\mu^{2/3}}{c_\mu^{1/3}}d^{2/3}\Gamma_T^{1/3}T^{2/3})$ / $\widetilde{\mathcal{O}}(\Gamma_T)$ | 当 $\Gamma_T$ 极小时自动退化回平稳速率 $\widetilde{\mathcal{O}}(d\sqrt{T})$ |

### 关键发现
- **强非线性下 DOMD-GLB 优势更显著**：尽管 SCB-PW-WeightUCB 在分段平稳环境的理论界比 DOMD-GLB 少了 $c_\mu^{-1/3}$ 因子，但在实际实验中表现反而更差，原因是其 UCB 探索奖励显式包含 $c_\mu^{-1/2}$ 而过于保守，而 DOMD-GLB 的 $\beta_t(\delta)$ 不含 $1/c_\mu$ 依赖。
- **常数每轮运行时间经实验验证**：在 $T=5000$ 轮交互中，DOMD-GLB 的每轮计算时间保持平坦常数，而基于加权 MLE 或重启的基线（尤其是需要投影梯度下降近似非凸投影的方法）开销明显更高且随历史增长。
- **MASTER 在时变动作集下表现失灵**：MASTER + GLM-UCB 在所有实验配置下累计遗憾接近线性，一方面因其理论保证仅适用于固定动作集，另一方面也印证了黑盒自适应重启机制在有限轮次下的高实践开销。
- **自协调性在有界奖励下自动满足**：论文指出依据 Proposition 3（Sawarni et al., 2024），只要奖励有界 $r_t \in [0, R]$，GLM 即自动满足 $|\mu''(z)| \le R\mu'(z)$，因此前人工作在有界奖励之外额外施加的自协调假设实质上是冗余的。

## 亮点与洞察
- **预更新矩阵 $A_t$ 与后更新矩阵 $H_t$ 的精确区分**：作者没有机械沿用平稳 OMD 的 $H_t$ 作为近端矩阵，而是先老化一步得到 $A_t = \gamma H_t + (1-\gamma)\lambda I_d$，确保历史曲率权重与折扣目标完全对齐并支撑后续逆遗憾抵消。
- **用固定时刻条件 Jensen 绕开折扣非上鞅障碍**：面对折扣累加过程 $e^{S_t}$ 破坏 Ville 不等式这一核心卡点，利用 $w_{s,t} = \gamma^{t-1-s} \in (0,1]$ 的幂函数凹性直接给出固定时刻指数矩上界，再配合 $\pi^2 t^2/6$ 并集界恢复一致高概率保证，这一技巧可直接迁移到其他折扣在线学习与遗忘型序贯决策分析中。
- **严谨的截断折扣因子三区间分析**：相比此前多篇折扣老虎机论文隐含假设 $P_T$ 或 $\Gamma_T$ 次线性而导致调参公式在大漂移下越界，本文显式将 $\gamma$ 截断在 $[1/T, 1)$ 内，使理论界在极小、中等、极大非平稳度下全部自洽。

## 局限与展望
- **最优折扣因子 $\gamma$ 依赖未知非平稳度先验**：定理 6 与定理 7 的最优遗憾界需要预先知道路径长度 $P_T$ 或突变次数 $\Gamma_T$ 来设定 $\gamma$；在无先验场景下如何以常数开销实现自适应调参仍未解决。
- **分段平稳场景仍残留 $c_\mu^{-1/3}$ 依赖**：相比离线重算历史数据的 SCB-PW-WeightUCB 达到的 $\widetilde{\mathcal{O}}(d^{2/3}\Gamma_T^{1/3}T^{2/3})$，DOMD-GLB 仍保留了 $c_\mu^{-1/3}$ 因子，作者将其视为换取 $\mathcal{O}(1)$ 计算与内存的代价，并在文末将进一步消去 $1/c_\mu$ 列为开放问题。
- **实验规模与真实场景验证较薄弱**：数值实验仅在合成伯努利逻辑老虎机（$d=5, T=5000, N=30$）上开展，缺少高维特征、泊松/二项等其他 GLM 链接函数以及真实推荐或定价数据集上的验证，也未给出主实验的精确数值汇总表。
- **外生漂移与有界奖励假设**：分析要求参数序列 $\{\theta_t^\star\}$ 独立于观测噪声（外生漂移），且奖励几乎必然有界于 $[0, R]$，对自适应对抗漂移或重尾/次高斯无界噪声尚未覆盖。

## 相关工作与启发
- **vs GLB-OMD (Zhang et al., 2025)**：GLB-OMD 首次用单遍 OMD 在平稳 GLB 中同时实现近似最优遗憾与 $\mathcal{O}(1)$ 每轮开销，但采用无折扣曲率累加与 Ville 上鞅集中界；本文将其拓展到非平稳环境，重构了预更新折扣几何、固定时刻指数集中界与损失空间漂移界。
- **vs SCB-WeightUCB / SCB-PW-WeightUCB (Wang et al., 2023)**：后者基于加权 MLE，在漂移与分段平稳环境下分别达到 $\widetilde{\mathcal{O}}(c_\mu^{-1/2}d^{3/4}P_T^{1/4}T^{3/4})$ 与 $\widetilde{\mathcal{O}}(d^{2/3}\Gamma_T^{1/3}T^{2/3})$，但需要 $\mathcal{O}(t)$ 内存且含无多项式时间保证的非凸投影；本文在漂移场景追平其阶数，并将计算与内存降至 $\mathcal{O}(1)$，同时在分段平稳实验中凭借无 $1/c_\mu$ 探索半径取得更优实测遗憾。
- **vs MASTER + GLM-UCB (Wei & Luo, 2021)**：MASTER 无需非平稳度先验即可在固定动作集下达到更紧的 $P_T^{1/3}T^{2/3}$ 与 $\sqrt{\Gamma_T T}$ 阶，但不适用于本文考虑的时变上下文动作集 $\mathcal{X}_t$，且维护多尺度基学习器带来 $\mathcal{O}(t\log t)$ 存储与较差的实际表现。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将在线镜像下降成功推进到非平稳广义线性老虎机，折扣几何与非上鞅集中界处理具有明显方法论创新。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖了漂移与分段平稳两类标准合成场景及主要基线对比，但维度较低、缺少真实数据与更多 GLM 族验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、证明草图、与前人假设差异及截断调参细节均交代得清晰严谨。
- 价值: ⭐⭐⭐⭐☆ 为高效、可落地的非平稳广义线性老虎机提供了首个常数开销理论框架，对后续无先验自适应非平稳 OMD 研究具重要启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] An analysis of Mirror-Descent Soft Actor-Critic](an_analysis_of_mirror-descent_soft_actor-critic.md)
- [\[NeurIPS 2025\] Generalized Linear Bandits: Almost Optimal Regret with One-Pass Update](../../NeurIPS2025/reinforcement_learning/generalized_linear_bandits_almost_optimal_regret_with_one-pass_update.md)
- [\[ICLR 2026\] Single Index Bandits: Generalized Linear Contextual Bandits with Unknown Reward Functions](../../ICLR2026/reinforcement_learning/single_index_bandits_generalized_linear_contextual_bandits_with_unknown_reward_f.md)
- [\[ICLR 2027\] Independent Reinforcement Learning in Discounted Markov Games](independent_reinforcement_learning_in_discounted_markov_games.md)
- [\[NeurIPS 2026\] Flow Matching Policy Optimization with Mirror Descent and Entropy Constraints](../../NeurIPS2026/reinforcement_learning/flow_matching_policy_optimization_with_mirror_descent_and_entropy_constraints.md)

</div>

<!-- RELATED:END -->
