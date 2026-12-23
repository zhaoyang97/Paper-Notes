---
title: >-
  [论文解读] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization
description: >-
  [ICLR 2027][优化/理论][Muon 优化器] 本文通过折扣在线到非凸归约框架证明，Muon 优化器中原本仅用于廉价近似极分解的有限步 Newton–Schulz 迭代实际上起到了平滑奇异值映射的关键作用，使带阻尼动量的 Muon 仅需 $O(\log(1/\varepsilon))$ 步迭代即可在非光滑非凸优化中达到 $O(\rho^{-1}\varepsilon^{-3}+\varepsilon^{-2})$ 的最优阶样本复杂度，而在该设定下精确极分解版 Muon 反而可能不收敛。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "Muon 优化器"
  - "Newton–Schulz 迭代"
  - "非光滑非凸优化"
  - "在线到非凸归约"
  - "FTRL 正则化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization

**会议**: ICLR 2027  
**arXiv**: [2608.26288](https://arxiv.org/abs/2608.26288)  
**OpenReview**: [https://openreview.net/forum?id=afc0DiW11W](https://openreview.net/forum?id=afc0DiW11W)  
**领域**: 优化/理论  
**关键词**: Muon 优化器, Newton–Schulz 迭代, 非光滑非凸优化, 在线到非凸归约, FTRL 正则化  
**网页版**: [https://papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/](https://papernotes.org/ICLR2027/optimization/muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim/)  

## 一句话总结
本文通过折扣在线到非凸归约框架证明，Muon 优化器中原本仅用于廉价近似极分解的有限步 Newton–Schulz 迭代实际上起到了平滑奇异值映射的关键作用，使带阻尼动量的 Muon 仅需 $O(\log(1/\varepsilon))$ 步迭代即可在非光滑非凸优化中达到 $O(\rho^{-1}\varepsilon^{-3}+\varepsilon^{-2})$ 的最优阶样本复杂度，而在该设定下精确极分解版 Muon 反而可能不收敛。

## 研究背景与动机
在大语言模型（LLM）预训练中，绝大多数可训练参数都是矩阵，Muon 凭借对动量矩阵执行近似正交化更新，已成为 AdamW 的强劲替代方案，并在 Kimi K2、GLM-4.5 等前沿大模型训练中取得显著效率优势。理想情况下，Muon 对动量 $M = U\Sigma V^{\top}$ 取精确极因子 $UV^{\top}$（将所有正奇异值映射为 $1$），但为了避免高昂的奇异值分解（SVD），实际实现采用固定阶数的奇数矩阵多项式执行有限步 Newton–Schulz 迭代。然而，现有关于 Muon 的收敛性理论大多假设目标函数光滑，且要么直接用精确极因子或精确线性最小化预言机（LMO）替代该循环，要么将有限步 Newton–Schulz 视为相对于精确极因子的近似误差——在这些分析视角下，有限步迭代只会损害理论保证。

与此同时，另一条面向非光滑非凸优化的理论路线借助在线到非凸归约（O2NC），将优化器的更新规则视为在线学习器，并把遗憾界转化为 Goldstein 型 $(\rho,\varepsilon)$-平稳性保证。此前研究发现，精确极分解版 Muon 等价于算子范数球上的跟随领导者算法（FTL），而 FTL 在最坏情况下会遭受线性遗憾，且已有反例构造出精确极分解 Muon 在非光滑凸 Lipschitz 函数上无法收敛的情形。为了获得非光滑收敛保证，Pion 和 Leon 等方法不得不抛弃 Muon 原本的更新结构，转而引入高斯随机扰动或双曲平滑等额外机制，却完全绕开了实际 Muon 真正在运行的有限步 Newton–Schulz 迭代。

这就引出了一个根本性的理论空白：有限步 Newton–Schulz 究竟只是为了省算力而不得不容忍的近似误差，还是本身就具备促成非光滑收敛的结构性收益？**核心 idea：将有限步 Newton–Schulz 视为对不连续极映射的 Lipschitz 平滑机制，在折扣 O2NC 框架下把 Muon 刻画为带有平滑谱势能的梯度预测算法（GBPA）与 FTRL 学习器，从而量化迭代深度 $q$ 控制的惩罚-稳定性权衡，证明仅需对数级深度 $q = O(\log(1/\varepsilon))$ 即可在非光滑与光滑非凸优化中同时获得最优阶收敛保证。**

## 方法详解

### 整体框架
本文在矩阵空间 $\mathbb{R}^{m\times n}$（设 $r=\min\{m,n\}=m$）上研究无光滑性假设的非凸随机优化问题 $\min_W \mathcal{L}(W)$，仅假设随机梯度无偏、二阶矩有界 $\mathbb{E}[\|G\|_{\mathrm{F}}^2\mid W]\le\Gamma^2$、噪声方差有界 $\sigma^2$ 且算子范数满足 $\|G_s\|_{\mathrm{op}}\le G_{\mathrm{op}}$。整体分析通过四个环环相扣的理论模块展开：首先借助折扣 O2NC 将非光滑目标的 $(\rho,\varepsilon)$-平稳性归约到在线学习器的折扣遗憾；接着把任意谱映射更新表达为平滑谱势能的梯度，并沿动量序列直接分解折扣遗憾；随后针对有限步 Newton–Schulz 迭代精确刻画惩罚项与稳定性项随深度 $q$ 的几何变化规律，选出平衡深度并推出非光滑与光滑样本复杂度；最后通过 Fenchel 对偶揭示其 FTRL 隐式正则化本质并推广到一般谱映射。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["非光滑非凸目标 L(W)<br/>有界噪声随机梯度预言机"] --> B["折扣在线到非凸归约<br/>随机线段采样 + 折扣线性损失"]
    B --> C["平滑谱势能与动量遗憾分解<br/>GBPA 视角 + 惩罚项与稳定性项"]
    C --> D["有限 Newton–Schulz 深度权衡<br/>q = O(log(1/ε)) 平衡 Δ(h_q) 与 Lip(h_q)"]
    D --> E["FTRL 对偶正则化解释<br/>Fenchel 共轭谱正则项 + 通用谱映射"]
    E --> F["平稳性保证与样本复杂度<br/>非光滑 O(ρ⁻¹ε⁻³) / 光滑 O(ε⁻⁴)"]
```

### 关键设计

**1. 折扣在线到非凸归约：无光滑性假设下将平稳性转化为折扣遗憾**

传统基于下降引理的分析依赖梯度 Lipschitz 连续性，无法覆盖非光滑非凸目标。本文采用与 Muon 动量系数 $\beta\in(0,1)$ 天然对齐的折扣 O2NC 协议（Algorithm 2）：每轮在线学习器在算子范数球 $\|X_t\|_{\mathrm{op}}\le D$ 内输出更新步长 $X_t$，主算法更新 $W_t = W_{t-1}+X_t$，但在两点连线的随机位置 $\widetilde{W}_t = W_{t-1}+u_t X_t$（$u_t\sim\operatorname{Unif}([0,1])$）处查询随机梯度 $G_t$。由微积分基本定理，函数值变化满足 $\mathcal{L}(W_t)-\mathcal{L}(W_{t-1}) = \mathbb{E}[\langle G_t, X_t\rangle \mid W_{t-1}, X_t]$，从而在不要求任何光滑性的前提下，把非凸函数下降直接转化为关于折扣线性损失 $\ell_t^{[\beta]}(X) = \beta^{-t}\langle G_t, X\rangle$ 的在线线性优化问题。

算法最终输出按分布 $\mathbb{P}(\tau=t)$ 随机抽取的指数加权平均迭代点 $\bar{W}_\tau$，其中 $\bar{W}_t = \frac{1-\beta}{1-\beta^t}\sum_{s=1}^t \beta^{t-s}\widetilde{W}_s$。通过 Lemma 3.1，核范数下的 $(\rho,\varepsilon)$-平稳性期望 $\mathbb{E}[\|\nabla\mathcal{L}(\bar{W}_\tau)\|_*^{[\rho]}]$（允许在期望算子范数半径 $\rho$ 内的分布上对梯度做凸组合抵消）完全由目标初值差、随机梯度噪声以及在线学习器的期望折扣遗憾 $\mathbb{E}[\operatorname{Reg}_t^{[\beta]}(1)]$ 控制。在此框架下，精确极分解版 Muon 恰好是 $\ell_s^{[\beta]}$ 上的 FTL，因而缺乏次线性遗憾保证；而任何能让折扣遗憾次线性的平滑更新都能立刻获得非光滑收敛定理。

**2. 平滑谱势能与动量遗憾分解：在动量空间建立通用的惩罚-稳定性上界**

为了分析 Muon 的实际更新并同时覆盖一般谱映射，本文考虑对归一化动量施加奇异值映射 $X_t^h = -D\mathcal{H}_h(M_{t-1}/C_t)$ 的在线学习器，其中 $h:[0,\infty)\to[0,1]$ 连续非减且满足 $h(0)=0$、Lipschitz 常数 $\operatorname{Lip}(h)<\infty$ 及与精确极映射的积分偏差 $\Delta(h)=\int_0^\infty (1-h(u))\,\mathrm{d}u < \infty$。论文证明（Lemma 4.3），该更新严格等价于梯度预测算法（GBPA）$X_t^h = -D\nabla\widetilde{\Phi}_{h,C_t}(M_{t-1})$，其对应的平滑谱势能定义为

$$\widetilde{\Phi}_{h,C}(M) \coloneqq C \sum_{i=1}^{r} \phi_h\!\left(\frac{\sigma_i(M)}{C}\right), \qquad \phi_h(x) \coloneqq \int_0^x h(u)\,\mathrm{d}u,$$

它是核范数基势能 $\Phi(M)=\|M\|_*$ 的凸光滑近似。与前人沿累积梯度做遗憾分解的做法不同，Lemma 4.4 直接沿着动量序列 $M_t = \beta M_{t-1} + (1-\beta)G_t$ 展开折扣遗憾，只要缩放序列满足 $C_{s+1}\ge\beta C_s$，势能跨轮变化项恒非正，从而得到干净的两项上界（Theorem 4.2）：第一项是与 $\Delta(h)$ 成正比的惩罚项 $r C_t \Delta(h)/(1-\beta)$，刻画平滑势能逼近核范数的误差；第二项是由动量轨迹上的 Bregman 散度 $B_{\widetilde{\Phi}_{h,C_s}}(M_s\|M_{s-1})$ 累积而成的稳定性项。

这一动量域分解带来双重好处：在非光滑设定下，利用 $\nabla\widetilde{\Phi}_{h,C}$ 在 Frobenius 范数下为 $(\operatorname{Lip}(h)/C)$-Lipschitz 的性质（Lemma 4.6），直接把稳定性项上界化为 $2\Gamma^2\operatorname{Lip}(h)/C$；而在算子范数光滑设定下，保留精确的 Bregman 散度形式使分析能够利用相邻梯度差缩小，从而在确定性光滑情形下取得最优的 $O(\varepsilon^{-2})$ 复杂度，而非传统累积梯度分解带来的次优阶。

**3. 有限 Newton–Schulz 的深度权衡：以对数步数同时压制逼近误差与更新震荡**

针对 Muon 常用的五次 Newton–Schulz 多项式 $f(x)=\frac{15}{8}x-\frac{5}{4}x^3+\frac{3}{8}x^5$（对应 $\lambda^{-1/2}$ 在 $\lambda=1$ 处 $\kappa=2$ 阶泰勒截断），连续执行 $q$ 步等价于对 $[0,1]$ 内归一化奇异值施加 $q$ 次复合映射 $h_q = f^{\circ q}$，其中原点斜率 $A = f'(0) = \frac{15}{8}$。当采用固定归一化 $C_t = G_{\mathrm{op}}$ 时，所有奇异值均落在 $[0,1]$ 内，Algorithm 1 精确落入上述谱映射学习器框架。

本文最核心的技术引理（Lemma 5.2，并在 Lemma D.1 中推广至任意泰勒阶数 $\kappa\ge 1$）精确量化了有限步迭代的两个对立指标随深度 $q$ 的几何演化规律：

$$\operatorname{Lip}(h_q) = A^q, \qquad \frac{1}{2A^q} \le \Delta(h_q) \le \frac{1}{A^q+1} \le \frac{1}{A^q}, \qquad A = \frac{15}{8}.$$

可见随着深度 $q$ 增加，逼近误差 $\Delta(h_q)$ 以 $A^{-q}$ 速率几何衰减，但决定在线更新稳定性的 Lipschitz 常数 $\operatorname{Lip}(h_q)$ 同步以 $A^q$ 速率几何膨胀；当 $q\to\infty$ 退化为精确极分解时，稳定性项发散，这从数学上解释了精确极分解版 Muon 在非光滑目标上可能持续震荡的根源。将上述估计代入 Theorem 4.2 并平衡两项，取对数级深度 $q = \lceil\log_A(G_{\mathrm{op}}\sqrt{r}/(\Gamma\sqrt{1-\beta}))\rceil$ 即可获得期望折扣遗憾上界 $(1+2A)D\Gamma\sqrt{r/(1-\beta)}$（Theorem 5.1），这与实践中仅需寥寥数步 Newton–Schulz 即可稳定训练的现象高度吻合。

**4. FTRL 对偶正则化解释与通用谱映射下界：揭示有限步迭代的隐式正则机制**

利用 Fenchel 共轭与奇异值函数的对偶性质，Theorem 5.7 证明了带有限步 Newton–Schulz 的 Muon 在折扣线性损失上严格等价于带谱正则项的跟随正则化领导者算法（FTRL）：

$$X_t^{h_q} \in \arg\min_{\|X\|_{\mathrm{op}}\le D}\left\{\left\langle \sum_{s=1}^{t-1}\beta^{-s}G_s,\, X\right\rangle + \frac{R_{h_q,C_t}(X)}{(1-\beta)\beta^{t-1}}\right\}, \qquad R_{h_q,C}(X) = D C \sum_{i=1}^{r}\phi_{h_q}^{*}\!\left(\frac{\sigma_i(X)}{D}\right),$$

其中标量共轭满足 $\phi_{h_q}^*(a) = \int_0^a h_q^{-1}(v)\,\mathrm{d}v$（$a\in[0,1]$）且最大值为 $\phi_{h_q}^*(1)=\Delta(h_q)$。这一对偶视角把深度 $q$ 直接映射为正则化强度旋钮：当 $q=0$ 时退化为算子范数球上的欧氏二次正则 $(C_t/2D)\|X\|_{\mathrm{F}}^2$；随着 $q$ 增大，正则项逐点单调递减并在 $q\to\infty$ 时在球内坍缩为零，退化回不稳定的 FTL。进一步地，附录 F 证明了任何满足 Assumption 4.1 的谱映射都必然受制于固有下界 $\Delta(h)\ge 1/(2\operatorname{Lip}(h))$，而有限步 Newton–Schulz 仅差 2 倍常数即触及该帕累托前沿，且该理论无缝涵盖如 $\widetilde{h}_a(x)=ax/\sqrt{1+a^2x^2}$ 等近期提出的显式平滑极松弛方法。

### 损失函数 / 训练策略
在理论配置中，固定归一化尺度 $C_t \equiv G_{\mathrm{op}}$。针对**非光滑非凸目标**（Theorem 5.3），设 $B_{\mathrm{NS}} = \sqrt{r}((1+2A)\Gamma+\sigma)$，取动量系数 $1-\beta = \min\{1/9,\, (\varepsilon/3B_{\mathrm{NS}})^2\}$、步长半径 $D = (1-\beta)\rho/(4\beta)$ 与迭代深度 $q = \lceil\log_A\max\{1,\, 3B_{\mathrm{NS}}G_{\mathrm{op}}\sqrt{r}/(\Gamma\varepsilon)\}\rceil$，即可在 $T = O(\max\{\Delta_{\mathcal{L}}r(\Gamma+\sigma)^2/(\rho\varepsilon^3),\, r(\Gamma+\sigma)^2/\varepsilon^2\})$ 次梯度查询内达到 $(\rho,\varepsilon)$-平稳。针对**算子范数 $L_{\mathrm{op}}$-光滑非凸目标**（Theorem 5.6），取 $1-\beta = \min\{1/2,\, \varepsilon^2/(144r\sigma^2)\}$、$D = (1-\beta)\varepsilon/(48\beta L_{\mathrm{op}})$ 与 $q = \lceil\log_A\max\{1,\, 12rG_{\mathrm{op}}/\varepsilon\}\rceil$，通过 Lemma 5.5 将 $(\rho,\varepsilon)$-平稳性转为标准核范数平稳性 $\mathbb{E}[\|\nabla\mathcal{L}(\bar{W}_\tau)\|_*]\le\varepsilon$。

## 实验关键数据

### 主实验
本文以理论收敛性证明为主，附录 A 将本文建立的梯度预言机复杂度与现有代表性非光滑及光滑 Muon 理论工作进行了系统对比。下表首先汇总非光滑非凸目标在 $(\rho,\varepsilon)$-平稳性准则下的复杂度（其中 $r=m$，$\nu=(n/(n-r-1))^{1/4}$，NS 表示 Newton–Schulz）：

| 方法 / 文献 | 平滑机制 | 极分解计算 | 梯度预言机复杂度 |
|---|---|---|---|
| Exact-polar Muon | 无 | 精确极因子 | 折扣 O2NC 无法覆盖（可能不收敛） |
| Pion (Jiang et al., 2026a) | 高斯随机扰动 | 精确极因子（Monte Carlo 需多样本） | $O\big(\max\{\frac{\nu^2\|Q\|_*^2\Delta_{\mathcal{L}}}{\rho\varepsilon^3},\, \frac{\nu^2\|Q\|_*^2}{\varepsilon^2},\, \frac{\nu r G}{\varepsilon}\}\big)$ |
| Leon (Jiang et al., 2026a) | 双曲平滑 | 精确极因子 | $O\big(\max\{\frac{\|Q\|_*^2\Delta_{\mathcal{L}}}{\rho\varepsilon^3},\, \frac{\|Q\|_*^2}{\varepsilon^2},\, \frac{r G}{\varepsilon}\}\big)$ |
| **本文 (Theorem 5.3)** | **有限步 NS** | **$q = O(\log(1/\varepsilon))$ 步 NS** | **$O\big(\max\{\frac{r(\Gamma+\sigma)^2\Delta_{\mathcal{L}}}{\rho\varepsilon^3},\, \frac{r(\Gamma+\sigma)^2}{\varepsilon^2}\}\big)$** |

下表汇总算子范数光滑、核范数平稳设定下的光滑非凸目标复杂度（确定性为精确梯度，随机性为单样本有界方差 $\sigma^2$；$\delta<1$ 为不精确 LMO 的一致加性误差，$\chi_q=(1-\varepsilon_q)^{-1}$ 为 Kim & Oh 的 NS 误差放大因子）：

| 文献 | 确定性复杂度 | 随机复杂度 | 极分解计算 |
|---|---|---|---|
| Kovalev (2025) | $O\big(\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$ | $O\big(\max\{\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{\sqrt{r}\sigma}{\varepsilon},\, \frac{r^{3/2}\sigma^3}{\varepsilon^3},\, \frac{r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$ | 精确极因子 |
| Shen et al. (2026) | $O\big(\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$ | $O\big(\max\{\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{r^2\sigma^4}{L_{\mathrm{op}}\Delta_{\mathcal{L}}\varepsilon^2},\, \frac{r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$ | 精确极因子 |
| Shulgin et al. (2026a) | $O\big(\frac{(1+\delta)^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{(1-\delta)^2\varepsilon^2}\big)$ | $O\big(\frac{(1+\delta)r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{(1-\delta)^4\varepsilon^4}\big)$ | 不精确 LMO |
| Kim & Oh (2026) | $O\big(\frac{\chi_q^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$ | $O\big(\max\{\frac{\chi_q^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{\chi_q^2 r^2\sigma^2}{\varepsilon^2},\, \frac{\chi_q^4 r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$ | 有限步 NS |
| **本文 (Theorem 5.6)** | **$O\big(\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2}\big)$** | **$O\big(\max\{\frac{L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^2},\, \frac{r\sigma^2}{\varepsilon^2},\, \frac{r\sigma^2 L_{\mathrm{op}}\Delta_{\mathcal{L}}}{\varepsilon^4}\}\big)$** | **有限步 NS** |

### 消融实验
附录 G 在合成各向异性非光滑非凸目标 $\mathcal{L}(W) = \frac{1}{N}\sum_{k=1}^N \psi(\langle J_k, W\rangle)$（其中 $\psi(z)=|z|(1-a\cos(\omega z))$，$d=20, N=100, a=0.9, \omega=3$，$J_k=SZ_kS$ 带指数衰减条件数 $s_i=10^{-(i-1)/(d-1)}$）上验证了迭代深度 $q$ 的惩罚-稳定性权衡。所有方法均采用 $\beta=0.9$、学习率 $\{0.01, 0.05\}$ 并在当前迭代点直接求次梯度，Muon (NS) 固定 $G_{\mathrm{op}}=3.2$：

| 配置 | 理论特性 ($\Delta(h_q)$ / $\operatorname{Lip}(h_q)$) | 大步长 ($\text{lr}=0.05$) 行为与效率观察 |
|---|---|---|
| Muon (NS, $q=0$) | $\Delta=0.5$, $\operatorname{Lip}=1$（仅归一化动量） | 过程稳定但下降极慢，需要多得多的梯度评估才能达到相近损失 |
| **Muon (NS, $q=2, 5$)** | **中等深度，平衡逼近误差与平滑性** | **同时避免震荡与慢收敛：下降迅速且保持稳定，墙钟时间效率高** |
| Muon (NS, $q=10$) | $\Delta$ 极小，但 $\operatorname{Lip}=(15/8)^{10}\approx 533$ | 在大步长下出现明显不稳定，持续在高损失附近剧烈波动 |
| Muon (SVD, 精确极因子) | $\Delta=0$, $\operatorname{Lip}=\infty$（不连续） | 与 $q=10$ 类似，在大步长下持续在高损失处震荡而无法稳定收敛 |
| Pion / Leon | 外加高斯扰动（10 样本）或双曲平滑 | 两者均可稳定下降，但 Pion 因每步需计算多次扰动极因子而墙钟时间显著更慢 |

### 关键发现
- **中等深度 $q\in\{2,5\}$ 印证惩罚-稳定性权衡**：过小深度（$q=0$）缺乏谱正交化带来的各向异性预条件收益而收敛缓慢，过大深度（$q=10$ 或精确 SVD）则因更新映射 Lipschitz 常数爆炸而在大步长下持续震荡，唯有中等有限步数兼顾了快速下降与稳定性。
- **光滑与非光滑双料最优阶**：本文不仅在非光滑设定下以无需额外扰动或 SVD 的纯 Newton–Schulz 迭代匹配了 Pion/Leon 的 $O(\rho^{-1}\varepsilon^{-3})$ 主导阶，还在光滑设定下消除了 Kim & Oh (2026) 中的误差放大因子 $\chi_q$，并将中间项从 $r^2\sigma^2/\varepsilon^2$ 改进至 $r\sigma^2/\varepsilon^2$。
- **对数级深度需求**：理论所需的 $q=O(\log(1/\varepsilon))$ 对目标精度和矩阵维度仅呈对数依赖，为 LLM 预训练中 Muon 仅用 5 步左右 Newton–Schulz 就能表现优异提供了直接理论支撑。

## 亮点与洞察
- **化误差为正则的视角翻转**：以往所有关于有限步 Newton–Schulz 的分析都将其视为与理想极因子之间的截断误差，本文通过 GBPA 与 FTRL 对偶将其重新诠释为自带平滑谱势能的隐式正则化机制，彻底解释了“近似反而比精确更好收敛”的反直觉现象。
- **动量域 Bregman 遗憾分解技巧**：不同于传统 O2NC 沿累积梯度拆分遗憾的做法，Lemma 4.4 直接对动量序列 $M_t$ 做伸缩展开，使同一套证明框架在非光滑下导出最紧的 $\operatorname{Lip}(h)$ 稳定性界，又能在光滑下无损衔接梯度差界从而拿满确定性 $O(\varepsilon^{-2})$ 下界。
- **普适的谱映射设计准则**：Lemma 5.2 与附录 F 共同给出了一个清晰的帕累托下界 $\Delta(h)\cdot\operatorname{Lip}(h)\ge 1/2$，这不仅证明五次 Newton–Schulz 已在常数 2 倍内达到最优权衡，也为后续设计新型谱整形优化器（如 Polar Express 或 Softsign 谱松弛）提供了现成的非光滑收敛判据。

## 局限与展望
- **理论变体与部署版 Muon 仍存在三处差距**：本文假设归一化常数 $C_t\equiv G_{\mathrm{op}}$ 在训练前已知且固定，而实际 Muon 使用数据相关的动态归一化（如动量 Frobenius 范数），这可能破坏 Theorem 4.2 中的缩放单调条件 $C_{s+1}\ge\beta C_s$；此外，本文分析的是经典泰勒截断系数（$15/8, -5/4, 3/8$）而非 Jordan 等人经验调优的五次多项式系数，且 O2NC 在迭代线段随机点而非当前迭代点求梯度。
- **强预言机有界性假设与实验规模**：理论结果要求随机梯度几乎必然满足算子范数上界 $\|G_s\|_{\mathrm{op}}\le G_{\mathrm{op}}$，这在重尾噪声或无界梯度场景下偏强；实证部分也仅限于 $20\times 20$ 维合成非光滑函数，尚未在真实神经网络或 LLM 预训练的非光滑激活/重尾梯度场景中检验动态归一化与迭代深度的交互规律。
- **后续改进方向**：可探索自适应或截断的动态归一化机制以在满足 $C_{s+1}\ge\beta C_s$ 的同时去除先验常数 $G_{\mathrm{op}}$；将分析推广至经验调优的非单调 Newton–Schulz 多项式（如 Polar Express 序列）以及无随机线段采样的标准单点梯度查询。

## 相关工作与启发
- **vs Jiang et al. (2026a)（Pion / Leon）**：二者同样基于折扣 O2NC 建立非光滑非凸矩阵优化的 $(\rho,\varepsilon)$-平稳性，但 Pion/Leon 认为精确极分解 Muon 属于不稳定的 FTL，因此用高斯扰动或双曲平滑替换了更新规则；本文不改动 Muon 的有限步 Newton–Schulz 主体，证明其本身即提供等价的平滑效果，且避免了每步昂贵的精确极分解或多次采样。
- **vs Kim & Oh (2026) / Shulgin et al. (2026a)**：这些工作虽然在光滑非凸设定下考虑了有限步 Newton–Schulz 或不精确 LMO，但将其建模为逼近误差（引入 $\chi_q$ 或要求一致误差 $\delta<1$），因此步数越少界越差且无法处理非光滑目标；本文通过平衡惩罚项与稳定性项，不仅拓展至非光滑非凸设定，在光滑设定下还消除了 $\chi_q$ 并改进了随机次要项对矩阵秩 $r$ 的依赖。
- **vs Parshakova et al. (2026)**：后者构造了精确极分解 Muon 在非光滑凸 Lipschitz 函数上不收敛的反例，凸显了极映射不连续带来的稳定性隐患；本文则从正面补全了拼图，阐明有限步 Newton–Schulz 恰好是化解该不连续性的关键平滑机制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将 Muon 中的有限步 Newton–Schulz 从“近似误差”翻转为“非光滑收敛所必需的平滑与 FTRL 正则化机制”，视角极具洞察力。
- 实验充分度: ⭐⭐⭐☆☆ 作为纯理论论文，复杂度对比详尽且合成实验精准验证了深度权衡，但缺乏真实深度学习或 LLM 规模的实证支撑。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、定理组织极其清晰，从一般谱映射到 Newton–Schulz 再到 FTRL 对偶与帕累托下界层层递进，可读性极佳。
- 价值: ⭐⭐⭐⭐☆ 为大模型时代最受关注的矩阵优化器 Muon 补上了非光滑非凸收敛理论的核心拼图，同时为通用谱映射优化器提供了可复用的分析工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Convergence of Muon with Newton-Schulz](../../ICLR2026/optimization/convergence_of_muon_with_newton-schulz.md)
- [\[ICLR 2027\] Predictive Dual Smoothing for Column Generation](predictive_dual_smoothing_for_column_generation.md)
- [\[ICLR 2027\] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters](to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters.md)
- [\[ICML 2025\] Improved Sample Complexity for Private Nonsmooth Nonconvex Optimization](../../ICML2025/optimization/improved_sample_complexity_for_private_nonsmooth_nonconvex_optimization.md)
- [\[ICLR 2027\] Riemannian Newton Methods with Statistical Inference](riemannian_newton_methods_with_statistical_inference.md)

</div>

<!-- RELATED:END -->
