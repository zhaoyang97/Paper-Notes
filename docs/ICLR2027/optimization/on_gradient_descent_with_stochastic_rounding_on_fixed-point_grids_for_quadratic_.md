---
title: >-
  [论文解读] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives
description: >-
  [ICLR 2027][优化/理论][随机舍入] 本文在二次目标与定点网格设定下，将带随机舍入的梯度下降（SR-GD）建模为离散马尔可夫链，严格刻画了到达网格极小值的时间与优化误差，证明其收敛性不再仅由海森谱决定，而是会因特征基旋转或极小值相对网格的位置产生从 $O(\log d)$ 到 $e^{\Omega(d)}$ 的指数级分化。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "随机舍入"
  - "定点网格"
  - "梯度下降"
  - "到达时间"
  - "优化误差"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives

**会议**: ICLR 2027  
**arXiv**: [2612.06845](https://arxiv.org/abs/2612.06845)  
**OpenReview**: [https://openreview.net/forum?id=G7oo8Xl4y4](https://openreview.net/forum?id=G7oo8Xl4y4)  
**领域**: 优化/理论  
**关键词**: 随机舍入, 定点网格, 梯度下降, 到达时间, 优化误差  
**网页版**: [https://papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/](https://papernotes.org/ICLR2027/optimization/on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_/)  

## 一句话总结
本文在二次目标与定点网格设定下，将带随机舍入的梯度下降（SR-GD）建模为离散马尔可夫链，严格刻画了到达网格极小值的时间与优化误差，证明其收敛性不再仅由海森谱决定，而是会因特征基旋转或极小值相对网格的位置产生从 $O(\log d)$ 到 $e^{\Omega(d)}$ 的指数级分化。

## 研究背景与动机
在连续实数空间上，梯度下降（GD）处理强凸光滑二次目标的收敛速度已非常清晰：误差以条件数决定的线性速率衰减，维度 $d$ 只通过条件数、光滑常数与初始距离间接进入收敛界，海森矩阵的谱分布几乎完全决定了优化快慢。然而在低精度训练中，参数只能落在有限表示的离散网格上，当单步更新量小于网格间距 $\Delta$ 的一半时，最近邻舍入（round-to-nearest）会直接把更新吞噬为零，导致迭代在远离最优解处停滞。为了消除这种停滞，随机舍入（Stochastic Rounding, SR）按更新点到相邻两个网格点的距离反比随机向上或向下取整，使单步舍入在期望上保持无偏，因此成为低精度训练（如 FP8、NVFP4、定点训练）的标准组件。

尽管已有不少研究分析了带随机舍入的 SGD、GD 与 Adam 的收敛性（如 Li et al., 2017; Li and De Sa, 2019; Xia et al., 2024, 2025; Liu et al., 2025; Ozkara et al., 2025），它们大多将随机舍入视作对精确更新的加性扰动，仅给出期望优化误差的上界（通常在实数收敛项之外多出 $O(\Delta\sqrt{d})$ 或 $O(\Delta^2 d)$ 量级的舍入误差项）。仅凭上界无法回答三个更本质的问题：这些与维度相关的误差下限究竟是不是紧的、算法需要多少步才能真正命中网格上的最优解（grid minimizer）、以及海森谱是否依然主导收敛速度。现有文献缺乏能够区分“几步收敛”与“长期滞留高误差”的下界理论。

本文选择最简洁却能做精确刻画的模型——带随机舍入的二次目标定点梯度下降（SR-GD），不再把舍入当作外生噪声去放缩，而是直接把网格上的迭代序列视作马尔可夫链，系统追踪汉明距离与目标函数值的演化。**核心 idea：通过分析一步更新中迭代矩阵非对角项引发的“坐标错误扩散”与加权 $\ell_1$ 势函数的“乘性收缩”，给出 SR-GD 到达时间与优化误差的紧上下界，揭示特征基方向、海森秩以及极小值相对网格位置对低精度优化动态的决定性影响。**

## 方法详解

### 整体框架
本文研究凸二次目标 $f(\mathbf{w}) = \frac{1}{2}(\mathbf{w}-\mathbf{w}^\star)^\top \mathbf{A}(\mathbf{w}-\mathbf{w}^\star)$（其中 $\mathbf{A} \succeq \mathbf{0}$，$\lambda_{\max}(\mathbf{A}) > 0$），在间距为 $\Delta$、范围为 $[-M\Delta, M\Delta]^d$ 的定点网格 $\mathcal{W} = \mathcal{G}^d$ 上执行步长 $\eta = S / \lambda_{\max}(\mathbf{A})$（$S \in (0,1)$）的随机舍入梯度下降：

$$\mathbf{w}^{(t+1)} = \mathrm{SR}\!\left(\mathbf{w}^\star + \mathbf{J}(\mathbf{w}^{(t)} - \mathbf{w}^\star)\right), \qquad \mathbf{J} \triangleq \mathbf{I}_d - \eta \mathbf{A}$$

其中随机舍入 $\mathrm{SR}$ 在各坐标与各迭代步独立执行，并在越界时先截断到 $[-M\Delta, M\Delta]$。记网格极小值集合为 $\mathcal{M} = \arg\min_{\mathbf{w} \in \mathcal{W}} f(\mathbf{w})$，最小网格目标值为 $f^\star_{\mathcal{W}}$。作者围绕三个核心指标构建了完整分析框架：当前迭代到 $\mathcal{M}$ 的汉明距离 $h^{(t)} = \min_{\mathbf{v} \in \mathcal{M}} \|\mathbf{w}^{(t)} - \mathbf{v}\|_0$、首次命中网格极小值的到达时间 $\tau_{\mathcal{M}} = \inf\{t \ge 0 : h^{(t)} = 0\}$，以及相对网格最优值的优化误差 $f(\mathbf{w}^{(t)}) - f^\star_{\mathcal{W}}$。全文沿着“网格上存在最优解（on-grid）”与“最优解落在网格外（off-grid）”两条主线，分别建立了慢收敛（指数下界与紧上界）、快收敛（对数上界与紧下界）、低秩解耦（小误差伴随大汉明距离）以及离格极小值位置跳变四大理论板块，并将结果具体化到高斯最小二乘问题 $\mathbf{A} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$。

### 关键设计

**1. 非对角排斥机制：特征基旋转如何诱发指数级到达时间与持续优化误差**

在连续空间中，只要 $\mathbf{A}$ 的特征值落在常数区间 $[a, b]$ 内，GD 就能在 $O(\log d)$ 步内把误差压到网格尺度以内，且完全与特征基无关。但在随机舍入下，每个原本已经对齐的坐标（$z_i = w_i - w_i^\star = 0$）在单步更新后都会受到迭代矩阵非对角部分 $\mathbf{K} \triangleq \mathbf{J} - \operatorname{diag}(\mathbf{J})$ 的耦合干扰，从而以 $\min\{1, |(\mathbf{K}\mathbf{z})_i|/\Delta\}$ 的概率被随机舍入“推离”最优值。当 $\mathbf{K}$ 对所有稀疏误差向量都具有扩展性，即满足 $\|\mathbf{K}\mathbf{z}\|_1 \ge m\|\mathbf{z}\|_2$（对所有 $1 \le \|\mathbf{z}\|_0 \le r$）时，Proposition 3 证明单步后的期望汉明距离满足强排斥下界：

$$\bar{h}(\mathbf{w}) \triangleq \mathbb{E}\!\left[\|\mathbf{w}^{(1)} - \mathbf{w}^\star\|_0 \mid \mathbf{A}, \mathbf{w}^{(0)} = \mathbf{w}\right] \ge 4\sqrt{k \min\{\|\mathbf{w}-\mathbf{w}^\star\|_0, k\}}$$

其中 $k = \rho \min\{m^2, r\}$。对于谱在 $[a, b]$ 且特征值方差为 $\Omega(1)$、特征基服从 Haar 均匀随机正交阵的 $\mathbf{A}$，非对角耦合以高概率给出 $m = \Theta(\sqrt{d})$ 与 $r = \Theta(d)$，从而 $k = \Theta(d)$。结合各坐标条件独立后的 Chernoff 界，Theorem 1 表明：即便从仅错 1 个坐标的稀疏初值出发，汉明距离也会在 $O(\log\log d)$ 步内迅速膨胀到 $\Omega(d)$，随后在 $e^{\Omega(d)}$ 步内一直被困在 $\Omega(d)$ 水平；通过受限最小特征值下界 $f(\mathbf{w}) \ge \frac{\Delta^2}{2}\lambda_{\min}(\mathbf{A}; \mathcal{W}-\mathbf{w}^\star)h(\mathbf{w})$，优化误差会从 $O(\Delta^2)$ 反向恶化至 $\Omega(\Delta^2 d)$ 并长期滞留，证明 Li & De Sa (2019) 的 $O(\Delta^2 d)$ 上界在该时间尺度上已达常数因子紧。同时，Theorem 2 证明只要条件数 $\kappa(\mathbf{A})$ 有界，任意特征基的到达时间上界都是 $e^{O(d)}$，说明 $e^{\Theta(d)}$ 刻画是紧的。将同一排斥框架用于高斯最小二乘（Theorem 4），在 $\Omega(d) \le n \le o(d^2)$ 范围内可得到 $\tau_{\mathcal{M}} > e^{\Omega(\min\{d, d^2/n\})}$——即便在 $n = \lceil d^{3/2}\rceil$、条件数已趋近 $1 + O(d^{-1/4})$ 的极良态区域，到达时间仍高达 $e^{\Omega(\sqrt{d})}$。作者还在附录中指出，该论证仅依赖梯度 Lipschitz 性与稀疏扰动下的非零坐标梯度 $\ell_1$ 下界，因此可直接推广到局部二次或带 Cauchy 惩罚的非二次/非凸目标。

**2. 势函数乘性漂移：基于 $|\mathbf{J}|$ 谱范数的对数级到达时间判据与相变谱系**

为了解释为何相同特征谱在特定特征基下可以极快收敛，作者引入了乘性漂移（multiplicative drift）分析（Proposition 5）：只要存在非负势函数 $\psi: \mathcal{W} \to [0, \infty)$ 满足 $\psi(\mathbf{w}^\star)=0$、在其余网格点 $\psi(\mathbf{w}) \ge 1$ 且全局有界 $\psi(\mathbf{w}) = O(d)$，同时单步期望以与维度无关的因子 $q \in (0,1)$ 收缩，那么由马尔可夫不等式即可推出 $\Pr(\tau_{\mathcal{M}} > t \mid \mathbf{w}^{(0)}) \le \psi(\mathbf{w}^{(0)}) q^t$，从而以高概率得到 $O(\log d)$ 到达时间。

基于这一工具，作者提炼出了区分 SR-GD 与连续 GD 的核心矩阵判据：与连续 GD 依赖谱范数 $\|\mathbf{J}\|_2 < 1$（特征基不变）不同，SR-GD 的加权 $\ell_1$ 势函数 $\langle \mathbf{y}, |\mathbf{w}-\mathbf{w}^\star| \rangle / \Delta$ 收缩依赖逐元素取绝对值后的谱范数 $\||\mathbf{J}|\|_2 < 1$。对角海森矩阵 $\mathbf{A} = \boldsymbol{\Lambda}$ 满足 $\||\mathbf{J}|\|_2 \le 1 - Sa/b$，因而仅需 $O(\log d)$ 步即可命中；而将其特征基做一次 Haar 随机旋转，就会令 $\||\mathbf{J}|\|_2 = \Theta(\sqrt{d})$，到达时间瞬间从 $O(\log d)$ 跳变到 $e^{\Omega(d)}$。该收缩框架还覆盖了对角占优海森、非正非对角项海森（此时 $|\mathbf{J}| = \mathbf{J}$）、近对角海森（$\sqrt{d}\|\mathbf{J} - \operatorname{diag}(\mathbf{J})\|_2 = O(1)$）以及常尺寸分块对角海森（后两类通过到达时间的指数矩构造势函数）。作为下界补充，Theorem 6 证明当初始汉明距离 $h^{(0)} = \Omega(d)$ 时，任意具有唯一网格解的海森都需要 $\Omega(\log d)$ 步，说明对数上界无法改进。把近对角分析应用于高斯最小二乘（Theorem 7），作者完整画出了样本量 $n$ 增长时的三相图景：$n = \Theta(d)$ 时为指数级 $e^{\Omega(d)}$，$n = \Theta(d^2 / \log d)$ 时与 Theorem 4 下界匹配为多项式级 $d^{\Theta(1)}$，而当 $n = \Omega(d^2 / \log\log d)$ 时进入最优对数区 $\Theta(\log d)$。

**3. 低秩海森解耦机制：汉明距离与优化误差的指数级分离**

在良态满秩设定下，大汉明距离必然通过受限最小特征值 $\lambda_{\min}(\mathbf{A}; \mathcal{W}-\mathbf{w}^\star) = \Omega(1)$ 迫使优化误差维持在 $\Omega(\Delta^2 d)$。但当海森矩阵低秩时，这一绑定会彻底瓦解。Theorem 8 考察秩为 $r = o(d)$、非零特征值为 $\Theta(d/r)$（使平均特征值 $d^{-1}\operatorname{tr}(\mathbf{A})$ 仍保持 $\Theta(1)$）且具 Haar 随机特征基的 $\mathbf{A}$：尽管零空间与离散网格的交集几乎必然只有零向量（因此 $\mathbf{w}^\star$ 仍是唯一网格极小值），但网格上受限最小特征值会塌缩至 $O(r/d)$。

在此机制下，从初始汉明距离 $h^{(0)} = \Omega(d)$ 出发，SR-GD 会在短短 $t_\star = O(\log(d/r))$ 步内将目标函数值压低到 $O(\Delta^2 r) = o(\Delta^2 d)$，与此同时汉明距离在多达 $T = (d/r)^{1-\epsilon}$ 步内仍以 $1 - o(1)$ 的概率维持在至少 $h^{(0)}/2 = \Omega(d)$。这表明在低秩高维问题（如过参数化高斯最小二乘 $n = o(d)$，Corollary 9）中，优化误差达到小值的时间可以比真正命中网格极小值的时间指数级提前，参数在近似零空间方向上长期漂移而不妨碍目标值快速下降。

**4. 离格极小值分析：吸收性失效与极小值位置引发的对数-指数跳变**

当连续最优解 $\mathbf{w}^\star \notin \mathcal{W}$ 时，网格极小值不仅可能不再唯一，还失去了马尔可夫链的吸收性：即使迭代抵达网格极小值 $\mathbf{v} \in \mathcal{W}^\circ$，只要 $\mathbf{A}(\mathbf{v}-\mathbf{w}^\star) \neq \mathbf{0}$，非零梯度就会通过随机舍入把迭代再次“踢出”极小值。Theorem 10 与 Proposition 11 证明，只要每个网格极小值落在网格边界上的坐标比例不超过常数 $\theta \in (0, 1/8)$（例如 $\mathbf{w}^\star$ 远离边界或邻近内部网格点），Haar 随机特征基的 $e^{\Omega(d)}$ 到达时间下界依然成立；不过与在格情形不同，大汉明距离本身不再自动保证大优化误差（除非 $\mathbf{w}^\star$ 足够靠近网格），因为当 $\mathbf{w}^\star$ 处于网格单元中心附近时，多个顶点目标值几乎相等。

更令人意外的是，在收缩条件原本完美成立的情形下，仅改变 $\mathbf{w}^\star$ 在网格单元内的亚像素位置就足以引发相变。Theorem 12 针对 $\|\mathbf{A} - \mathbf{I}_d\|_\infty \le C < 1/3$（含单位阵 $\mathbf{A} = \mathbf{I}_d$）、唯一网格极小值为 $\mathbf{0}$、初值固定为 $\Delta\mathbf{1}$ 的问题给出了鲜明对比：当 $\mathbf{w}^\star = \varepsilon\Delta\mathbf{1}$ 且 $0 \le \varepsilon \le 1/(8d)$ 时，加权 $\ell_1$ 势函数仍能保持收缩，到达时间为 $O(\log d)$；而一旦将 $\mathbf{w}^\star$ 移至 $\Delta\mathbf{1}/4$，即便海森矩阵、唯一网格极小值和初值完全不变，单步在 $\mathbf{0}$ 附近仍会将每个坐标以常数概率舍入离 $\mathbf{0}$，导致汉明距离与优化误差在 $e^{cd}$ 步内分别被锁定在 $\Omega(d)$ 与 $\Omega(\Delta^2 d)$，到达时间退化为紧的 $e^{\Theta(d)}$。与在格情形不同，这里的排斥力并非来自非对角耦合，而是源于网格极小值处不可消除的舍入噪声。

## 实验关键数据

### 主实验
作者在附录 H 中以 8-bit 定点网格（$M=127, \Delta=4/127, S=0.8, T=2^{16}$，每组 960 条轨迹）为主基准，系统验证了四大理论现象（数值结果见附录 H.2–H.6）：

| 实验场景 | 核心设定（$T=2^{16}$，960 轨迹） | 到达时间 / 命中表现 | 汉明距离与优化误差表现 | 对应理论 |
|---|---|---|---|---|
| 固定谱二次目标（特征基对比） | 特征值 $\{1,4\}$ 各半，稀疏初值 $\Delta\mathbf{e}_1$ | 对角阵中位 $\tau=1$；Haar 随机基在 $d=16 \to 64$ 从 $\approx 9$ 增至 $\approx 6{,}300$，$d>64$ 超过 $T$ | $d=1024$ 时 Haar 随机基 $\ge 950/960$ 条轨迹全程（$32 \le t \le T$）保持 $h^{(t)} \ge 0.13d$、误差 $\ge 0.1\Delta^2 d$ | Theorem 1, 2 & Prop. 5 |
| 高斯最小二乘（样本量相变） | $\mathbf{A}=\mathbf{X}^\top\mathbf{X}/n$，稠密初值 $\Delta\mathbf{1}$ | $n=4d$（$d\ge 128$）与 $n=\lceil d^{3/2}\rceil$（$d=1024$）中位 $\tau>T$；$n=\lceil d^2/\log d\rceil$ 从 $\approx 13$ 增至 $\approx 33$；$n \ge \lceil d^2/\log\log d\rceil$ 保持 $7$–$10$ | $n=4d$ 稀疏初值在 $d=1024$ 时 1st 百分位保持 $h^{(t)} \ge 0.07d$、误差 $\ge 0.03\Delta^2 d$ | Theorem 4, 6 & 7 |
| 低秩二次目标（误差-距离解耦） | $d=1024, r=32$，稠密初值 $\Delta\mathbf{1}$ | 无轨迹在 $T$ 步内命中网格极小值 | 全部 960 条轨迹 64 步内误差降至 $<0.332\Delta^2 r$（Haar）或 $<0.124\Delta^2 r$（高斯），但全程 $h^{(t)} > 0.728d$ | Theorem 8 & Cor. 9 |
| 离格极小值（位置跳变） | $\mathbf{A}=\mathbf{I}_d, \mathbf{w}^\star=\varepsilon\Delta\mathbf{1}$，稠密初值 $\Delta\mathbf{1}$ | $\varepsilon \in \{0, 1/(8d)\}$ 全部轨迹 16 步内命中（$d\le 1024$）；$\varepsilon=1/4$ 在 $d\ge 64$ 时 0 条命中 | $\varepsilon=1/4$ 在 $d=1024$ 时全部轨迹全程保持 $h^{(t)} \ge 0.18d$、误差 $\ge 0.04\Delta^2 d$（均值约 $d/4$ 与 $\Delta^2 d/16$） | Theorem 12 |

### 消融实验
为验证理论发现是否局限于固定步距定点网格或纯二次目标，作者进一步在精度变化、浮点格式、平滑非二次/非凸函数以及真实数据集模型上做了跨假设对照（附录 H.7–H.10）：

| 拓展维度 | 对照配置 | 关键实验指标 | 说明 |
|---|---|---|---|
| 定点位宽 $b \in \{4,8,16,32\}$ | 固定原单位初值 $\mathbf{w}^{(0)}=\mathbf{e}_1$，$\Delta_b=2^{3-b}$ | 对角阵中位 $\tau$ 为 $1, 3, 7$（$b=4,8,16$）；Haar 基在 $d=64$ 达 $\approx 9{,}800$ | 截断前以 $\Delta_b$ 归一化后的轨迹与位宽无关；4-bit 下 Haar 基末期误差比初值高 1 个数量级以上 |
| 浮点网格 FP8 / FP16 / FP32 | $\mathbf{w}^\star = 1.5\mathbf{1}$，$\mathbf{w}^{(0)}=(0,1.5,\dots,1.5)$ | 对角阵中位 $\tau \approx 2, 5, 11$；Haar 基在 $d=64$ 均增至 $\approx 2^{13}$；$\mathbf{A}=\mathbf{I}_d$ 偏移 $u_f/4$ 在 $d=64$ 均 0 命中 | 极小值邻域内浮点网格退化为间距 $u_f$ 的定点网格；$d=1024$ 时 FP8 误差停在 $\approx 3$（初值 $2.8$），FP32 降至 $2.81\times 10^{-12}$ |
| 平滑非二次/非凸目标 | Logistic（$\lambda \in \{0, 1/4\}$）与非凸 Cauchy（$\lambda=1/4$） | 单位基中位 $\tau$ 维持 $2^5$–$2^6$，Haar 基在 $d=64$ 达 $2^{11}$–$2^{13}$；$d=32$ 平移 $\Delta\mathbf{1}/4$ 使中位 $\tau$ 从 $40$–$58$ 飙升至 $9{,}798$–$13{,}198$（$d=64$ 时 0 命中） | $d=1024$ 时 Haar 基全部轨迹满足 $h^{(t)}\ge 0.08d$、误差 $\ge 0.08\Delta^2 d$；动态由极小值处局部海森决定，与全局凸性无关 |
| 真实数据模型（$\lambda=0.1$） | Gisette 逻辑回归（$d=5000$）、MNIST Softmax（$d=7850$）、两层 MLP（$d=6370$） | 原始网格稠密/均匀初值在 $T$ 内 0 命中（Gisette 稀疏初值扩散至约 375 维）；海森特征基对齐网格 960/960 全部命中（Gisette 稠密初值中位 $\approx 1.8\times 10^4$） | 在对齐网格上每维平移 $\Delta/1024$ 后，Gisette 命中降至 444–453/960，MNIST Softmax 降至 518–546/960 |

### 关键发现
- **特征基决定指数与对数的分水岭**：即使特征谱完全相同（甚至条件数趋近于 1，如 $n = \lceil d^{3/2} \rceil$ 的高斯最小二乘），只要海森特征基与网格坐标轴未对齐，SR-GD 就会因非对角耦合出现误差反向放大和指数级滞留；一旦旋转到海森特征基对齐的网格（包括 Gisette/MNIST 等真实任务），收敛速度立刻恢复到对数级。
- **浮点与非凸目标在局部遵循同一机制**：FP8/FP16/FP32 在最优解附近的局部网格本质上仍是等距定点网格，而强凸 Logistic 与非凸 Cauchy 只要在极小值处具有相同的局部海森谱（$\lambda=1/4$），就表现出几乎一致的到达时间与稳态误差，说明局部二阶结构而非全局凸性主导了低精度后期的随机舍入行为。
- **离格最优解具有高敏感性与非吸收性**：当 $\varepsilon = 1/(8d)$ 时，虽然所有轨迹在 16 步内都访问过网格极小值 $\mathbf{0}$，但因 $\mathbf{0}$ 不再吸收，后期仅有约 $e^{-1/8} \approx 88\%$ 的轨迹停留在 $\mathbf{0}$；一旦偏移达到 $\Delta/4$（或在真实高维对齐网格上偏移仅 $\Delta/1024$ 使 $d\varepsilon \gg 1/8$），命中率便断崖式下降。

## 亮点与洞察
- **跳出“加性扰动上界”范式，用离散马尔可夫链建立紧下界**：既往低精度分析只把随机舍入当成有界噪声叠加到实数 GD 上，因而无法判断 $O(\Delta^2 d)$ 误差项是否虚高；本文直接追踪坐标级汉明距离的出生-消亡过程，首次证明该误差下限在一般特征基下不仅不可避免，而且从单坐标扰动出发也会在 $O(\log\log d)$ 步内自发膨胀到位。
- **揭示 $\||\mathbf{J}|\|_2 < 1$ 这一坐标轴敏感判据**：连续优化的旋转不变性在定点网格上被坐标级舍入彻底打破，用逐元素绝对值矩阵 $|\mathbf{J}|$ 的谱范数替代 $\|\mathbf{J}\|_2$ 非常干净地解释了为何对角/对角占优/非正非对角矩阵与随机旋转矩阵之间存在指数级鸿沟。
- **对低精度训练与预处理设计的迁移启发**：真实数据实验展示“对齐海森特征基的网格”能让所有初值完全收敛，这为低精度训练中引入正交旋转变换（如 Hadamard/K-FAC 预处理、旋转量化）或优化器预条件器以压低 $|\mathbf{I}-\eta\mathbf{A}|$ 的非对角能量提供了直接的理论支撑。

## 局限与展望
- **理论设定仍以确定性全批量与等距定点为主**：主定理假设精确全批量梯度、固定步长、二次目标（或附录 G 中局部二次/特定可分离扰动）以及均匀定点网格；虽然附录 H 在浮点网格和真实数据上验证了现象延续，但对带小批量噪声的 SGD、动量法、Adam（含自适应预条件）以及动态学习率衰减的严格下界尚未建立。
- **低秩情形的下界时间尺度仍有收紧空间**：Theorem 8 仅证明了 $T = (d/r)^{1-\epsilon}$ 步内汉明距离保持 $\Omega(d)$，但数值实验（附录 H.5）显示即使在 $d/r = 32$ 时，汉明距离在 $T = 2^{16}$ 步内也始终高于 $0.728d$，说明低秩情形的真实到达时间远长于当前的多项式下界。
- **未给出面向实用训练的算法修复方案**：本文定位是基础理论剖析，指出了特征基失配与离格偏移的根源，但并未设计在训练期低开销近似对齐特征基或抑制离格舍入排斥的具体算法（例如动态平移网格、主权重补偿或块对角旋转预处理），这是后续值得推进的方向。

## 相关工作与启发
- **vs Li et al. (2017) & Li and De Sa (2019)**: 它们分析定点网格上的随机舍入 SGD，分别给出 $O(\Delta\sqrt{d})$ 与 $O(\Delta^2 \kappa_1^2)$（二次问题上为 $O(\Delta^2 d)$）的期望优化误差上界；本文则通过构造下界证明在随机特征基下 $O(\Delta^2 d)$ 在指数级时间内是常数因子紧的，同时揭示了当特征基对齐或海森低秩时误差和到达时间可以远优于最坏上界。
- **vs Xia et al. (2024, 2025)**: 它们研究浮点与定点随机舍入 GD，证明只要单步更新量远大于网格间距 $\Delta$，实数空间的收敛率即可保持；本文则聚焦更新量进入网格尺度 $\Delta$ 后的晚期动态，补全了“逼近极小值后究竟是迅速命中还是被困在 $\Omega(\Delta^2 d)$ 误差平台”这一空白。
- **vs Ozkara et al. (2025) & Liu et al. (2025)**: 它们针对低精度 LLM 训练中的 Adam 与 mini-batch SGD with SR 推导了含维度依赖项（如 $O(d)$ 或 $O(\Delta\sqrt{d})$）的上界；本文虽在更简化的二次模型上展开，但给出的特征基旋转敏感性与极小值位置效应为理解现代低精度（FP8/FP4）大模型训练中“随机舍入仍出现损失平台”提供了清晰机理。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在定点随机舍入 GD 上建立到达时间与优化误差的紧下界，揭示特征基旋转与极小值亚格位置诱发的对数-指数相变，视角极其锐利。
- 实验充分度: ⭐⭐⭐⭐☆ 理论论文却配有极为扎实的数值验证（960 条轨迹路径统计、置信区间），并延伸至浮点格式、非凸损失与真实数据模型；唯一缺憾是未覆盖 SGD/Adam 等实用随机优化器。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、定义严谨、定理与证明草图衔接自然，主文与长达百页的附录分工明确，读来毫无冗余。
- 价值: ⭐⭐⭐⭐⭐ 为低精度训练的理论基础补上了关键下界拼图，对理解量化误差平台及设计旋转/预条件低精度优化算法具有重要指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent](broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen.md)
- [\[ICLR 2027\] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization](rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz.md)
- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[AAAI 2027\] The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads](../../AAAI2027/optimization/the_one-step_symmetry_defect_of_stochastic_gradient_descent_where_noise-only_dif.md)
- [\[ICLR 2026\] On the Convergence Direction of Gradient Descent](../../ICLR2026/optimization/on_the_convergence_direction_of_gradient_descent.md)

</div>

<!-- RELATED:END -->
