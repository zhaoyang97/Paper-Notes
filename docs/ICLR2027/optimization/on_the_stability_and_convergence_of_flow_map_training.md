---
title: >-
  [论文解读] On the Stability and Convergence of Flow Map Training
description: >-
  [ICLR 2027][优化/理论][流映射] 本文从泛函优化视角建立了 MeanFlow 与 Lagrangian 流映射训练的收敛与稳定性理论，证明停止梯度诱导的梯度流可解析收敛至真实流映射，并揭示离散梯度下降会因无界微分算子发散，而指数 $p \ge 0.5$ 的自适应归一化（尤其 $p=1$）能够约束更新量并保证在真实解邻域内收敛。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "流映射"
  - "MeanFlow"
  - "停止梯度"
  - "泛函梯度流"
  - "自适应归一化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On the Stability and Convergence of Flow Map Training

**会议**: ICLR 2027  
**arXiv**: [2610.20674](https://arxiv.org/abs/2610.20674)  
**OpenReview**: [https://openreview.net/forum?id=YDa8hCw653](https://openreview.net/forum?id=YDa8hCw653)  
**领域**: 优化/理论  
**关键词**: 流映射, MeanFlow, 停止梯度, 泛函梯度流, 自适应归一化  
**网页版**: [https://papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/](https://papernotes.org/ICLR2027/optimization/on_the_stability_and_convergence_of_flow_map_training/)  

## 一句话总结
本文从泛函优化视角建立了 MeanFlow 与 Lagrangian 流映射训练的收敛与稳定性理论，证明停止梯度诱导的梯度流可解析收敛至真实流映射，并揭示离散梯度下降会因无界微分算子发散，而指数 $p \ge 0.5$ 的自适应归一化（尤其 $p=1$）能够约束更新量并保证在真实解邻域内收敛。

## 研究背景与动机
扩散模型与流匹配（flow matching）已经在图像、音频、视频乃至文本生成中取得极高保真度，但推理阶段仍需对常微分方程做数十到上百步数值积分，带来高昂的网络评估开销。为了实现单步或极少步生成，流映射（flow map）方法直接学习任意两个时刻 $s \le t$ 之间的 ODE 解算子 $\Phi(x_s, s, t)$，从而只需一次前向传播即可将噪声映射为样本。近年来围绕流映射提出了 MeanFlow、Lagrangian（等价于加权后的 Align Your Flow AYF-LMD）、ESD/LSD 等多种训练目标，但在实际训练中几乎无一例外地依赖一组经验技巧：在回归目标中插入停止梯度（stop gradient）算子、对损失施加自适应归一化权重、精心挑选时间对采样分布等。

尽管这些技巧在实践中决定着训练成败，其背后的理论机理却长期处于空白状态。停止梯度算子虽然消除了二阶反向传播的计算负担，但它改变了更新方向，以至于 MeanFlow 诱导的更新矢量场甚至不是任何标量损失的真实梯度，实践中也能观察到训练损失并不单调趋近于零。这就引发了一个根本疑问：带停止梯度的目标在动力学上究竟会不会收敛到真实流映射？另一方面，即便连续时间下的优化方向正确，离散步长训练依然极易失稳，自适应归一化为何能显著压低 FID、指数 $p$ 又该如何选取，此前同样缺乏第一性原理的解释。

本文选择在泛函空间（函数空间的 $L^2$ 内积）中直接剖析 MeanFlow 与 Lagrangian 目标的训练动力学，将无限维优化转化为可精确求解的偏微分方程，从而把经验技巧背后的收敛性与稳定性机制彻底拆解清楚。**核心 idea：通过特征线法求出带停止梯度的泛函梯度流解析解以证明其必然收敛至真实流映射，同时构造离散梯度下降的发散反例，并证明自适应归一化（$p \ge 0.5$ 控界、$p=1$ 保证邻域收敛）是抵消无界微分算子放大误差的关键机制。**

## 方法详解

### 整体框架
本文并非提出新的生成模型架构，而是为流映射训练建立一套从连续时间到离散迭代的泛函分析框架。研究对象是用平均速度 $u(x,s,t)$ 参数化的流映射 $\Phi(x,s,t) = x + (t-s)u(x,s,t)$，该参数化天然保证对角线恒等条件 $\Phi(x,s,s)=x$。论文围绕由欧拉恒等式导出的 MeanFlow 目标和由拉格朗日恒等式导出的 Lagrangian 目标展开三层递进分析：首先在 $L^2(\mathbb{R}^d \times \Delta)$ 内积下定义带采样密度 $\rho(x,s,t)$ 的泛函梯度并写出连续时间梯度流 PDE；其次用特征线法求得两种目标下流映射的精确闭式演化轨迹，并由此推导出 $L^\infty$ 与 $L^2$ 收敛速率；最后转向实际使用的离散梯度下降，证明固定步长更新在任意小初值误差下都可能发散，并分析自适应归一化更新如何恢复更新有界性与邻域收敛。

### 关键设计

**1. 泛函梯度流与特征线闭式解：证明停止梯度仍能精确收敛至真实流映射**

针对“停止梯度改变了更新方向、无法保证最小化原损失”的疑虑，作者在无限维函数空间中取 $L^2(\mathbb{R}^d \times \Delta)$ 内积，将带采样密度 $\rho(x,s,t)$ 的回归损失写成泛函形式。由于目标项 $u_{\mathrm{tgt}}$ 被包裹在停止梯度内，求 Fréchet 导数时它被视作常数，因此泛函梯度简洁地等于 $\rho(u - u_{\mathrm{tgt}})$。代入连续时间梯度流 $\partial_\tau u_\tau = -\nabla_u \mathcal{L}(u_\tau)$ 后，MeanFlow 导出一个线性一阶偏微分方程，而 Lagrangian 虽然因 $u_\tau$ 嵌套在速度场 $v$ 内部而导出非线性 PDE，两者却都可以借助特征线法（method of characteristics）求出精确闭式解：

$$\Phi_{\tau}^{\mathrm{MF}}(x,s,t) = \Phi_0\big(\Phi^{\star}(x,s,t_{\tau}),\, t_{\tau},\, t\big), \qquad \Phi_{\tau}^{\mathrm{L}}(x,s,t) = \Phi^{\star}\big(\Phi_0(x,s,s_{\tau}),\, s_{\tau},\, t\big)$$

其中 $t_\tau = t - (t-s)F^{-1}(\tau)$ 随优化时间 $\tau$ 单调递增并趋近于 $t$，$s_\tau = s + (t-s)F^{-1}(\tau)$ 单调递减并趋近于 $s$，衰减因子 $F^{-1}(\tau)$ 由采样密度 $\rho$ 决定。这两个闭式解清晰揭示了两种目标的几何分工：MeanFlow 在训练过程中先用真实流 $\Phi^\star$ 将样本推进到越来越靠后的时刻 $t_\tau$，剩余路段交由初始映射 $\Phi_0$ 补齐；Lagrangian 则相反，先用初始映射走一小段到越来越靠前的 $s_\tau$，再由真实流接管到终点 $t$。随着 $\tau \to \infty$，初始映射的区间收缩为零，两者从相反方向逐点收敛至真实流映射 $\Phi^\star$。

**2. $L^\infty$ 与 $L^2$ 收敛速率对比：揭示 MeanFlow 对速度场膨胀性的天然优势**

仅仅证明逐点收敛还不足以区分两种目标在实践中的优劣。利用闭式解与 Grönwall 不等式，作者在 $\rho \ge \rho_{\min} > 0$ 且初值与速度场有界（$\|u_0\|_\infty, \|v\|_\infty \le M$）的温和假设下，分别给出了 $L^\infty$ 收敛界。对于 MeanFlow，误差以 $2M(t-s)e^{-\rho_{\min}\tau}$ 的指数速率衰减，完全不依赖速度场 $v$ 的 Lipschitz 常数；而对于 Lagrangian，由于真实流映射 $\Phi^\star$ 作用在初始映射的输出上，其误差会被流映射本身的 Lipschitz 常数放大，收敛界中不可避免地出现指数因子 $e^{L(t-s_\tau)}$（作者在附录中构造了分段线性速度场证明该 $e^L$ 因子紧致、不可消除）。

进一步地，借助物质导数算子 $\mathcal{D}_v = v \cdot \nabla_x + \partial_s$ 并沿真实轨迹做变量替换，作者证明了 MeanFlow 的平均速度误差在加权 $L^2(p_s/\rho)$ 范数下同样以 $e^{-\rho_{\min}\tau}$ 指数衰减。同时，附录中的 Proposition 2 刻画了采样密度 $\rho(x,s,t) \asymp g(t-s)$ 在对角线附近的行为：只有满足 $\int_0^1 \frac{1}{r g(r)}\mathrm{d}r = \infty$ 时，特征线才不会在有限时间内撞击 $s=t$ 边界，否则内部解将被边界噪声牵引。

**3. 离散梯度下降发散反例：定位训练失稳的根源是无界微分算子**

连续时间梯度流能全局收敛，但实际训练使用的是固定步长 $\eta$ 的离散梯度下降 $u_{k+1} = u_k - \eta \nabla_u \mathcal{L}(u_k)$。作者指出，MeanFlow 与 Lagrangian 的泛函梯度中都含有微分算子（分别为 $(t-s)\mathcal{D}_v$ 和 $(t-s)\partial_t$），而微分算子在函数空间上是无界的，会对高频或高阶误差模式产生剧烈放大。

基于这一机制，Proposition 1 构造了显式反例：对任意步长 $\eta > 0$、任意小的初值误差上界 $\varepsilon > 0$ 以及任意光滑正密度 $\rho$，只要将初始误差取为高阶多项式模态 $e_0 = \varepsilon(t-s)^m a$（并乘以紧支集光滑截断函数，使 $\eta(m+1) > 2$），那么在 MeanFlow 下（对任意速度场 $v$）以及在 Lagrangian 下（即使速度场退化为 $v=0$），每一步迭代都会把误差乘以 $1 - \eta(m+1)$，从而在 $L^2(\rho)$ 与 $L^\infty$ 范数下同步发散。这说明流映射 PDE 具有内在刚性（stiffness），单纯减小固定学习率永远无法同时覆盖所有高阶模态。

**4. 自适应归一化更新：用 $p \ge 0.5$ 控界并用 $p=1$ 建立邻域收敛保证**

既然发散源于残差 $r_k := u_k - u_{\mathrm{tgt}, k}$ 被无界算子放大，自然对策是按残差范数动态缩放更新步长。作者考察了与 MeanFlow 经验权重直接对应的泛函自适应归一化迭代：

$$u_{k+1} = u_k - \eta \rho \frac{r_k}{\left(\|r_k\|_{L^2(\rho)}^2 + c\right)^p}$$

其中 $c > 0$ 为防除零小常数，$p$ 为归一化指数。Theorem 4 给出了清晰的分水岭：只要 $p \ge 0.5$，分子上的残差范数与分母上的归一化项互相制衡，单步更新的 $L^2(p_s/\rho)$ 范数便具有一致上界，彻底杜绝单步爆炸；更进一步，当 $p = 1$ 时，只要残差平方范数至多随迭代步数线性增长（从而保证有效总步长 $\sum_i (\|r_i\|_{L^2(\rho)}^2 + c)^{-1} = \infty$），MeanFlow 的离散迭代必然进入并停留在真实平均速度 $u^\star$ 周围半径为 $\mathcal{O}(\eta^{1/2})$ 的邻域球内。这一结论恰好解释了原始 MeanFlow 论文在 ImageNet $256 \times 256$ 从头训练时发现 $p=1.0$ 效果最佳的经验现象。

### 损失函数 / 训练策略
论文在图像蒸馏实验中采用与理论公式一一对应的自适应加权 MeanFlow 损失与 Lagrangian 损失，权重取为 $w = \mathrm{sg}\big((\|u_k - u_{\mathrm{tgt},k}\|_2^2 + c)^{-p}\big)$，其中 $c = 10^{-3}$，消融范围覆盖 $p \in \{0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50\}$。CIFAR-10 教师模型采用预训练的 OT-CFM（EMA），FFHQ $64 \times 64$ 教师模型采用由 EDM VE 去噪器转换的流匹配模型；学生骨干均为改进时间嵌入的 EDM2 风格 U-Net（参数量分别为 54.7M 与 59.9M）。时间嵌入输入为 $(s, t-s)$，50% 样本采自对角线 $s=t$，其余非对角线样本从 LogitNormal 分布采样后取序对；使用 Adam 优化器（学习率 CIFAR-10 为 $2\times 10^{-3}$，FFHQ 为 $1\times 10^{-3}$），batch size 为 256，warmup 2.5k 步，总训练 200k 步，EMA 衰减率 0.9999，bf16 混合精度训练，所有结果报告 3 个随机种子的均值与标准差。

## 实验关键数据

### 主实验
在 CIFAR-10 与 FFHQ $64 \times 64$ 上使用 MeanFlow 损失蒸馏预训练教师模型，比较不同自适应归一化指数 $p$ 在 NFE = 1、2、4 下的 FID（越低越好，3 次运行均值 $\pm$ 标准差）：

| $p$ | 更新有界 | CIFAR-10 NFE 1 | CIFAR-10 NFE 2 | CIFAR-10 NFE 4 | FFHQ $64\times 64$ NFE 1 | FFHQ $64\times 64$ NFE 2 | FFHQ $64\times 64$ NFE 4 |
|---|---|---|---|---|---|---|---|
| 0.00 | ✗ | $10.62 \pm 0.21$ | $10.00 \pm 0.69$ | $9.60 \pm 0.61$ | $15.38 \pm 0.84$ | $12.67 \pm 0.60$ | $12.49 \pm 0.43$ |
| 0.25 | ✗ | $6.81 \pm 0.23$ | $6.70 \pm 0.30$ | $6.49 \pm 0.18$ | $10.92 \pm 0.43$ | $9.46 \pm 0.97$ | $9.72 \pm 0.68$ |
| 0.50 | ✓ | $5.51 \pm 0.06$ | $5.55 \pm 0.36$ | $4.93 \pm 0.37$ | $8.93 \pm 0.21$ | $7.89 \pm 0.68$ | $8.15 \pm 0.53$ |
| 0.75 | ✓ | **5.46** $\pm 0.06$ | **5.05** $\pm 0.16$ | $4.78 \pm 0.04$ | **8.67** $\pm 0.30$ | $6.86 \pm 0.91$ | **7.69** $\pm 0.74$ |
| 1.00 | ✓ | $5.61 \pm 0.20$ | $5.17 \pm 0.05$ | $4.69 \pm 0.04$ | $10.11 \pm 0.21$ | **5.64** $\pm 1.11$ | $7.85 \pm 0.72$ |
| 1.25 | ✓ | $5.93 \pm 0.19$ | $5.25 \pm 0.08$ | **4.46** $\pm 0.04$ | $12.70 \pm 0.04$ | $9.48 \pm 4.69$ | $9.89 \pm 4.17$ |
| 1.50 | ✓ | $6.32 \pm 0.26$ | $5.37 \pm 0.54$ | $5.48 \pm 1.53$ | $20.25 \pm 1.56$ | $57.25 \pm 35.14$ | $13.92 \pm 0.46$ |

### 消融实验
附录 Table 2 给出了 CIFAR-10 上改用 Lagrangian 损失时，不同归一化指数 $p$ 对应的 FID（3 次运行均值 $\pm$ 标准差），验证了理论预测的“$p \ge 0.5$ 显著稳定、且 Lagrangian 整体弱于 MeanFlow”双重结论：

| 配置 ($p$) | CIFAR-10 NFE 1 | CIFAR-10 NFE 2 | CIFAR-10 NFE 4 | 说明 |
|---|---|---|---|---|
| Lagrangian ($p=0.00$) | $74.01 \pm 8.71$ | $25.82 \pm 3.51$ | $9.75 \pm 1.16$ | 无自适应归一化，表现最差 |
| Lagrangian ($p=0.25$) | $56.61 \pm 1.46$ | $21.51 \pm 0.85$ | $8.14 \pm 0.71$ | 仍处于理论无界区，FID 偏高 |
| Lagrangian ($p=0.50$) | $51.99 \pm 8.56$ | $19.24 \pm 1.30$ | $6.80 \pm 0.15$ | 进入有界更新区，误差显著下降 |
| Lagrangian ($p=0.75$) | $42.54 \pm 1.87$ | $15.25 \pm 1.06$ | **5.94** $\pm 0.24$ | NFE 4 最优 |
| Lagrangian ($p=1.00$) | **39.58** $\pm 5.96$ | **13.94** $\pm 2.17$ | $6.35 \pm 0.67$ | NFE 1/2 最优，与 MeanFlow 相比仍大幅落后 |
| Lagrangian ($p=1.25$) | $54.33 \pm 7.59$ | $21.00 \pm 3.00$ | $8.06 \pm 1.17$ | 过度归一化导致有效步长衰减 |
| Lagrangian ($p=1.50$) | $45.85 \pm 2.94$ | $20.32 \pm 1.93$ | $8.47 \pm 1.05$ | 过度归一化，收敛变慢 |

### 关键发现
- **理论闭式解精确复现合成训练轨迹**：在一维高斯到高斯（$\mathcal{N}(0,1) \to \mathcal{N}(1,0.36)$）的 $129\times 33\times 33$ 离散网格查找表实验中，MeanFlow 与 Lagrangian 在多个优化时刻 $\tau$ 下学到的平均速度曲线与 Theorem 1 闭式预测几乎完全重合；更改时间权重 $\rho = (t-s)^a$ 时，$a<0$ 的内部解确实在理论撞击时刻附近受边界变化干扰而出现更高 MSE。
- **$p \in [0.5, 1.0]$ 是跨数据集、跨目标的稳定甜蜜区**：在 MeanFlow 下，CIFAR-10 单步 FID 从 $p=0$ 的 $10.62$ 降至 $p=0.75$ 的 $5.46$（降幅近半），FFHQ $64\times 64$ 从 $15.38$ 降至 $8.67$；当 $p > 1$（尤其 $p=1.5$）时，过度归一化使有效步长过小且方差剧增（FFHQ NFE 2 飙升至 $57.25 \pm 35.14$）。
- **高 Lipschitz 膨胀速度场显著放大 Lagrangian 劣势**：在 64 维线性膨胀流 $v(x,t) = \lambda x$ 的 MLP 实验中（$\lambda \in [0.25, 4]$），MeanFlow 在所有 $\lambda$ 下相对 $L^2$ 误差均低于 Lagrangian，且当 $\lambda > 3.5$ 时 Lagrangian 直接训练失败，与 Theorem 2 中 $e^L$ 因子一致。
- **高阶误差模态验证 PDE 刚性**：将初始误差设为 $(t-s)^k$（$k=2,8,24$）时，随着 $k$ 增大，保持稳定所需的学习率 $\eta$ 必须按 $1/k$ 量级收缩，直观印证了 Proposition 1 的发散机制。

## 亮点与洞察
- **用特征线法把“非梯度”停止梯度动力学彻底透明化**：此前学界已知 MeanFlow 更新不是任何标量损失的梯度，但本文直接解出连续梯度流 PDE 的闭式解，让人一眼看清 MeanFlow 与 Lagrangian 是如何从时间区间两端对称地用真实流替换初始映射的。
- **同时解释了“为何必须归一化”与“为何 $p$ 不能太大或太小”**：Proposition 1 把训练发散归因于微分算子无界性与 PDE 刚性，Theorem 4 则精确标定 $p \ge 0.5$ 为有界阈值、$p=1$ 为邻域收敛点，而 $p>1$ 会因分母增长过快破坏有效总步长发散条件，理论曲线与 FID 的 U 形谷底严丝合缝。
- **面向连续时间一致性模型与通用自蒸馏的迁移价值**：由于连续时间一致性模型可视作固定终点 $t=1$ 的 MeanFlow 特例，本文关于停止梯度特征线演化、采样密度边界条件及自适应梯度归一化的分析框架可直接迁移到一致性模型切线归一化（tangent normalization）与时间权重调度设计中。

## 局限与展望
- **理论仅覆盖 MeanFlow 与 Lagrangian 两类目标**：作者明确指出，本文尚未涵盖原始无停止梯度的 ESD/LSD 目标以及使用 EMA 教师的 Terminal Velocity Matching（TVM）等变体的梯度流收敛证明。
- **泛函设定忽略了神经网络参数化几何与随机性**：分析假设采用确定性精确梯度以及无空间耦合的 $L^2$ 泛函内积，未计入神经切线核（NTK）诱导的预条件效应、mini-batch 随机梯度噪声以及实践中常用的 50% 对角线采样比例对收敛动力学的影响。
- **理论归一化与工程实现存在细微落差**：Theorem 4 依赖全局积分残差范数 $\|r_k\|_{L^2(\rho)}^2$，而实际图像实验采用的是逐样本（per-sample）的 $L^2$ 残差加权，将全局界推广至逐样本自适应权重与 Adam 优化器是后续值得深入的方向。

## 相关工作与启发
- **vs MeanFlow (Geng et al., 2025; 2026) & Align Your Flow (Sabour et al., 2025)**: 前者提出 MeanFlow 目标与自适应损失加权、后者提出 AYF-EMD/LMD 蒸馏方法，均以经验观察为主；本文证明 AYF-LMD 在加权意义下等价于 Lagrangian 目标，并为两者的停止梯度与 $p=1$ 归一化提供了首个严格收敛与稳定性理论。
- **vs Non-Gradient Vector Flow (Goldstein et al., 2026)**: 该工作指出 MeanFlow 更新不是标量损失的梯度并担忧伪极小点问题；本文则证明在泛函梯度流意义下，带停止梯度的 MeanFlow 并不会停滞在局部伪极小点，而是必然收敛到真实流映射。
- **vs 同期工作 Shen et al. (2026)**: 同期工作基于停止梯度回归原理同样推出了 MeanFlow/Lagrangian 的闭式梯度流和 $L^\infty$ 界，但其结论限于均匀权重 $\rho=1$；本文将其推广到一般采样密度 $\rho(x,s,t)$，新增了 $L^2$ 收敛速率，并独立完成了离散梯度下降发散与自适应归一化收敛分析。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在一般采样密度下给出流映射停止梯度泛函梯度流闭式解，并从 PDE 刚性与自适应归一化角度完整解释离散训练稳定性。
- 实验充分度: ⭐⭐⭐⭐☆ 合成网格实验精准验证闭式轨迹与边界效应，CIFAR-10 与 FFHQ 64×64 补齐了高维图像消融，但缺少更大分辨率或从头训练（非蒸馏）场景验证。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰严谨，几何直觉（双向替换初始映射）与经验技巧的对应关系交代得非常透彻。
- 价值: ⭐⭐⭐⭐⭐ 为流映射与连续时间一致性模型中最核心却最神秘的两个工程技巧（stop gradient 与 adaptive weighting）奠定了坚实的理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] The Road Taken: The Role of Optimizers at the Edge of Stability](the_road_taken_the_role_of_optimizers_at_the_edge_of_stability.md)
- [\[NeurIPS 2025\] Unveiling the Power of Multiple Gossip Steps: A Stability-Based Generalization Analysis in Decentralized Training](../../NeurIPS2025/optimization/unveiling_the_power_of_multiple_gossip_steps_a_stability-based_generalization_an.md)
- [\[NeurIPS 2026\] Edge of Stochastic Stability: Revisiting the Edge of Stability for SGD](../../NeurIPS2026/optimization/edge_of_stochastic_stability_revisiting_the_edge_of_stability_for_sgd.md)
- [\[ICLR 2027\] AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games](altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games.md)
- [\[ICLR 2027\] ExpertMuon-Compass: Alignment-Guided Step Sizes for Mixture-of-Experts Training](expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training.md)

</div>

<!-- RELATED:END -->
