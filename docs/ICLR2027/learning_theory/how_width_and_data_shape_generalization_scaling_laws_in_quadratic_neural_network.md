---
title: >-
  [论文解读] How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks
description: >-
  [ICLR 2027][学习理论][缩放律] 本文通过将带 $\ell_2$ 正则化的有限宽两层二次神经网络 ERM 映射为带秩约束的半正定矩阵感知问题，并借助非渐近近似消息传递（AMP）状态演化方程，刻画了特征学习机制下超额测试误差随宽度、样本数、正则化强度与目标谱结构联合变化的完整相图，证明有限宽度不仅决定容量，还作为隐式正则化器在最优宽度处达到与最优权重衰减及训练后剪枝等价的贝叶斯最优缩放率。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "缩放律"
  - "二次神经网络"
  - "特征学习"
  - "隐式正则化"
  - "近似消息传递"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks

**会议**: ICLR 2027  
**arXiv**: [2606.28242](https://arxiv.org/abs/2606.28242)  
**OpenReview**: [https://openreview.net/forum?id=BspLB4V0W5](https://openreview.net/forum?id=BspLB4V0W5)  
**代码**: [https://github.com/SPOC-group/WidthQuadraticNetworks](https://github.com/SPOC-group/WidthQuadraticNetworks)  
**领域**: 学习理论  
**关键词**: 缩放律, 二次神经网络, 特征学习, 隐式正则化, 近似消息传递  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/](https://papernotes.org/ICLR2027/learning_theory/how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network/)  

## 一句话总结
本文通过将带 $\ell_2$ 正则化的有限宽两层二次神经网络 ERM 映射为带秩约束的半正定矩阵感知问题，并借助非渐近近似消息传递（AMP）状态演化方程，刻画了特征学习机制下超额测试误差随宽度、样本数、正则化强度与目标谱结构联合变化的完整相图，证明有限宽度不仅决定容量，还作为隐式正则化器在最优宽度处达到与最优权重衰减及训练后剪枝等价的贝叶斯最优缩放率。

## 研究背景与动机
缩放律已成为理解现代深度学习系统性能随数据量、模型规模和计算量变化的核心工具。然而，现有关于缩放律的理论工作大多集中在固定特征或无限宽机制（如核回归、随机特征模型），其中增加参数量不会改变学到的表征，模型宽度对特征学习的真正作用被抹平；另一类关注特征学习机制的近期研究则主要刻画连续时间总体动力学或在线 SGD 极限，由训练时间或步长乘以迭代次数主导，无法直接回答有限样本经验风险最小化（ERM）下的测试误差、训练误差与插值行为如何随参数量和样本数联合缩放。

这一空白背后的核心矛盾在于：在真实的特征学习模型中，有限网络宽度既限制了模型表达能力，又使优化问题变为非凸，导致标准凸分析与全秩理论（如 $p \ge d$ 的二次网络分析）无法直接迁移；与此同时，现实数据往往具有幂律衰减的谱结构，样本有限时学习器会在拟合低阶强信号方向与过拟合噪声方向之间产生复杂的权衡，甚至出现双下降与插值峰。如果不能把网络宽度 $p$、样本量 $n$、权重衰减 $\lambda$ 和目标谱衰减指数 $\gamma$ 放在同一个可解析框架下，就无法分清宽度究竟是纯粹的容量旋钮，还是会像正则化一样重塑学到的特征谱。

为了在保持可解性的同时抓住真正的特征学习机制，本文选取了高维幂律目标上的中心化二次两层神经网络作为最小非平凡模型，将权重空间中的有限宽 ERM 精确等价为半正定锥上的低秩核范数正则化矩阵感知问题。**核心 idea：利用有限宽诱导的秩约束与非渐近 AMP 状态演化方程，将学到的二次特征矩阵刻画为目标矩阵加 GOE 噪声后的谱阈值化与 rank-$p$ 截断，从而显式推导出宽度与样本量联合作用的泛化相图，并揭示有限宽度作为隐式正则化器可达到贝叶斯最优缩放率。**

## 方法详解

### 整体框架
本文研究输入维度 $d \gg 1$、隐藏层宽度 $p = \Theta(d^\rho)$、样本量 $n = \Theta(d^\alpha)$、有效正则化 $\tilde{\lambda} = \lambda\sqrt{p/d} = \Theta(d^\ell)$ 的高维缩放极限下的 $\ell_2$ 正则化 ERM 问题。输入为独立标准高斯向量，标签由具有幂律谱衰减特征值 $\{\sqrt{d}i^{-\gamma}/\sqrt{\zeta(2\gamma)}\}_{i=1}^d$（$\gamma > 1/2$）的对称目标矩阵与方差为 $\Delta \ge 0$ 的高斯噪声生成。整个理论分析流水线分为四个前后衔接的阶段：先将两层二次网络重参数化为低秩半正定矩阵感知问题，再通过高斯普适性与副本对称 AMP 推导非渐近状态演化方程，接着基于 BBP 尖峰加半圆谱分解求解低正则与高正则下的完整缩放相图，最后对比最优权重衰减、最优宽度与训练后谱剪枝三种正则化路径的缩放率。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["高维高斯样本与幂律谱目标<br/>n=Θ(d^α), p=Θ(d^ρ), γ>1/2"] --> B["低秩矩阵感知等价重构<br/>S=W^T W/√(pd), rk(S)≤p"]
    B --> C["非渐近 AMP 状态演化<br/>谱截断去噪器与 (δ, ε) 方程组"]
    C --> D["BBP 尖峰+半圆谱渐近分析<br/>区分欠正则、过正则与秩坍塌"]
    D -->|ℓ < α/2-1| E["欠正则四相图<br/>低宽衰减→过拟合→插值后下降→平台"]
    D -->|α/2-1 < ℓ < α-3/2| F["过正则两相图<br/>低宽衰减→全宽平台"]
    E --> G["三种最优正则化路径对比<br/>最优 λ / 最优宽度 / 训练后剪枝"]
    F --> G
```

### 关键设计

**1. 低秩矩阵感知等价重构：把网络宽度转化为显式秩约束**

直接分析两层神经网络权重空间中的全局极小值非常困难，但中心化二次激活函数 $\sigma_j(z) = z^2 - \|\boldsymbol{w}_j\|_2^2/d$ 允许将网络输出改写为矩阵内积 $f(\boldsymbol{x}_\mu; \boldsymbol{W}) = \operatorname{Tr}[\boldsymbol{S}\boldsymbol{G}_\mu]$，其中 $\boldsymbol{S} = \boldsymbol{W}^\top\boldsymbol{W}/\sqrt{pd} \in \mathbb{R}^{d\times d}$，$\boldsymbol{G}_\mu = (\boldsymbol{x}_\mu\boldsymbol{x}_\mu^\top - \boldsymbol{I}_d)/\sqrt{d}$。当第一层权重在 $\mathbb{R}^{p\times d}$ 上变化时，$\boldsymbol{S}$ 恰好遍历秩不超过 $p$ 的半正定矩阵锥，而原本的权重衰减 $\lambda\|\boldsymbol{W}\|_F^2$ 精确转化为迹（核范数）正则化 $d\tilde{\lambda}\operatorname{Tr}(\boldsymbol{S})$。

$$
\boldsymbol{\hat{S}} = \arg\min_{\boldsymbol{S}\succeq 0,\,\mathrm{rk}(\boldsymbol{S})\le p}\left\{\sum_{\mu=1}^{n}\left(y_\mu - \operatorname{Tr}[\boldsymbol{S}\boldsymbol{G}_\mu]\right)^2 + d\tilde{\lambda}\operatorname{Tr}(\boldsymbol{S})\right\}, \quad \tilde{\lambda} = \lambda\sqrt{\frac{p}{d}}
$$

这一重构把两个关键机制清晰分离：显式权重衰减控制核范数稀疏性，而有限宽度 $p < d$ 引入非凸秩约束，迫使学习器只保留最多 $p$ 个主特征方向。与前人 $p \ge d$ 的凸核范数问题不同，正是这个 $\mathrm{rk}(\boldsymbol{S}) \le p$ 的截断使宽度能够充当隐式正则化器。

**2. 非渐近 AMP 状态演化：用标量方程刻画有限宽 ERM 的谱与泛化误差**

为了在非凸秩约束下定量预测超额测试误差 $\mathcal{E}(\boldsymbol{\hat{W}})$ 与训练损失，本文采用高斯普适性替换（用 $\text{GOE}(d)$ 矩阵替代二次特征矩阵 $\boldsymbol{G}_\mu$）并结合处理不可分正则项的副本对称 AMP 状态演化框架。核心一步是解析求解带半正定与秩约束的矩阵去噪器：借助 Von Neumann 迹不等式，最优去噪输出与输入矩阵共享特征向量，仅对其按降序排列的前 $p$ 个特征值做 ReLU 平移截断，其余特征值全部置零。

由此得到 Result 1：在 $n, p, d \gg 1$ 时，学到的矩阵在分布上等价于目标矩阵叠加强度为 $\delta$ 的 GOE 噪声并做平移截断后的低秩投影，而测试误差与训练损失完全由标量参数 $(\delta, \epsilon)$ 决定：

$$
\boldsymbol{\hat{S}} \overset{d}{\sim} (\boldsymbol{S}_\star + \delta\boldsymbol{Z} - \tilde{\lambda}\epsilon\boldsymbol{I}_d)_{(p)}^{+}, \qquad \mathcal{E}(\boldsymbol{\hat{W}}) \sim \frac{2n}{d^2}\delta^2 - \frac{\Delta}{2}
$$

其中 $(\delta, \epsilon)$ 满足由二阶谱矩 $J_p(\delta, \tilde{\lambda}\epsilon) = \frac{1}{d}\operatorname{Tr}(\boldsymbol{\hat{S}}_{\delta,\tilde{\lambda}\epsilon}^2)$ 及其偏导数构成的耦合不动点方程组（式 9）。这一结论把高维非凸优化问题压缩成两个标量方程，并将标准 $n=\Theta(d^2)$ 的渐近 AMP 框架启发式推广到任意多项式缩放区间的非渐近预测。

**3. BBP 尖峰加半圆谱渐近分析：推导出欠正则与过正则完整相图**

基于状态演化方程，本文借鉴随机矩阵中的 BBP 相变理论，将 $\boldsymbol{S}_\star + \delta\boldsymbol{Z}$ 的谱近似为半径 $2\delta$ 的 Wigner 半圆体与 $K$ 个跳出半圆的离散信号尖峰（满足 $\sqrt{d}K^{-\gamma} \ge \delta$）。通过枚举秩截断位置 $x_0$ 落在尖峰区、半圆体内部或完全不激活（$x_0 \le 0$）等情形，作者解析解出了全部缩放相（Result 2 与 Result 3）。

在欠正则区（$\ell < \alpha/2 - 1, \alpha > 1$），随宽度指数 $\rho$ 增大，超额测试误差指数 $\beta$（满足 $\mathcal{E} = \Theta(d^\beta)$）依次经历最多四个相：当 $\rho < \min\{(\alpha-1)/(2\gamma), 1\}$ 时处于**低宽相**，学到的 $p$ 个尖峰完美对齐前 $p$ 个目标特征空间，误差由未覆盖的目标谱尾部主导，呈数据依赖衰减 $\beta = -(2\gamma-1)\rho$；当样本数 $\alpha < 1+2\gamma$ 且宽度继续增大，进入**插值前过拟合相**（$\beta = \rho+1-\alpha$），多出的自由度开始拟合噪声半圆体中的虚假特征值导致误差上升，并在 $\alpha = \rho+1$ 处触发**插值峰**（$\beta = -\frac{2}{3}\ell + \frac{\rho-1}{3}$）；若 $\alpha < 2$，越过插值峰后进入**插值后下降相**（$\beta = \alpha-1-\rho$），虚假噪声块收缩带来过参数化收益；最终在 $\rho > \rho_{\mathrm{eff},1}(\alpha,\gamma)$ 进入与全宽网络一致的**全宽平台相**。而在过正则区（$\alpha/2-1 < \ell < \alpha-3/2$），强核范数惩罚压制了噪声半圆体，彻底消除了中间的过拟合与插值峰，相图简化为低宽衰减 $\beta = -(2\gamma-1)\rho$ 直接过渡到全宽平台 $\phi_2(\alpha,\gamma)$。此外，当 $\alpha < \max(1, \ell+3/2)$ 时出现**秩坍塌**，权重全为零且 $\mathcal{E} \sim 1$。

**4. 三种最优正则化路径对比：证明宽度限制与剪枝可达到贝叶斯最优率**

借助完整相图，本文进一步比较了三种显式/隐式控制复杂度的手段——最优 $\ell_2$ 正则化、固定低正则下的最优有限宽度、以及全宽训练后的最优谱剪枝（保留前 $p_{\mathrm{pruning}}$ 个最大特征值）。分析表明：只要网络不受限于过小宽度，取最优有效正则化 $\ell = \alpha/2 - 1$（对应原参数 $\lambda_{\mathrm{opt}} = \Theta(d^{(\alpha-\rho-1)/2})$）即可达到已知的贝叶斯最优样本缩放率；等价地，在欠正则区间内直接选取最优有限宽度 $\rho_{\mathrm{opt\,width}}^{\mathrm{under\,reg}}$（多数区域为 $\min\{(\alpha-1)/(2\gamma), 1\}$，在 $1 < \alpha < A(\gamma)$ 且 $G(\gamma,\Delta)<0$ 时跳变至 $\rho_{\mathrm{eff},1}$），或者在全宽凸问题上单次训练后再剪枝到 $\rho_{\mathrm{opt\,pruning}} = \min\{(\alpha-1)/(2\gamma), 1\}$，同样能够完全消除插值峰并达到相同的贝叶斯最优缩放率：

$$
\log_d \mathcal{E}_{\mathrm{Bayes}} \sim \begin{cases} (1-\alpha)\left(1 - \frac{1}{2\gamma}\right), & \alpha < 2\gamma + 1 \\ 2 - \alpha, & \alpha > 2\gamma + 1 \end{cases}
$$

这一结果说明在缩放指数层面，结构化的有限宽度与训练后低秩剪枝具有与最优权重衰减同等的正则化能力，且训练后剪枝只需在凸的全宽目标上跑一次训练，避免了反复交叉验证正则化强度的开销。

### 损失函数 / 训练策略
理论预测的数值求解并未直接对自由能 $\Psi$ 求数值偏导（作者发现幂律目标下直接求导数值不稳定），而是改用等价的期望迹与特征值散度不动点迭代方程（式 157）：固定 $n_{\mathrm{empirical}} = 16$ 个采样好的 $\text{GOE}(d)$ 噪声矩阵，在每次迭代中计算投影矩阵 $\boldsymbol{\hat{S}}$ 的特征值并更新 $(m, q, \Sigma)$ 直至收敛。实验验证侧则直接在 PyTorch 中用 LBFGS 求解非凸原目标（式 1），每组参数至少运行 2 次独立随机实现并统计标准差。

## 实验关键数据

### 主实验
本文的核心贡献是解析缩放律与相图，实验部分用于验证非渐近 AMP 状态演化预测（Result 1）和渐近缩放指数（Result 2、3）在有限维度（$d = 400$ 或 $d = 800$）下与 LBFGS 直接优化非凸二次网络的一致性。下表汇总了 Result 2、Result 3 与 Section 3 推导出的核心缩放指数 $\beta$（$\mathcal{E} = \Theta(d^\beta)$）及对应相边界：

| 机制与相 | 适用条件 | 超额测试误差指数 $\beta$ | 随宽度 $p$ 变化趋势 |
|---|---|---|---|
| 欠正则·低宽相 | $\ell < \alpha/2-1,\ \rho < \min\{(\alpha-1)/(2\gamma), 1\}$ | $-(2\gamma-1)\rho$ | 单调下降（数据谱主导） |
| 欠正则·插值前过拟合 | $\ell < \alpha/2-1,\ (\alpha-1)/(2\gamma) < \rho < \min(1, \alpha-1)$ | $\rho + 1 - \alpha$ | 单调上升（拟合噪声） |
| 欠正则·插值峰 | $\ell < \alpha/2-1,\ \alpha = \rho + 1,\ \rho < 1$ | $-\frac{2}{3}\ell + \frac{\rho-1}{3}$ | 局部极大值（精确插值点） |
| 欠正则·插值后下降 | $\ell < \alpha/2-1,\ \min(1,\alpha-1) < \rho < \rho_{\mathrm{eff},1},\ \alpha < 2$ | $\alpha - 1 - \rho$ | 单调下降（噪声块收缩） |
| 欠正则·全宽平台 | $\ell < \alpha/2-1,\ \rho > \rho_{\mathrm{eff},1}(\alpha,\gamma)$ | $\phi_1(\alpha,\gamma)$ | 平台（与 $p \ge d$ 一致） |
| 过正则·低宽相 | $\alpha/2-1 < \ell < \alpha-3/2,\ \rho < \rho_{\mathrm{eff},2}(\alpha,\gamma,\ell)$ | $-(2\gamma-1)\rho$ | 单调下降（数据谱主导） |
| 过正则·全宽平台 | $\alpha/2-1 < \ell < \alpha-3/2,\ \rho > \rho_{\mathrm{eff},2}(\alpha,\gamma,\ell)$ | $\phi_2(\alpha,\gamma)$ | 平台（无插值峰） |
| 秩坍塌区 | $\alpha < \max(1, \ell+3/2)$ | $0$（$\mathcal{E} \sim 1$） | 权重归零（无学习） |

### 消融实验
本文通过五组受控数值实验（均对比非渐近 AMP 理论曲线与 PyTorch LBFGS 实测点）检验不同关键因子（宽度 $p$、样本数 $n$、谱指数 $\gamma$、噪声方差 $\Delta$ 与正则化强度 $\ell$）对缩放律和最优宽度的影响：

| 实验配置（图号） | 关键参数设置 | 实测现象与理论吻合度 |
|---|---|---|
| 宽度与样本双扫（Fig. 1） | $d=400,\ \gamma=1.25,\ \tilde{\lambda}=\sqrt{n/(100d^2)}$ | LBFGS 散点与 Result 1 曲线从 $p=1$ 起高度重合；低宽呈 $1-2\gamma$ 幂律衰减，最优宽度包络线精确贴合贝叶斯最优斜率 $-1+1/(2\gamma)$ |
| 过正则谱指数扫描（Fig. 3 左 / Fig. 5） | $d=800,\ \alpha=4,\ \ell=1.2,\ \sqrt{\Delta}=0.5$（另含 $d=400,\ \alpha=2.5,\ \ell=0.45$） | 多组 $\gamma$ 下均呈现 $1-2\gamma$ 低宽衰减后进入平台，与 Eckart-Young 低秩下界 $\mathcal{E}_{EY}(p)$ 及状态演化预测吻合 |
| 噪声驱动最优宽度跳变（Fig. 3 右） | $d=400,\ \ell=-0.15,\ \alpha=1.7,\ \gamma=0.6$，变化 $\Delta$ | 随标签噪声 $\Delta$ 减小，全局最优宽度从低宽局部极小值处发生不连续跳变，直接跃迁到全宽平台起点，印证 $G(\gamma,\Delta)$ 符号翻转 |
| 无噪声双机制验证（Fig. 6） | $d=400,\ \Delta=0$；欠正则 $\alpha=1.9,\ell=-0.5$ 与过正则 $\alpha=2.5,\ell=0.1$ | 无噪声时不再出现过拟合上升，欠正则下误差按 $p^{1-2\gamma}$ 下降并在 $p=n/d$ 后进入平台，大宽度与低正则始终更优 |
| 正则化扫描与双下降（Fig. 7） | $d=400,\ \alpha=1.8,\ \sqrt{\Delta}=0.5,\ \gamma=0.75$，扫描多档 $\ell$ | 随 $\ell$ 降低，测试误差在插值点附近浮现显著双下降峰，同时训练误差降至平台；LBFGS 点、理论曲线与 Result 2 斜率一致 |

### 关键发现
- **有限宽度即隐式谱正则化**：在欠正则区，宽度 $p$ 并非越大越好；超过 $(\alpha-1)/(2\gamma)$ 后，多余神经元会拟合 GOE 噪声半圆体中的虚假特征值，引发测试误差上升和双下降峰；而将宽度控制在最优值或采用强 $\ell_2$ 正则化都能彻底抹平插值峰。
- **极度过采样处的相变不连续性**：在样本极多时（欠正则区 $\alpha > 2\gamma+1$ 或过正则区 $\alpha > \ell + 3/2 + \gamma$），测试误差缩放指数在宽约束与全宽的边界 $\rho = 1$ 处发生不连续跳变（例如欠正则下从 $\rho \to 1^-$ 的 $-2\gamma$ 跳变为 $\rho > 1$ 的 $2-\alpha$）。
- **最优宽度的非平凡噪声依赖**：在低正则、中等样本区（$1 < \alpha < A(\gamma)$），低宽局部极小点与全宽平台具有相同的渐近缩放指数，最优宽度取决于常数项符号 $G(\gamma,\Delta)$；实验表明降低噪声 $\Delta$ 会触发最优宽度的不连续跳变。
- **三种正则化路径在缩放率上等价**：最优权重衰减、最优有限宽度与全宽训练后低秩剪枝在对应有效区间内均能达到贝叶斯最优缩放率，但工程代价不同——训练后剪枝只需一次凸优化即可完成。

## 亮点与洞察
- **矩阵感知重参数化打通非凸宽度与谱分析**：将有限宽两层二次网络精确等价为带 $\mathrm{rk}(\boldsymbol{S}) \le p$ 约束的半正定核范数回归，让宽度限制与权重衰减在同一特征谱视角下形成直接对照（截断前 $p$ 个特征值 vs. 整体平移阈值）。这种统一视角非常清晰地解释了为何宽度既是容量上限也是隐式正则化器。
- **三种过参数化概念的精确界定**：论文用同一张相图同时划出了三类常被混淆的过参数化边界——精确插值边界 $\alpha < \min(2, 1+\rho)$、有效秩饱和边界 $\rho > \rho_{\mathrm{eff},1/2}$（再加宽不再改变泛化）、以及无伪局部极小值的良性优化边界 $\rho > 1$（$p \ge d$）。
- **单头注意力模型的自然延伸**：由于绑定键-查询矩阵的单头自注意力同样通过双线性二次投影 $\boldsymbol{x}_{\mathrm{in}}WW^\top\boldsymbol{x}_{\mathrm{in}}^\top$ 运作，附录 B.4 将本文的有限宽相图猜想自然推广到了任意键/查询维度 $p$ 的单头注意力序列任务，为理解 Transformer 注意力头维度缩放提供了理论模板。

## 局限与展望
- **高度理想化的模型与数据假设**：作者坦承为换取解析可解性，研究限定在两层中心化二次网络、各向同性高斯输入和幂律谱教师模型，具体缩放指数不能直接套用到深层真实架构或自然数据分布。
- **非渐近与非凸 AMP 的严格数学证明仍悬而未决**：Result 1 依赖两步启发式外推——把 $n=\Theta(d^2)$ 的渐近 AMP 推广到多项式缩放区，以及在 $p<d$ 非凸秩约束下维持副本对称假设（附录 B 的 replicon 稳定性条件在截断落入噪声半圆体内部时仅在 $n \gg d^2 \log d$ 下成立）。
- **优化动力学与全局极小值的理论鸿沟**：理论针对的是 ERM 全局极小值，尽管 LBFGS 在 $d=400, 800$ 上与理论高度吻合，但在 $p < d$ 的非凸景观中严格证明梯度下降为何总能收敛到同一宏观解仍是开放问题；此外，决定 $1 < \alpha < A(\gamma)$ 区间最优宽度跳变的常数函数 $G(\gamma,\Delta)$ 目前尚无法解析求得。

## 相关工作与启发
- **vs Defilippis et al. (2026b) / Erba et al. (2026)**：这两篇前作建立了全宽（$p \ge d$）二次网络的凸核范数 AMP 理论与样本缩放律；本文突破了 $p \ge d$ 限制，引入非凸秩约束 $\mathrm{rk}(\boldsymbol{S}) \le p$，揭示了相图左侧全部有限宽新相（低宽衰减、插值前过拟合、插值峰及插值后下降），并证明有限宽自身即可充当最优正则化器。
- **vs Ren et al. (2025) / Ben Arous et al. (2026)**：他们从在线 SGD 或连续时间总体动力学视角分析特征学习下的宽度缩放律，性能由训练时间控制；本文则面向有限样本 ERM，刻画了训练误差、测试误差、插值峰与有限样本噪声过拟合的联合相图。
- **vs Martin et al. (2026)**：该工作研究了 $1 \ll p \le d$ 二次网络在梯度流长时间极限且 $n \propto d^2$ 下的稳态；本文在渐近极限下与之一致，并进一步推广到一般多项式缩放（$n=\Theta(d^\alpha), p=\Theta(d^\rho)$）和幂律谱目标，给出了显式缩放指数与剪枝等价性。
- **vs 随机特征 / 核回归缩放律（Bordelon et al., 2020; Maloney et al., 2022; Bahri et al., 2024）**：固定特征模型中增加宽度仅提升对固定核的近似精度，不改变所学表征；本文展示了特征学习模型中宽度直接决定能从目标谱中恢复多少信号尖峰以及何时开始吸收噪声块。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次在特征学习的有限样本 ERM 设定下给出宽度、样本数与正则化联合作用的完整缩放相图，清晰揭示有限宽度的隐式正则化等价性。
- 实验充分度: ⭐⭐⭐⭐☆ 在多组 $(\gamma, \alpha, \ell, \Delta)$ 及无噪声设定下用 LBFGS 系统验证了非渐近状态演化与双下降、最优宽度跳变等精细现象，但仅限合成二次模型。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑脉络极为清晰，相图、物理直觉与详尽的附录推导（含剪枝与单头注意力推广）配合紧凑，易于把握核心结论。
- 价值: ⭐⭐⭐⭐☆ 为理解特征学习中的模型尺寸缩放律、过参数化分类以及宽度限制/剪枝替代权重衰减提供了可精确计算的分析基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] When do data mixtures improve scaling laws? Insights from high-dimensional regression.](when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres.md)
- [\[ICLR 2026\] Scaling Laws and Spectra of Shallow Neural Networks in the Feature Learning Regime](../../ICLR2026/learning_theory/scaling_laws_and_spectra_of_shallow_neural_networks_in_the_feature_learning_regi.md)
- [\[ICLR 2026\] Theory of Scaling Laws for In-Context Regression: Depth, Width, Context and Time](../../ICLR2026/learning_theory/theory_of_scaling_laws_for_in-context_regression_depth_width_context_and_time.md)
- [\[ICLR 2027\] "Deep lifts": Neural networks can generalize even with the dumbest optimizer](deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer.md)
- [\[ICLR 2026\] Implicit bias produces neural scaling laws in learning curves, from perceptrons to deep networks](../../ICLR2026/learning_theory/implicit_bias_produces_neural_scaling_laws_in_learning_curves_from_perceptrons_t.md)

</div>

<!-- RELATED:END -->
