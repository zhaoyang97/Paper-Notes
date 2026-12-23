---
title: >-
  [论文解读] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients
description: >-
  [ICLR 2027][优化/理论][广义 Lipschitz 优化] 本文提出梯度范数受最优性间隙仿射上界约束的 $(M_0, M_1)$-广义 Lipschitz 非光滑优化函数类，证明带裁剪与指数衰减的标量步长 AdamW 在随机凸设定下能消除 SGD 与 AdaGrad 无法避免的指数级复杂度因子，并可推广至广义 Hölder 光滑、拟星凸与对角/矩阵预条件场景。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "广义 Lipschitz 优化"
  - "非光滑凸优化"
  - "Clipped AdamW"
  - "指数衰减"
  - "收敛复杂度下界"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Stochastic Non-Smooth Convex Optimization with Unbounded Gradients

**会议**: ICLR 2027  
**arXiv**: [2605.15522](https://arxiv.org/abs/2605.15522)  
**OpenReview**: [https://openreview.net/forum?id=wDgx4gxcxR](https://openreview.net/forum?id=wDgx4gxcxR)  
**领域**: 优化/理论  
**关键词**: 广义 Lipschitz 优化, 非光滑凸优化, Clipped AdamW, 指数衰减, 收敛复杂度下界  
**网页版**: [https://papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/](https://papernotes.org/ICLR2027/optimization/stochastic_non-smooth_convex_optimization_with_unbounded_gradients/)  

## 一句话总结
本文提出梯度范数受最优性间隙仿射上界约束的 $(M_0, M_1)$-广义 Lipschitz 非光滑优化函数类，证明带裁剪与指数衰减的标量步长 AdamW 在随机凸设定下能消除 SGD 与 AdaGrad 无法避免的指数级复杂度因子，并可推广至广义 Hölder 光滑、拟星凸与对角/矩阵预条件场景。

## 研究背景与动机
非光滑一阶随机优化是现代深度学习训练的核心基石，包含 ReLU 激活与最大池化等非光滑组件的神经网络普遍依赖此类方法。然而，传统非光滑优化理论几乎都建立在「目标函数全局 Lipschitz 连续」、即梯度范数一致有界的强假设之上。这一假设不仅在数学上过于严苛——甚至连简单的两层 ReLU 神经网络训练损失都可能不满足全局有界梯度——更在理论解释力上留下了明显缺口：在全局有界梯度设定下，朴素 SGD 及其动量变体就已经在凸与非凸问题上分别达到最优复杂度，这根本无法解释为何 Adam 和 AdamW 在实践中持续大幅领先于 SGD、AdaGrad 与 Signum。

这种理论与实践之间的脱节，源于两个相互交织的难题。首先，如果放宽全局有界梯度、允许梯度随函数值增长而无界，那么将可行域限制在包含最优解 $x^*$ 的半径 $R$ 球 $Q_R$ 上再退化回全局 Lipschitz 分析，会引入随 $R M_1$ 指数爆炸的局部 Lipschitz 常数；而直接照搬确定性设置里有效的归一化梯度下降或 Polyak 步长，又会在随机环境下破坏梯度估计的无偏性，甚至在一维凸问题上直接发散。其次，即使在在线学习到批量转换（online-to-batch conversion）或原始平均（primal averaging）框架下使用 AdaGrad 或简单平均版 AdamW，迭代复杂度中仍残留 $\exp(O[R G_1])$ 的指数级预热阶段。

受光滑优化中 $(L_0, L_1)$-广义光滑性用一阶导数的仿射函数界定二阶导数的启发，本文将导数阶数整体降一阶，提出用最优性间隙的仿射函数界定梯度范数的 $(M_0, M_1)$-广义 Lipschitz 假设，并从在线线性优化转换的视角重新审视 AdamW 的指数加权机制。**核心 idea：通过恒定混合系数诱导指数衰减的带裁剪 AdamW（Clipped AdamW），利用迭代点在局部窗口内的稳定性控制函数值与梯度变化，配合两阶段衰减调度，在无界梯度随机非光滑凸优化中彻底消除 $\exp(O[R G_1])$ 指数复杂度因子，首次从理论上严格分离 AdamW 与 SGD/AdaGrad 的复杂度。**

## 方法详解

### 整体框架
本文构建了一套「假设建模 → 在线转换构造算法 → 稳定性驱动的指数衰减分析 → 多场景通用推广」的完整理论框架。首先在非光滑设定下定义 $(M_0, M_1)$-广义 Lipschitz 条件及其随机分解版本，刻画无界梯度问题；随后构造加权代理函数与在线线性优化（OLO）的迭代耦合机制，将带裁剪的 AdamW 精确表征为「原始平均外环 + SOLO-FTRL 内环」的统一形式；最后通过恒定衰减系数与两阶段调度策略，利用迭代稳定性将首阶段复杂度从指数级压降至多项式级线性收敛，并进一步验证其对广义 Hölder 光滑、拟星凸以及对角/矩阵预条件器的普适性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["非光滑随机凸目标 f(x)<br/>解范数上界 ||x*||_2 <= R"] --> B["广义 Lipschitz 建模<br/>梯度范数受最优性间隙仿射界定"]
    B --> C["在线到批量转换与 Clipped AdamW<br/>外环凸组合 + 内环 SOLO-FTRL"]
    C -->|简单平均 alpha_k = 1/k| D1["Algorithm 1<br/>保留指数级初始阶段 exp(O(RG1))"]
    C -->|恒定系数 alpha_k = alpha| D2["指数衰减与迭代稳定性分析<br/>Algorithm 2 消除指数因子"]
    D2 --> E["两阶段调度与多维推广<br/>首阶段线性收敛 + 末阶段最优次线性"]
    E --> F["广义 Hölder 光滑 / 拟星凸<br/>对角与矩阵预条件 (AdamW/LeonW)"]
```

### 关键设计

**1. 广义 Lipschitz 建模：以最优性间隙仿射界刻画无界梯度**

传统全局 Lipschitz 假设要求任意点的梯度范数不超过常数 $M_0$，无法覆盖如 $f(x)=\|Ax-b\|_\infty^p$（$p>1$）或 $f(x)=\exp(\|Ax-b\|_\infty)$ 等在远离最优点时梯度剧烈增长的常见目标。受 $(L_0, L_1)$-广义光滑性界定 Hessian 谱范数的启发，本文对局部 Lipschitz 函数提出 $(M_0, M_1)$-广义 Lipschitz 条件：对所有 $x \in \mathbb{R}^d$，局部斜率（可微时即 $\|\nabla f(x)\|_2$）满足

$$
\limsup_{u \to 0} \frac{|f(x+u) - f(x)|}{\|u\|_2} \le M_0 + M_1 [f(x) - f^*]
$$

引理 1 证明该条件等价于函数值差满足 $|f(x')-f(x)| \le ([M_0/M_1] + f(x) - f^*)(\exp(M_1\|x'-x\|_2)-1)$。这意味着在半径为 $R$ 的球 $Q_R$ 上，目标函数虽然仍具有某种全局 Lipschitz 常数 $M$ 与最大函数间隙 $F$，但二者最坏会按 $\exp(O[RM_1])$ 随 $RM_1$ 指数膨胀。在随机设定下（Assumption 2），论文要求无偏随机梯度 $\nabla_\xi f(x)$ 可分解为噪声项 $u_\xi(x)$ 与随间隙缩放的信号/乘性项 $v_\xi(x)$，分别满足 $\mathbb{E}[\|u_\xi(x)\|_2^2] \le G_0^2$ 与 $\|v_\xi(x)\|_2 \le G_1[f(x)-f^*]$ 几乎必然成立。这一分解在 $G_1=0$ 时精确退化为经典有界二阶矩假设，同时为无界梯度下的收敛分析提供了可操作的结构。

**2. 在线到批量转换与 Clipped AdamW：统一原始平均与自适应内环**

在确定性设定下，归一化梯度下降和 Polyak 步长可以消除常数步长 GD 的指数因子，但在随机设定中它们会破坏无偏性并导致发散。为此，论文通过定义加权函数 $f_k(x) = \pi_k f(\alpha_k x + (1-\alpha_k)x_{k-1})$（其中 $\pi_k(1-\alpha_k) = \pi_{k-1}$），将优化轨迹写为外环凸组合 $x_k = (1-\alpha_k)x_{k-1} + \alpha_k z_k$，而内环点 $z_k \in Q_R$ 由在线线性优化算法在随机梯度 $g_k = \nabla_{\xi_k} f_k(z_k)$ 上生成，并要求其满足无梯度上界假设下的最优遗憾界 $\text{Reg}_K \le C R \sqrt{\sum_{k=1}^K \|g_k\|_2^2}$。

当内环采用 SOLO-FTRL 求解在线线性优化时，外环与内环的耦合直接导出带单位球欧氏裁剪 $\text{clip}_2$ 的标量步长 AdamW。论文同时给出两个对比版本：当取传统原始平均参数 $\alpha_k = 1/k$ 时，得到采用简单累加平均的 Algorithm 1，其复杂度仍为 $\tilde{O}[\exp(O[RG_1])(RG_0/\epsilon) + (RG_0/\epsilon)^2]$，并未超越 SGD 和 AdaGrad-Norm；而当改为恒定系数 $\alpha_k = \alpha$ 时，一阶矩与二阶矩自动呈现指数加权衰减形态，即 Algorithm 2：

$$
m_k = (1-\alpha)m_{k-1} + \alpha \hat{g}_k, \quad v_k = (1-\alpha)^2 v_{k-1} + \alpha^2 \|\hat{g}_k\|_2^2, \quad x_{k+1} = (1-\alpha)x_k - \alpha R \, \text{clip}_2(m_k / \sqrt{v_k})
$$

这里 $x_{k+1}$ 中的 $(1-\alpha)x_k$ 恰好对应解耦权重衰减（weight decay），而 $\text{clip}_2$ 保证了 $z_k \in Q_R$。这一构造表明，AdamW 并非启发式地拼接动量、RMSProp 和权重衰减，而是指数加权在线到批量转换与自适应 FTRL 结合的自然产物。

**3. 指数衰减与迭代稳定性分析：用局部稳定性取代全局梯度上界**

为什么简单平均（Algorithm 1）会被指数因子卡死，而指数衰减（Algorithm 2）却能彻底摆脱它？核心突破在于引理 4 对「迭代稳定性」的严格刻画。在恒定步长 $\alpha$ 下，将迭代序列按窗口长度 $T = \lceil \hat{C}[RG_1]^2 \rceil$ 分块，只要满足 $\alpha T R G_1 \le 1$，同一窗口内任意两点之间的距离就被牢牢限制在 $\|x_k - x_{k_s}\|_2 \le O[1/G_1]$。结合广义 Lipschitz 引理 1，指数因子 $\exp(G_1 \|x_k - x_{k_s}\|_2)$ 在窗口内坍缩为 $O(1)$ 常数，从而保证窗口内的函数值间隙 $f(x_k) - f^*$ 相对稳定。

利用这一稳定性，引理 4 将期望遗憾中的二阶累积项吸收到左侧的 $\frac{1}{2}\sum_{k=1}^K \alpha_k \pi_k \mathbb{E}[f(x_k)-f^*]$ 中，避免了像传统分析那样用全局最大间隙 $F$ 去放大梯度上界。最终，迭代复杂度对初始间隙 $F$ 仅呈**对数依赖** $\ln(e + F/\epsilon)$，由于 $\ln F = O[RG_1]$，原本在 SGD 和 AdaGrad 中不可避免的 $\exp(O[RG_1])$ 彻底降阶为多项式项 $[RG_1]^4$。同时，因为 $v_k$ 带有指数衰减，有效步长 $1/\sqrt{v_k}$ 是非单调的，能够在脱离早期指数级大梯度区域后迅速「遗忘」历史大梯度并恢复步长，这是单调递减步长的 AdaGrad 无法做到的。

**4. 两阶段调度与多维推广：兼顾初期线性收敛与末期最优速率**

恒定 $\alpha$ 虽然在第一阶段能以线性速率快速收敛到精度 $\hat{\epsilon} = O[G_0/G_1]$，但当目标精度 $\epsilon < \hat{\epsilon}$ 时，Corollary 3 中的次线性项会多出一个 $RG_1$ 因子。为此，Theorem 7 设计了简洁的两阶段 $\alpha_k$ 调度：前 $ST$ 步取较大常数 $\alpha_k = 1/(TRG_1)$ 以完成首阶段快速线性收敛，将误差从可能指数大的 $F$ 压降至 $O[G_0/G_1]$；后阶段切换为与目标精度 $\epsilon$ 匹配的较小常数 $\alpha_k$，从而在第二阶段无缝衔接到最优次线性速率 $\tilde{O}[(RG_0/\epsilon)^2]$，总复杂度达到 $\tilde{O}[[RG_1]^4 + (RG_0/\epsilon)^2]$。

进一步地，附录 B、C、D 展示了该框架的三重通用性：在广义 Hölder 光滑条件（插值于广义 Lipschitz 与 $(L_0, L_1)$-光滑之间）下，Clipped AdamW 具备**普适性（universality）**，无需先验知晓 Hölder 指数 $\nu$ 即可自动达到 $\tilde{O}[[RL_1]^4 + (R^{1+\nu}L_0/\epsilon)^{2/(1+\nu)} + (R\sigma/\epsilon)^2]$；在 $\gamma$-拟星凸（quasar-convex）非凸设定下，通过在相邻迭代点连线上随机采样计算广义梯度，可得到 $\tilde{O}[\gamma^{-6}(RG_1)^4 + \gamma^{-2}(RG_0/\epsilon)^2]$；此外，将内环 SOLO-FTRL 或 Leon 替换为对角和矩阵版本，即可自然导出带坐标裁剪的标准对角预条件 AdamW（Algorithm 3 Option I）以及无裁剪的对角/矩阵预条件 LeonW（Algorithm 3 Option II 与 Algorithm 4）。

## 实验关键数据

本文为纯理论研究，未包含数值实验或深度学习训练曲线，核心验证通过**各算法上界复杂度对比**与**匹配下界及拓展设定分析**完成。

### 主实验
下表汇总了本文在确定性 $(M_0, M_1)$-广义 Lipschitz（Assumption 1）与随机 $(G_0, G_1)$-广义 Lipschitz（Assumption 2）凸优化问题上的主要迭代复杂度上界与下界（省略通用常数与对数因子，假设 $RM_1 \ge 1, RG_1 \ge 1$）：

| 设定 | 算法 | 定理/推论 | 迭代复杂度上界 | 下界验证 |
|------|------|-----------|----------------|----------|
| 确定性 | GD（常数步长） | Corollary 1 | $\exp(O[RM_1])\cdot [RM_0/\epsilon] + [RM_0/\epsilon]^2$ | — |
| 确定性 | Normalized GD / Polyak GD | Theorem 2 | $[RM_1]^2 + [RM_0/\epsilon]^2$ | — |
| 随机 | SGD（常数步长） | Theorem 3 / 8 | $\exp(O[RG_1])\cdot [RG_0/\epsilon] + [RG_0/\epsilon]^2$ | $\Omega[\exp(\Omega[RG_1])\cdot RG_0/\epsilon]$ |
| 随机 | AdaGrad-Norm | Theorem 4 / 9 | $\exp(O[RG_1])\cdot [RG_0/\epsilon] + [RG_0/\epsilon]^2$ | $\Omega[\exp(\Omega[RG_1])]$ |
| 随机 | Clipped AdamW（两阶段调度） | Corollary 4 | $\tilde{O}[[RG_1]^4 + [RG_0/\epsilon]^2]$ | 指数级分离（超越 SGD/AdaGrad） |

### 消融实验
下表对比了 Clipped AdamW 内部关键机制（平均方式、$\alpha_k$ 调度策略）以及在不同广义函数类拓展下的理论复杂度变化：

| 变体 / 拓展设定 | 对应定理/推论 | 关键设计差异 | 迭代复杂度 | 说明 |
|-----------------|---------------|--------------|------------|------|
| Clipped AdamW (Alg. 1) | Corollary 2 | 简单平均 $\alpha_k = 1/k$ | $\tilde{O}[\exp(O[RG_1])\cdot [RG_0/\epsilon] + [RG_0/\epsilon]^2]$ | 无指数衰减，退化至与 SGD/AdaGrad 同阶 |
| Clipped AdamW (Alg. 2，单阶段) | Corollary 3 | 恒定 $\alpha_k = \alpha$（指数衰减） | $\tilde{O}[[RG_1]^4 + [RG_1]^3(RG_0/\epsilon) + RG_1(RG_0/\epsilon)^2]$ | 消除指数因子，但末期精度项多出 $RG_1$ |
| Clipped AdamW（两阶段调度） | Corollary 4 | 两阶段分段常数 $\alpha_k$ | $\tilde{O}[[RG_1]^4 + [RG_0/\epsilon]^2]$ | 首阶段线性收敛 + 末阶段最优次线性 |
| 广义 Hölder 光滑（$\nu \in [0,1]$） | Corollary 5 | 无需预知 $\nu$ 的普适调度 | $\tilde{O}[[RL_1]^4 + (R^{1+\nu}L_0/\epsilon)^{\frac{2}{1+\nu}} + (R\sigma/\epsilon)^2]$ | 统一覆盖广义 Lipschitz 与 $(L_0,L_1)$-光滑 |
| $\gamma$-拟星凸非光滑设定 | Corollary 6 | 线段随机采样广义梯度 | $\tilde{O}[\gamma^{-6}[RG_1]^4 + \gamma^{-2}[RG_0/\epsilon]^2]$ | 放宽凸性假设，仍无指数因子 |

### 关键发现
- **指数衰减是消除指数复杂度的决定性组件**：对比 Algorithm 1（Corollary 2）与 Algorithm 2（Corollary 3/4）可见，同样基于在线到批量转换与 SOLO-FTRL，仅将梯度与二阶矩的简单累加改为指数衰减，即可将对 $RG_1$ 的依赖从 $\exp(O[RG_1])$ 降至多项式 $[RG_1]^4$。
- **SGD 与 AdaGrad 的指数下界不可避免**：Appendix A 中 Theorem 8 与 Theorem 9 通过一维分段指数反例证明，无论常数步长 SGD 还是自适应的 AdaGrad-Norm，其复杂度中的 $\exp(\Omega[RG_1])$ 因子都是算法本质缺陷而非分析松弛，从而在随机非光滑凸设定下确立了 Clipped AdamW 相对于 SGD 和 AdaGrad 的严格理论优势。
- **两阶段调度消除高精度区域的额外代价**：纯恒定 $\alpha$ 在高精度区（$\epsilon < O[G_0/G_1]$）会引入额外的 $RG_1$ 乘数，而切换到两阶段常数调度后，既保留了首阶段对初始间隙 $F$ 的对数依赖（线性收敛），又在末阶段精确匹配无界噪声下的最优次线性下界 $\tilde{O}[(RG_0/\epsilon)^2]$。

## 亮点与洞察
- **用「迭代稳定性」重写 AdamW 的理论叙事**：传统文献多把 Adam 理解为估计一二阶矩的 EMA，或类比 RMSProp 与 AdaGrad 的关系，但这两种视角都无法证明 Adam 比 AdaGrad 更快。本文指出 AdamW 的真正威力在于恒定混合系数带来的局部迭代稳定性与非单调遗忘机制，这一洞见对理解大模型训练中的梯度尖峰与动态步长极具启发。
- **首次证明高级平均方案可在复杂度上严格超越 Polyak-Ruppert 平均**：此前原始平均（primal averaging）、online-to-batch conversion 和 schedule-free 等方法虽能给出末次迭代保证或改善实践表现，但缺乏超越经典 Polyak-Ruppert 平均的理论速率优势。本文的 Theorem 7 在无界梯度设定下首次给出了指数级分离的严格证明。
- **从光滑到非光滑的优雅类比与普适性**：将 $(L_0, L_1)$-光滑降一阶得到 $(M_0, M_1)$-广义 Lipschitz，并进一步用广义 Hölder 光滑将二者统一，使同一算法框架在无需知晓光滑指数 $\nu$ 的情况下自动获得最优速率，为设计面向非光滑深度学习景观的通用优化器提供了清晰蓝图。

## 局限与展望
- **理论假设仍含一定理想化成分**：随机分解 Assumption 2 要求乘性项 $v_\xi(x)$ 满足几乎必然界 $\|v_\xi(x)\|_2 \le G_1[f(x)-f^*]$，略强于仅对二阶矩平方根做仿射约束；此外，分析依赖已知解范数上界 $R$、常数 $G_1$ 以及（在两阶段调度中）目标精度 $\epsilon$ 来设定 $\alpha_k$ 和阶段切换点 $ST$。
- **缺乏实验验证与完整矩阵预条件证明**：全文未提供合成凸函数或 ReLU 神经网络上的数值实验来直观展示 Clipped AdamW 与 SGD/AdaGrad 的性能差距；同时，Appendix D 中对角与矩阵预条件版 AdamW/LeonW 的统一收敛证明被留待后续版本补全。
- **多项式依赖的紧性有待进一步探索**：Clipped AdamW 目前在首阶段的复杂度依赖为 $\tilde{O}[[RG_1]^4]$，而确定性 Normalized/Polyak GD 为 $[RM_1]^2$；随机设定下 $[RG_1]^4$ 是否最优，以及能否通过无参数（parameter-free）或自适应调度去除对 $R, G_1, \epsilon$ 的先验依赖，是值得跟进的方向。

## 相关工作与启发
- **vs $(L_0, L_1)$-广义光滑优化（Zhang et al., 2019; Gorbunov et al., 2024; Li et al., 2023a/b）**：该系列工作通过放宽梯度 Lipschitz 连续性解释梯度裁剪和 Adam 在光滑问题上的优势，但大多要求可微甚至二阶可微，且一般非凸分析中 Adam 并未严格优于 SGD。本文将广义光滑降阶至非光滑的 $(M_0, M_1)$-Lipschitz，并在凸与拟星凸设定下通过全局收敛对数依赖初始间隙 $F$，严格证明了 AdamW 相对 SGD/AdaGrad 的指数级优势。
- **vs 经典非光滑随机凸优化（Nemirovski et al., 2009; Duchi et al., 2011; Streeter & McMahan, 2010）**：经典理论基于全局有界梯度，得出 SGD 与 AdaGrad 均达最优速率且无本质差距。本文打破有界梯度前提，并补全了 SGD 与 AdaGrad-Norm 的指数级下界，揭示了经典最优性结论在无界梯度景观下的失效原因。
- **vs 在线到非凸转换与 Adam-as-FTRL 分析（Cutkosky et al., 2023; Ahn et al., 2024; Ahn & Cutkosky, 2024）**：同样采用在线优化转换来解释带指数衰减的 Adam，但此前工作聚焦于全局 Lipschitz 的一般非凸平稳点保证，复杂度不可避免地线性依赖初始函数间隙 $F$（在广义 Lipschitz 下即呈指数爆炸），而本文结合凸/拟星凸结构与局部稳定性，将对 $F$ 的依赖压至对数级。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出极具洞察力的 $(M_0, M_1)$-广义 Lipschitz 设定，首次在随机非光滑凸优化中严格证明 Clipped AdamW 相对 SGD 和 AdaGrad 的指数级复杂度优势。
- 实验充分度: ⭐⭐⭐☆☆ 作为纯理论论文，上下界构造与多种拓展（广义 Hölder、拟星凸、预条件）非常扎实，但缺少数值验证实验且矩阵预条件证明留待后续版本完善。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、结构紧凑，从确定性到随机、从简单平均到指数衰减再到两阶段调度的推进逻辑层层递进，可读性极佳。
- 价值: ⭐⭐⭐⭐⭐ 为长期困扰优化社区的「为何 AdamW 优于 SGD/AdaGrad」及「指数衰减与非单调步长的理论作用」提供了里程碑式的理论解释。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Stochastic Momentum Methods for Non-smooth Non-Convex Finite-Sum Coupled Compositional Optimization](../../NeurIPS2025/optimization/stochastic_momentum_methods_for_non-smooth_non-convex_finite-sum_coupled_composi.md)
- [\[ICLR 2026\] Derandomized Online-to-Non-convex Conversion for Stochastic Weakly Convex Optimization](../../ICLR2026/optimization/derandomized_online-to-non-convex_conversion_for_stochastic_weakly_convex_optimi.md)
- [\[ICML 2026\] SPSsafe: Safeguarded Stochastic Polyak Step Sizes for Non-smooth Optimization](../../ICML2026/optimization/safeguarded_stochastic_polyak_step_sizes_for_non-smooth_optimization_robust_perf.md)
- [\[ICLR 2026\] High Probability Bounds for Non-Convex Stochastic Optimization with Momentum](../../ICLR2026/optimization/high_probability_bounds_for_non-convex_stochastic_optimization_with_momentum.md)
- [\[ICLR 2027\] Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets](lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets.md)

</div>

<!-- RELATED:END -->
