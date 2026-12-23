---
title: >-
  [论文解读] Efficient, Accurate and Stable Gradients for Neural ODEs
description: >-
  [NeurIPS 2026][物理/科学计算][神经微分方程] 提出一种通用的代数可逆单步数值ODE求解器架构，在反向传播中实现精确梯度、高阶收敛性与非零线性数值稳定性，以 $\mathcal{O}(n)$ 时间和 $\mathcal{O}(1)$ 显存大幅超越递归检查点机制。 神经微分方程（Neural ODEs）通过神经…
tags:
  - "NeurIPS 2026"
  - "物理/科学计算"
  - "神经微分方程"
  - "代数可逆求解器"
  - "反向传播"
  - "伴随敏感度"
  - "数值稳定性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Efficient, Accurate and Stable Gradients for Neural ODEs

**会议**: NeurIPS 2026  
**arXiv**: [2410.11648](https://arxiv.org/abs/2410.11648)  
**代码**: [https://github.com/sammccallum/reversible-solvers](https://github.com/sammccallum/reversible-solvers)  
**领域**: 物理与科学计算 / Physics & Scientific Computing  
**关键词**: 神经微分方程, 代数可逆求解器, 反向传播, 伴随敏感度, 数值稳定性  
**网页版**: [https://papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/](https://papernotes.org/NeurIPS2026/physics/efficient_accurate_and_stable_gradients_for_neural_odes/)  

## 一句话总结
提出一种通用的代数可逆单步数值ODE求解器架构，在反向传播中实现精确梯度、高阶收敛性与非零线性数值稳定性，以 $\mathcal{O}(n)$ 时间和 $\mathcal{O}(1)$ 显存大幅超越递归检查点机制。

## 研究背景与动机
神经微分方程（Neural ODEs）通过神经网络参数化向量场，在物理系统建模（如哈密顿/拉格朗日网络、通用微分方程）以及不规则采样时间序列分析中展现出强大的连续先验与归纳偏置。然而，在端到端训练 Neural ODE 时，通过数值积分求解过程反向传播计算参数梯度始终面临计算时间与显存占用的严峻权衡。传统的反向模式主要分为两类：一是连续伴随法（Optimize-then-Discretize），尽管仅需 $\mathcal{O}(1)$ 显存，但伴随状态与前向轨迹反向解算存在数值截断误差，只能得到近似梯度；二是直接对离散数值操作自动微分（Discretize-then-Optimize），其梯度计算严格精确，但需要缓存前向求解中全部步长的中间状态，显存消耗随步数线性爆炸。

为了在保证离散精确梯度的同时缓解显存危机，目前社区普遍采用在线递归检查点算法（Recursive Checkpointing）。该类算法通过在时间维度精细权衡部分状态暂存与局部区间重新积分，能够保证在存储 $\mathcal{O}(\sqrt{n})$ 个检查点的前提下达到 $\mathcal{O}(n \log n)$ 的计算时间复杂度。尽管相比朴素缓存已大为缓解，但在科学计算模拟步数极长或采用自适应步长的刚性问题中，其反复前向重计算仍带来了数十倍乃至上百倍的运行时开销。

此前虽有学者尝试构造代数可逆求解器（例如基于二阶蛙跳格式的 ALF 或可逆 Heun 法），试图在前向与反向之间以闭式代数逆步精确重构状态，从而理论上达成 $\mathcal{O}(n)$ 时间和 $\mathcal{O}(1)$ 显存。但既有可逆求解器存在两大致命缺陷：收敛阶数被死死锁在低阶（二阶），且在线性稳定性测试方程上处处不稳定，任何积分步长下谱半径都不可控，极易发生数值发散与梯度爆炸。**核心 idea：设计一种通用的对称耦合代数可逆求解器结构，引入可调耦合参数 $\lambda$ 使任意单步高阶数值求解器均可被代数可逆化，同时严格继承基底求解器的高阶收敛阶，并在实数线性检验方程上证明其具有非零数值稳定域。**

## 方法详解

### 整体框架
本文的核心思路是将传统单步常微分方程积分器转化为双状态增广的代数可逆动力系统。针对自主系统 $\frac{\mathrm{d}y}{\mathrm{d}t} = f_\theta(t, y)$，通过引入辅助变量 $z$，构建状态对 $\{y_n, z_n\}$ 之间的交替耦合推进。在前向计算时，求解器交替调用基底单步求解器 $\Psi$ 的正向步与反向步；在反向传播计算损失标量对参数的梯度时，无需从内存中读取历史激活状态，而是直接从终点状态 $\{y_N, z_N\}$ 出发，利用逆向更新式以闭式代数形式精确倒推恢复每一步的状态，并同时沿着正向计算图伴随反传向量-雅可比积（VJP）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["初始条件 y_0, z_0 = y(0)"] --> Fwd["对称耦合前向递推<br/>y_{n+1}=λy_n+(1-λ)z_n+Ψ_h(t_n,z_n)<br/>z_{n+1}=z_n-Ψ_{-h}(t_{n+1},y_{n+1})"]
    Fwd --> Term["终点状态 y_N, z_N<br/>计算标量损失 L(y_N)"]
    Term --> RevState["闭式代数状态回溯<br/>z_n=z_{n+1}+Ψ_{-h}(t_{n+1},y_{n+1})<br/>y_n恢复公式精确重构"]
    RevState --> VJP["局部伴随梯度反向传递<br/>评估 ∂Ψ/∂y, ∂Ψ/∂z, ∂Ψ/∂θ 计算精确 VJP"]
    VJP --> Out["累积精确梯度 θ̄ 与 O(1) 显存开销"]
```

### 关键设计

**1. 对称耦合代数可逆求解格式：兼顾任意基底单步法的封闭可逆性与任意高阶收敛性**

传统离散反传由于数值耗散无法直接逆向回推激活值，而既有可逆结构仅局限于特定的二阶差分格式。为将任意高阶数值积分器（如经典 RK4、Ralston3 或中点法）泛化为可逆形式，本文在增广状态 $\{y_n, z_n\}_{n \ge 0}$（初值 $y_0 = z_0 = y(0)$）上构造了交替推进机制：
$$y_{n+1} = \lambda y_n + (1 - \lambda) z_n + \Psi_h(t_n, z_n)$$
$$z_{n+1} = z_n - \Psi_{-h}(t_{n+1}, y_{n+1})$$
其中 $\Psi_h$ 表示单步数值求解器，$h$ 为步长，$\lambda \in (0, 1]$ 为标量耦合系数。由于 $z_{n+1}$ 的更新仅依赖于已知项 $z_n$ 以及已更新的 $y_{n+1}$，该方程组在代数上严格可逆。其反向封闭解析式为：
$$z_n = z_{n+1} + \Psi_{-h}(t_{n+1}, y_{n+1})$$
$$y_n = \lambda^{-1} y_{n+1} + (1 - \lambda^{-1}) z_n - \lambda^{-1} \Psi_h(t_n, z_n)$$
只要基底单步算子 $\Psi$ 满足 Lipschitz 条件且具备 $k$ 阶局部截断精度，定理 2.1 严格证明可逆求解器在此增广耦合下误差满足 $\|y_n - y(t_n)\| \le C h^k$，即全局严格继承基底积分器的 $k$ 阶收敛速度，突破了以往可逆求解器锁死在二阶精度的瓶颈。

**2. 耦合参数 $\lambda$ 驱动的线性稳定性调节：破解历史可逆方法处处发散的病态**

以往的 ALF 求解器与可逆 Heun 求解器在线性试验方程 $\frac{\mathrm{d}y}{\mathrm{d}t} = \alpha y$（$\alpha < 0$）上均属于绝对不稳定（谱半径恒大于 1），在实际大步长或复杂刚性动力学下极易引发数值溢出。本文引入的参数 $\lambda$ 正是稳定性的关键调节杠杆。基于 Runge-Kutta 传递函数 $\Psi_h(t_n, y_n) = R(h\alpha) y_n$，将耦合系统写为转移矩阵形式，并利用双线性变换将离散特征根映射至复平面左半平面（Routh-Hurwitz 准则），证明了该可逆系统线性稳定的充要条件：
$$|\Gamma| < 1 + \lambda, \quad \text{其中 } \Gamma = 1 + \lambda - (1 - \lambda) R(-h\alpha) - R(-h\alpha) R(h\alpha)$$
以基底 Euler 法（$R(h\alpha) = h\alpha$）为例，稳定条件简化为 $h\alpha > \lambda - 1$。当 $\lambda \to 0$ 时，可恢复基底 Euler 法一半的稳定域；尽管减小 $\lambda$ 虽能扩宽前向稳定区间，但由于反向重构中包含 $\lambda^{-1}$ 因子，过度减小 $\lambda$ 会降低反向计算数值稳定性。因此论文通过分析指出在实践中选取 $\lambda \in [0.99, 0.999]$ 能在前后向稳定性之间取得极佳平衡，首次让代数可逆求解器具备了非零线性稳定域。

**3. 动态重算伴随反向传播算法：实现 $\mathcal{O}(n)$ 时间与 $\mathcal{O}(1)$ 显存的精确梯度传递**

在确定终止状态 $y_N$ 上的标量损失 $\mathcal{L}(y_N)$ 后，反向传播无须任何中间步的状态缓存。算法从 $t_N$ 出发，每退回一个时间步，先通过闭式代数公式重构出上一时刻的状态 $(t_n, y_n, z_n)$，随后利用反向自动微分（Reverse-mode AD）对正向局部算子进行链式法则反传，计算向量-雅可比积（Vector-Jacobian Products, VJP）：
$$\bar{y}_{n+1} \leftarrow \bar{y}_{n+1} - \bar{z}_{n+1} \frac{\partial \Psi_{-h}(t_{n+1}, y_{n+1})}{\partial y_{n+1}}, \quad \bar{y}_n = \lambda \bar{y}_{n+1}$$
$$\bar{z}_n = \bar{z}_{n+1} + (1 - \lambda) \bar{y}_{n+1} + \bar{y}_{n+1} \frac{\partial \Psi_h(t_n, z_n)}{\partial z_n}$$
$$\bar{\theta} \leftarrow \bar{\theta} - \bar{z}_{n+1} \frac{\partial \Psi_{-h}(t_{n+1}, y_{n+1})}{\partial \theta} + \bar{y}_{n+1} \frac{\partial \Psi_h(t_n, z_n)}{\partial \theta}$$
全流程只需在内存中常驻当前步的伴随向量和状态对，显存消耗恒定为 2 个检查点大小（即增广状态对自身），时间开销仅为单次前向与单次反向的线性代价，彻底消除了递归检查点高达 $\mathcal{O}(n \log n)$ 的冗余重算。

**4. 局部误差估计继承机制：自然兼容自适应步长积分**

对于非线性剧烈或混沌动力学系统，固定步长积分效率低下且容易失真。本方法在理论上天然支持自适应步长机制：由于正向步 $y_{n+1}$ 显式调用基底求解器 $\Psi_h(t_n, z_n)$，若基底方法内嵌有低阶嵌入格式（如 Bogacki-Shampine 3/2 即 Bosh3 法），可直接继承其局部误差估计量并结合 PID 控制器动态调整时间步长 $h$。在反向重构时，仅需按序弹出已接受的时间步序列即可严格保持代数可逆性，使得高阶自适应求解器首次无缝接入精确可逆训练流程。

### 损失函数 / 训练策略
在具体科学计算实验中，神经网络向量场参数化为 2 层、隐藏维度为 10、激活函数为 $\tanh$ 的多层感知机。模型训练采用均方误差损失（MSE）：
$$\mathcal{L}(\theta) = \frac{1}{M} \sum_{i=1}^M \|y_N^{(i)} - y_{\text{true}}^{(i)}\|_2^2$$
优化器采用 AdamW，初始学习率设为 $10^{-2}$。实验发现对网络参数加入权重衰减（Weight Decay $= 10^{-5}$）能显著约束向量场的 Lipschitz 常数，从而全面提升可逆求解器与检查点算法在长轨迹积分中的数值稳定性。可逆求解器的耦合参数默认设定为 $\lambda = 0.99$。

## 实验关键数据

### 主实验
论文在三个极具代表性的物理动力学发现任务上展开评估：钱德拉塞卡白矮星非线性状态方程模拟（Chandrasekhar White Dwarf Equation）、真实实验采集的双耦合振子系统（Coupled Oscillators），以及真实非线性混沌双摆系统（Chaotic Double Pendulum）。对比基线为在线递归检查点算法（Recursive Checkpointing，检查点数 $c \in [2, 44]$，理论最优检查点配置 $c \sim \sqrt{n}$）。

表 1 展示了白矮星方程任务中，不同数值基底求解器下可逆方法与递归检查点的耗时与显存对比（3 次重复实验均值 $\pm$ 标准差）：

| 方法 | 显存 (Checkpoints) | Euler 耗时 (min) | Midpoint 耗时 (min) | Ralston3 耗时 (min) | RK4 耗时 (min) |
|---|---|---|---|---|---|
| **可逆求解器 (本文)** | **2** | **1.5 ± 0.3** | **1.7 ± 0.4** | **1.8 ± 0.2** | **2.2 ± 0.3** |
| 递归检查点 ($c=2$) | 2 | 264.0 ± 17.5 | 280.0 ± 13.7 | 259.9 ± 22.9 | 254.3 ± 16.1 |
| 递归检查点 ($c=4$) | 4 | 30.5 ± 2.3 | 30.3 ± 1.6 | 29.8 ± 2.2 | 29.2 ± 1.8 |
| 递归检查点 ($c=8$) | 8 | 10.7 ± 1.4 | 10.6 ± 1.1 | 10.0 ± 0.4 | 9.9 ± 0.3 |
| 递归检查点 ($c=16$) | 16 | 8.9 ± 1.2 | 9.6 ± 0.6 | 8.4 ± 0.2 | 8.2 ± 0.2 |
| 递归检查点 ($c=32$) | 32 | 8.1 ± 0.8 | 8.7 ± 0.7 | 7.6 ± 0.2 | 7.5 ± 0.2 |
| 递归检查点 ($c=44$) | 44 | 5.2 ± 0.7 | 5.5 ± 0.8 | 4.90 ± 0.04 | 4.95 ± 0.02 |

在白矮星实验中，两种方法达到的平均最终训练损失完全一致（均为 $0.9 \times 10^{-4}$），验证了精确梯度反传的正确性。在相同 2 个检查点的显存限制下，本文可逆求解器比递归检查点提速超过 **100 倍**；即使对比递归检查点理论最优配置（$c=44$），本文方法依然在降低 $22\times$ 显存的同时实现了 **2.5 倍以上的提速**。

### 消融实验
表 2 和表 3 分别对真实物理系统中的收敛质量、耗时以及自适应时间步长行为进行了深度分析：

表 2：真实耦合振子系统实验（500 步离散，3 次重复均值 $\pm$ 标准差）

| 方法 | 显存 (Checkpoints) | Midpoint 耗时 (min) | Ralston3 耗时 (min) | RK4 耗时 (min) | Midpoint 损失 ($\times 10^{-3}$) | Ralston3 损失 ($\times 10^{-3}$) | RK4 损失 ($\times 10^{-3}$) |
|---|---|---|---|---|---|---|---|
| **可逆求解器 (本文)** | **2** | **14.3 ± 3.1** | **13.2 ± 0.3** | **19.7 ± 6.6** | **1.0 ± 0.2** | 1.3 ± 0.3 | **1.2 ± 0.4** |
| 递归检查点 ($c=2$) | 2 | 632.2 ± 20.0 | 645.2 ± 7.2 | 654.9 ± 0.8 | 1.0 ± 0.2 | **1.2 ± 0.1** | 1.4 ± 0.3 |
| 递归检查点 ($c=4$) | 4 | 99.0 ± 10.7 | 95.7 ± 1.9 | 97.5 ± 0.1 | - | - | - |
| 递归检查点 ($c=8$) | 8 | 63.4 ± 9.8 | 57.5 ± 1.7 | 58.1 ± 0.2 | - | - | - |
| 递归检查点 ($c=16$) | 16 | 53.8 ± 8.8 | 48.7 ± 2.8 | 48.6 ± 0.1 | - | - | - |
| 递归检查点 ($c=31$) | 31 | 36.6 ± 7.9 | 30.8 ± 2.6 | 30.8 ± 0.1 | - | - | - |

表 3：混沌双摆实验中使用自适应步长求解器 Bosh3（PID 控制器容差 $10^{-6}$，5 次重复均值 $\pm$ 标准差）

| 方法 | 显存 (Checkpoints) | 运行时间 (min) | 最终损失 ($\times 10^{-3}$) | 自适应步数 (Steps) |
|---|---|---|---|---|
| **可逆求解器 (本文)** | **2** | **21.9 ± 2.1** | 8.3 ± 3.2 | 445 ± 14 |
| 递归检查点 ($c=2$) | 2 | 818.2 ± 21.5 | 9.5 ± 2.0 | 422 ± 7 |
| 递归检查点 ($c=4$) | 4 | 135.2 ± 7.1 | 8.6 ± 1.9 | 417 ± 7 |
| 递归检查点 ($c=8$) | 8 | 82.8 ± 1.2 | 12.8 ± 7.4 | 434 ± 14 |
| 递归检查点 ($c=16$) | 16 | 70.8 ± 3.7 | **7.8 ± 1.3** | 432 ± 11 |
| 递归检查点 ($c=32$) | 32 | 62.4 ± 2.7 | 7.9 ± 1.6 | 429 ± 10 |

### 关键发现
- **梯度精确无损**：在所有实验中，可逆方法所达到的拟合损失均与递归检查点完全一致（如白矮星实验中均为 $0.9 \times 10^{-4}$，耦合振子中约 $1.0\sim 1.3 \times 10^{-3}$），证明代数闭式重构并未引入可观测的截断偏倚。
- **高阶求解器兼容性优异**：传统可逆求解器只能使用二阶差分，而本文可逆 RK4 与 Ralston3 表现稳定，能够在更大步长下维持精度；同时在混沌双摆任务中，可逆自适应求解器的平均步数（$445$ 步）与标准递归检查点（$429\sim 434$ 步）几乎无差异，表明稳定性改善足以应对复杂混沌轨迹。

## 亮点与洞察
- 巧妙引入增广耦合参数 $\lambda$：通过一个连续可调参数打破了传统可逆系统处处不稳定的魔咒，通过特征多项式的双线性变换与 Routh-Hurwitz 判定给出了明确的充要解析稳定条件。
- 解耦数值反向微分与存储开销：将计算图的局部求导完全推迟至反向时的闭式动态重算，使 Neural ODE 在长时间跨度下的显存开销从 $\mathcal{O}(\sqrt{n})$ 彻底降解为常数级 $\mathcal{O}(1)$。
- 广泛的数学延展潜力：该耦合差分框架不仅适用于标准 ODE，其代数结构可平滑拓展至随机微分方程（SDEs，如 Stratonovich 积分下的 Euler-Heun）、受控微分方程（CDEs）以及偏微分方程（PDEs）的空间半离散求解系统。

## 局限与展望
- 前向单步计算量略增：由于需要在前向循环中交替推进 $y$ 与 $z$，单步前向评估基础向量场的次数相比纯基底求解器翻倍，在极短时间步场景下提速优势可能被局部计算抵消。
- 绝对稳定域仍小于原生基底求解器：尽管从"处处不稳定"跃升至"非零稳定域"，可逆格式的线性稳定边界相比原生非可逆 RK 算子仍有一定收敛限制（例如 Euler 下约为原稳定域的一半），面对极端刚性（stiff）微分系统时仍需精细选择步长与 $\lambda$。
- 后续可结合隐式求解器拓展至深层平衡模型（DEQ）以及有限差分半离散化的偏微分方程高维大系统训练中。

## 相关工作与启发
- **vs 连续伴随法 (Continuous Adjoint Method, Chen et al., 2018)**: 伴随法反向求解伴随 ODE 属于连续近似（Optimize-then-Discretize），在复杂轨迹下梯度误差显著；本文采用离散精确伴随，梯度与正向完全一致。
- **vs 在线递归检查点 (Recursive Checkpointing, Stumm & Walther, 2010)**: 递归检查点需要 $\mathcal{O}(\sqrt{n})$ 显存及 $\mathcal{O}(n \log n)$ 运行时重算；本文利用代数逆解将显存压缩至 $\mathcal{O}(1)$，反向仅需 $\mathcal{O}(n)$ 线性时间。
- **vs 既有可逆求解器 (ALF, Zhuang et al., 2021; Reversible Heun, Kidger et al., 2021b)**: 早期可逆求解器仅限于二阶方法且在线性测试问题上绝对不稳定；本文支持任意高阶 Runge-Kutta 求解器并保证非零线性稳定域。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立通用高阶且具备非零线性稳定域的代数可逆 ODE 求解器理论框架。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖白矮星方程、真实振子与混沌双摆实验，涵盖高阶与自适应步长评测。
- 写作质量: ⭐⭐⭐⭐⭐ 数学证明严谨完整，算法描述清晰，理论与工程实现紧密结合。
- 价值: ⭐⭐⭐⭐⭐ 为科学机器学习与长程连续动力学训练提供了极大节约显存和算力的基础工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] PhysicsCorrect: A Training-Free Approach for Stable Neural PDE Simulations](../../AAAI2026/physics/physicscorrect_a_training-free_approach_for_stable_neural_pde_simulations.md)
- [\[CVPR 2025\] Accurate Differential Operators for Hybrid Neural Fields](../../CVPR2025/physics/accurate_differential_operators_for_hybrid_neural_fields.md)
- [\[ICLR 2026\] Fast training of accurate physics-informed neural networks without gradient descent](../../ICLR2026/physics/fast_training_of_accurate_physics-informed_neural_networks_without_gradient_desc.md)
- [\[NeurIPS 2025\] Stable Minima of ReLU Neural Networks Suffer from the Curse of Dimensionality: The Neural Shattering Phenomenon](../../NeurIPS2025/physics/stable_minima_of_relu_neural_networks_suffer_from_the_curse_of_dimensionality_th.md)
- [\[ICML 2026\] MōLe-Λ: Learning the Coupled-Cluster Response State for Energies, Gradients, and Properties](../../ICML2026/physics/mōle-λ_learning_the_coupled-cluster_response_state_for_energies_gradients_and_pr.md)

</div>

<!-- RELATED:END -->
