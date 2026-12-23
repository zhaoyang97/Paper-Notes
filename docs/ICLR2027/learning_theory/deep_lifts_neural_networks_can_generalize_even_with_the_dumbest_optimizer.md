---
title: >-
  [论文解读] "Deep lifts": Neural networks can generalize even with the dumbest optimizer
description: >-
  [ICLR 2027][学习理论][泛化界] 本文提出连续参数空间上的“深度提升”（deep lifting）证明技术，证明即便采用最朴素的均匀随机插值采样器，宽 $W$ 深 $D$ 的连续权重 ReLU 网络也能在存在小规模稳定见证网络时自适应泛化，且在对抗标签噪声、不可实现目标及分类任务下依然成立。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "泛化界"
  - "深度提升"
  - "过参数化神经网络"
  - "结构稳定性"
  - "温和过拟合"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# "Deep lifts": Neural networks can generalize even with the dumbest optimizer

**会议**: ICLR 2027  
**arXiv**: [2610.23009](https://arxiv.org/abs/2610.23009)  
**OpenReview**: [https://openreview.net/forum?id=qY0WTSkFj9](https://openreview.net/forum?id=qY0WTSkFj9)  
**领域**: 学习理论  
**关键词**: 泛化界, 深度提升, 过参数化神经网络, 结构稳定性, 温和过拟合  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/](https://papernotes.org/ICLR2027/learning_theory/deep_lifts_neural_networks_can_generalize_even_with_the_dumbest_optimizer/)  

## 一句话总结
本文提出连续参数空间上的“深度提升”（deep lifting）证明技术，证明即便采用最朴素的均匀随机插值采样器，宽 $W$ 深 $D$ 的连续权重 ReLU 网络也能在存在小规模稳定见证网络时自适应泛化，且在对抗标签噪声、不可实现目标及分类任务下依然成立。

## 研究背景与动机
过参数化深度神经网络的泛化能力长期挑战经典统计学习理论：宽度 $W$、深度 $D$ 的 ReLU 网络足以拟合完全随机的标签，若直接用整个假设类的 VC 维或一致收敛界评估，泛化速率会退化为 $\tilde{O}(W^2 D / n)$。过去数年，学界普遍将深度学习的“简单性偏置”（simplicity bias）归功于优化器本身，例如证明梯度下降配合特定损失函数会隐式偏向低范数、低秩、最大间隔或平坦极小值解。然而现实中，神经网络在多种优化器与损失函数组合下都能稳定泛化，这引发了一个根本疑问：泛化究竟有多大程度必须依赖“聪明的优化器”，又有多少纯粹来自深层 ReLU 架构本身的几何体积优势？

为了剥离优化器偏置，一种理想化的研究对象是“最笨的学习算法”——在所有能插值训练数据的参数集合中做均匀随机采样。此前 Buzaglo 等人与 Harel 等人已针对离散权重或二值权重网络给出过计数证明：当数据可由一个更小的 $w \times d$ 见证网络（witness）解释时，它可以等价扩展为指数数量级的 $W \times D$ 插值网络，从而把泛化率改善到 $\tilde{O}(wWD/n)$。但该路线存在两大瓶颈：其一，连续权重空间中严格等价的提升集合勒贝格测度为零，离散计数法完全失效；其二，既有分析大多局限于无噪可实现回归或受限的二值分类，难以应对插值对抗标签噪声与不可实现目标函数（如不连续半空间）的情形。

本文正面攻克这两大障碍，将离散计数升级为连续体积下界分析，并把数据依赖的噪声记忆机制纳入同一框架。**核心 idea：通过刻画小规模见证网络的结构稳定性（structured stability），在宽 $W$ 深 $D$ 的连续参数空间中显式构造具有正勒贝格测度的近似等价“深度提升”集合，并用梯形尖峰记忆小工具（memorization gadget）吸收受损标签，从而证明均匀随机插值器仅凭 ReLU 架构诱导的体积偏置即可在无噪、有噪与不可实现场景下实现自适应泛化。**

## 方法详解

### 整体框架
本文并非提出一个新的训练算法，而是建立一套针对连续权重均匀随机插值器 $\hat{\theta} \sim U_{\tau,n}^{W,D,M}$ 的理论分析框架，用以界定其在精度 $\tau$ 下的插值风险 $\Delta_\tau(\hat{\theta}; f) := \Pr_{x \sim \mu_X}[\|g_{\hat{\theta}}(x) - f(x)\|_\infty > \tau]$。给定独立同分布样本 $\{(x_i, y_i)\}_{i=1}^n$ 与有界参数盒 $\mathcal{C}_M(W, D) = [-M, M]^{N_{W,D}}$，分析按四个核心环节展开：首先基于基础见证网络（在有噪或不可实现场景下并联一个梯形记忆小工具）并做恒等深度填充，得到一个在训练集上实现 $\tau/2$-插值的窄网络；接着借助扰动稳定性推导其结构稳定性参数；然后围绕该窄网络在全参数空间构造正测度的连续深度提升集合，为所有 $\tau$-插值解的总体积提供指数级下界；最后通过分子/分母体积比分解，将高风险插值解的期望体积与提升集合体积相除，导出高概率泛化界。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["训练样本与小规模见证网络"] --> B["梯形记忆小工具与深度填充<br/>无噪直通 / 有噪局部纠偏"]
    B --> C["结构稳定性与扰动稳定性<br/>控制权重微扰下的输出偏差"]
    C --> D["连续深度提升构造<br/>屏蔽新增神经元并放开自由权重"]
    D --> E["分子/分母体积比分解<br/>高风险期望体积 ÷ 提升体积下界"]
    E --> F["高概率插值风险与非参数泛化界"]
```

### 关键设计

**1. 梯形记忆小工具与深度填充：在强制插值对抗噪声时保住窄网络结构**

在无噪可实现场景下，只需将深度 $d$ 的见证网络通过恒等映射填充至深度 $D$，即可得到一个宽度为 $w$ 的 $\tau/2$-插值器。但当训练集中有至多 $m$ 个样本被对抗性地加上有界扰动 $\delta_i \in [-\Gamma, \Gamma]^s$ 时，原本拟合真实函数 $f$ 的小网络不再满足插值条件，直接应用提升论证会失效。

为此，作者仅在证明层面构造了一个数据依赖的记忆小工具 $\theta_{\mathrm{mem}}$（Lemma 12），与真实函数见证网络并联。该小工具沿特征第一维 $x[1]$ 在每个受损点附近构建由 4 个 ReLU 折点组成的局部梯形脉冲（trapezoidal bump），使其在受损点处精确输出纠偏向量 $\delta_i$，而在其他未受损点处严格为零。借助深度 $D$，网络将 $m$ 个受损点均摊到每一层，每层仅记忆 $B = \lceil m/D \rceil$ 个点，因此只需额外宽度 $w_{\mathrm{mem}} = 2 + 2s + 4B$。在输入分布边缘密度有界（Assumption 5）的温和条件下，只要区间宽度足够窄，各脉冲以高概率互不重叠且不误伤干净样本；且作者强调，最终采样的 $\hat{\theta}$ 并不需要真的学出这个小工具，小工具只是用来“见证”全空间中存在足够大体积的插值解。

**2. 结构稳定性与扰动稳定性：把逐层误差传播压缩为可组合的稳定证书**

在离散权重设定下，见证网络的对应权重可以完全冻结，但在连续空间里冻结任意一维都会导致集合测度归零。要让提升集合拥有正勒贝格测度，必须允许承载见证网络的核心权重在半径 $\rho$ 的邻域内自由浮动，同时保证浮动后网络仍在整个输入支撑集上保持 $\tau/2$ 以内的输出误差。

作者为此定义了 $(H, L, C)$-结构稳定性（Definition 9）：要求见证网络各层激活值上界为 $H$，且任意 $\ell_\infty$ 距离不超过 $\rho \le C^{-1}$ 的邻居参数仍保持激活上界 $H+1$ 且输出变化不超过 $L\rho$。对于一般深度 $d$ 的见证网络，恒等填充到深度 $D$ 后，其稳定性参数仅随原深度 $d$ 指数增长（而非环境深度 $D$），即 $\log(H \vee L \vee C) = \tilde{O}(d)$。为了避免在并联记忆小工具或构造特殊非参数见证时反复做冗长的归纳，作者还引入了更强但具备良好组合性的“扰动稳定性”（disturbance stability，Definition 26），即要求网络在每一层都注入有界扰动时仍能抑制误差累积。扰动稳定性不仅可直接推出结构稳定性（Lemma 27），还对恒等填充与并联组合封闭，使得 Barron 函数类能获得随深度线性而非指数退化的稳定性，从而拿下紧致的非参数速率。

**3. 连续深度提升构造：利用 ReLU 截断机制释放海量自由参数体积**

给定一个具有 $(H, L, C)$-结构稳定性的窄插值器 $\theta^\dagger \in \mathcal{C}_M(u, D)$，作者将大网络 $\phi \in \mathcal{C}_M(W, D)$ 的每层激活划分为 $u$ 维“承载态”（carried state）与 $W - u$ 维“新增态”（added state），权重矩阵对应分块为 $A_k, B_k, C_k, D_k$ 与偏置 $a_k, c_k$、读出矩阵 $(Q_1, Q_2)$。核心技巧在于利用 ReLU 的负半轴截断特性：把耦合矩阵 $C_k$ 的每个元素限制在宽度 $2\rho'$ 的小区间内，同时将新增神经元的偏置 $c_k$ 选在 $[-M, -M + 2\rho']$ 的强负区间里。由于承载态激活受 $H$ 约束，只要 $\rho'$ 足够小，所有新增神经元的预激活恒为负，经过 ReLU 后恒输出 0。

一旦新增态恒为零，负责把新增态送回承载态或下一层新增态的权重块 $B_k$、$D_k$ 以及读出块 $Q_2$ 就完全不影响网络输出，可以在整个 $[-M, M]$ 区间内任意取值；与此同时，承载块 $A_k, a_k, Q_1$ 在 $\theta^\dagger$ 对应权重周围的半径 $\rho$ 邻域内自由变动。由此构成的连续深度提升集合 $\mathscr{L}_{u \to W}^{\rho,\rho'}(\theta^\dagger)$ 全部落在 $\tau$-插值集 $S_{\tau,n}^{W,D,M}$ 内，其精确勒贝格测度可直接分解为三类权重区间长度的乘积：

$$\lambda\!\left(\mathscr{L}_{u\to W}^{\rho,\rho'}(\theta^\dagger)\right) = (2M)^{F_{u,W,D}}\,\rho^{N_{u,D}}\,(2\rho')^{K_{u,W,D}},$$

其中 $F_{u,W,D}$ 是完全自由参数个数，$N_{u,D}$ 是承载参数个数，$K_{u,W,D}$ 是抑制新增神经元所需的耦合参数个数。由于自由参数占据了 $W^2 D$ 的绝大部分，该集合体积与整个参数盒体积 $(2M)^{N_{W,D}}$ 的比值仅以 $q_{\mathrm{eff}}^{-O(uWD)}$ 衰减，彻底摆脱了 $W^2 D$ 的二次宽度代价。

**4. 分子/分母体积比分解：绕开一致收敛直接导出高概率泛化界**

令 $B_t$ 表示所有 $\tau$-插值参数中真实风险 $\Delta_\tau(\theta; f) \ge t$ 的“坏解”集合。在存在稳定窄插值器的高概率数据事件 $\mathcal{G}$（概率至少 $1-\eta$）上，均匀采样器选到坏解的概率受控于条件期望 $\mathbb{E}[\lambda(B_t)/\lambda(S_{\tau,n}^{W,D,M}) \mid \mathcal{G}]$。分母由连续深度提升集合的确定性体积直接给下界，可以从期望中提出。

分子则通过 Fubini 定理交换积分顺序，转化为对每个固定高风险参数 $\theta$ 计算其恰好插值所有未受损样本的概率。在至多 $m$ 个标签被对抗篡改的情况下，任意固定坏解至少要蒙对 $n-m$ 个干净样本，而对手选择篡改子集的方式至多 $\binom{n}{m}$ 种，因此分子期望体积被压制为 $(2M)^{N_{W,D}} \binom{n}{m} e^{-t(n-m)}$。分子与分母相除后，总参数盒体积 $(2M)^{N_{W,D}}$ 中的自由维度因子恰好完全抵消，只剩下与 $uWD \log q_{\mathrm{eff}}$ 成正比的复杂度项，从而在不需要任何 PAC-Bayes 或 VC 维一致收敛工具的情况下直接得到 Lemma 11 与后续各主定理。

### 一个完整示例

以不可实现目标中的半空间学习（Section 3.3 / Appendix I.2）为例，真实函数 $f(x) = \mathbf{1}\{a^\top x - b > 0\}$ 在超平面处不连续，因此任何连续 ReLU 网络都无法在 $\tau < 1$ 时一致逼近它，无噪可实现定理（Theorem 3）无法直接套用。此时可构造宽度仅 $w_n = 2$、深度 $d_n = 1$ 的斜坡近似网络 $f_h(x) = \frac{1}{2h}(\sigma(a^\top x - b + h) - \sigma(a^\top x - b - h))$，它在远离边界 $|a^\top x - b| \ge h$ 处与 $f$ 完全一致，最大偏差不超过 $\Gamma = 1/2$。在边缘密度有界于 $\Lambda$ 的条件下，取带宽 $h_n = \frac{1}{2\Lambda n}$，不一致区域的概率测度仅为 $\epsilon_n = 1/n$，训练集中落在该狭缝内的点被视作“伪噪声”交给记忆小工具吸收。只要环境宽度满足 $W > 6 + 4\lceil (2 + \log(4/\delta))/D \rceil$ 且权重上界 $M_n$ 随 $n$ 多项式增长，均匀随机插值器以高概率达到 $L_1$ 风险 $\tilde{O}(WD/n)$。

## 实验关键数据

### 主实验

本文为纯学习理论研究，原文未报告实证数值实验或消融实验。下表汇总了论文在回归、非参数函数类与分类场景下建立的核心高概率泛化界（对数项与 $p, s$ 常数吸收在 $\tilde{O}(\cdot)$ 中）。

| 任务场景 | 核心假设与见证规模 | 架构条件 | 泛化风险上界 | 依据 |
|---|---|---|---|---|
| 无噪可实现回归 | 存在 $w \times d$ 见证网络一致 $\tau/2$-逼近 $f$ | $W > w,\; D \ge d$ | $\Delta_\tau(\hat{\theta}; f) \le \tilde{O}\!\left(\frac{wdWD}{n}\right)$ | Theorem 3 |
| Hölder 光滑函数（指数 $\beta$） | $[0,1]^p$ 上 $\beta$-Hölder 函数；$w \asymp \tau^{-p/\beta},\; d \asymp \log(1/\tau)$ | $W \asymp w,\; D \asymp d$ | $\|\hat{f}-f\|_{L_1(\mu_X)} = \tilde{O}\!\left(n^{-\frac{\beta}{\beta+2p}}\right)$ | §3.1, Appendix I.1 |
| ReLU-Barron 函数（范数 $Q$） | 单位球 $B_p$ 上 Barron 函数；$w = 2p+3,\; d_\tau \asymp (Q/\tau)^{\frac{2p}{p+3}}$，稳定性线性于 $d_\tau$ | $W > 2p+3,\; D \asymp d_\tau$ | $\|\hat{f}-f\|_{L_2(\mu_X)}^2 = \tilde{O}\!\left(Q^2 \left(\frac{W}{n}\right)^{\frac{p+3}{2p+3}}\right)$ | §3.1, Theorem 36, Appendix I.1 |
| 对抗标签噪声回归 | 至多 $m$ 个标签被有界扰动 $\Gamma$；$\mu_X$ 满足 $\Lambda$-边缘有界 | $D \ge d,\; W \gtrsim w + s + m/D$ | $\Delta_\tau(\hat{\theta}; f) \le \tilde{O}\!\left(\frac{W(wD+m)d}{n}\right)$ | Theorem 6 / Theorem 37 |
| 常数比例噪声（温和过拟合） | $m \sim \mathrm{Binom}(n, \epsilon)$；给定固定样本量 $n$ | $W \gtrsim w+s+B,\; D = \Theta(n)$ | $\Delta_\tau(\hat{\theta}; f) \le \tilde{O}\!\left(Wd(1+w/B)\epsilon\right)$ | Corollary 7 / Theorem 40 |
| 不可实现回归（半空间特例） | 见证网络在 $1-\epsilon_n$ 测度上 $\tau/2$-逼近 $f$；半空间取 $\epsilon_n = 1/n,\; w_n=2,\; d_n=1$ | $W_n > w_n + \tilde{O}(1 + \epsilon_n n/D_n)$ | 半空间 $L_1$ 风险 $\tilde{O}\!\left(\frac{W_n D_n}{n}\right)$ | Theorem 8 / Appendix I.2 |
| 有噪多分类 & Boltzmann 采样 | 见证网络以间隔 $\gamma$ 实现真实类别；交叉熵 Boltzmann 逆温 $\beta$ | $D \ge d,\; W > w + O(1 + m/D)$ | 均匀采样 $\tilde{O}\!\left(\frac{W(wD+m)d}{n}\right)$；Boltzmann 额外乘以 $\beta$ | Theorem 44–47, Remark 48 |

### 消融实验

原文未设实证消融，下表从理论机制维度对照各个关键假设与技术组件对泛化率的影响。

| 分析维度 | 朴素/前人结果 | 本文结果与机制原因 |
|---|---|---|
| 宽度依赖（过参数化代价） | 经典 VC / 一致收敛界为 $\tilde{O}(W^2 D / n)$ | 降至线性 $\tilde{O}(wWD / n)$；新增神经元的 $B_k, D_k, Q_2$ 块在 $[-M,M]$ 中完全自由，抵消了 $W^2$ 维参数空间体积 |
| 参数空间类型 | Buzaglo 等人 (2024) / Harel 等人 (2024) 仅限离散或二值权重 | 推广至连续有界权重 $[-M, M]$；用 $\log q_{\mathrm{eff}}$ 取代离散字母表大小，依靠结构稳定性保证正勒贝格测度 |
| 深度 $d$ 对稳定性的影响 | 通用深层见证网络的最坏稳定性随 $d$ 指数恶化，带来额外因子 $d$ | 引入扰动稳定性与 Theorem 36，对 Barron 等存在线性稳定深层见证的函数类消除了指数恶化，匹配 $L_2^2$ 极小极大下界指数 $\frac{p+3}{2p+3}$ |
| 噪声与插值的共存 | 先前连续权重分析要求无噪可实现，无法解释插值噪声 | 记忆小工具把 $m$ 个受损点均摊到 $D$ 层（每层 $m/D$），将宽度门槛从 $W > w$ 温和放宽到 $W \gtrsim w+s+m/D$，导出现象级温和过拟合下限 $\tilde{O}(W\epsilon)$ |

### 关键发现
- **架构体积本身即可驱动自适应泛化**：由于 Theorem 3 与 Lemma 11 对任意可嵌入环境架构的稳定见证网络同时成立，泛化界会自动对“最小稳定解释”取最优；增大网络宽度 $W$ 仅付出线性而非平方代价，这从纯架构视角解释了过参数化的温和成本。
- **逼近论到泛化论的直接桥梁**：只要逼近理论能构造出一个窄且结构稳定的深层见证，深度提升框架就能直接把它转化为均匀插值器的非参数泛化率——在 ReLU-Barron 类上，当 $p \to \infty$ 时 $L_2$ 误差指数趋近 $1/4$，克服了维度灾难，并与高斯噪声回归的极小极大下界（截至对数因子）吻合。
- **深度有助于分摊噪声记忆开销**：在对抗标签噪声下，宽度松弛项仅依赖 $m/D$，意味着更深的网络可以用常数级额外宽度逐层消化线性增长的噪声点，在 $D = \Theta(n)$ 时形成 $\tilde{O}(W\epsilon)$ 的温和过拟合风险平台。
- **交叉熵 Boltzmann 分布的直接延拓**：在分类设定中，任何插值解的经验交叉熵损失都被 $\log s$ 上界锁死，因此条件 Boltzmann 密度相对均匀插值分布的似然比至多为 $s^\beta$，从而把均匀采样界几乎无缝迁移到了更贴近带噪梯度下降（Langevin 动力学）的 Boltzmann 采样器。

## 亮点与洞察
- **用“连续体积”替代“离散计数”的几何直觉**：把离散权重里的“冻结部分参数、放开冗余参数”转化为连续空间里的“核心权重取 $\rho$-邻域、耦合权重取 $\rho'$-负偏置屏蔽、冗余块全区间自由”，精准打通了连续权重下零测度集无法积分的死结。
- **证明专用（proof-only）的梯形记忆小工具**：不需要假设算法真的学出局部尖峰，而只用小工具在参数空间中锚定一块正测度的插值区域，从而证明“绝大多数能插值噪声的大网络依然在总体上贴近真实函数”，思路简洁且极具复用性。
- **扰动稳定性的模块化抽象**：论文在 AI 使用声明中也坦诚提及，引入逐层扰动稳定性将原本针对恒等填充与并联记忆小工具的繁琐归纳统一成可组合引理，这一抽象有望迁移到 ResNet、Transformer 等其他含门控/截断机制架构的体积分析中。

## 局限与展望
- **学习规则高度理想化**：从非凸插值集合 $S_{\tau,n}^{W,D,M}$ 做精确均匀采样在计算上不可行，论文仅通过附录 H.1 的条件 Boltzmann 分布与 Langevin 动力学建立启发式联系，尚未覆盖实际 SGD 的动力学轨迹差异（例如某些矩阵分解场景下已有工作表明梯度法优于随机采样）。
- **常数比例噪声下非渐近发散**：Corollary 7 的温和过拟合界 $\tilde{O}(W\epsilon)$ 仅在特定样本量窗口成立；由于 $\log q_{\mathrm{eff},n}$ 含有 $\log n$ 依赖，当 $n \to \infty$ 时该理论上界会按 $\Theta(\log n)$ 缓慢发散，未能给出严格渐近的常数上界。
- **架构与分布假设的局限**：当前连续深度提升高度依赖 ReLU 的精确零截断特性以释放自由权重块 $B_k, D_k$，对 GELU/SiLU 等非精确归零激活函数或自注意力层尚无直接推广；有噪与不可实现结果也依赖单坐标边缘密度有界（Assumption 5）和多项式增长的权重界 $M$。

## 相关工作与启发
- **vs Buzaglo et al. (2024) & Dziugaite & Roy (2025)**: 前者首创基于“窄教师见证”的计数泛化证明，后者将其改写并拓展到基于损失的 Boltzmann 分布，但均局限于离散参数空间与无噪可实现设定；本文把深度提升推广至连续权重 $[-M, M]$ 并引入结构稳定性与记忆小工具，覆盖对抗标签噪声与不可实现目标。
- **vs Harel et al. (2024)**: 该工作证明了典型插值网络在有噪二分类中的温和过拟合，但限定于二值权重网络；本文在任意深度连续权重 ReLU 网络上实现了多维回归与多分类的对抗噪声泛化与温和过拟合界。
- **vs 优化器隐式偏置理论（Soudry et al., 2018; Lyu & Li, 2020; Arora et al., 2022）**: 传统理论重点刻画梯度下降在特定损失下的最大间隔、低秩或平坦极小值偏置；本文从正交角度证明，即便完全移除优化器的智能选择，深层 ReLU 架构在插值流形上的体积几何本身就足以产生显著的自适应泛化能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在连续权重深层 ReLU 网络中系统打通“深度提升”体积分析，并统一处理对抗噪声、不可实现目标与非参数逼近转化。
- 实验充分度: ⭐⭐⭐☆☆ 纯理论论文无实证实验，但通过 Hölder、Barron 与半空间三个非参数特例以及多分类 Boltzmann 延拓充分检验了定理的紧致性与适用边界。
- 写作质量: ⭐⭐⭐⭐⭐ 概念命名（deep lifting、structured/disturbance stability、memorization gadget）清晰直观，正文直觉与附录严密证明衔接顺畅，且透明披露了 AI 辅助细节。
- 价值: ⭐⭐⭐⭐☆ 为理解“架构偏置 vs 优化器偏置”提供了坚实的连续空间理论基准，其将稳定逼近率直接转为泛化率的框架具有较高后续研究价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Universal interpolation for deep residual self-attention networks](universal_interpolation_for_deep_residual_self-attention_networks.md)
- [\[ICLR 2027\] How Width and Data Shape Generalization Scaling Laws in Quadratic Neural Networks](how_width_and_data_shape_generalization_scaling_laws_in_quadratic_neural_network.md)
- [\[ICLR 2026\] Random Label Prediction Heads for Studying Memorization in Deep Neural Networks](../../ICLR2026/learning_theory/random_label_prediction_heads_for_studying_memorization_in_deep_neural_networks.md)
- [\[ICLR 2026\] On Universality of Deep Equivariant Networks](../../ICLR2026/learning_theory/on_universality_of_deep_equivariant_networks.md)
- [\[ICLR 2026\] Tversky Neural Networks: Psychologically Plausible Deep Learning with Differentiable Tversky Similarity](../../ICLR2026/learning_theory/tversky_neural_networks_psychologically_plausible_deep_learning_with_differentia.md)

</div>

<!-- RELATED:END -->
