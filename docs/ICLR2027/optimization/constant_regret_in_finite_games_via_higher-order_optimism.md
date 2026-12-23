---
title: >-
  [论文解读] Constant Regret in Finite Games via Higher-Order Optimism
description: >-
  [ICLR 2027][优化/理论][博弈学习] 本文提出了一种非耦合、无需预知轮数的全信息博弈学习算法 HOOD，通过将 $(N+1)$ 阶几何折扣乐观预测器与定制的提升单形熵正则化相结合，首次在任意 $N$ 人 $K$ 动作有限一般和博弈中实现了与时间范围 $T$ 无关的 $\mathcal{O}(N^3\log^2 K)$ 个体常数遗憾，并将粗相关均衡（CCE）的收敛速率推进至 $\mathcal{O}(1/T)$。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "博弈学习"
  - "高阶乐观预测"
  - "常数遗憾"
  - "提升单形正则化"
  - "OFTRL"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Constant Regret in Finite Games via Higher-Order Optimism

**会议**: ICLR 2027  
**arXiv**: [2609.04113](https://arxiv.org/abs/2609.04113)  
**OpenReview**: [https://openreview.net/forum?id=3LkAAAp6uA](https://openreview.net/forum?id=3LkAAAp6uA)  
**领域**: 优化/理论  
**关键词**: 博弈学习, 高阶乐观预测, 常数遗憾, 提升单形正则化, OFTRL  
**网页版**: [https://papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/](https://papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/)  

## 一句话总结
本文提出了一种非耦合、无需预知轮数的全信息博弈学习算法 HOOD，通过将 $(N+1)$ 阶几何折扣乐观预测器与定制的提升单形熵正则化相结合，首次在任意 $N$ 人 $K$ 动作有限一般和博弈中实现了与时间范围 $T$ 无关的 $\mathcal{O}(N^3\log^2 K)$ 个体常数遗憾，并将粗相关均衡（CCE）的收敛速率推进至 $\mathcal{O}(1/T)$。

## 研究背景与动机
在重复博弈的在线学习中，单个学习者面对完全对抗环境时，外部遗憾（external regret）存在不可逾越的 $\mathcal{O}(\sqrt{T})$ 下界。然而，当博弈中的所有参与者都采用平滑的迭代学习规则时，各方策略在相邻轮次间的变化幅度较小，收益序列因此具备可预测性。基于此，Rakhlin 和 Sridharan 提出的乐观正则化跟随领导者（OFTRL）在双人零和博弈中实现了 $\mathcal{O}(1)$ 常数遗憾，后续工作也将其推广至变分稳定博弈、势博弈与调和博弈等具备特定变分结构的博弈类。但一旦脱离这些特殊结构、进入任意 $N$ 人有限一般和博弈，一名参与者的策略微调可能通过多线性收益耦合不断放大其他参与者的震荡，导致难以直接控制轨迹稳定性。经过十余年的推进，非耦合学习在一般博弈中的个体遗憾上界依次从 $\mathcal{O}(T^{1/4})$（Syrgkanis 等）、$\mathcal{O}(\mathrm{polylog}(T))$（Daskalakis 等）收紧至 $\mathcal{O}(\log T)$（Farina 等、Soleymani 等），却始终未能跨过从对数增长到与 $T$ 无关的最后一步。

阻碍一般博弈达成常数遗憾的核心矛盾集中在两个相互纠缠的技术障碍上。其一，经典的 RVU（Regret bounded by Variation in Utilities）不等式虽然自带负的 Bregman 策略变化惩罚项，但因为个体外部遗憾本身可能为负，对所有参与者求和时某些人的巨大负遗憾会掩盖另一些人的正遗憾，导致无法将预测误差能量与 Bregman 变化量直接闭环；即便引入包含原点的提升单形（lifted simplex）将遗憾转化为非负正部 $[\mathrm{Reg}_i(T)]_+$，朴素提升也会在质量变量 $\lambda \to 0$ 时破坏局部强凸性与雅可比界之间的尺度抵消，令高阶展开失控。其二，要仅凭有限步差分完全压制多玩家耦合带来的预测误差，必须展开到至少 $N+1$ 阶时间差分，但普通高阶差分 $\Delta^{N+1}$ 的算子范数会引入 $2^{N+1}$ 的指数爆炸，使步长与遗憾界对玩家数 $N$ 呈指数恶化。

本文的切入点是将算法设计与高阶证明结构深度绑定，而非事后分析既有的乐观算法。**核心 idea：构造一个直接将预测误差写成 $(N+1)$ 阶几何折扣差分 $e_i = \sigma^{N+1}\Delta^{N+1}g_i$ 的高阶乐观预测器以消除 $2^{N+1}$ 指数损失，并配以含 $\sqrt{\lambda}h(x)$ 与 $-3L\sqrt{\lambda(1-\lambda)}$ 耦合项的提升单形熵正则化器，使质量因子 $\lambda$ 在重复玩家项中精确抵消，从而在 $N$ 层有限展开内将预测误差与 Bregman 变化量彻底闭环。**

## 方法详解

### 整体框架
HOOD（Higher-Order Optimism with Discounting）面向 $N$ 人有限一般和博弈（每人至多 $K$ 个纯动作，收益归一化至 $[-1,1]$）的全信息反馈场景。每一轮中，玩家 $i$ 仅利用自身的历史中心化收益向量 $g_{i,s} = v_{i,s} - u_i(x_s)\mathbf{1}$ 与历史预测向量 $m_{i,s}$，通过固定步长 $\eta$ 和折扣因子 $\delta = N/(N+1)$ 完成策略更新，全程非耦合且不依赖总轮数 $T$。算法每轮按如下三步运转：先由折扣高阶乐观预测器生成当前乐观预测 $m_{i,t}$ 并叠加到累积分数上，再经由提升单形熵正则化诱导的选择映射 $Q(\cdot)$ 输出混合策略 $x_{i,t}$ 并观测新收益，最后可选地通过对抗鲁棒切换规则监控累积遗憾，在对手偏离协议时无缝切换至对抗性无遗憾算法。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["历史中心化收益与预测<br/>累积分数 y_{i,t-1}"] --> B["折扣高阶乐观预测器<br/>(N+1) 阶折扣递推生成 m_{i,t}"]
    B --> C["提升单形熵正则化<br/>1D 质量优化 + 温度缩放 Softmax"]
    C --> D["执行策略 x_{i,t} 并观测收益<br/>更新 g_{i,t} 与 y_{i,t}"]
    D --> E["对抗鲁棒切换规则<br/>检验遗憾是否超出常数阈值 B"]
    E -->|未超阈值：进入下一轮| A
    E -->|超出阈值：永久切换| F["标准对抗无遗憾算法<br/>如 Hedge"]
```

### 关键设计

**1. 折扣高阶乐观预测器：用 $(N+1)$ 阶几何折扣差分同时实现有限终止与多项式依赖**

传统 OFTRL 仅用上一轮收益作为预测，产生的预测误差为一阶差分，在一般和博弈中无法通过一次展开吸收多玩家耦合震荡；而若直接采用普通 $(N+1)$ 阶差分 $\Delta^{N+1}$，算子范数会上涨至 $2^{N+1}$，造成对玩家数 $N$ 的指数级惩罚。HOOD 在第 $t$ 轮按二项系数与几何折扣 $\delta = \frac{N}{N+1}$ 递推构造预测向量（对 $k \le 0$ 补零）：

$$m_{i,t} = \sum_{k=1}^{N+1}(-1)^{k+1}\binom{N+1}{k}\left[(1-\delta^k)g_{i,t-k}+\delta^k m_{i,t-k}\right]$$

令预测误差为 $e_{i,t} = g_{i,t} - m_{i,t}$，并定义折扣求和算子 $(\sigma w)_t = \sum_{k=0}^\infty \delta^k w_{t-k}$，上述递推在代数上精确等价于 $e_i = \sigma^{N+1}\Delta^{N+1}g_i$。在证明分析中，作者引入算子族 $\kappa_p = \sigma^{N+1}\Delta^{N+1-p}$，利用 $\kappa_p = \kappa_{p+1}\Delta$ 逐层释放时间差分。由于收益函数对所有玩家策略呈多线性，每施加一次 $\Delta$ 都会通过乘积法则把收益差或策略差展开为策略变化 $\Delta x_j = r_j + J_j g_j - J_j \Delta e_j$：其中泰勒余项 $r_j$ 与误差项 $J_j \Delta e_j$ 可直接由 Bregman 变化量或预测误差能量 $E(T)$ 控制，只有 $J_j g_j$ 需要继续展开；而一旦新引入的玩家标签 $j$ 与当前项中已有的雅可比标签重复，重复玩家界就会立即将其吸收。因此，任何未终止分支每深入一层都必须引入一个全新的玩家标签，而博弈总共只有 $N$ 名玩家，展开必然在至多 $N$ 层后彻底终止。与此同时，几何折扣 $\delta = N/(N+1)$ 保证了 $(\sigma\Delta)^q$ 在 $\ell_2$ 序列范数下仅放大 $\mathcal{O}(N+1)$ 倍而非 $2^q$ 倍，使得 $\kappa_p$ 的范数增长保持在 $4(N+1)^{p+1}$ 的多项式级别；再配合每层新增一个范数至多 $2\eta$ 的雅可比矩阵以及最多 $3p(N-p)$ 个分支，只要步长满足 $0 < \eta \le \frac{1}{60(N+1)^3}$，各层贡献便按几何级数严格收缩，最终给出以 Bregman 变化量控制 $\sqrt{E(T)}$ 的闭环不等式。

**2. 提升单形熵正则化：把外部遗憾抬升为非负正部，并精确抵消质量退化带来的奇异性**

在原始概率单形上运行 OFTRL 时，RVU 不等式左端的外部遗憾可能为负，无法反推总 Bregman 变化量的上界。借鉴 Farina 等人的思路，HOOD 将优化域扩展为包含原点的提升单形 $\mathcal{K} = \{z \in \mathbb{R}_+^K : \langle \mathbf{1}, z \rangle \le 1\}$，任一非零点唯一写作 $z = \lambda x$（质量 $\lambda \in (0,1]$，混合策略 $x \in \mathcal{X}_K$）。由于中心化收益满足 $\langle x_{i,t}, g_{i,t}\rangle = 0$，提升空间上的比较器遗憾恰好等于 $[\mathrm{Reg}_i(T)]_+ \ge 0$，从而立刻从提升 RVU 不等式得到总 Bregman 变化量的上界 $P(T)+G(T) \le \frac{N\Omega}{\eta} + \eta E(T)$。然而，若采用朴素提升 $\psi_0(\lambda x) = \lambda h(x) + \varphi(\lambda)$，条件于 $\lambda$ 的选择映射仍是普通 Softmax，其雅可比范数在 $\lambda \to 0$ 时不衰减，而策略变化的 Bregman 强凸界却携带 $1/\lambda$ 因子，导致重复玩家项出现 $\eta^3/\lambda$ 并在 $\lambda \to 0$ 时发散。

为彻底修复这一奇异性，HOOD 构造了如下提升熵正则化器（令 $h(x)=\sum_\alpha x_\alpha \log x_\alpha$ 为负熵，$L = 4 + \log K + \frac{1}{4}\log^2 K$，且 $\psi(0)=0$）：

$$\psi(\lambda x) = (\lambda + \sqrt{\lambda})h(x) - 3L\sqrt{\lambda(1-\lambda)}$$

固定最优质量 $\lambda$ 时，对 $x$ 求解闭式极大值直接给出带质量依赖温度的 Softmax 选择映射 $Q(y) = \mathrm{softmax}\!\left(\frac{\sqrt{\lambda}}{1+\sqrt{\lambda}}y\right)$，因此每轮只需额外求解一个光滑的一维标量优化问题即可得到最优 $\lambda$。更为关键的是，新增的 $\sqrt{\lambda}h(x)$ 项让选择映射雅可比获得 $\sqrt{\lambda}$ 衰减因子（$\|J_{i,t'}\|_{\infty\to 1}^2 \lesssim \eta^2 \lambda_{i,t-1}$），而 $-3L\sqrt{\lambda(1-\lambda)}$ 项结合对数方差上界 $\mathrm{Var}_x(\log x) \le L-2$，既确保了 $\psi$ 在 $\mathcal{K}$ 上关于 $\ell_1$ 范数 $1$-强凸，又压制了最优质量对分数的敏感度（$|D\lambda(y)[q]| \lesssim \lambda^{3/2}\|q\|_\infty$ 且 $|D\log\lambda(y)[q]| \le \frac{1}{4}\|q\|_\infty$），使相邻 $N+1$ 轮的质量可互相比较。于是，在重复玩家项中，策略变化的 $\eta/\lambda_{i,t-1}$ 因子与雅可比平方的 $\eta^2\lambda_{i,t-1}$ 因子精确抵消为 $\eta^3$，同时雅可比差分与泰勒余项均由提升 Bregman 散度稳定控制，最终与预测误差上界联立解出与 $T$ 无关的 $E(T) < 62^2(N+1)^6 L$ 及个体遗憾上界 $[\mathrm{Reg}_i(T)]_+ < \frac{3L}{\eta}$。

**3. 对抗鲁棒切换规则：在保留自博弈常数遗憾的同时补齐对抗环境下的无遗憾保障**

高阶乐观预测器依赖所有玩家共同遵守平滑学习协议，若对手采取任意对抗策略，单纯运行 HOOD 无法保证亚线性遗憾。作者利用 HOOD 在全员自博弈下的遗憾具有显式且不依赖 $T$ 的常数上界 $B = \frac{3}{\eta}\left(4 + \log K + \frac{1}{4}\log^2 K\right)$，设计了一个极简的单次永久切换规则：玩家 $i$ 持续追踪自身实际外部遗憾 $\mathrm{Reg}_i(t)$，一旦在某轮 $\tau_i$ 首次观测到 $\mathrm{Reg}_i(\tau_i) > B$，便从第 $\tau_i+1$ 轮起永久切换为一个全新启动的标准对抗无遗憾算法（如合适步长的 Hedge）。

该机制之所以完全无损，是因为当所有玩家均执行此切换规则时，假设存在至少一名玩家触发切换，取全员最早的切换时刻 $\tau = \min_j \tau_j$，则在截至第 $\tau$ 轮的整段历史中尚无任何人切换，轨迹与全员运行原始 HOOD 完全一致，由主定理必有所有玩家的 $\mathrm{Reg}_j(\tau) \le B$，与触发条件矛盾，故实际永远不会触发切换（$\tau_i = \infty$）；反之，面对任意偏离的对手，切换前的遗憾至多为 $B+2$，切换后则继承对抗算法的 $o(T)$ 保证，从而在自博弈与对抗两套场景下同时达到最优渐近阶。

## 实验关键数据

说明：本文为纯理论研究论文，未包含数值仿真实验；下表汇总了论文表 1 中任意有限一般和博弈非耦合学习算法的理论遗憾界对比，以及论文第 4 节与附录中对各核心设计组件的理论消融分析。

### 主实验

| 算法 / 工作 | 个体遗憾上界 | 超参调优方式 | 渐近 CCE 收敛率 |
|---|---|---|---|
| Syrgkanis et al. (2015) | $\mathcal{O}(\sqrt{N}\log K \cdot T^{1/4})$ | 静态，依赖 $N$ 与 $T$ | $\mathcal{O}(T^{-3/4})$ |
| Daskalakis et al. (2021) | $\mathcal{O}(N\log K \cdot \log^4 T)$ | 静态，依赖 $N$ 与 $T$ | $\mathcal{O}(\log^4 T / T)$ |
| Farina et al. (2022) | $\mathcal{O}(NK\log T)$ | 静态，仅依赖 $N$ | $\mathcal{O}(\log T / T)$ |
| Soleymani et al. (2025) | $\mathcal{O}(N\log^2 K \cdot \log T)$ | 自适应，依赖 $N$ 与 $K$ | $\mathcal{O}(\log T / T)$ |
| Liu et al. (2026) [ECHO-OFTRL] | $\mathcal{O}(N^{21}\log^4 K)$（对 $T$ 一致） | 静态，依赖 $N$ 与 $K$ | $\mathcal{O}(1/T)$ |
| **HOOD（本文）** | **$\mathcal{O}(N^3\log^2 K)$（对 $T$ 一致）** | **静态，依赖 $N$ 与 $K$（步长仅依赖 $N$）** | **$\mathcal{O}(1/T)$** |

### 消融实验

| 理论变体配置 | 关键理论结果 | 说明 |
|---|---|---|
| 完整 HOOD（$\eta = \frac{1}{60(N+1)^3}$，$\delta = \frac{N}{N+1}$） | $\sup_{T\ge 1}\mathrm{Reg}_i(T) \le 45(N+1)^3[16+4\log K+\log^2 K]$ | 完整算法；遗憾界对 $T$ 一致且静态步长仅依赖 $N$ |
| 去掉提升单形（直接在 $\mathcal{X}_K$ 上运行） | 无法由 RVU 反推 $P(T)+G(T)$ 上界 | 外部遗憾可为负，跨玩家求和时正负遗憾相互抵消，闭环断裂 |
| 朴素提升 $\psi_0(\lambda x)=\lambda h(x)+\varphi(\lambda)$ | 重复玩家界退化为 $\eta^3/\lambda$，在 $\lambda\to 0$ 时失控 | 缺少 $\sqrt{\lambda}h(x)$ 带来的雅可比 $\sqrt{\lambda}$ 衰减，无法抵消 Bregman 界的 $1/\lambda$ |
| 去掉几何折扣（直接用普通差分 $\Delta^{N+1}$） | 算子范数升至 $\|\Delta^{N+1}w\|_{\ell_2} \le 2^{N+1}\|w\|_{\ell_2}$ | 对玩家数 $N$ 产生指数爆炸，导致步长与遗憾界随 $N$ 指数恶化 |
| 去掉对抗切换规则（仅运行 Algorithm 1） | 仅保自博弈常数遗憾，无对抗环境无遗憾保证 | 对手偏离平滑协议时高阶预测失效；加入切换规则后自博弈零损失且对抗 $\limsup \mathrm{Reg}_i(T)/T \le 0$ |

### 关键发现
- 论文给出了完全显式、不含隐藏大常数的非渐近遗憾上界：只要静态步长满足 $0 < \eta \le \frac{1}{60(N+1)^3}$，对所有 $T \ge 1$ 均有 $\mathrm{Reg}_i(T) \le \frac{3L}{\eta}$，取最大允许步长即得 $45(N+1)^3[16+4\log K+\log^2 K] = \mathcal{O}(N^3\log^2 K)$，且步长本身仅依赖 $N$（动作数 $K$ 通过正则化器中的 $L$ 进入算法）。
- 相比此前最优的 $\mathcal{O}(N\log^2 K \log T)$ 界（Soleymani 等，2025），HOOD 以额外付出 $N^2$ 的玩家数因子为代价，彻底消除了对时间范围 $T$ 的最后一点对数依赖，同时保留了对动作数 $K$ 的 $\log^2 K$ 依赖。
- 相比同期独立工作 ECHO-OFTRL（Liu 等，2026）的 $\mathcal{O}(N^{21}\log^4 K)$，HOOD 将玩家数指数从 $N^{21}$ 大幅压缩至 $N^3$，动作数依赖从 $\log^4 K$ 降为 $\log^2 K$，主要得益于直接的 $(N+1)$ 阶递推与按玩家标签的显式代数展开，而非多级 EMA 级联滤波与递归加权变分分析。
- 在正则化器范围方面，$\Omega = \max_{\mathcal{K}}\psi - \min_{\mathcal{K}}\psi \le \frac{13}{6}L = \mathcal{O}(\log^2 K)$，而单轮实现中条件于 $\lambda$ 的 $x$ 求解是闭式 Softmax，额外计算代价仅为一维凹函数最大化。

## 亮点与洞察
- **用「新标签计数」强制截断高阶展开**：将预测误差直接设计为 $(N+1)$ 阶折扣差分，使每一次未能被 Bregman 变化量或重复玩家界吸收的展开分支都必须引入一个全新的玩家索引，从而利用「总共只有 $N$ 个玩家」这一纯组合事实在有限步内强制终止展开，思路非常干净。
- **$\sqrt{\lambda}h(x)$ 与 $-3L\sqrt{\lambda(1-\lambda)}$ 的精巧配平**：通过给负熵项加上 $\sqrt{\lambda}$ 系数，把 Softmax 温度调成 $\frac{\sqrt{\lambda}}{1+\sqrt{\lambda}}$，再借由质量正则项压住 $D\log\lambda$，恰好让雅可比平方的 $\lambda$ 因子与局部 Bregman 强凸界的 $1/\lambda$ 因子严丝合缝地对消，这一提升正则化构造对其他需要边界退化控制的在线优化问题极具借鉴价值。
- **折扣算子 $(\sigma\Delta)^q$ 消除高阶差分指数灾难**：用 $\delta = N/(N+1)$ 的几何折扣把普通高阶差分的 $2^{N+1}$ 范数上界压回多项式级别 $\mathcal{O}((N+1)^{p+1})$，在保留逐层释放 $\Delta$ 代数结构的同时避免了指数爆炸，可迁移至任何需要高阶光滑性估计的多智能体动力学分析。
- **基于常数上界的零开销对抗切换**：利用自博弈遗憾被常数 $B$ 严格封顶的性质，只需一次阈值检测即可把协议敏感型高阶算法升级为兼具自博弈 $\mathcal{O}(1)$ 与对抗 $o(T)$ 的双优算法，且全员合作时永不误触发。

## 局限与展望
- **玩家数依赖与步长偏小**：当前步长需满足 $\eta \le \frac{1}{60(N+1)^3}$，由此带来的遗憾上界为 $\mathcal{O}(N^3\log^2 K)$（系数约 $45(N+1)^3$），在多人博弈中常数与 $N^3$ 因子仍然较大；能否将 $N^3$ 降回接近 $N$、或将 $\log^2 K$ 进一步收紧至 $\log K$ 是最直接的开放问题。
- **严格依赖全信息反馈与有限一般和博弈**：本文仅适用于确定性全信息混合收益向量反馈下的有限正则型博弈，尚未覆盖随机/噪声反馈、强盗（bandit）反馈或一般连续凸博弈，且对更强的交换遗憾（swap regret）是否能实现常数界仍有待探索。
- **算法复杂度高于经典一阶 OFTRL**：每轮需要维护长度为 $N+1$ 的历史窗口并求解一维最优质量 $\lambda$；经典一阶 OFTRL 或更简洁的规则在适当正则化与步长下是否也能获得常数遗憾，作者将其列为重要的后续研究方向。
- **缺少数值实验验证**：论文未展示不同 $N,K$ 与典型博弈实例下的经验收敛曲线，实际运行中有效步长能否远大于理论阈值 $\frac{1}{60(N+1)^3}$ 尚不清楚。

## 相关工作与启发
- **vs Liu et al. (2026) [ECHO-OFTRL]**: 两篇同期独立工作均用提升单形正则化与几何稳定化高阶差分实现了任意有限博弈的常数个体遗憾；ECHO-OFTRL 从信号处理出发构造 $N$ 级 EMA 级联预测器并用递归加权变分分析得到 $\mathcal{O}(N^{21}\log^4 K)$，而 HOOD 直接编码 $(N+1)$ 阶折扣递推并用按新鲜玩家标签截断的显式代数展开，将界大幅锐化至 $\mathcal{O}(N^3\log^2 K)$。
- **vs Daskalakis et al. (2021) & Farina et al. (2022) & Soleymani et al. (2025)**: 前者开启了一般博弈的高阶光滑性分析并取得 $\mathcal{O}(\mathrm{polylog}(T))$ 遗憾，后两者分别借助提升单形和谨慎乐观将界压至 $\mathcal{O}(NK\log T)$ 与 $\mathcal{O}(N\log^2 K \log T)$；HOOD 继承了提升单形与高阶差分两条主线，但不再依赖事后证明一阶算法的高阶差分变小，而是把高阶折扣差分直接内置进预测器，从而彻底消除了 $\log T$ 因子。
- **vs Rakhlin & Sridharan (2013) [经典 OFTRL]**: 经典一阶乐观预测仅依赖前一轮收益，在双人零和、势博弈、调和博弈等有变分结构的博弈中即可获 $\mathcal{O}(1)$ 遗憾，但在一般和博弈中无法压制多玩家耦合放大；HOOD 可视为经典 OFTRL 向高阶折扣预测与质量自配平提升正则化的自然推广。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 彻底解决了有限一般和博弈非耦合学习能否达到常数个体遗憾的长期公开问题，高阶折扣预测器与质量自抵消提升正则化的协同设计极为精妙。
- 实验充分度: ⭐⭐⭐☆☆ 作为纯理论论文，数学证明完备且给出显式常数与清晰对比表，但缺少数值仿真以检验实际步长与经验收敛表现。
- 写作质量: ⭐⭐⭐⭐⭐ 第 4 节的证明导览层次分明，把复杂的附录引理提炼为四条直觉主线，可读性极强。
- 价值: ⭐⭐⭐⭐⭐ 完成了一般博弈遗憾界 $\sqrt{T} \to T^{1/4} \to \mathrm{polylog}(T) \to \log T \to \mathcal{O}(1)$ 的最终闭环，对博弈论与在线优化理论具有里程碑意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization](a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o.md)
- [\[ICLR 2026\] Convergence of Regret Matching in Potential Games and Constrained Optimization](../../ICLR2026/optimization/convergence_of_regret_matching_in_potential_games_and_constrained_optimization.md)
- [\[ICLR 2027\] From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences](from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence.md)
- [\[ICLR 2027\] AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games](altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)

</div>

<!-- RELATED:END -->
