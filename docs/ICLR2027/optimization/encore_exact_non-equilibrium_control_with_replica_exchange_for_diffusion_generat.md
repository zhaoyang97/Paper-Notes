---
title: >-
  [论文解读] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation
description: >-
  [ICLR 2027][优化/理论][扩散模型推理时控制] 本文提出首个精确的并行扩散模型推理时控制方法 ENCORE，通过让每个副本存储部分生成轨迹并将上行交换改为轨迹截断，绕开难以计算的时间反转核，在理论与合成/分子/蒸馏文生图任务上均实现无偏、高多样性的分布倾斜采样。 预训练扩散模型在图像、视频与分子生成中表现出色…
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "扩散模型推理时控制"
  - "副本交换"
  - "路径空间采样"
  - "非平衡蒙特卡洛"
  - "Doob 变换"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation

**会议**: ICLR 2027  
**arXiv**: [2610.02538](https://arxiv.org/abs/2610.02538)  
**OpenReview**: [https://openreview.net/forum?id=VfF8pxLQ8f](https://openreview.net/forum?id=VfF8pxLQ8f)  
**领域**: 优化/理论  
**关键词**: 扩散模型推理时控制, 副本交换, 路径空间采样, 非平衡蒙特卡洛, Doob 变换  
**网页版**: [https://papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/](https://papernotes.org/ICLR2027/optimization/encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat/)  

## 一句话总结
本文提出首个精确的并行扩散模型推理时控制方法 ENCORE，通过让每个副本存储部分生成轨迹并将上行交换改为轨迹截断，绕开难以计算的时间反转核，在理论与合成/分子/蒸馏文生图任务上均实现无偏、高多样性的分布倾斜采样。

## 研究背景与动机
预训练扩散模型在图像、视频与分子生成中表现出色，但下游任务往往需要在不重新训练模型的前提下，将采样分布 $p_0$ 按给定奖励或似然函数 $G_0$ 倾斜到目标分布 $\pi_0(\mathrm{d}x_0) \propto G_0(x_0)p_0(\mathrm{d}x_0)$。现有的推理时控制主要分为三类：第一类是基于引导（Guidance）的方法，试图近似精确的 Doob $h$-变换，但由于条件期望不可解，近似引导通常会产生端点分布偏差；第二类是以 TDS 和 FKD 为代表的序贯蒙特卡洛（SMC）方法，能通过重要度加权精确瞄准 $\pi_0$，但需要大规模并行粒子群，容易出现权重与祖先退化，且无法在不重启的情况下在线持续采样；第三类是以 CREPE 为代表的并行退火（副本交换 / 并行回火，RE/PT）方法，通过跨层级持久化演化副本实现了在线采样与更低内存占用。

然而，现有并行控制方法都无法做到精确采样。副本交换在相邻层级之间同时需要向下提案（去噪）和向上提案（回退到高噪声层），其 Metropolis-Hastings 接受率依赖不可解的边缘密度比 $\mathrm{d}p_{n-1}/\mathrm{d}p_n$，也就是去噪核的精确时间反转核 $P_{n|n-1}$。SMC 无需模拟向上提案，因此可以直接令前向提案等于 $P_{n|n-1}$ 使该项消去；但副本交换必须显式模拟向上移动。CREPE 只能用扩散训练时的加噪核 $\widehat{P}_{n|n-1}$ 来近似 $P_{n|n-1}$，一旦存在模型误差或离散化误差，该近似就会在跨越多个采样步的交换中累积偏差，运行再久也无法消除；更致命的是，对于 SDXL-Turbo、DMD2 等蒸馏少步采样器或确定性采样器，根本不存在配对的加噪核，CREPE 完全无法适用。

本文发现，虽然中间边缘分布 $p_n$ 不可解，但由参考分布和去噪核连乘定义的**部分生成路径分布** $\mathbf{p}_n$ 是完全显式的。只要把副本状态从单个状态提升到部分轨迹，向上移动就不再需要模拟加噪过程，而只是把已有轨迹截断一步，公共路径概率因子在接受率中严格抵消。**核心 idea：将副本交换提升至部分生成轨迹空间，用“截断下层轨迹 + 向下延伸上层轨迹”的可逆跳转交换实现等价于精确时间反转前向提案的无偏并行控制，并基于连续时间扩散分析给出引导与非引导阶梯的全局通信壁垒诊断。**

## 方法详解

### 整体框架
给定预训练采样器的参考分布 $\eta$、去噪核序列 $P_{n-1|n}$、中间势函数 $G_n$（满足 $G_N \equiv 1$ 且端点为 $G_0$）以及向下提案核 $Q_{n-1|n}$，ENCORE 在 $N+1$ 个层级上构造提升后的轨迹分布阶梯 $\bm{\pi}_n(\mathrm{d}\mathbf{x}_n) \propto G_n(x_n)\mathbf{p}_n(\mathrm{d}\mathbf{x}_n)$，其中第 $n$ 层副本存储从第 $N$ 层到第 $n$ 层的部分去噪轨迹 $\mathbf{x}_n = (x_N, \dots, x_n)$。每次迭代先从 $\eta$ 刷新顶层参考副本，再按奇偶交替调度并行配对相邻层级 $(n-1, n)$：上层副本向下延伸一步，下层副本直接截断末尾状态，并用仅含可计算后向权重比值的接受率决定是否交换，最后记录第 $0$ 层轨迹的末端状态 $x_0$ 作为目标分布 $\pi_0$ 的样本。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：参考分布 η、去噪核 P、势函数 G、提案 Q"] --> B["轨迹空间阶梯提升<br/>第 n 层存储部分轨迹 x_N..x_n"]
    B --> C["迭代刷新顶层参考副本 x_N ~ η<br/>并按奇偶层并行配对 (n-1, n)"]
    C --> D["无模拟路径交换<br/>上层按 Q 延伸一步，下层直接截断末尾"]
    D --> E["精确接受率判别<br/>仅用后向权重比 w_{n-1|n} 决定交换"]
    E -->|接受或保持| F["可选层内局部 MCMC 更新<br/>记录第 0 层末端状态 x_0 ~ π_0"]
    F -->|下一次迭代| C
```

### 关键设计

**1. 轨迹空间阶梯提升：绕开不可解边缘密度与加噪核依赖**

传统状态级副本交换的瓶颈在于边缘分布 $p_n$ 需要对所有历史去噪步积分，导致精确时间反转核 $P_{n|n-1}$ 既不可评估也不可采样。ENCORE 改用路径视角：记第 $n$ 层副本为部分轨迹 $\mathbf{x}_n = (x_N, \dots, x_n)$，其由采样器诱导的路径分布满足递推关系 $\mathbf{p}_{n-1} = \mathbf{p}_n \otimes P_{n-1|n}$，且其末端状态 $x_n$ 的边缘分布恰好是 $p_n$。由此将目标阶梯提升为轨迹上的联合目标 $\bm{\pi}_N \otimes \cdots \otimes \bm{\pi}_0$，其中 $\bm{\pi}_n(\mathrm{d}\mathbf{x}_n) \propto G_n(x_n)\mathbf{p}_n(\mathrm{d}\mathbf{x}_n)$。

这一提升带来的关键好处是第 $0$ 层的末端边缘分布严格等于所需目标 $\pi_0$，同时整个算法不再需要任何配对加噪核 $\widehat{P}_{n|n-1}$。即使底层采样器是蒸馏少步模型（如 DMD2）甚至是确定性采样器（在非引导设置下 $Q_{n-1|n}=P_{n-1|n}$ 时权重化简为 $G_{n-1}/G_n$，不涉及核密度），该构造依然成立。

**2. 无模拟路径交换：用记忆截断替代向上加噪模拟**

在相邻层级 $(n-1, n)$ 配对交换时，下层副本为 $\mathbf{x}_{n-1} = (\mathbf{y}_n, x_{n-1})$，其中 $\mathbf{y}_n = \mathcal{T}_{n|n-1}(\mathbf{x}_{n-1})$ 是丢弃最后一个状态后的截断轨迹；上层副本 $\mathbf{x}_n$ 则通过向下提案采样 $y_{n-1} \sim Q_{n-1|n}(\cdot \mid x_n)$ 延伸为 $\mathbf{y}_{n-1} = (\mathbf{x}_n, y_{n-1})$。随后提议将两层状态互换为 $(\mathbf{y}_{n-1}, \mathbf{y}_n)$。这是一个可逆跳转（reversible-jump）交换：其逆过程恰好是用 $Q_{n-1|n}$ 把 $\mathbf{y}_n$ 重新延伸回 $\mathbf{x}_{n-1}$。

由于 $\mathbf{p}_{n-1} = \mathbf{p}_n \otimes P_{n-1|n}$，在公共空间上比较两者的密度比时，整条前缀路径的分布因子 $\mathbf{p}_n$ 完全抵消，不需要任何中间边缘密度，交换接受率只依赖末端两步的后向增量权重 $w_{n-1|n}$：

$$\bm{\alpha}_{n-1,n}(\mathbf{x}_{n-1},\mathbf{x}_{n};\,\mathbf{y}_{n-1},\mathbf{y}_{n}) = \min\left\{1,\ \frac{w_{n-1|n}(y_{n-1}, x_n)}{w_{n-1|n}(x_{n-1}, y_n)}\right\}, \quad w_{n-1|n}(x_{n-1}, x_n) = \frac{G_{n-1}(x_{n-1})}{G_n(x_n)}\frac{P_{n-1|n}(x_{n-1}\mid x_n)}{Q_{n-1|n}(x_{n-1}\mid x_n)}$$

定理 3.1 证明该转移严格保持联合目标分布不变，其平稳拒绝率与“使用精确时间反转核 $P_{n|n-1}$ 作为前向提案的非平衡副本交换”完全一致；且每次迭代只需并行模拟 $\lfloor N/2 \rfloor$ 次向下提案（CREPE 需要 $N$ 次），代价是存储完整轨迹带来的 $O(N^2 d)$ 内存开销。当且仅当势函数与提案满足精确 Doob 关系时，重启率达到理论上限 $\tau = 1/2$。

**3. 扩散通信壁垒分析与引导/非引导阶梯调度**

为了指导实际中层数 $N$、时间离散化与是否使用引导的选择，作者将采样器具体化为生成 SDE 的 Euler-Maruyama 离散化，分析了 $N \to \infty$ 时累计拒绝率 $\sum_n r_{n-1,n}$ 的极限行为。核心结论（定理 3.2）揭示了引导与非引导阶梯的本质差异：在非引导（$Q=P$）时，单步对数权重是 $O(\sqrt{\Delta t})$ 量级的零均值随机波动，单层拒绝率按 $\lambda^{\mathrm{u}}(t_n)\sqrt{\Delta t_n}$ 缩放，细化阶梯反而导致总拒绝率发散至 $\infty$、重启率趋于 $0$；而加入得分引导 $\sigma_t\sigma_t^\top \nabla \log G_t$ 后，两个同协方差高斯核的对数密度比恰好精确抵消 $\sqrt{\Delta t}$ 项，使单步对数权重降至 $O(\Delta t)$，总拒绝率收敛到有限的全局通信壁垒 $\Lambda = \int_0^1 \lambda(t)\,\mathrm{d}t < \infty$。

这一壁垒直接量化了引导阶梯与精确 Doob 变换的偏离程度，并给出清晰的调参准则：对于引导阶梯，取约 $N \approx 2\Lambda$ 个等拒绝率层级即可达到稳定通信，此后增加迭代次数 $M$ 而非继续加密层数更划算；对于非引导阶梯，应控制相邻层对数权重标准差约 $1.2$，并在高噪声且 $G_t \equiv 1$ 的区域合并为单一大跨度层级（即粗到细阶梯），因为当 $Q=P$ 且 $G_n=G_{n-1}\equiv 1$ 时交换接受率恒为 $1$。

### 一个完整示例
以丙氨酸六肽（A6）的粗到细阶梯 $(200, 80, 76, \dots, 0)$ 为例，说明 ENCORE 与 CREPE 在高噪声区间的行为差异：
1. 第 $N$ 层（时间步 200）从参考分布 $\eta$ 刷新一个新噪声状态 $x_{200}$，其轨迹长度为 1。
2. 与下一层（时间步 80）配对时，上层副本连续执行从 200 到 80 的原生去噪步得到 $y_{80}$ 并拼成轨迹 $(x_{200}, y_{80})$；下层副本直接丢弃末尾状态，退回 $x_{200}$ 级轨迹。由于该高噪声区间势函数恒为 $1$ 且采用原生去噪提案，后向权重比 $w_{80|200} = 1$，因此跨 120 步的交换接受率恒为 100%，不会引入任何偏差。相比之下，CREPE 在同一跨度上近似时间反转误差急剧累积，导致该层交换几乎全部被拒绝。
3. 副本进入低噪声细粒度区间 $(80, 76, \dots, 0)$ 后，势函数逐步爬坡至完整的玻尔兹曼温度重加权 $G_0(x) = \exp\{-(\beta_{T_t} - \beta_{T_s})U(x)\}$，相邻层通过奇偶交替的无模拟路径交换持续向第 0 层输送无偏独立构象。

## 实验关键数据

### 主实验
在丙氨酸六肽（A6, $800 \to 600\,\mathrm{K}$）玻尔兹曼回火基准上，各方法每次评估使用 5,000 个样本（3 次子采样均值 $\pm$ 标准差，来源 Table 2）：

| 方法 | Energy TVD $\downarrow$ | Distance TVD $\downarrow$ | Aligned $\mathrm{W}_2$ $\downarrow$ | Torsion $\mathrm{MMD}^2$ $\downarrow$ |
|------|------------------------:|---------------------------:|------------------------------------:|----------------------------------------:|
| Uncontrolled | $0.8897 \pm 0.0017$ | $0.0201 \pm 0.0013$ | $1.2625 \pm 0.0020$ | $0.0094 \pm 0.0002$ |
| CREPE | $0.3366 \pm 0.0070$ | $0.0140 \pm 0.0007$ | $1.2879 \pm 0.0019$ | $0.0042 \pm 0.0002$ |
| RNE | $0.1600 \pm 0.0042$ | $0.0226 \pm 0.0008$ | $1.5912 \pm 0.0029$ | $0.0091 \pm 0.0006$ |
| FKC-Score | $0.1687 \pm 0.0047$ | $0.0123 \pm 0.0005$ | $1.5962 \pm 0.0054$ | $0.0112 \pm 0.0006$ |
| FKC-Noise | $0.1346 \pm 0.0047$ | $0.0097 \pm 0.0009$ | $1.5842 \pm 0.0037$ | $0.0083 \pm 0.0003$ |
| FKD | $0.1963 \pm 0.0061$ | $0.0059 \pm 0.0003$ | **$1.1928 \pm 0.0030$** | **$0.0011 \pm 0.0000$** |
| **ENCORE (本文)** | **$0.0982 \pm 0.0017$** | **$0.0055 \pm 0.0003$** | $1.2531 \pm 0.0030$ | $0.0016 \pm 0.0002$ |

在四步蒸馏文生图模型 SDXL-Turbo-4 与 DMD2-UNet-4 上进行 ImageReward 倾斜采样（32 条提示词，每条 32 张图，来源 Tables 12–13）：

| 模型与方法 | IR $\uparrow$ | HPS $\uparrow$ | CLIP-T $\uparrow$ | DINO-Vendi $\uparrow$ | LPIPS $\uparrow$ | Unique (%) $\uparrow$ |
|-----------|--------------:|---------------:|------------------:|----------------------:|-----------------:|----------------------:|
| SDXL-Turbo · Uncontrolled | $1.048$ | $0.311$ | $0.285$ | $3.905$ | $0.609$ | $100.0$ |
| SDXL-Turbo · FKD | $1.703$ | $0.326$ | $0.291$ | $1.720$ | $0.299$ | $44.9$ |
| SDXL-Turbo · CREPE (16 chains) | $1.704$ | $0.320$ | $0.290$ | $3.095$ | $0.583$ | $78.8$ |
| SDXL-Turbo · **ENCORE (16 chains)** | **$1.711$** | $0.324$ | $0.290$ | $3.020$ | $0.577$ | $84.1$ |
| DMD2-UNet · Uncontrolled | $0.962$ | $0.314$ | $0.295$ | $3.976$ | $0.619$ | $100.0$ |
| DMD2-UNet · FKD | $1.659$ | $0.324$ | $0.298$ | $1.473$ | $0.194$ | $38.5$ |
| DMD2-UNet · CREPE | N/A | N/A | N/A | N/A | N/A | N/A |
| DMD2-UNet · **ENCORE (16 chains)** | **$1.661$** | $0.324$ | **$0.299$** | **$3.276$** | **$0.595$** | **$78.3$** |

### 消融实验
下表对比了合成奖励倾斜中“标称 vs 扰动转移方差”（81,920 输出/种子，8 种子，来源 Table 4）以及 A6 分子回火中“密集阶梯 vs 粗到细阶梯”（3 种子，来源 Table 11）的关键鲁棒性分析：

| 实验配置 | 对比方法 | 核心误差指标 1 | 核心误差指标 2 | 说明 |
|----------|----------|----------------|----------------|------|
| 1D 合成倾斜 · 标称方差 ($c=1$) | ENCORE / CREPE | $\mathrm{W}_2$: $0.024$ / $0.029$ | — | 两者均接近真实目标 |
| 1D 合成倾斜 · 扰动方差 ($c=0.01$) | ENCORE / CREPE | $\mathrm{W}_2$: **$0.015$** / $0.650$ | — | 转移核失配时 CREPE 严重失真，ENCORE 仍精确 |
| 2D 连续倾斜 · 扰动方差 | ENCORE / CREPE | $\mathrm{SW}_2$: **$0.458$** / $0.609$ | — | FKD(256) 为 $8.291$，TDS(256) 为 $0.525$ |
| A6 密集阶梯 $(200,196,\dots,0)$ | ENCORE / CREPE | RMSD $\mathrm{W}_1$: $0.0057$ / $0.0024$ | Energy TVD: **$0.1435$** / $0.3291$ | ENCORE 能量分布显著更准 |
| A6 粗到细阶梯 $(200,80,76,\dots,0)$ | ENCORE / CREPE | RMSD $\mathrm{W}_1$: **$0.0063$** / $0.0296$ | Energy TVD: **$0.1394$** / $0.2914$ | 粗跨度下 CREPE 误差暴涨约 12 倍，ENCORE 保持稳定 |

### 关键发现
- **对采样器扰动与反转误差完全免疫**：在 1D 扰动采样器下，CREPE 因加噪核与实际去噪核不再互为时间反转，误差从 $0.029$ 飙升至 $0.650$ 且随计算预算增加不收敛；ENCORE 误差反而保持在 $0.015$，且随预算增加单调下降（Table 5）。
- **粗到细阶梯验证理论预测**：在 ALDP、A4 和 A6 三个肽体系上，ENCORE 在高噪声零势能区间实现 100% 交换接受率，用更少层级即可维持与密集阶梯相当甚至更低的 Energy TVD；而 CREPE 在粗区间几乎 0% 接受，RMSD $\mathrm{W}_1$ 显著恶化。
- **少步蒸馏模型上的独特优势与高多样性**：DMD2 的原生 LCM 采样器缺少配对加噪核，CREPE 无法运行；ENCORE 直接适用，并在与 FKD 相当的 ImageReward（$1.661$ vs $1.659$）下将 DINO-Vendi 多样性提升一倍以上（$3.276$ vs $1.473$），独特图像比例从 $38.5\%$ 提到 $78.3\%$。
- **稀缺过渡态采样更清晰**：在 ALDP $800\,\mathrm{K}$ 过渡区域采样任务中（Table 9），ENCORE 在 17.36M 预算下取得最低区域 TVD（$0.012$），优于 CREPE（$0.027$）、FKD（$0.037$）和 TDS（$0.037$），且无需 TDS 额外的反向梯度评估。

## 亮点与洞察
- **用空间换无偏的优雅路径提升**：把副本从单点状态提升为部分生成轨迹后，原本不可解的精确时间反转模拟退化为“丢弃数组最后一个元素”的截断操作，同时把每轮前向模拟次数从 $N$ 减半到 $\lfloor N/2 \rfloor$。
- **统一序贯与并行控制的理论通信壁垒**：定理 3.2 首次在连续时间扩散极限下证明非引导阶梯细化会因 $O(\sqrt{\Delta t})$ 波动导致总拒绝率发散，而得分引导通过高斯对数密度比精确抵消该项、得到有限壁垒 $\Lambda$，这一机制同时解释了 SMC（FKD/TDS）与 RE（ENCORE）的权重方差行为。
- **对少步蒸馏与确定性采样器的天然兼容**：无需配对加噪核、在非引导下甚至无需计算转移核密度，意味着该框架可直接迁移到流匹配（Flow Matching）、一致性模型、LCM 以及任意离散步黑盒生成链的推理时控制中。

## 局限与展望
- **轨迹存储带来 $O(N^2 d)$ 内存开销**：相比状态级 RE 的 $O(Nd)$，高维图像或超细阶梯下存储所有部分轨迹会增加显存压力（但当目标样本数 $M > N^2$ 时仍低于 SMC 的 $O(Md)$）。
- **依赖相对采样器输出 $p_0$ 的定义**：ENCORE 精确采样的是 $\pi_0 \propto G_0 p_0$，无法修正底层预训练扩散模型 $p_0$ 自身相对真实物理或数据分布的建模误差。
- **阶梯与势函数仍需手工设计**：实际采样效率受层级划分、中间势函数 $G_n$ 和提案核 $Q_{n-1|n}$ 质量影响，未来可结合在线通信壁垒估计做自适应阶梯调整，或探索检查点/压缩轨迹表示以降低显存。

## 相关工作与启发
- **vs CREPE (He et al., 2026b)**：两者均为并行副本交换控制方法；CREPE 在状态空间运行、内存为 $O(Nd)$，但依赖配对加噪核近似时间反转而存在持久偏差；ENCORE 升维到轨迹空间，以 $O(N^2 d)$ 内存换取严格无偏性、一半的每轮模拟量以及对蒸馏/粗阶梯的适用性。
- **vs FKD / TDS (Singhal et al., 2025; Wu et al., 2023a)**：两者是无引导/引导版 ENCORE 的序贯蒙特卡洛（SMC）对偶方法，同样精确但采用一次性粒子群演化，内存为 $O(Md)$ 且易发祖先退化；ENCORE 支持在线持续采样，在文生图与多峰分布上保持更高样本多样性，但在延迟极度敏感且只需小批量样本时 SMC 更有并行时间优势。
- **vs RNE / FKC (He et al., 2026a; Skreta et al., 2025)**：RNE 用转移密度比近似边缘密度比通常有偏，FKC 在连续时间推导边缘目标权重并在离散阶梯上退化为 TDS；ENCORE 则从离散路径测度出发直接证明有限步精确不变性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出首个精确并行扩散推理时控制方法，路径截断抵消不可解时间反转的想法简洁而深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖合成扰动、分子过渡态、三种肽玻尔兹曼回火以及两类蒸馏文生图模型，与理论预测高度吻合。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严密，将 SMC 与 RE 的对偶关系及连续时间通信壁垒讲得非常透彻。
- 价值: ⭐⭐⭐⭐☆ 为扩散与少步蒸馏模型的无偏测试时缩放提供了实用框架，内存与自适应调度仍有进一步优化空间。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Predictive Dual Smoothing for Column Generation](predictive_dual_smoothing_for_column_generation.md)
- [\[CVPR 2026\] Learning to Learn Weight Generation via Local Consistency Diffusion](../../CVPR2026/optimization/learning_to_learn_weight_generation_via_local_consistency_diffusion.md)
- [\[ICLR 2027\] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy](bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc.md)
- [\[NeurIPS 2025\] MDNS: Masked Diffusion Neural Sampler via Stochastic Optimal Control](../../NeurIPS2025/optimization/mdns_masked_diffusion_neural_sampler_via_stochastic_optimal_control.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)

</div>

<!-- RELATED:END -->
