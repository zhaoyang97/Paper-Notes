---
title: >-
  [论文解读] Vertical Sliced Wasserstein Distances for Meta-Measures
description: >-
  [ICLR 2027][优化/理论][元测度] 本文提出面向「分布的分布」（元测度）的垂直切片 Wasserstein 距离（VSW），通过高斯过程采样连续测试函数将每个内层测度直接投影为标量后再做外层一维最优传输，在保证严格度量性、弱收敛拓扑等价与无维统计收敛率的同时，免去内层 OT 与分位数构建，在点云、图像块与形状分类等任务上较 DSW 提速 2.3–5.7 倍并支持显式粒子梯度流优化。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "元测度"
  - "最优传输"
  - "切片 Wasserstein 距离"
  - "高斯过程"
  - "粒子梯度流"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Vertical Sliced Wasserstein Distances for Meta-Measures

**会议**: ICLR 2027  
**arXiv**: [2610.20743](https://arxiv.org/abs/2610.20743)  
**OpenReview**: [https://openreview.net/forum?id=dyRAZ3n57Z](https://openreview.net/forum?id=dyRAZ3n57Z)  
**领域**: 优化/理论  
**关键词**: 元测度, 最优传输, 切片 Wasserstein 距离, 高斯过程, 粒子梯度流  
**网页版**: [https://papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/](https://papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/)  

## 一句话总结
本文提出面向「分布的分布」（元测度）的垂直切片 Wasserstein 距离（VSW），通过高斯过程采样连续测试函数将每个内层测度直接投影为标量后再做外层一维最优传输，在保证严格度量性、弱收敛拓扑等价与无维统计收敛率的同时，免去内层 OT 与分位数构建，在点云、图像块与形状分类等任务上较 DSW 提速 2.3–5.7 倍并支持显式粒子梯度流优化。

## 研究背景与动机
现代机器学习中大量对象天然表现为「分布的分布」（Distributions of Distributions），数学上称为元测度 $\mathbb{P} \in \mathcal{P}(\mathcal{P}(\Omega))$：例如数据集可视为各类别条件分布构成的分布，三维形状集合可视为点云经验分布的分布，此外文档主题、单细胞群体和混合模型也都具有这种双层概率结构。度量两个元测度之间的差异需要同时刻画内层分布的内部变异与外层群体的跨分布结构。最直接的几何工具是 Wasserstein-over-Wasserstein（WoW）及其在数据集距离上的变体 OTDD，它以内层 Wasserstein 距离作为外层最优传输的地面代价。然而，精确计算 WoW 需要在每一对内层分布之间反复求解最优传输，不仅计算开销极其高昂，还在内外两层同时承受 Wasserstein 估计的维数灾难。

为了降低计算成本，近期工作尝试将切片思想推广到元测度空间，例如 Double-Sliced Wasserstein（DSW）先将高维内层测度切片投影到一维并构造分位数函数，再在函数空间上做第二次切片；Busemann 切片沿着 Wasserstein 空间的测地线方向投影；s-OTDD 则依赖矩特征代理来近似数据集距离。尽管这些方法比精确 WoW 快得多，但它们本质上都在「水平」传输几何上做文章，要么仍需对每个内层分布单独排序并构造分位数网格，要么依赖高斯或矩近似代理，在理论上也面临 Busemann 投影尚未证明能一般性地分辨元测度、矩投影需要额外可辨识假设等问题。

本文换了一个对偶视角：与其沿着内层测度的传输几何做水平切片，不如利用紧空间上概率测度作为连续函数空间对偶的线性泛函结构，直接用连续测试函数把整个内层测度「垂直」压缩成一个实数期望，再在外层用一维 Wasserstein 距离比较标量分布。**核心 idea：以具有泛化核（universal kernel）的高斯过程作为随机测试函数分布，将每个内层测度通过积分期望映射为单一标量，并在所有切片上平均外层一维 Wasserstein 距离，由此构造出无需内层最优传输、具备严格度量性与无维收敛率的垂直切片 Wasserstein 距离（VSW）。**

## 方法详解

### 整体框架
给定紧度量空间 $\Omega \subset \mathbb{R}^d$ 上的两个经验元测度（每条外层样本是一个点云或经验分布），VSW 的计算无需对内层分布求解任何最优传输或分位数排序。首先，算法通过共享随机傅里叶特征（RFF）将每个内层分布的所有样本点一次性编码并平均为固定维度的核均值嵌入向量；接着，从以泛化核 $\kappa$ 为协方差的高斯过程中采样 $L$ 个连续测试函数，将每个内层分布直接投影为一个标量；随后，对每个切片上的外层标量集合排序并闭式计算一维 $p$-Wasserstein 距离，跨切片取平均即得 VSW 距离估计。在优化与生成场景下，利用排序置换的局部常值性与测试函数的解析梯度，还可直接计算经验 $\mathrm{VSW}_2^2$ 对支撑粒子的显式梯度，驱动粒子梯度流或反传训练参数化生成器。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：两个经验元测度<br/>（多组内层点云 / 分布）"] --> B["共享随机傅里叶特征投影<br/>单次编码内层样本并求均值"]
    B --> C["垂直测试函数切片<br/>采样高斯权重得内层标量"]
    C --> D["外层一维分位数匹配与希尔伯特核化<br/>排序求闭式 1D W_p 并跨切片平均"]
    D -->|距离评估与核方法| E["输出：VSW 距离 / 特征核"]
    D -->|粒子优化与生成| F["显式粒子梯度流优化<br/>按排序置换反传粒子梯度"]
    F --> G["输出：更新后粒子 / 生成器参数"]
```

### 关键设计

**1. 垂直测试函数切片：用对偶泛函取代内层最优传输**

传统水平切片方法（如 DSW、Busemann 切片）需要沿着内层测度的空间位移几何构造投影或分位数表示，导致每条内层分布都要经历高昂的预处理。VSW 依据 Riesz-Markov 对偶结构，为每个连续测试函数 $f \in C(\Omega)$ 定义垂直投影 $P_f(\mu) := \int_\Omega f\,\mathrm{d}\mu$，它在测度混合 $(1-t)\mu_0 + t\mu_1$ 上严格仿射（故称「垂直」，区别于位移插值的「水平」几何）。令测试函数服从零均值高斯过程 $\sigma = \mathrm{GP}(0, \kappa)$，其中 $\kappa$ 为连续、对称正定且泛化的核（例如高斯 RBF 核），则 $p$ 阶垂直切片 Wasserstein 距离定义为：

$$\mathrm{VSW}_p(\mathbb{P}, \mathbb{Q}) := \left( \int_{C(\Omega)} \mathrm{W}_p^p\big((P_f)_\# \mathbb{P}, (P_f)_\# \mathbb{Q}\big) \,\mathrm{d}\sigma(f) \right)^{1/p}$$

因为每个测试函数都将整个内层分布压成一个标量，外层只需在 $\mathbb{R}$ 上算一维 Wasserstein 距离。更重要的是，只要核 $\kappa$ 是泛化的（其 RKHS 在 $C(\Omega)$ 中稠密），高斯过程支撑集便覆盖整个 $C(\Omega)$，结合 Cramér-Wold 定理与 Dynkin $\pi$-$\lambda$ 定理即可证明 $\mathrm{VSW}_p$ 对所有 $p \in [1, \infty)$ 都是 $\mathcal{P}(\mathcal{P}(\Omega))$ 上的严格度量，且精确度量弱收敛拓扑，无需对元测度施加任何矩条件或额外假设。在几何定位上，VSW 恰好架起核方法与最优传输的桥梁：当元测度退化为 Dirac 测度时，它与最大均值差异精确成比例（$\mathrm{VSW}_p(\delta_\mu, \delta_\nu) = c_p^{1/p}\mathrm{MMD}_\kappa(\mu, \nu)$）；对一般元测度，它被夹在均值强度（intensity）的 MMD 与以 MMD 为地面代价的 WoW 之间，且能严格区分具有完全相同均值强度但外层结构不同的元测度。

**2. 共享随机傅里叶特征投影：消除内层排序并实现线性级复杂度**

直接从无限维高斯过程采样连续函数难以落地。针对平移不变核 $\kappa$（如高斯 RBF 核，其谱测度为高斯分布 $\tau_\kappa$），本文采用 $R$ 个随机傅里叶特征（RFF）近似每个切片函数，即由随机频率、相位与标准正态系数加权求和得到 $f_R(x) = \sqrt{2/R}\sum_{r=1}^R a_r \cos(\langle \omega_r, x \rangle + b_r)$。若为 $L$ 个切片各自独立重采频率与相位，面对最多 $N$ 个内层分布、每个分布最多 $n$ 个点的场景，总复杂度为 $O(LNnRd + LN\log N)$。

为了大幅削减计算量，实际实现中在所有 $L$ 个切片间共享同一组傅里叶基 $(\omega_r, b_r)_{r=1}^R$，仅重采样高斯权重向量 $a \sim \mathcal{N}(0, I_R)$。这样只需对每个内层分布计算并平均一次 $R$ 维特征映射，后续每个切片退化为一次 $R$ 维内积与长度为 $N$ 的标量排序，总复杂度降至 $O(NnRd + LNR + LN\log N)$，彻底避免了 DSW 那样对每个内层分布单独排序和插值分位数的开销。作者同时严谨地指出，固定有限基后该实现等价于在 $\mathbb{R}^R$ 特征均值嵌入空间上做带缩放系数 $\sqrt{R}$（$p=2$ 时）的高斯切片 Wasserstein 距离，在有限 $R$ 下仅构成原元测度空间的伪度量，而随着 $R \to \infty$（例如通过 Karhunen-Loève 截断）可一致收敛至真实度量。

**3. 外层一维分位数匹配与希尔伯特核化：兼具核机器兼容性与无维收敛率**

对于每个切片产生的外层一维投影分布，一维最优传输直接由分位数函数的 $L^p$ 距离闭式给出。当 $p=2$ 时，将元测度 $\mathbb{P}$ 映射到切片分位数函数 $T(\mathbb{P})(f, u) := q_{(P_f)_\# \mathbb{P}}(u)$ 构成了从 $(\mathcal{P}(\mathcal{P}(\Omega)), \mathrm{VSW}_2)$ 到可分希尔伯特空间 $L^2(C(\Omega) \times (0,1), \sigma \otimes \lambda)$ 的精确等距嵌入。借助 Schoenberg 定理与 Bernstein 完全单调性，由此立即推出对任意 $\gamma > 0$ 与 $\beta \in (0, 2]$，核函数 $K_{\gamma, \beta}(\mathbb{P}, \mathbb{Q}) = \exp(-\gamma \mathrm{VSW}_2(\mathbb{P}, \mathbb{Q})^\beta)$ 不仅是正定核，还是紧弱拓扑空间上的泛化特征核，可直接用于元测度上的核检验、分类与回归。

在统计复杂度方面，针对双阶段抽样模型（外层抽取 $N$ 个内层分布，每个内层分布观测 $n$ 个点），本文利用一维经验 Wasserstein 界与中心均值方差界证明了完全不依赖空间维度 $d$ 的收敛速率：期望距离误差满足 $\mathbb{E}\,\mathrm{VSW}_p(\mathbb{P}, \widetilde{\mathbb{P}}_{N,n}) = O(N^{-1/(2p)} + n^{-1/2})$，蒙特卡洛切片误差满足 $\mathbb{E}|\widehat{\mathrm{VSW}}_L^p - \mathrm{VSW}_p^p| = O(L^{-1/2})$。对 $p=2$，最坏情况下的外层速率 $N^{-1/4}$ 被双原子反例证明是紧的，而在投影分布具有正则密度的条件下可进一步提升至参数速率 $N^{-1/2}$。

**4. 显式粒子梯度流优化：将 VSW 拓展至高维传输与层次化生成**

为了支持元测度上的优化与生成建模，本文固定目标经验元测度 $\mathbb{Q}$，将源元测度的支撑点 $X = (x_{ij}) \in (\mathbb{R}^d)^{N \times n}$ 视为待优化变量，构建目标 $\mathcal{F}(X) := \mathrm{VSW}_2^2(\mathbb{P}_X, \mathbb{Q})$。尽管每个切片上的一维 $\mathrm{W}_2^2$ 涉及非光滑排序，但只要核 $\kappa$ 是特征核且源/目标内层点云各自两两不同，作者证明对 $\sigma$-几乎所有测试函数 $f$，投影后的标量严格互异，因此最优排序置换 $\pi_f$ 在 $X$ 的局部邻域内保持常值。结合 Borell-TIS 不等式提供的可积控制包络与控制收敛定理，求导与期望可合法交换，得到显式粒子梯度：

$$\nabla_{x_{ij}} \mathcal{F}(X) = \frac{2}{Nn}\,\mathbb{E}_{f \sim \sigma}\!\left[\big(s_i(f) - t_{\pi_f(i)}(f)\big)\nabla f(x_{ij})\right]$$

其中 $s_i(f), t_k(f)$ 分别为源与目标内层点云在切片 $f$ 下的标量均值，而 RFF 切片的梯度 $\nabla f_R(x)$ 具有解析正弦形式。该公式不仅可以直接以粒子梯度流 $\dot{x}_{ij} = -\nabla_{x_{ij}}\mathcal{F}(X)$ 传输高维图像点云，也能通过链式法则无缝反传至可微层次化生成器 $x_{ij} = g_\theta(z_i, \zeta_{ij})$。

### 损失函数 / 训练策略
在所有距离计算实验中，VSW 默认选用高斯 RBF 核，带宽 $\ell$ 通过中位数启发式（median heuristic）自动确定：将两个待比较元测度的全部内层点合并，随机抽取 2,000 个点计算两两欧氏距离的中位数作为 $\ell$，在采样切片前仅计算一次。特征数与切片数按任务规模配置：数据集距离、点云与图像块实验采用 $R = 128$（$L$ 视预算为 $10^3$–$10^4$ 或 $2000$），形状分类因内层为局部一维距离分布仅需 $L = 100, R = 16$。在 ImageNet 高维粒子梯度流（$\Omega \subset \mathbb{R}^{12288}$，$N=5$ 类每类 $n=20$ 张 $64\times 64$ 图像）中，每步重采 $L=8000, R=4096$ 的新鲜切片，将粒子梯度乘以 $Nn$ 以消除粒子数对步长的影响，配合 0.9 的 heavy-ball 动量运行 110,000 步，并采用两阶段带宽调度（大带宽先对齐类簇中心，小带宽随后解析单张图像细节，切换时重置动量），单卡耗时约 6 分钟。在二维参数化生成（Checkerboard 与 8-Gaussians）中，直接以经验 $\mathrm{VSW}_2^2$ 为损失端到端训练轻量级 MLP 生成器。

## 实验关键数据

### 主实验
在 5 个标准形状分类基准上，将每个形状的成对测地/欧氏距离矩阵视为一维局部距离分布的元测度，执行 1000 次随机 25%/75% 划分的 3-NN 分类，结果如下（CPU 单次距离计算耗时）：

| 方法 | 2D Shapes Acc. / Time | Animals Acc. / Time | FAUST-500 Acc. / Time | FAUST-1000 Acc. / Time | MNIST-2000 Acc. / Time |
|------|-----------------------|---------------------|-----------------------|------------------------|------------------------|
| **VSW (本文)** | 97.7±2.6% / 0.35 ms | 99.0±1.3% / 0.34 ms | **39.0±5.5%** / 2.80 ms | 41.2±6.0% / **3.76 ms** | **96.5±3.4%** / **7.48 ms** |
| SQW | 99.4±1.2% / 0.93 ms | 99.3±1.0% / 0.95 ms | 37.5±5.5% / 6.51 ms | 40.8±6.0% / 10.15 ms | 86.0±4.3% / 18.46 ms |
| TLB | **100.0±0.2%** / 0.91 ms | **100.0±0.0%** / 0.97 ms | 36.7±5.6% / 40.96 ms | 40.2±6.0% / 163.06 ms | 95.5±3.3% / 653.84 ms |
| STLB | 98.5±2.0% / 0.99 ms | 99.0±1.3% / 1.00 ms | 35.2±5.5% / 10.01 ms | 38.4±5.9% / 10.65 ms | 82.2±3.8% / 18.36 ms |
| AE | 99.7±0.8% / **0.13 ms** | 97.9±1.8% / **0.13 ms** | 37.5±5.7% / **2.63 ms** | **42.0±5.9%** / 4.46 ms | 93.2±4.0% / 19.79 ms |
| GW | 99.7±0.6% / 3.1 ms | **100.0±0.0%** / 6.2 ms | 29.2±4.4% / 346.3 ms | 33.0±5.3% / 1824.7 ms | 超时 |

在三维点云分布（662 个 ShapeNet 真实椅子 vs 662 个 PVD 生成样本，每云 2048 点，单张 RTX A5000 GPU）和图像块分布（32 张 $64\times 64$ Perlin 噪声图，每图 3249 个 $8\times 8$ 块，CPU）的单次距离计算耗时对比如下：

| 任务与硬件 | OT-NNA | 精确 WoW | DSW（向量化优化） | VSW (本文) | 相对 DSW 加速 |
|------------|--------|----------|-------------------|------------|---------------|
| ShapeNet 椅子点云 (GPU) | 6077.65 s | 3094.22 s | 0.0709 ± 0.00017 s | **0.0125 ± 0.00003 s** | **5.7×** |
| Perlin 噪声图像块 (CPU) | — | 669 s | 298 ms | **67 ms** | **4.4×** |

### 消融实验
在 FashionMNIST 数据集距离任务上（30 对不相交子数据集，与精确 OTDD 比较相关性，5 次独立采样均值±标准差），对 VSW 专属超参随机傅里叶特征数 $R$ 进行消融，并在匹配切片预算 $L = S = 10^3$ 与 $10^4$ 下与基线对比：

| 配置（切片预算） | Pearson (↑) | Spearman (↑) | 耗时 5–10k (ms) | 耗时 $10^4$ (ms) | 耗时 $6\times 10^4$ (ms) |
|------------------|-------------|--------------|-----------------|------------------|--------------------------|
| VSW, $R=8$ ($10^3$) | 0.6030±0.0548 | 0.6015±0.0695 | 3.4 | 3.2 | 12.8 |
| VSW, $R=16$ ($10^3$) | 0.7931±0.0362 | 0.7750±0.0519 | 3.6 | 3.8 | 17.7 |
| VSW, $R=64$ ($10^3$) | 0.8044±0.0164 | 0.8174±0.0309 | 5.6 | 6.5 | 36.4 |
| **VSW, $R=128$ ($10^3$)** | 0.8413±0.0115 | 0.8575±0.0151 | 8.2 | 10.4 | 61.4 |
| VSW, $R=512$ ($10^3$) | 0.8730±0.0116 | 0.8878±0.0051 | 22.1 | 25.9 | 224.3 |
| VSW, $R=1024$ ($10^3$) | **0.8803±0.0049** | **0.8897±0.0117** | 54.9 | 75.5 | 401.0 |
| DSW ($10^3$) | 0.7215±0.0373 | 0.7356±0.0359 | 46.9 | 47.7 | 141.9 |
| s-OTDD ($10^3$) | 0.2813±0.1932 | 0.2948±0.1429 | 291.7 | 388.6 | 2403.4 |
| **VSW, $R=128$ ($10^4$)** | 0.8468±0.0080 | 0.8629±0.0095 | 25.8 | 27.2 | 79.0 |
| VSW, $R=512$ ($10^4$) | 0.8768±0.0070 | 0.8893±0.0116 | 84.3 | 82.3 | 289.0 |
| DSW ($10^4$) | 0.8396±0.0125 | 0.8385±0.0151 | 90.6 | 104.4 | 438.2 |
| s-OTDD ($10^4$) | 0.4897±0.0670 | 0.5305±0.0608 | 2955.9 | 3889.8 | 24193.5 |

### 关键发现
- **特征数 $R$ 存在清晰甜点且低切片预算优势显著**：在 $L=10^3$ 时，仅需 $R \ge 16$ 的 VSW 就能在 Pearson 和 Spearman 相关性上全面超过 DSW 与 s-OTDD；增大 $R$ 可持续提升相关性但在 $R > 512$ 后边际收益收窄，而 $R=128$ 在精度与速度间取得最佳平衡（$10^4$ 切片、6 万样本下比 DSW 快 5.5 倍）。
- **大规模场景下速度优势放大**：在形状分类任务中，VSW 在所有数据集上比 SQW 快 2.3–2.8 倍；尤其在顶点数最多的 MNIST-2000 上，VSW 以 7.48 ms 取得全场最高的 96.5% 准确率，显著领先 SQW（86.0%，18.46 ms）和 TLB（95.5%，653.84 ms），而 GW 直接超时。
- **敏感度与优化收敛均与传输基线一致且更快**：在 ModelNet-10 点云扰动（形状数、高斯噪声、分辨率）和 Perlin 噪声图像块（persistence/lacunarity）实验中，VSW 曲线趋势与精确 WoW、DSW 高度一致；在 Checkerboard 与 8-Gaussians 参数化生成上，VSW 在实际墙钟时间内比 DSW 和 MMDSW 更早将点级 $\mathrm{W}_2^2$ 降至低误差；在 $d \in \{2, 10, 20, 50, 100\}$ 的高斯混合元测度验证中，经验收敛斜率与理论的 $L^{-1/2}$、$N^{-1/2}$、$n^{-1}$ 高度吻合且对维度几乎不敏感。

## 亮点与洞察
- **用「垂直」对偶切片替代「水平」传输切片**：把内层概率测度看作连续函数空间的线性泛函而非仅靠位移插值比较的几何体，一次标量期望就绕过了内层 OT 和分位数网格，同时借助泛化核的高斯过程保证理论无损，思路极为简洁干净。
- **精巧地统一了 MMD 与 WoW 两大范式**：理论证明 VSW 在单点元测度上精确退化为 MMD，在一般元测度上保留了外层最优传输的分辨力（能区分同均值不同分布结构的元测度），而且 $p=2$ 时天然希尔伯特化，免费送出一族元测度上的泛化特征核。
- **共享 RFF 基与解析粒子梯度的工程落地**：将特征映射外提至切片循环之外把 $O(LNnRd)$ 压到 $O(NnRd + LNR)$，并严格证明了无重排平局条件下的梯度交换合法性，使得 VSW 不仅能做离线评测指标，还能直接当作可微损失用于元测度生成模型和数据集蒸馏等下游优化任务。

## 局限与展望
- **理论与实现的细微鸿沟**：论文坦承，实际使用的独立/共享随机傅里叶特征仅能保证协方差一致收敛至 $\kappa$，并未给出从 RFF 协方差误差到切片距离误差的定量耦合界，且有限 $R$ 下严格来说是伪度量而非度量；此外，小批量参数化生成器训练目标与总体 $\mathrm{VSW}_2^2$ 目标之间的梯度收敛性也尚未建立。
- **对核带宽选择敏感**：虽然中位数启发式在多数离线比较任务上工作良好，但在高维图像粒子流任务中需要手动设计两阶段带宽退火调度才能兼顾类簇对齐与单图细节，且高维空间中上确界矩 $\Lambda_p = \mathbb{E}_\sigma\|f\|_\infty^p$ 会随支撑域相对带宽的尺度增长，隐含常数受此影响。
- **生成实验与理论框架待拓展**：参数化生成目前仅在二维玩具分布（Checkerboard 和 8-Gaussians）上验证，尚未扩展到高维点云或图像层次化生成；同时，将经验粒子梯度流上升为 $(\mathcal{P}(\mathcal{P}(\Omega)), \mathbb{W}_2)$ 空间上的连续 WoW 梯度流并分析离散格式收敛性仍是值得推进的开放问题。

## 相关工作与启发
- **vs DSW（Double-Sliced Wasserstein, Piening & Beinert 2026）**：DSW 先将高维内层分布随机投影到一维并构造 $L^2([0,1])$ 分位数函数，再做高斯过程函数切片；VSW 直接在原始空间用测试函数把内层分布压成标量，省去内层切片与分位数排序，在点云、图像块和数据集任务上快 2.3–5.7 倍，低切片预算下与 OTDD 相关性显著更高。
- **vs s-OTDD（Nguyen et al., 2025）与 Busemann 切片（Bonet et al., 2025a）**：s-OTDD 依赖矩投影需要分布可由矩决定的额外假设，Busemann 切片沿 Wasserstein 测地线投影但尚未证明能一般性地分辨任意元测度；VSW 仅凭核的泛化性即严格保证度量性与弱拓扑等价，且在 FashionMNIST 上与 OTDD 的相关性大幅领先 s-OTDD。
- **vs 层次化 IPM（Catalano & Lavenant, 2024）与 MMDSW（Bonet et al., 2025b）**：层次化 IPM 虽同样利用测试泛函并在外层达到 $N^{-1/2}$ 速率，但需要在函数类上求解上确界优化；MMDSW 基于切片 Wasserstein 核构造 MMD。VSW 无需内层或函数空间优化，直接闭式平均即可计算，并在参数化生成上展现更快的实际墙钟收敛速度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从「水平传输切片」转向「垂直对偶测试函数切片」，视角清晰且理论浑然一体。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖数据集距离、点云、图像块、形状分类、高维图像粒子流与二维生成六大场景，但高维参数化生成仍有拓展空间。
- 写作质量: ⭐⭐⭐⭐⭐ 数学证明严谨克制，对有限 RFF 伪度量、最坏速率紧性与小批量梯度差异等边界条件交代非常诚实。
- 价值: ⭐⭐⭐⭐⭐ 兼具严格度量性、特征核构造、无维收敛率与极高计算效率，有望成为元测度比较与层次化生成建模的基础工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Statistical and Computational Guarantees of Kernel Max-Sliced Wasserstein Distances](../../ICML2025/optimization/statistical_and_computational_guarantees_of_kernel_max-sliced_wasserstein_distan.md)
- [\[ICLR 2027\] Adaptive Bregman Alternating Projections for Feasible Gromov-Wasserstein Learning](adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin.md)
- [\[NeurIPS 2025\] Wasserstein Transfer Learning](../../NeurIPS2025/optimization/wasserstein_transfer_learning.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)
- [\[ICLR 2027\] Whitening Improves Robustness to Spurious Correlations in Linear Probes](whitening_improves_robustness_to_spurious_correlations_in_linear_probes.md)

</div>

<!-- RELATED:END -->
