---
title: >-
  [论文解读] KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots
description: >-
  [ICLR 2027][计算生物][Koopman 算子] 本文提出基于 Koopman-Mori-Zwanzig 理论的生成式动力学框架 KoopCell 及其记忆增强版 KoopCell-M，仅从时间稀疏且无细胞配对的单细胞分布快照中交替学习线性潜空间动力学与表征，并引入非马尔可夫记忆显式建模发育分支，在三个高维 scRNA-seq 数据集的外推任务上将平均 $W_2$ 误差较最强基线降低 2.0%–7.3%。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "Koopman 算子"
  - "单细胞动力学"
  - "Mori-Zwanzig 形式"
  - "分布快照"
  - "细胞发育分支"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots

**会议**: ICLR 2027  
**arXiv**: [2609.33350](https://arxiv.org/abs/2609.33350)  
**OpenReview**: [https://openreview.net/forum?id=foEizau8LN](https://openreview.net/forum?id=foEizau8LN)  
**领域**: 计算生物  
**关键词**: Koopman 算子, 单细胞动力学, Mori-Zwanzig 形式, 分布快照, 细胞发育分支  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/](https://papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/)  

## 一句话总结
本文提出基于 Koopman-Mori-Zwanzig 理论的生成式动力学框架 KoopCell 及其记忆增强版 KoopCell-M，仅从时间稀疏且无细胞配对的单细胞分布快照中交替学习线性潜空间动力学与表征，并引入非马尔可夫记忆显式建模发育分支，在三个高维 scRNA-seq 数据集的外推任务上将平均 $W_2$ 误差较最强基线降低 2.0%–7.3%。

## 研究背景与动机
高通量单细胞 RNA 测序（scRNA-seq）能够在多个发育时间点捕获细胞群体的高维基因表达谱，为研究细胞命运决定、识别驱动基因和预测未来细胞状态提供了直接观测。然而，scRNA-seq 的测量过程具有破坏性，每个细胞只能被测序一次，因此实验只能得到时间上稀疏且缺乏跨时间细胞配对关系的截面分布快照。近年来，学界广泛采用神经常微分方程（如 MIOFlow、scNODE）、神经随机微分方程（如 PRESCIENT、PI-SDE）以及结合非平衡最优传输的流匹配方法（如 VGFM）在潜空间中拟合群体演化，这些方法在训练时间窗口内的插值任务上表现良好，但在训练时间范围之外的长期外推时往往误差迅速累积。

现有方法难以稳定外推的深层矛盾在于两方面。一方面，黑箱神经网络矢量场缺乏全局谱结构约束，超出观测窗口后动力学行为容易发散；相比之下，Koopman 理论能将非线性动力学提升到可观测量空间中变为线性演化，但经典神经 Koopman 方法和扩展动态模态分解（EDMD）均依赖配对的状态转移或完整轨迹，无法直接处理无配对的群体快照。另一方面，单纯的马尔可夫线性流或 Lipschitz 连续 ODE 在拓扑上无法将单峰、连通的初始细胞群体分裂为多个分离的分化谱系，而发育生物学中干细胞向多种特化细胞分化的分支过程恰恰需要模型具备从相似初始状态产生分化轨迹的能力。

本文从连续性方程的弱形式与统计力学中的 Mori-Zwanzig 约化理论切入：既然无配对快照的演化由概率密度连续性方程刻画，就可以在测试函数空间中把 Koopman 生成元的估计转化为闭式加权最小二乘问题；而当有限维线性闭合不足以刻画发育分支时，未解析的隐含命运偏置在理论正交投影下自然表现为非马尔可夫记忆项。**核心 idea：构建基于 Koopman-Mori-Zwanzig 理论的生成式潜空间框架，一方面利用弱连续性方程在无配对快照上交替进行闭式线性生成元估计与 VAE 表征学习（KoopCell），另一方面通过马尔可夫嵌入将非马尔可夫记忆与发育路径先验引入增广潜空间以显式建模细胞分支演化（KoopCell-M）。**

## 方法详解

### 整体框架
KoopCell 与 KoopCell-M 均以时间条件化的变分自编码器（VAE）为骨架，将高维基因表达向量与观测时间共同编码到低维潜空间，在潜空间中沿线性（或记忆增广线性）动力学解析推进，再由解码器映射回基因表达空间以预测任意时刻的细胞群体分布。整个训练采用两阶段流程：第一阶段在标准高斯先验下预训练 VAE（KoopCell-M 同时预训练细胞状态分类器）；第二阶段在「固定表征，闭式求解线性生成元」与「固定生成元，基于传输先验、群体分布匹配和弱残差正则更新表征及记忆参数」之间交替迭代。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["无配对分布快照<br/>(基因表达 x, 时间 t)"] --> B["时间条件化 VAE 编码器<br/>映射至可见潜状态 Z"]
    B --> C["弱连续性方程闭式生成元估计<br/>傅里叶测试函数 + 加权最小二乘"]
    C -->|更新线性生成元 A, b_z| D["传输高斯先验与群体匹配<br/>矩阵指数推进 + Sinkhorn 对齐"]
    B --> E["Mori-Zwanzig 记忆嵌入与发育分支<br/>增广状态 (Z, H) + 路径混合先验 R"]
    E -->|扣除记忆漂移项| C
    E --> F["解析变分推断与路径一致性约束<br/>高斯条件记忆 + 状态分类器 DP"]
    D --> G["VAE 解码器<br/>输出任意时刻预测群体分布"]
    F --> G
```

### 关键设计

**1. 弱连续性方程闭式生成元估计：在无配对快照上实现 EDMD 级别的解析求解**

经典 EDMD 依赖成对的轨迹转移 $(x_i, y_i)$ 做回归，面对破坏性采样得到的无配对快照无法直接计算单细胞的时间导数。本文在固定编码器诱导的潜空间分布流 $\mu_t$ 后，用连续性方程的弱群体残差 $r_{\bm{A}}(t) = \partial_t \mu_t + \nabla_{\bm{z}} \cdot (\bm{A}\bm{z}\mu_t)$ 度量线性矢量场与真实分布演化之间的偏差，并在负 Sobolev 范数下将残差极小化转化为对偶测试空间中的极小极大问题。定理 3.1 证明该目标等价于在 $L^2(\mathrm{d}t\,\mathrm{d}\mu_t)$ 中寻找对规范 Wasserstein 速度的最优投影线性逼近；进一步将对偶空间限制到有限组多尺度随机傅里叶测试函数张成的子空间后，无需任何密度时间导数，问题直接化为带岭正则的加权最小二乘闭式解：

$$\operatorname{vec}(\widehat{\bm{A}}_{D,m}) = (\bm{G}^\top \bm{M}^{-1} \bm{G} + \lambda \bm{I})^{-1} \bm{G}^\top \bm{M}^{-1} \bm{y}$$

实际实现中，作者在相邻不规则观测区间上用梯形法则离散时间积分，用编码细胞的经验均值替代分布期望，并通过预处理共轭梯度（PCG）与指数滑动平均（EMA）稳定交替训练时的矩阵更新。在 Koopman 不变再生核希尔伯特空间（RKHS）假设下，作者在附录 A 中进一步证明：随着可观测量维度 $D \to \infty$，最小弱残差趋于零，在有限时间稳定性与线性可辨识性条件下，学到的线性传播子满足局部一致强半群收敛，这为模型在训练窗口外稳定外推提供了直接的理论支撑。

**2. 传输高斯先验与交替表征学习：让潜空间几何主动贴合全局线性动力学**

仅有固定坐标下的生成元估计还不够，原始基因表达或固定降维空间（如 PCA）通常并非 Koopman 不变子空间。因此 KoopCell 将生成元估计嵌入 VAE 表征学习中，在固定最新估计的线性仿射流 $\mathcal{F}_t(\bm{z}) = \bm{F}_t \bm{z} + \bm{c}_t$ 后更新编码器与解码器。具体而言，模型不再使用静态的标准正态先验，而是把初始先验 $\mathcal{N}(\bm{0}, \bm{I}_D)$ 经线性流解析传输到时刻 $t$ 形成动态高斯先验 $p_t = \mathcal{N}(\bm{c}_t, \bm{F}_t \bm{F}_t^\top)$，以此计算 KL 正则项，迫使不同时刻的编码分布自动对齐线性流的演化几何。

为了兼顾多步预测精度与潜空间线性度，表征更新同时联合优化两项动力学约束：一是在所有前向观测时间对 $(s < t)$ 上，利用矩阵指数直接前推潜分布并解码，分别在潜空间与基因表达空间用去偏 Sinkhorn 散度对齐预测群体与真实快照；二是保留基于当前小批量编码特征的弱残差损失 $\mathcal{L}_{\mathrm{weak}}$ 并对编码器反传梯度，主动重塑潜坐标使群体演化更接近线性。由于前向传播完全依靠矩阵指数而非数值 ODE 求解器，KoopCell 可以在任意目标时刻一步生成预测分布，避免步长累积误差与昂贵的伴随反传。

**3. Mori-Zwanzig 记忆嵌入与发育分支：用增广马尔可夫系统打破单峰线性流的拓扑限制**

单一线性流在保持高斯性的同时也锁定了单峰结构，且配合 Lipschitz 受限解码器无法把初始连通、均质的祖细胞群体分裂为多个分离的终末细胞类型。作者借用统计力学中的 Mori-Zwanzig 形式给出机理解释：scRNA-seq 无法观测到全部决定细胞命运的隐含状态（如表观遗传偏置），这些未解析变量在投影到可见潜空间 $\bm{Z}_t \in \mathbb{R}^D$ 后表现为非马尔可夫记忆核与外力项。为了使非马尔可夫广义 Langevin 方程可计算，KoopCell-M 引入辅助隐藏记忆变量 $\bm{H}_t \in \mathbb{R}^{d_h}$ 构建增广线性随机微分方程：

$$\mathrm{d}\bm{Z}_t = (\bm{A}\bm{Z}_t + \bm{B}\bm{H}_t + \bm{b}_z)\,\mathrm{d}t, \qquad \mathrm{d}\bm{H}_t = (\bm{C}\bm{Z}_t + \bm{\Lambda}\bm{H}_t + \bm{b}_h(r))\,\mathrm{d}t + \bm{\Sigma}_h\,\mathrm{d}\bm{W}_t$$

其中耗散矩阵 $\bm{\Lambda}$ 保证记忆衰减，而解码器仅读取可见状态 $\bm{Z}_t$。为了触发真实的群体分化，作者引入离散发育路径变量 $R \in \mathscr{R}$ 索引粗粒度细胞状态有向无环图（DAG）中的候选根到终末路径：所有路径共享相同的初始可见先验 $\bm{Z}_0 \mid R=r \sim \mathcal{N}(\bm{0}, \bm{I}_D)$，但在隐藏记忆初始分布 $\bm{H}_0 \mid \bm{Z}_0, R=r$ 与隐藏偏置 $\bm{b}_h(r)$ 上存在异质性。即便初始可见群体完全单峰，通过耦合项 $\bm{B}\bm{H}_t$ 与反馈项 $\bm{C}\bm{Z}_t$ 的持续作用，隐藏异质性会逐步转化为可见潜空间中分离的高斯混合模态，从而在保持线性计算优势的同时原生支持发育分支。

**4. 解析变分推断与路径一致性约束：实现可微记忆推断与生物学顺序对齐**

在增广生成模型中，给定任意源时刻 $s$ 的单细胞表达 $\bm{x}$，前推预测需要先推断该细胞所属的路径后验与隐藏记忆分布。由于条件于路径 $R=r$ 时增广系统是联合高斯线性过程，且观测似然只依赖可见状态 $\bm{Z}_t$，后验记忆分布严格满足 $p(\bm{H}_t \mid \bm{Z}_t, R, \bm{X}_t) = p(\bm{H}_t \mid \bm{Z}_t, R)$，可直接由矩阵指数算出的增广高斯矩解析求得条件均值与协方差，无需额外的变分记忆网络。在闭式更新可见生成元 $(\bm{A}, \bm{b}_z)$ 时，只需从弱连续性方程右端减去当前推断出的记忆漂移贡献 $\bm{B}\bar{\bm{h}}_t$，即可复用与 KoopCell 完全相同的加权最小二乘求解器。

为防止隐藏路径沦为无生物学意义的自由聚类，KoopCell-M 联合训练一个潜空间细胞状态分类器 $c_{\bm{\omega}}(c \mid \bm{z})$，并在沿每条候选路径 $r=(c_1, \ldots, c_{\ell_r})$ 采样的模拟轨迹上施加路径一致性损失 $\mathcal{L}_{\mathrm{path}}$。该损失借鉴 CTC 思想，利用前向动态规划对所有满足单调不跳步状态转移（$i_m - i_{m-1} \in \{0, 1\}$、无空白符）的合法时间对齐路径求边缘概率和并最大化其对数似然，从而迫使各分支轨迹严格按照发育 DAG 定义的生物学先后顺序推进。

### 损失函数 / 训练策略

KoopCell 与 KoopCell-M 均先进行 500 轮标准高斯 VAE 预训练（单细胞任务可见潜维 $D=50$，batch size 为 256），再进入 4,000 轮交替训练（batch size 为 128，随机傅里叶测试函数数量 $m=2,048$，KL 权重 $\beta=0.01$）。KoopCell 的表征更新目标为：

$$\mathcal{L}_{\mathrm{KC}} = \mathcal{L}_{\mathrm{VAE}} + \mathcal{L}_{\mathrm{pop}} + \lambda_{\mathrm{weak}}\mathcal{L}_{\mathrm{weak}}$$

其中 $\mathcal{L}_{\mathrm{pop}}$ 对所有 $s < t$ 的训练快照对计算潜空间与表达空间的去偏 Sinkhorn 散度。KoopCell-M 将 $\mathcal{L}_{\mathrm{VAE}}$ 扩展为包含细胞状态监督分类损失的快照目标 $\mathcal{L}_{\mathrm{snap}} = \mathcal{L}_{\mathrm{rec}} + \beta\mathrm{KL} + \lambda_c \mathcal{L}_{\mathrm{state}}$，并叠加路径一致性损失 $\lambda_R \mathcal{L}_{\mathrm{path}}$（$\lambda_R = 0.1$）和扣除记忆项后的弱残差损失 $\lambda_{\mathrm{weak}}\mathcal{L}_{\mathrm{weak}}$，使用 AdamW 优化 VAE、记忆动力学参数与状态分类器。

## 实验关键数据

### 主实验

实验在三个高维 scRNA-seq 基准数据集（各取 2,000 个高变基因）上评估：斑马鱼胚胎发育（ZB，38,731 细胞，12 个时间点）、果蝇胚胎发育（DR，27,386 细胞，11 个时间点）和小鼠 iPSC 重编程（SC，23,619 细胞，19 个时间点）。下表汇总最具挑战性的 **Hard 任务**（同时挖空中间插值与末端外推快照）中，各方法在基因表达空间的平均 Wasserstein-2 距离（$W_2 \downarrow$，三颗随机种子均值，按原文 Table 1 各时间点计算插值/外推均值并附关键末端时间点）：

| 数据集 | 任务区间 | scNODE | LGP-OT | MIOFlow | PRESCIENT | PI-SDE | VGFM | KoopCell | KoopCell-M |
|--------|----------|--------|--------|---------|-----------|--------|------|----------|------------|
| ZB | 插值 ($t=3,5,7,9$ 均值) | 511.05 | 492.30 | 526.56 | 535.50 | **487.74** | 508.28 | 489.51 | 488.77 |
| ZB | 外推 ($t=11$) | 653.56 | 605.14 | 654.64 | 656.41 | 612.74 | 635.96 | 595.82 | **588.73** |
| ZB | 外推 ($t=12$) | 719.28 | 665.78 | 720.67 | 700.68 | 679.61 | 720.54 | 648.91 | **639.78** |
| DR | 插值 ($t=3,5,7$ 均值) | 482.16 | 472.50 | 482.54 | 503.09 | **469.64** | 482.90 | 471.84 | 471.65 |
| DR | 外推 ($t=9,10$ 均值) | 598.02 | 568.89 | 645.07 | 584.89 | 590.92 | 622.71 | 561.38 | **557.24** |
| DR | 外推 ($t=11$) | 726.16 | 713.37 | 860.26 | 716.82 | 751.16 | 851.07 | **694.53** | 699.49 |
| SC | 插值 ($t=6,8,10,12,16$ 均值) | 97.33 | 86.94 | 108.96 | 105.03 | 91.74 | 107.42 | 87.63 | **86.57** |
| SC | 外推 ($t=17,18,19$ 均值) | 140.03 | 122.05 | 214.30 | 136.74 | 149.39 | 170.89 | 116.77 | **112.57** |

在仅考察外推的 **Medium 任务**（Appendix Table 11）中，KoopCell-M 同样全面领先：ZB 外推（$t=11,12$）达到 `548.66` / `603.10`（最强基线 LGP-OT 为 `570.90` / `642.06`）；DR 外推（$t=9,10,11$）达到 `495.08` / `496.61` / `643.43`（最强基线 LGP-OT 为 `514.14` / `520.71` / `661.35`）；SC 外推（$t=17,18,19$）达到 `114.75` / `109.09` / `113.48`（最强基线 LGP-OT 为 `115.15` / `122.09` / `126.47`）。综合三个数据集，KoopCell-M 相对各数据集最强基线在 Medium 任务上降低平均 $W_2$ 误差 **3.6%–7.3%**，在 Hard 任务外推部分降低 **2.0%–6.6%**。

### 消融实验

论文通过两组受控合成实验分别验证「Koopman 谱恢复对外推的贡献」与「Mori-Zwanzig 记忆机制对分支建模的贡献」（后者在相同预训练自编码器、相同解码器 Lipschitz 上界与相同训练协议下严格对比无记忆的 KoopCell 与有记忆的 KoopCell-M）：

| 实验与配置 | 关键指标 1 | 关键指标 2 | 说明 |
|------------|-----------|-----------|------|
| Toy I 2D / 64D — scNODE | 外推 SWD = 0.1936 (2D) | 外推 SWD = 0.2011 (64D) | 神经 ODE 超出训练窗口后误差持续发散 |
| Toy I 2D / 64D — KoopCell | 外推 SWD = **0.0665** (2D) | 外推 SWD = **0.0641** (64D) | 精确恢复特征值 `{-0.195, -0.423, -0.977}`（真值 `-0.2, -0.4, -1.0`） |
| Toy II 2D / 64D — scNODE | 外推 SWD = 0.1076 (2D) | 外推 SWD = 0.0277 (64D) | 阻尼 Duffing 双稳态系统 |
| Toy II 2D / 64D — KoopCell | 外推 SWD = **0.0592** (2D) | 外推 SWD = **0.0175** (64D) | 恢复振荡对 `-0.298±1.481i` 及零特征值吸引盆分离模态 `0.0105` |
| Pitchfork 分支（所有测试时刻）— KoopCell | SWD = 0.1557±0.0146 | Branch $W_1$ = 0.2245±0.0069 | 线性流难以维持双分支分离，外推中心残留质量误差 0.0951 |
| Pitchfork 分支（所有测试时刻）— KoopCell-M | SWD = **0.1124±0.0046** | Branch $W_1$ = **0.0866±0.0026** | 外推 Branch $W_1$ 从 0.344 降至 **0.106**，中心质量误差降至 **0.0016** |

### 关键发现
- **线性 Koopman 谱结构是稳定外推的核心**：在 Toy I/II 与三个 scRNA-seq 数据集上，即便个别早期插值时间点 PI-SDE 或 LGP-OT 略优，一旦进入训练窗口之外的外推阶段，不带记忆的纯线性 KoopCell 就已稳定超越所有神经 ODE/SDE 和流匹配基线（如 MIOFlow 与 VGFM 在 SC Hard $t=19$ 外推 $W_2$ 飙升至 243.97 和 181.55，而 KoopCell 仅 121.87）。
- **记忆嵌入对分支分离与潜表征解耦作用显著**：在 Pitchfork 受控分支实验中，加入记忆使外推期的能量距离从 $10.790 \times 10^{-3}$ 降至 $2.393 \times 10^{-3}$，Branch $W_1$ 误差下降超 60%；在 SC 数据集的 UMAP 潜表征可视化中，KoopCell-M 能清晰分离基质细胞（stromal）与 iPSC 两条重编程分支，而 KoopCell 的晚期群体显著重叠。
- **学到的动力学具备生物学可解释性**：在 ZB 全快照拟合的 KoopCell-M 上结合 CellRank 命运相关性分析，成功找回体节前中胚层（PSM）的关键驱动基因 `MSGN1`（$r=0.665$）与 `TBX16`（$r=0.500$）以及后脑（Hindbrain）关键基因 `SOX19A`（$r=0.568$）与 `SOX3`（$r=0.540$）；基于 Jacobian-向量积计算的 8–12 hpf 基因表达速率聚类模块也显著富集到肌肉发育与神经发育 GO 通路。

## 亮点与洞察
- **用弱连续性方程把无配对分布学习降维成解析 EDMD**：作者没有硬套神经 ODE 伴随求解或复杂的对抗生成，而是利用负 Sobolev 范数对偶把群体连续性方程残差化为随机傅里叶测试空间上的闭式加权最小二乘，既绕开了不可观测的密度时间导数，又保证了交替优化的高效与理论收敛性。
- **以 Mori-Zwanzig 记忆闭合统一「线性可解」与「非线性分支」**：这是本文最精彩的“啊哈”时刻——作者没有放弃线性动力学的外推优势去退回黑箱非线性场，而是通过引入带路径先验的辅助记忆变量，让可见状态边际分布自然演化为多峰高斯混合，同时保留了矩阵指数解析转移和闭式高斯条件推断。
- **可迁移的设计范式**：弱连续性方程闭式估计器与马尔可夫记忆嵌入并不限于单细胞转录组，可直接迁移至生态群体演化、流行病传播分布预测、粒子物理/多智能体无标签群集追踪等「仅能观测截面分布且存在状态分岔」的通用动力学建模任务。

## 局限与展望
- **作者明确指出的理论边界**：附录 A.4.4 承认，当前的半群强收敛证明仅针对固定 Koopman 不变 RKHS 嵌套投影下的精确弱残差极小化器，尚未涵盖有限样本误差、梯形积分离散误差、岭正则与 EMA 交替优化以及神经网络表征联合训练的收敛保证，也未给出特征谱本身的收敛界。
- **发育路径 DAG 与粗粒度状态标注依赖先验知识**：KoopCell-M 在单细胞任务上依赖已有文献或终端聚类构建的粗粒度细胞状态标签及候选发育 DAG，并通过逻辑回归补全中间标签；在完全未知谱系结构或缺乏先验注释的新生物体系中，如何全无监督地发现离散路径 $R$ 仍有待探索。
- **未显式建模细胞增殖与凋亡（非平衡质量变化）及随机 Koopman 算子**：当前连续性方程假设概率总质量守恒，未像 VGFM 或 WFR-FM 那样耦合生长/死亡率；未来可结合非平衡最优传输或进一步探索从分布快照直接学习随机 Koopman 算子与多组学联合动力学。

## 相关工作与启发
- **vs scNODE (Zhang et al., 2024)**：scNODE 同样联合训练 VAE 与潜空间动力学，但使用黑箱神经 ODE 建模潜状态演化，缺乏谱结构约束导致外推误差随时间显著放大；KoopCell 用弱连续性方程估计线性 Koopman 生成元并用矩阵指数一步推进，外推更稳定且计算更轻。
- **vs LGP-OT (Balik & Lähdesmäki, 2026) / PI-SDE (Jiang & Wan, 2024)**：LGP-OT 在潜空间拟合高斯过程并用最优传输对齐，PI-SDE 引入物理先验正则的神经 SDE，两者在短程插值上表现强劲，但缺乏显式分支机制与全局半群外推结构，在三个数据集的中远期外推上均落后于 KoopCell-M。
- **vs VGFM (Wang et al., 2025) / MIOFlow (Huguet et al., 2022)**：这类方法在固定降维空间（PCA 或测地嵌入）中拟合流匹配或神经 ODE，虽能处理非平衡增殖，但固定潜空间未针对动力学线性化优化，在稀疏采样与跨时间外推时误差剧增；KoopCell 通过交替优化让动力学反过来塑造潜空间表征。
- **vs Delay Flow Matching (Zhao et al., 2026)**：两者都指出 Lipschitz ODE 无法拆分连通分布并引入非马尔可夫机制来建模分支，但 Delay Flow Matching 依赖历史延迟轨迹，而 KoopCell-M 通过 Mori-Zwanzig 马尔可夫嵌入将历史记忆压缩为高斯增广状态，实现了闭式解析推断与线性生成元求解。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将弱连续性方程闭式 Koopman 估计与 Mori-Zwanzig 记忆嵌入有机结合，同时攻克无配对快照线性学习与发育分支两大核心难题。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖理论证明、谱恢复与分支受控合成实验、三个高维 scRNA-seq 基准及生物学驱动基因与 GO 富集验证，但缺乏针对超参数（如 $m$、$d_h$、$\lambda_{\mathrm{weak}}$）及无标注 DAG 敏感性的系统消融表。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨、直觉清晰，正文与附录组织严密且诚实交代理论假设边界。
- 价值: ⭐⭐⭐⭐⭐ 为计算生物学单细胞动力学外推与通用无配对群体动力学建模提供了兼具理论优雅性与高维可扩展性的新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems](supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems.md)
- [\[ICLR 2026\] Learning Explicit Single-Cell Dynamics Using ODE Representations](../../ICLR2026/computational_biology/learning_explicit_single-cell_dynamics_using_ode_representations.md)
- [\[ICLR 2027\] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)
- [\[NeurIPS 2025\] Generative Distribution Embeddings: Lifting Autoencoders to the Space of Distributions for Multiscale Representation Learning](../../NeurIPS2025/computational_biology/generative_distribution_embeddings_lifting_autoencoders_to_the_space_of_distribu.md)
- [\[ICLR 2026\] BioMD: All-atom Generative Model for Biomolecular Dynamics Simulation](../../ICLR2026/computational_biology/biomd_all-atom_generative_model_for_biomolecular_dynamics_simulation.md)

</div>

<!-- RELATED:END -->
