---
title: >-
  [论文解读] Skaling: Chinchilla's Exponents Meet Kaplan's Coupling
description: >-
  [ICLR 2027][预训练][缩放定律] 本文提出仅增加单个外层耦合指数 $k$ 的广义缩放定律 Skaling，在保留 Chinchilla 独立内指数与闭式算力最优解的同时消除加性定律在极端配比边界的系统偏差，将外推误差降低 $1.5$–$3\times$，并配合 L 形低算力边界采样以约 $10\times$ 更低的探索算力准确恢复全网格规律。
tags:
  - "ICLR 2027"
  - "预训练"
  - "缩放定律"
  - "模型预训练"
  - "耦合指数"
  - "算力最优分配"
  - "L 形稀疏网格"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Skaling: Chinchilla's Exponents Meet Kaplan's Coupling

**会议**: ICLR 2027  
**arXiv**: [2608.07222](https://arxiv.org/abs/2608.07222)  
**论文**: [OpenReview](https://openreview.net/forum?id=AIy7MvmZLA)  
**领域**: 预训练  
**关键词**: 缩放定律, 模型预训练, 耦合指数, 算力最优分配, L 形稀疏网格  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/](https://papernotes.org/ICLR2027/llm_pretraining/skaling_chinchillas_exponents_meet_kaplans_coupling/)  

## 一句话总结
本文提出仅增加单个外层耦合指数 $k$ 的广义缩放定律 Skaling，在保留 Chinchilla 独立内指数与闭式算力最优解的同时消除加性定律在极端配比边界的系统偏差，将外推误差降低 $1.5$–$3\times$，并配合 L 形低算力边界采样以约 $10\times$ 更低的探索算力准确恢复全网格规律。

## 研究背景与动机
现代大语言模型的预训练高度依赖神经缩放定律，通过少量小规模实验预测高算力运行的验证损失并规划参数量 $N$ 与训练词元数 $D$ 的分配。尽管早期的 Kaplan 定律将模型规模与数据量耦合在同一幂次之下，学术界与工业界随后普遍转向 Chinchilla 的纯加性形式，将可约损失拆成两个相互独立的幂律之和。然而实证误差分析表明，Chinchilla 定律仅在训练网格内部拟合良好，一旦走向数据极度匮乏或严重过训练的边角区域，便会出现符号相反、幅值高达数个百分点的鞍形系统残差。

这种边界失效的根源并不在于优化器调参或统计计法，而在于纯加性结构强行令混合二阶偏导恒为零，隐含假设参数量与数据量对损失的影响彼此独立。与此同时，现有试图引入交互项的替代方案往往代价高昂：例如 Farseer 定律通过 9 个参数让数据指数与幅值随模型规模变化，不仅难以在稀疏网格上稳定拟合，在数据外推上反而误差更大；而简单追加乘积交互项又会引发单调性与负耦合符号的数学冲突。另一方面，常规均匀对数网格的绝大部分探索算力被消耗在右上角少数超大运行上，如何用更少实验准确拟合大尺度外推同样悬而未决。

本文首先直接用非参数微分工具检验真实损失曲面，证实其混合偏导在整个网格上非零且为负（即同步扩大规模与数据具有协同降损效应），由此提出兼顾简洁性、物理单调性与拟合稳定性的折中方案。**核心 idea：在 Chinchilla 独立幂律项之和的外部引入单个自由耦合指数 $k$（即 Skaling 形式），以最小参数代价恢复 Kaplan 式交互并保留闭式算力最优分配，同时利用渐近分离特性设计仅覆盖低算力边缘的 L 形稀疏采样网格。**

## 方法详解

### 整体框架
本文围绕「诊断交互 → 构造耦合函数 → 高效边界采样 → 外推与分配」展开：首先在不预设参数化形式的前提下，通过局部与全局微分估计确认预训练损失曲面存在 $N$–$D$ 负耦合；随后构造仅含 6 个参数的 Skaling 定律，在统一的对数空间 Huber 损失下拟合曲面，并推导出与 Chinchilla 同构的闭式最优词元参数比 $D^*/N^*$；最后针对均匀网格算力过度集中于大模型的瓶颈，提出只在低算力边缘扫描的 L 形采样策略，以极低预算完成全网格外推预测。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练实验网格 (N, D, L)"] --> B["非参数微分诊断<br/>MLS 与 GP 估计混合偏导，验证 N-D 负耦合"]
    B --> C["单指数耦合缩放形式<br/>独立内指数之和外加耦合指数 k"]
    C --> D["L 形边界稀疏采样<br/>小模型扫 D-band + 短周期扫 N-band"]
    D --> E["高算力外推与闭式最优分配 D*/N*"]
```

### 关键设计

**1. 非参数微分诊断：直接从数据曲面检验模型与数据的耦合结构**

以往关于缩放定律的分歧大多归因于参数计数或超参策略，很少直接检验损失曲面本身的几何性质。作者利用移动最小二乘（MLS，局部加权多项式泰勒展开）和高斯过程（GP，对 RBF 核后验均值解析求导）两套无网格微分估计器，在对数坐标下提取一阶导数与二阶混合偏导，借此剔除不可约误差 $E$ 并直接观察可约损失的结构。

实证结果显示，一阶边际导数虽然近似呈幂律衰减且跨轴斜率较小（$\gamma_N \approx 0.13$，$\gamma_D \approx 0.07$），使曲面在一阶上看似接近可分，但决定性的二阶混合偏导 $\partial^2 L / \partial N \partial D$ 在整个网格上显著非零、呈幂律衰减且主要为负值。负混合偏导意味着同时增加参数量与数据量带来的降损大于二者单独增益之和，任何纯加性定律因强制交叉导数为零而必然在配比失衡的边角处系统性偏离。此外，作者还利用零交叉条件 $\partial \ln L / \partial \ln N = \partial \ln L / \partial \ln D$，无需参数化定律即可无模型地追踪经验算力最优轨迹。

**2. 单指数耦合缩放形式：用单个外层指数桥接 Chinchilla 与 Kaplan**

为了在不牺牲可解释性与单调性的前提下刻画上述负耦合，本文保留 Chinchilla 的独立内指数 $\alpha, \beta$ 与不可约误差 $E$，仅在两项之和外部引入单个自由耦合指数 $k$：

$$L(N, D) = \left(\frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}\right)^{k} + E$$

当 $k=1$ 时该式精确退化为 Chinchilla 加性定律；当 $0 < k < 1$ 时则恢复了类似 Kaplan 的耦合效应，同时避免 Kaplan 将内指数绑定为 $\alpha_N / \alpha_D$ 所带来的刚性约束。作者证明，相比在 Chinchilla 后直接追加乘积交互项 $G N^{-\mu} D^{-\nu}$（负混合导数要求 $G<0$，却会在大 $N$ 小 $D$ 处破坏损失随规模单调递减的性质），Skaling 通过正的共享因子 $(A N^{-\alpha} + B D^{-\beta})^{k-1}$ 调节边际梯度，天生同时满足严格单调递减（$k>0$）与负混合偏导（$0<k<1$），并且自然解释了一阶跨轴斜率的非对称性。

在工程落地层面，由于单调外层变换 $x \mapsto x^k + E$ 不改变驻点位置，在固定算力 $C = 6ND$ 约束下最小化损失仍等价于令内层加和项导数为零，因此 Skaling 完整继承了 Chinchilla 的闭式最优词元参数比公式：

$$R_{\text{opt}} = \frac{D^*}{N^*} = 6^{\frac{\beta-\alpha}{\alpha+\beta}}\left(\frac{\beta B}{\alpha A}\right)^{\frac{2}{\alpha+\beta}} C^{\frac{\alpha-\beta}{\alpha+\beta}}$$

尽管代数形式一致，但因为耦合拟合得到的 $A, B, \alpha, \beta$ 与加性拟合截然不同，两者的外推分配预测在大算力尺度下会产生数量级差异，而 Skaling 的解析斜率与 MLS/GP 无模型梯度追踪高度一致。

**3. L 形边界稀疏采样：利用渐近分离以十分之一算力还原全网格**

标准对数均匀网格的算力高度集中在右上角「大模型 + 长周期」区域，用于拟合缩放定律极为浪费。从 Skaling 的渐近极限可以看到，当数据量足够大时误差收敛到仅依赖 $N$ 的项，而模型足够大时则收敛到仅依赖 $D$ 的项；实际中只需固定一轴、沿另一轴变化即可有效锚定对应的衰减率。

据此，本文提出 L 形稀疏采样策略：完全放弃昂贵的网格内部与右上角运行，仅沿低算力边缘构造两条带——对最小尺寸模型扫描数据量（D-band）以锁定 $(B, \beta)$，并在最短训练周期上扫描模型尺寸（N-band）以锁定 $(A, \alpha)$。由于 Skaling 正确刻画了全局曲率与边界耦合，仅凭这两条廉价边界即可准确推演整个 $(N, D)$ 网格乃至远端高算力区域的损失，而 Chinchilla 在同样稀疏采样下会出现严重的边界外推崩塌。

### 损失函数 / 训练策略
所有缩放定律统一在对数空间最小化 Huber 损失（$\delta = 0.05$），将幅值参数 $A, B$ 置于对数尺度优化以缓解多数量级病态条件。全局优化采用结合 Sobol 准随机多起点与自动微分的 L-BFGS-B basin-hopping（2000 次重启）；作者同时验证了无梯度进化算法 BIPOP-CMA-ES（9 次重启）可开箱即用达到同等精度。此外，针对不可约误差 $E$ 与 $k$ 之间的弱可辨识权衡，附录还评估了「支配对拟合」（dominated-pair fitting）：在满足 $F_i \ge F_j, D_i \ge D_j, L_i < L_j$ 的成对差值中消去 $E$，拟合完形状参数后再用残差中位数回推 $E$。自建数据集 SK-Grid 基于 Meta Lingua 与 StepLaw 超参公式动态设定各运行的批大小与学习率，并在 60% DCLM-Edu、30% 代码、10% 数学混合语料上训练。

## 实验关键数据

### 主实验
实验在公开的 Farseer 网格（404 组运行，100M–6.4B，1B–512B tokens）与作者自建的 SK-Grid（134 组运行，134M–4.9B，316M–316B tokens）上进行 5 折交叉验证，评估内插（Interp.）、单轴外推（Ext. $N$ / Ext. $D$）及双轴远端外推（Far）的 MAPE（%，越低越好）与内插 $R^2$（越高越好）。

| 数据集与采样方式 | 拟合算力 (FLOPs) | 定律 | Interp. $R^2$ | Interp. MAPE | Ext. $N$ MAPE | Ext. $D$ MAPE | Far MAPE |
|---|---|---|---|---|---|---|---|
| Farseer (Full) | $5.0 \times 10^{22}$ | Chinchilla | 0.995 | $0.77 \pm 0.04$ | $1.48 \pm 0.03$ | $1.98 \pm 0.08$ | $2.46 \pm 0.19$ |
| Farseer (Full) | $5.0 \times 10^{22}$ | Farseer (9-param) | 0.982 | $1.73 \pm 0.45$ | $2.37 \pm 0.08$ | $4.13 \pm 1.36$ | $2.43 \pm 1.93$ |
| Farseer (Full) | $5.0 \times 10^{22}$ | **Skaling** | **0.998** | **$0.41 \pm 0.05$** | **$0.47 \pm 0.03$** | **$0.88 \pm 0.06$** | **$2.31 \pm 0.18$** |
| Farseer (L-shape) | $5.1 \times 10^{21}$ | Chinchilla | 0.954 | $2.51 \pm 0.07$ | $4.32 \pm 0.13$ | $3.29 \pm 0.11$ | $9.82 \pm 0.48$ |
| Farseer (L-shape) | $5.1 \times 10^{21}$ | Farseer (9-param) | 0.974 | $1.81 \pm 1.23$ | $2.07 \pm 1.72$ | $2.52 \pm 1.95$ | $2.37 \pm 1.33$ |
| Farseer (L-shape) | $5.1 \times 10^{21}$ | **Skaling** | **0.995** | **$0.85 \pm 0.10$** | **$0.89 \pm 0.23$** | **$1.35 \pm 0.20$** | **$1.51 \pm 0.67$** |
| SK-Grid (Full) | $3.1 \times 10^{21}$ | Chinchilla | 0.992 | $0.81 \pm 0.14$ | $0.83 \pm 0.11$ | $1.44 \pm 0.03$ | $5.17 \pm 0.28$ |
| SK-Grid (Full) | $3.1 \times 10^{21}$ | Farseer (9-param) | 0.967 | $1.66 \pm 0.32$ | $0.90 \pm 0.49$ | $4.45 \pm 0.21$ | $3.98 \pm 1.25$ |
| SK-Grid (Full) | $3.1 \times 10^{21}$ | **Skaling** | **0.998** | **$0.33 \pm 0.11$** | **$0.39 \pm 0.05$** | **$0.58 \pm 0.07$** | **$0.70 \pm 0.39$** |
| SK-Grid (L-shape) | $6.5 \times 10^{20}$ | Chinchilla | 0.955 | $2.19 \pm 0.10$ | $6.09 \pm 0.24$ | $3.63 \pm 0.13$ | $14.63 \pm 0.39$ |
| SK-Grid (L-shape) | $6.5 \times 10^{20}$ | Farseer (9-param) | 0.987 | $0.82 \pm 0.52$ | $1.19 \pm 0.82$ | $2.66 \pm 2.42$ | $4.64 \pm 1.31$ |
| SK-Grid (L-shape) | $6.5 \times 10^{20}$ | **Skaling** | **0.998** | **$0.33 \pm 0.03$** | **$0.77 \pm 0.44$** | **$0.55 \pm 0.08$** | **$1.15 \pm 0.53$** |

在贴近前沿实验室实务的等比例算力外推评测中（在 Farseer 的 14 条固定 $D/N$ 射线上各留出算力最高的 8 个运行，共 112 个高算力测试点，仅用低算力点全局拟合），Skaling 同样全面领先：

| 定律 | 欠训练 ($D/N=1.8$–$7$) MAPE | 最优区 ($10$–$40$) MAPE | 过训练 ($56$–$158$) MAPE | 全集 $R^2$ | 全集 MAPE |
|---|---|---|---|---|---|
| 单射线幂律 (per-ratio) | $1.32 \pm 0.87$ | **$0.77 \pm 0.39$** | $0.86 \pm 0.75$ | 0.95 | $0.99 \pm 0.69$ |
| Chinchilla | $1.52 \pm 0.80$ | $3.47 \pm 0.65$ | $1.94 \pm 0.66$ | 0.74 | $2.34 \pm 1.11$ |
| Farseer (9-param) | $0.46 \pm 0.20$ | $1.20 \pm 0.20$ | $0.73 \pm 0.23$ | 0.97 | $0.80 \pm 0.38$ |
| **Skaling** | **$0.45 \pm 0.21$** | $0.88 \pm 0.15$ | **$0.42 \pm 0.15$** | **0.98** | **$0.60 \pm 0.27$** |

### 消融实验
下表汇总了不同数据集与采样网格上拟合出的耦合指数 $k$ 与不可约误差 $E$（以及补充数据集 Farseer-code 与原始 Chinchilla 数据的对照），揭示了 Skaling 发挥优势的条件与参数权衡机制：

| 数据集与配置 | Chinchilla $E$ | Skaling $k$ | Skaling $E$ | 外推表现与说明 |
|---|---|---|---|---|
| Farseer (Full) | $0.45 \pm 0.01$ | $0.41 \pm 0.01$ | $0.03 \pm 0.02$ | 强耦合；单轴外推 MAPE 降至 Chinchilla 的 $1/3$–$1/2$ |
| Farseer (L-shape) | $0.59 \pm 0.01$ | $0.45 \pm 0.03$ | $0.05 \pm 0.06$ | 强耦合；远端外推 MAPE 从 9.82% 降至 1.51% |
| SK-Grid (Full) | $1.75 \pm 0.02$ | $0.31 \pm 0.02$ | $1.14 \pm 0.06$ | 强耦合；远端外推 MAPE 从 5.17% 降至 0.70% |
| SK-Grid (L-shape) | $2.16 \pm 0.02$ | $0.31 \pm 0.02$ | $1.18 \pm 0.12$ | 强耦合；远端外推 MAPE 从 14.63% 降至 1.15% |
| Farseer-code (Full) | $0.65 \pm 0.01$ | $0.77 \pm 0.03$ | $0.60 \pm 0.02$ | 弱耦合；Ext. $D$ MAPE 从 0.60% 降至 0.26% |
| Chinchilla 原始数据 (Full) | $1.91 \pm 0.02$ | $0.77 \pm 0.06$ | $1.85 \pm 0.01$ | 弱耦合；整体与 Chinchilla 接近，Ext. $D$ 略优（0.51% vs 0.63%） |

### 关键发现
- **内插 $R^2$ 具有欺骗性**：Chinchilla 在全网格上的内插 $R^2$ 高达 0.992–0.995，看似拟合完美，但在配比失衡边界和远端外推上误差扩大数倍；在等比例算力外推中，Chinchilla 反而在最关键的「最优配比区」表现最差（MAPE 3.47%，$R^2=0.47$）。
- **参数多不等于外推准**：9 参数的 Farseer 定律在多数外推场景下劣于仅 6 参数的 Skaling（尤其数据外推 MAPE 达 4.13% 和 4.45%），且在稀疏网格与交叉验证留出设定下难以使用原始差分流水线拟合，说明匹配真实曲面的归纳偏置远比堆砌自由度重要。
- **耦合强度与数据/超参策略相关**：在 Farseer 和 SK-Grid 上 $k \approx 0.31$–$0.45$ 呈现显著次加性耦合，而在 Farseer-code 和原始 Chinchilla 数据上 $k \approx 0.77$–$0.90$ 接近加性；因 Skaling 将 Chinchilla 作为 $k=1$ 特例嵌套，弱耦合时自动退化至相近精度，无负面回归。
- **显著改写大尺度最优配比**：在 Farseer 上，MLS 与 GP 无模型梯度追踪给出 $D^*/N^* \propto C^{-0.15}$ 与 $C^{-0.14}$，与 Skaling 解析指数 $-0.11$ 高度吻合，而 Chinchilla 预测的 $+0.03$ 连方向都相反；外推至 $2 \times 10^{25}$ FLOPs 时两者推荐的词元参数比相差超过 $10\times$（20–40 vs $\sim 380$）。不过，最优配比随算力上升还是下降取决于数据集本身（Farseer 上 $\alpha < \beta$ 呈下降，SK-Grid 上 $\alpha > \beta$ 呈上升）。
- **支配对拟合主要修复 Chinchilla**：在附录 F 的消融中，消去 $E$ 的支配对拟合显著降低了 Chinchilla 的远端外推误差（Farseer 全网格 2.46% $\to$ 0.79%），说明加性定律的很大一部分外推误差源于 $E$ 的弱辨识，但对已经拟合曲面形状良好的 Skaling 并不带来一致增益。

## 亮点与洞察
- **先用无模型微分检验曲面再选函数形式**：作者没有凭直觉猜公式，而是用 MLS 与 GP 直接估计混合偏导 $\partial^2 L / \partial N \partial D$ 证伪加性假设。这种「先测几何性质、再反推满足单调性与符号约束的参数化」的研究范式清晰且极具说服力。
- **单参数解耦「曲面弯曲」与「最优驻点」**：在 $(A N^{-\alpha} + B D^{-\beta})^k + E$ 中，外层指数 $k$ 既引入了非零负混合导数又绝不破坏单调性，更巧妙的是单调外层映射保持 $Z'(N)=0$ 的驻点结构不变，使得闭式算力最优解完整保留。
- **从渐近性质推导实验设计（L 形采样）**：把缩放定律的极限形态直接转化为实验预算分配，只跑廉价的 D-band 与 N-band 就能节省近 $10\times$ 预训练探索算力。这一思路可直接迁移至多模态预训练、数据配比或 MoE 稀疏度等多维缩放定律的高效勘探中。

## 局限与展望
- **耦合指数 $k$ 与不可约误差 $E$ 存在辨识权衡**：由于所有实验均未达到损失完全饱和的尺度，$k<1$ 的凹外层映射会吸收原本由 $E$ 承担的平缓曲率，导致 Farseer 上拟合出 $E \approx 0.03$ 的近零值；这并非意味着真实熵下界为零，在超极限外推时可能引入不确定性。
- **耦合强度与分配方向高度依赖训练配方**：StepLaw 动态超参调优、词表大小、语料配比都会改变观测到的耦合强度 $k$ 以及 $\alpha$ 与 $\beta$ 的相对大小，因此跨架构或跨语料迁移时仍需重新做 L 形边界校准，无法套用固定常数。
- **尚未扩展至更多缩放维度与下游指标**：本文仅检验了单轮预训练的交叉熵验证损失，未来可将单外层耦合指数推广至重复数据（多 epoch）、数据混合权重、推理时测试计算量及下游任务基准的联合缩放建模。

## 相关工作与启发
- **vs Chinchilla (Hoffmann et al., 2022)**：Chinchilla 是本文在 $k=1$ 时的特例，假设模型规模与数据量加性独立；本文仅增 1 个耦合指数即消除边角鞍形残差，并在保持闭式最优分配公式的同时大幅提升边界与远端外推精度。
- **vs Kaplan et al. (2020)**：Kaplan 最早引入外层耦合指数，但将内层模型项的指数绑定为 $\alpha_N / \alpha_D$ 限制了两轴独立衰减率；Skaling 保留了 Kaplan 的外层耦合结构，同时恢复了 Chinchilla 独立自由的内指数。
- **vs Farseer (Li et al., 2025a)**：Farseer 通过 9 个参数显式让数据项随模型规模变化来建模交互；Skaling 仅用 6 个参数就在统一直接优化下取得更低的外推误差，且天然兼容稀疏 L 形网格与非规则观测点。
- **vs Busbridge et al. (2025)**：该蒸馏缩放定律工作在脚注中曾将同款未绑定外层指数形式用作监督基线，但未做受控对比或交互分析；本文则将 $N$–$D$ 耦合作为核心问题，补齐了混合偏导证据、系统外推评测与 L 形低算力采样方案。

## 评分
- 新颖性: ⭐⭐⭐⭐ 仅凭一个外层耦合指数就干净统一了 Chinchilla 与 Kaplan 两大范式，并由此自然引出 L 形稀疏采样。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 个不同规模与配方的预训练网格、5 折多维外推、等比例算力外推以及无模型微分验证，分析极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 从几何直觉、数学推导到实证验证层层递进，对参数退化与超参敏感性的讨论坦诚克制。
- 价值: ⭐⭐⭐⭐⭐ 几乎零迁移成本即可替换现有 Chinchilla 拟合脚本，L 形采样更能直接为预训练研发节省一个数量级的探索算力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](../../ICLR2026/llm_pretraining/llm-jepa_large_language_models_meet_joint_embedding_predictive_architectures.md)
- [\[ICLR 2027\] Small-Scale Experiments: Are We There Yet?](small-scale_experiments_are_we_there_yet.md)
- [\[ICLR 2027\] Scaling Laws for Looped Mixture of Experts](scaling_laws_for_looped_mixture_of_experts.md)
- [\[ICLR 2027\] Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)
- [\[ICLR 2027\] Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width](hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi.md)

</div>

<!-- RELATED:END -->
