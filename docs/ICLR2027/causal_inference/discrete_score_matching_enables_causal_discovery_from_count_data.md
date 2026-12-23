---
title: >-
  [论文解读] Discrete Score Matching Enables Causal Discovery from Count Data
description: >-
  [ICLR 2027][因果推理][因果发现] 本文提出条件曲率分数（CCS）与非对角曲率分数（OCS）来统一刻画并识别无需预设分布族的非线性半参数 GLM 因果图，并基于离散扩散与边际分数投影构建 DISCO 算法，在泊松、负二项、二项及混合分布计数数据上实现高精度 DAG 恢复，且单卡可扩展至 1,000 个节点（$d=1000$ 时中位 $F_1=0.769$，耗时 57.4 分钟）。
tags:
  - "ICLR 2027"
  - "因果推理"
  - "因果发现"
  - "离散分数匹配"
  - "计数数据"
  - "半参数广义线性模型"
  - "离散扩散模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Discrete Score Matching Enables Causal Discovery from Count Data

**会议**: ICLR 2027  
**arXiv**: [2609.39326](https://arxiv.org/abs/2609.39326)  
**OpenReview**: [https://openreview.net/forum?id=5zpTIz2Lly](https://openreview.net/forum?id=5zpTIz2Lly)  
**领域**: 因果推理  
**关键词**: 因果发现, 离散分数匹配, 计数数据, 半参数广义线性模型, 离散扩散模型  
**网页版**: [https://papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/](https://papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/)  

## 一句话总结
本文提出条件曲率分数（CCS）与非对角曲率分数（OCS）来统一刻画并识别无需预设分布族的非线性半参数 GLM 因果图，并基于离散扩散与边际分数投影构建 DISCO 算法，在泊松、负二项、二项及混合分布计数数据上实现高精度 DAG 恢复，且单卡可扩展至 1,000 个节点（$d=1000$ 时中位 $F_1=0.769$，耗时 57.4 分钟）。

## 研究背景与动机
RNA-seq 基因表达计数、生态物种丰度调查以及文本词频等现实因果发现任务天然是计数型的，且同一系统内部往往混合了多种离散分布族（例如测序分析中基因表达服从负二项分布而等位基因计数服从二项分布，生态调查则常混合泊松与过离散负二项分布）。在连续数据上，以 SCORE、DiffAN 和 DAS 为代表的基于分数匹配（score matching）的排序类因果发现方法凭借良好的可扩展性表现出色，但将其推广到计数数据却面临两重障碍：一方面，离散概率质量函数不存在连续导数；另一方面，即便引入 Concrete Score Matching 并用二阶有限差分替换导数，SCORE 所依赖的「汇点（sink）具有恒定曲率」判据依然失效——即使在没有子节点的汇点处，节点自身的条件分布族也会产生随节点取值 $X_j$ 变化的曲率，作者将其称为自身因子曲率（own-factor curvature）。

现有计数型 DAG 因果发现方法（如基于过离散度排序的 ODS、MRS 以及条件参数因果模型）虽然能够保证可识别性，但都强依赖预先指定每个节点的条件分布族及其方差结构（例如假设泊松或已知二次方差函数 QVF 参数）。一旦真实数据包含未知或混合分布族，预设分布族的误设会直接破坏拓扑排序与父节点恢复的可靠性。如何在不预设分布族、连接函数和参数形式的前提下，将分数匹配因果发现的理论与可扩展算法推广到计数数据，成为该领域的核心矛盾。

本文的切入角度是重新审视汇点曲率的结构：汇点的对数密度二阶曲率虽不必是常数，但只要固定该节点自身取值 $X_j$，其剩余条件方差就必然为零，而非汇点则会因非线性子节点机制产生额外的条件曲率波动。**核心 idea：将 SCORE 的恒定曲率判据推广为按节点取值条件化的条件曲率分数（CCS）用于因果排序，并引入非对角曲率分数（OCS）用于父节点恢复；从零 CCS 条件自然推导出无需预设分布族的半参数 GLM DAG 可识别模型类，并利用基于分数熵的离散扩散与摊销式边际分数投影构建 DISCO 算法，实现不依赖分布族先验的大规模计数 DAG 恢复。**

## 方法详解

### 整体框架
DISCO 面向计数型观测数据，输入为 $n$ 条 $d$ 维计数样本，输出为估计的有向无环图 $\widehat{G}$。整个流程采用交叉拟合（cross-fitting）框架，先通过秩变换将各变量映射到统一整数网格，再用离散扩散模型一次性估计联合 Concrete Score 并通过掩码条件投影网络摊销学习任意剩余节点集的边际 Concrete Score，最后依次利用条件曲率分数（CCS）递归剥离汇点恢复因果序，再利用非对角曲率分数（OCS）直接筛选父节点。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：n×d 计数观测数据"] --> B["秩变换预处理<br/>映射至经验秩网格并保持单调不变性"]
    B --> C["联合 Concrete Score 离散扩散估计<br/>SEDD 去噪分数熵学习相邻转移概率比"]
    C --> D["摊销式边际 Concrete Score 投影<br/>单掩码网络预测任意子集 R 的边际分数"]
    D --> E["条件曲率分数（CCS）因果排序<br/>按节点取值分组算曲率方差并递归删汇点"]
    E --> F["非对角曲率分数（OCS）父节点恢复<br/>单次前移批次批量评估前驱边并跨折筛选"]
    F --> G["输出：恢复的计数因果图 Ĝ"]
```

### 关键设计

**1. 秩变换预处理：消除单调尺度差异并建立统一网格**

在计数数据上，直接对原始取值做相邻差分会受到变量尺度或单调非线性变换（如对数变换、平方变换）的影响，进而改变有限差分曲率。DISCO 在训练集划分上先为每个变量拟合经验秩变换 $\widehat{T}_j$，将观测到的不同取值按升序依次映射为连续整数秩 $\{0,\dots,K_j\}$；评估折中的越界值按端点裁剪，落在两相邻训练值之间的取值按顺序归入对应秩（首个内部间隙固定为秩 1 以保留最小值独立状态）。这一预处理在算法层面保证了当使用 OCS 选父节点且固定随机种子时，DISCO 对每个变量的任意严格单调递增变换完全不变（Proposition 12）。

**2. 联合 Concrete Score 离散扩散估计：将连续分数匹配推广至离散相邻转移**

由于计数数据缺乏梯度，DISCO 使用 Concrete Score $s_{j,y}^R(x_R) := p_R(x_R^{j\to y})/p_R(x_R)$ 刻画单坐标偏移的概率比，并在全集 $R=V$ 上训练一个联合分数网络 $s_\theta(x;\sigma)$。前向加噪过程在公共网格 $\{0,\dots,K\}$（$K=\max_j K_j$）上采用反射生灭（reflecting birth–death）连续时间马尔可夫链核，仅允许坐标向相邻状态 $y = x_j \pm 1$ 跃迁。网络通过 SEDD 的去噪分数熵目标（denoising score-entropy）在几何噪声调度下进行训练；理论上，该目标的唯一总体极小值正是加噪分布的真实 Concrete Score，且当噪声水平 $\sigma \downarrow 0$ 时逐点收敛到真实数据分布的 Concrete Score。

**3. 摊销式边际 Concrete Score 投影：免重训获取任意剩余子集的边际分数**

在逐个移除汇点恢复因果序的过程中，每一步都需要计算剩余节点子集 $R \subseteq V$ 的边际分布 $P_R$ 对应的 Concrete Score，而直接截断联合分数并不能得到边际分数。作者证明了边际化恒等式（Proposition 10）：

$$s_{j,y}^{R}(x_R) = \mathbb{E}\!\left[s_{j,y}^{V}(X_V) \mid X_R = x_R\right]$$

基于这一条件期望关系，DISCO 无需在每次删除节点后重新训练扩散模型，而是将冻结的联合网络预测作为回归目标，以掩码后的状态和子集指示 $R$ 为输入，训练单一的掩码条件投影网络 $\widehat{s}_{\theta,\phi}^R(x_R;\sigma)$。训练时随机采样不同规模的剩余子集（并以 0.2 概率采样全集 $V$），采用与联合网络同结构的 MLP 学习相对于基准预测的对数修正项，从而将 $O(d)$ 次重训摊销为单次投影训练。

**4. 条件曲率分数（CCS）因果排序：剥离自身因子曲率以识别半参数 GLM 汇点**

为了克服计数分布族的自身因子曲率使 SCORE 恒定曲率判据失效的问题，本文定义统一算子 $\mathcal{D}_j$（连续变量为偏导，计数变量为前向差分），并提出对数密度二阶对角曲率 $H_{j,R} = \mathcal{D}_j^2 \log p_R$ 的条件曲率分数（CCS）：

$$S_j(R) = \mathbb{E}\!\left[\operatorname{Var}\!\left\{H_{j,R}(X_R) \mid X_j\right\}\right]$$

在二元情形下，定理 5 证明 $S_Y = 0$ 当且仅当条件分布 $p(y\mid x)$ 具有半参数 GLM 形式 $b_Y(y)\exp\{y\eta(x) - A_Y(\eta(x))\}$，其中基函数 $b_Y$ 和分布族无需预先指定；定理 6 进一步证明在正则条件下，因果方向 $X\to Y$ 可识别当且仅当规范参数函数 $\eta(x)$ 非线性。推及多元非线性半参数 GLM DAG（定理 8），对任意祖先剩余集 $R$，节点 $j$ 的曲率可分解为仅依赖 $X_j$ 的自身因子曲率 $\kappa_j(X_j)$ 与来自子节点的残差曲率 $\psi_{j,R}(X_R)$；按 $X_j$ 条件化后 $\kappa_j(X_j)$ 变为确定量，故 $j$ 是子图 $G_R$ 的汇点当且仅当 $S_j(R)=0$。实现中，DISCO 在近零噪声水平集合 $\mathcal{G}_\sigma$ 上用投影网络对数分数的差分构造 $\widehat{H}_{j,R}$，按 $X_j$ 的秩水平分组计算样本量加权的组内方差得到 $\widehat{S}_j(R)$，并递归移除最小值对应节点作为当前汇点。

**5. 非对角曲率分数（OCS）父节点恢复：复用分数网络实现 $O(d^2)$ 可扩展剪枝**

得到因果序 $\widehat{\pi}$ 后，对每个目标节点 $i$ 及其所有前驱组成的祖先集 $\widehat{R}_i = \{i\}\cup \mathrm{Pred}_{\widehat{\pi}}(i)$，节点 $i$ 必为子图 $G_{\widehat{R}_i}$ 的汇点。本文证明非对角曲率 $H_{ij,\widehat{R}_i} = \mathcal{D}_i\mathcal{D}_j \log p_{\widehat{R}_i}$ 满足：当 $j\in \mathrm{Pa}_G(i)$ 时等于 $\mathcal{D}_j \eta_i$，否则恒为 0；因此只要父节点效应非常数（甚至不必非线性），非对角曲率分数 $\mathrm{OCS}_{j\to i} = \mathbb{E}[|H_{ij,\widehat{R}_i}(X_{\widehat{R}_i})|] > 0$ 即精确刻画真实父边。利用差分可交换性 $H_{ij,\widehat{R}_i} = H_{ji,\widehat{R}_i}$，DISCO 只需将每个目标节点 $i$ 的坐标前移一步并做一次批量前向推理，即可同时算出所有前驱 $j$ 的 $\widehat{\mathrm{OCS}}_{j\to i}^{(b)}$，无需额外拟合回归或条件独立性检验。为消除有限样本噪声基线，算法在每个评估折内对候选前驱的 OCS 做中位数/四分位距稳健标准化得到 $Z_{j\to i}^{(b)}$，最终保留在至少 $\pi_{\min}$ 比例的折中超过阈值 $\tau_Z$（默认 $\tau_Z=2,\pi_{\min}=1$）的边。整体复杂度为 $O(nd + d^2)$。

### 损失函数 / 训练策略
联合 Concrete Score 网络与边际投影网络均为 4 层隐藏层、宽度 512、采用 SiLU 激活（无归一化与 Dropout）的 MLP，输入特征为标准化后的 $[x/K^\vee, \log(1+x)/\log(1+K^\vee)]$ 并拼接 $\log \sigma$。联合网络使用 SEDD 去噪分数熵损失 $\mathcal{L}_{\mathrm{DSE}}(\theta)$（几何噪声范围 $\sigma \in [10^{-3}, 3]$，乘以 $\dot{\sigma}(t)$ 权重），最多训练 800 轮（Adam，批大小 512，学习率 $10^{-3}$ 余弦退火至 $10^{-5}$，带 10% 内部验证早停）；投影网络使用同样基于分数熵的回归损失（不乘 $\dot{\sigma}(t)$，额外叠加权重为 1 的全集 $R=V$ 损失），训练 800 轮（学习率 $1.5\times 10^{-3}$ 余弦退火至 $3\times 10^{-5}$）。全流程采用 $B=3$ 折交叉拟合，评估时在 $[10^{-3}, 5\times 10^{-3}]$ 的 5 个几何间隔近零噪声水平上取平均，分组方差要求每组至少 $n_{\min}=2$ 个样本。

## 实验关键数据

### 主实验
在泊松 DAG 可扩展性基准（$n=5000$，ER3 图，240 分钟超时限制，报告中位数）上，DISCO 在所有图规模下均取得最高 $F_1$ 与排序准确率 $A_{\mathrm{top}}$，并且是唯一在 1,000 节点上未超时的方法：

| 方法 | $d=100$ $F_1$ / 耗时(min) | $d=200$ $F_1$ / 耗时(min) | $d=500$ $F_1$ / 耗时(min) | $d=1000$ $F_1$ / 耗时(min) |
|------|---------------------------|---------------------------|---------------------------|----------------------------|
| **DISCO** | **0.915** / 2.7 | **0.835** / 3.5 | **0.769** / 10.8 | **0.769** / 57.4 |
| ODS (Oracle) | 0.725 / 12.5 | 0.713 / 37.0 | 0.729 / 204.7 | Timeout |
| MRS | 0.786 / 3.5 | 0.763 / 10.8 | 0.742 / 96.3 | Timeout |
| NOTEARS-MLP | 0.467 / 174.1 | Timeout | Timeout | Timeout |
| DiffAN | Timeout | Timeout | Timeout | Timeout |

注：对应 $d=100,200,500,1000$ 时，DISCO 的中位排序准确率 $A_{\mathrm{top}}$ 分别为 0.937、0.902、0.914 和 0.908，显著高于 ODS (Oracle)（0.819 / 0.816 / 0.811）和 MRS（0.797 / 0.779 / 0.790）。

在真实 MLB（Lahman 2019–2025 击球计数数据，$d=17, n=1400$，q4 分位数表示）上，以 7 条领域先验包含/统计关系 $\mathcal{R}_7$ 评估排序一致性 $A_{\mathrm{top}}$：无需指定分布族的 DISCO 达到 **0.905**（在扩展 17 条关系 $\mathcal{R}_{17}$ 上为 0.843），而需要指定分布族的 ODS 在 Poi / NB / Bin 三种设定下仅取得 0.429 / 0.333 / 0.429。此外，在超出三种常规计数族的 COM–Poisson 基准（$d=50, n=5000$）上，DISCO 在 $\nu=0.5, 1, 2$ 下均保持高排序精度（$A_{\mathrm{top}}$ 分别为 0.934、0.928、0.920，$F_1$ 为 0.853、0.877、0.873）。

### 消融实验
在 $d=50, n=5000$ 下，保持相同拟合网络，对比本文条件曲率分数（CCS）与 SCORE 风格的恒定曲率判据（Constant），以及在相同 DISCO 估计序下对比三种父节点选择器（OCS、CAM、PCM-GAM）：

| 配置 / 对比维度 | Poi | NB | Bin | 说明 |
|-----------------|-----|----|-----|------|
| 汇点识别准确率 — Constant (%) | 68.3 | 73.3 | 80.0 | 恒定曲率判据受自身因子曲率干扰 |
| 汇点识别准确率 — **CCS (%)** | **81.7** (+13.3) | **93.3** (+20.0) | **83.3** (+3.3) | 条件化显著提升汇点识别率 |
| 完整 DAG $F_1$ — Constant | 0.883 ± 0.037 | 0.763 ± 0.070 | **0.884 ± 0.027** | 二项分布下恒定曲率略占优 |
| 完整 DAG $F_1$ — **CCS** | **0.892 ± 0.034** | **0.792 ± 0.066** | 0.877 ± 0.031 | Poi 与 NB 的 $F_1$ 与 SHD 均改善 |
| 父节点选择 $F_1$（给定估计序）— **OCS** | **0.858** | 0.751 | 0.828 | 无需额外回归，Poi 最优且速度最快 |
| 父节点选择 $F_1$（给定估计序）— CAM | 0.850 | **0.823** | **0.898** | NB 与 Bin 精度更高但计算开销更大 |
| 父节点选择 $F_1$（给定估计序）— PCM-GAM | 0.712 | 0.703 | 0.738 | 条件均值独立性检验在此设定下较弱 |

另外，在 $d=50, n=5000$ 的泊松数据上验证单调变换不变性：加入秩变换的 DISCO 在原始计数、$\log(1+x)$、Anscombe 变换和 $x^2+x$ 下中位 $F_1$ 始终恒定为 **0.894**（$A_{\mathrm{top}}=0.922$）；去掉秩变换（DISCO-NoRank）后，在 $x^2+x$ 下 $F_1$ 从 0.899 骤降至 0.301。在投影方式消融中，摊销式投影（Amortized）比逐阶段重训（Stagewise direct / recursive）耗时减少约 5.5 倍（~93 秒 vs ~512–545 秒），同时在三种分布族上均取得持平或更高的 $A_{\mathrm{top}}$ 与 $F_1$。

### 关键发现
- **自身因子曲率是计数数据上恒定曲率判据失效的根源**：当负二项参数 $r=1$（几何分布，自身因子曲率为 0）时，ODS (Oracle) 依然最强且 CCS 因估计条件方差存在一定有限样本效率代价；但在 $r=6$ 或混合分布（NB $\to$ Bin $\to$ Poi）下，汇点曲率非常数导致 DiffAN 随样本量增大也无一致提升，而 DISCO 在大样本下显著领先包括 Oracle 在内的基线。
- **OCS 与 CAM 存在精度-速度权衡**：在真实因果序下 CAM 的父节点 $F_1$ 接近完美（0.959–0.993），但在估计序下差距明显缩小且 Poi 上 OCS 反超；同时 OCS 将整体复杂度压至 $O(nd+d^2)$，使千节点规模成为可能。对 OCS 阈值做灵敏度分析发现，在固定 3 折一致下将 $\tau_Z$ 从 2 降至 1 或放宽为 2/3 折一致，可在三个分布族上进一步提升 $F_1$（如 NB 从 0.797 升至 0.870）。
- **连续数据同样受益于 CCS**：将 CCS 与边际投影嫁接到 DiffAN 的连续版 DISCO-Cont 在非高斯 Gamma 分布（$d=30, n=5000$）上显著优于 DiffAN（ER1 上 $A_{\mathrm{top}}$ 从 0.540 升至 0.640，ER3 上从 0.657 升至 0.718），验证了该模型类严格包含非线性高斯 ANM。

## 亮点与洞察
- **从判据反推模型类的优雅理论闭环**：作者并非先假设一个复杂的计数 SEM 再凑算法，而是直接把 SCORE 的 $\operatorname{Var}[H_j]=0$ 推广为 $\mathbb{E}[\operatorname{Var}(H_j\mid X_j)]=0$，再证明「零 CCS $\Leftrightarrow$ 半参数 GLM 条件形式」且「$\eta$ 非线性 $\Leftrightarrow$ 二元可识别」，以极简形式统一了连续与离散两类数据。
- **基于条件期望恒等式的摊销边际分数投影**：利用 $s_{j,y}^R(x_R)=\mathbb{E}[s_{j,y}^V(X_V)\mid X_R=x_R]$ 将联合 Concrete Score 投影到任意子集，既避免了对每个子集重训扩散模型的 $O(d)$ 倍开销，实证上还因为正则化效应比逐阶段微调更准更快。
- **差分可交换性带来的批量非对角曲率计算**：通过 $H_{ij,\widehat{R}_i} = H_{ji,\widehat{R}_i}$ 只需将目标节点 $i$ 偏移一步就能一次性读出所有前驱的 OCS，将原本需要 $O(d^2)$ 次网络前向传播的父节点评估压缩到 $O(d)$ 批次，这一技巧可直接迁移至其他基于离散分数或扩散模型的图结构学习任务。

## 局限与展望
- **端到端理论一致性尚未完全打通**：定理 11 依赖曲率估计误差的高层假设（Assumption 15）与确定性原始 OCS 阈值；从有限噪声离散扩散训练、摊销边际投影到稳健 Z-score 跨折投票规则的端到端统计收敛率与有限样本误差控制仍是开放问题。
- **模型假设边界与离散支持限制**：半参数 GLM DAG 要求条件分布的基函数 $b_j$ 和支撑集不随父节点变化（排除了父依赖的过离散参数 $r$ 或像棒球统计中“安打数不超过打数”这类父依赖可行域），且每个计数变量至少需要 3 个支撑水平（二值变量不适用）。
- **有限样本下的高基数计数稀疏性**：真实 Lahman 原始计数数据上直接使用可容许差分时，$A_{\mathrm{top}}$ 跌至 0.000，必须先做分位数压缩（如 q4/q6/q8）才能为每个秩水平凑足样本估计组内方差；未来可探索结合平滑条件方差估计或核加权分组以直接处理高基数稀疏计数。

## 相关工作与启发
- **vs SCORE / DiffAN / DAS（Rolland et al., 2022; Sanchez et al., 2023; Montagna et al., 2023a）**：它们在连续非线性高斯 ANM 下利用恒定对角曲率排序及非对角 Hessian 选父；本文通过条件化曲率与离散 Concrete Score 将其推广到无需预设分布族的计数与非高斯连续半参数 GLM DAG，在理论上严格包含非线性高斯 ANM。
- **vs ODS / MRS（Park & Raskutti, 2018; Park & Park, 2019a）**：它们依赖预设的泊松、QVF 或超几何分布族及其方差函数参数来建立可识别性；DISCO 完全摆脱分布族与连接函数先验，在混合分布族和未知分布族（如 COM–Poisson）上更具鲁棒性，且单卡可扩展至 $d=1000$。
- **vs 广义分数匹配离散因果发现（Vo et al., 2026）**：后者基于边缘化广义分数并在节点间条件随机性非递减的假设下排序；本文采用离散扩散（SEDD）估计 Concrete Score，在半参数 GLM 规范参数非线性假设下建立完整的 DAG 可识别性，无需跨节点条件随机性排序假设。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将恒定曲率推广为条件曲率并反推出无需预设分布族的半参数 GLM 可识别类，理论简洁且与离散扩散结合巧妙。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖多分布族、混合分布、COM–Poisson、连续 Gamma、单调变换不变性、千节点扩展性、投影/剪枝消融及真实 MLB 诊断。
- 写作质量: ⭐⭐⭐⭐⭐ 符号体系在连续与离散情形下高度统一，定理动机、直觉与附录实现细节交代清晰诚实（对局限与边界效应不回避）。
- 价值: ⭐⭐⭐⭐⭐ 填补了分数匹配因果发现在计数数据上的关键空白，为生信、生态等混合计数场景提供了高扩展性的无族先验工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Differentiable Structure Learning and Causal Discovery for General Binary Data](../../NeurIPS2025/causal_inference/differentiable_structure_learning_and_causal_discovery_for_general_binary_data.md)
- [\[ICLR 2027\] CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery](caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery.md)
- [\[ICLR 2027\] CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists](causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien.md)
- [\[ICLR 2026\] Independence Test for Linear Non-Gaussian Data and Applications in Causal Discovery](../../ICLR2026/causal_inference/independence_test_for_linear_non-gaussian_data_and_applications_in_causal_discov.md)
- [\[ICLR 2026\] Influence without Confounding: Causal Discovery from Temporal Data with Long-term Carry-over Effects](../../ICLR2026/causal_inference/influence_without_confounding_causal_discovery_from_temporal_data_with_long-term.md)

</div>

<!-- RELATED:END -->
