---
title: >-
  [论文解读] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference
description: >-
  [ICLR 2027][计算生物][单细胞轨迹推断] 本文提出 Finsler Flow Matching (FFM)，从单细胞马尔可夫转移矩阵的一阶与二阶局部矩构造受 Freidlin-Wentzell 最小作用量启发的 Randers 几何，进而指导神经测地线插值、非对称最优传输耦合与各向异性随机流匹配，在合成鞍面及胰腺/器官类分化基准上显著提升了缺失中间细胞群的恢复精度。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "单细胞轨迹推断"
  - "Finsler 几何"
  - "流匹配"
  - "最优传输"
  - "马尔可夫转移核"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference

**会议**: ICLR 2027  
**arXiv**: [2610.11318](https://arxiv.org/abs/2610.11318)  
**OpenReview**: [https://openreview.net/forum?id=CvdXzwOP6G](https://openreview.net/forum?id=CvdXzwOP6G)  
**代码**: [https://github.com/mlbelab/FinslerFlowMatching](https://github.com/mlbelab/FinslerFlowMatching)  
**领域**: 计算生物  
**关键词**: 单细胞轨迹推断, Finsler 几何, 流匹配, 最优传输, 马尔可夫转移核  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/](https://papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/)  

## 一句话总结
本文提出 Finsler Flow Matching (FFM)，从单细胞马尔可夫转移矩阵的一阶与二阶局部矩构造受 Freidlin-Wentzell 最小作用量启发的 Randers 几何，进而指导神经测地线插值、非对称最优传输耦合与各向异性随机流匹配，在合成鞍面及胰腺/器官类分化基准上显著提升了缺失中间细胞群的恢复精度。

## 研究背景与动机
单细胞测序能够在一次横截面实验中以高分辨率刻画细胞状态的连续谱，但测序本身具有破坏性，无法跨时间连续追踪同一个细胞，导致仅凭单次快照数据无法唯一确定细胞状态演化的连续动力学。为补充方向性信息，研究者发展了 RNA velocity、谱系追踪（lineage tracing）、代谢标记以及多时间点采样等手段；尽管实验与计算来源各异，这些动力学线索通常都可以统一表示为观测细胞之间的马尔可夫转移矩阵（如 CellRank 所构建的转移核）。然而，离散马尔可夫图只定义了有限观测节点之间的转移概率，无法直接描述系统在连续状态空间中（尤其是观测细胞之间或未观测区域）的演化轨迹。

另一方面，基于最优传输（OT）、流匹配（Flow Matching）与 Schrödinger Bridge 的连续生成模型能够直接学习群体分布之间的连续动力学，但在利用局部动力学先验方面存在明显短板。纯边际传输方法（如 OT-CFM）只匹配起点和终点分布；Metric Flow Matching (MFM) 引入了数据依赖的黎曼度量以捕捉流形上的各向异性，但黎曼度量天然对称（正反向代价相同），无法表达发育分化的方向偏好；Curly Flow Matching (Curly-FM) 虽然通过非零漂移参考过程引入了 RNA velocity 方向性，但每个状态只接受单一速度向量，丢弃了局部转移分布的二阶协方差结构，在噪声较大或高维流形上容易偏离真实的可达通道。

本文的切入角度是把离散的细胞-细胞马尔可夫转移核作为多源生物学先验的统一接口，同时提取其一阶矩（净转移方向）和二阶矩（各向异性可达性），在连续空间中恢复底层的有向几何结构。**核心 idea：受小噪声扩散的 Freidlin-Wentzell 最小作用量理论启发，将马尔可夫转移核的一、二阶局部矩转化为光滑的 Randers 型 Finsler 度量，据此学习有向测地线插值、求解 Finsler 最优传输耦合，并在各向异性条件高斯路径上通过无仿真流匹配与分数匹配蒸馏出连续随机动力学。**

## 方法详解

### 整体框架
FFM 的输入是观测细胞集合、源/目标子群体样本以及行随机的细胞-细胞马尔可夫转移矩阵 $P$，输出是能够将源分布连续传输到目标分布的确定性 ODE 或几何感知随机 SDE。整个流程串行分为四个阶段：首先从 $P$ 提取每个观测点的一阶和二阶空间位移矩并通过核平滑延拓到连续空间，构造正则化的 Randers 型 Finsler 度量 $F_P$；接着用神经网络参数化带边界约束的路径插值器，通过最小化 Finsler 能量近似任意起终点之间的有向测地线；然后用学得的测地线能量作为传输代价矩阵，通过 Sinkhorn 迭代求解熵正则化 Finsler 最优传输耦合；最后围绕测地线构造协方差由局部二阶矩决定的条件高斯桥，利用无仿真的条件流匹配（CFM）与条件分数匹配（CSM）联合训练边际向量场与分数网络。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：细胞状态 + 源/目标分布<br/>+ 马尔可夫转移矩阵 P"] --> B["转移核驱动的 Randers 度量构造<br/>提取一/二阶矩并核平滑延拓"]
    B --> C["神经 Finsler 测地线学习<br/>最小化能量泛函近似有向测地线"]
    C --> D["Finsler 最优传输耦合<br/>测地线积分代价 + Sinkhorn 求解"]
    D --> E["各向异性随机流与分数匹配<br/>条件高斯桥蒸馏连续 ODE / SDE"]
    E --> F["输出：连续单细胞分化轨迹<br/>与中间状态分布"]
```

### 关键设计

**1. 转移核驱动的 Randers 度量构造：用一、二阶局部矩同时编码方向偏好与流形可达性**

已有几何流匹配方法要么只用对称的黎曼度量忽略发育方向，要么只用单点速度向量忽略转移通道的各向异性宽度。FFM 直接在观测细胞上计算转移矩阵 $P$ 的一阶空间矩 $m(x_i) = \sum_j P_{ij}(x_j - x_i)$ 和二阶空间矩 $C(x_i) = \sum_j P_{ij}(x_j - x_i)(x_j - x_i)^\top$，其中一阶矩刻画净偏好位移方向，二阶矩刻画数据流形上高转移概率支撑的局部各向异性方向。为了让度量在连续路径上处处可微且保持半正定性，作者对这两个矩场做归一化非负核平滑延拓，并加上岭正则化项 $C_\rho(x) = C(x) + \rho I$ 保证严格正定。

在假设转移矩阵离散化了一个底层 Itô 扩散过程时，作者证明了一、二阶矩在时间尺度缩放下分别一致收敛于扩散过程的漂移项和扩散矩阵，并由 Freidlin-Wentzell 几何最小作用量推导出正则化的 Randers 型 Finsler 度量：

$$F_P(x, v) = \sqrt{v^\top C_\rho(x)^{-1} v} \sqrt{m(x)^\top C_\rho(x)^{-1} m(x) + \lambda^2} - v^\top C_\rho(x)^{-1} m(x)$$

其中第一项惩罚偏离高转移支撑区域的法向移动，末尾的线性内积项降低顺着一阶矩方向移动的代价、抬高逆向移动的代价，而中间的校准因子保证两项处于同一量纲且 $\lambda > 0$ 严格满足 Randers 度量的容许性条件（$\|\beta\|_{G^{-1}} < 1$）。理论分析（Proposition 8 与 Theorem 18）进一步表明，该度量下的极小测地线会被约束在高概率转移路径的邻域内，并在小噪声极限下收敛至底层扩散过程的最大似然转移曲线。此外，MFM 使用的对称 LAND 度量可视为省略一阶矩时的对角特例。

**2. 神经 Finsler 测地线学习：无仿真近似非对称有向最短路径**

高维空间中直接求解 Finsler 欧拉-拉格朗日方程计算开销极大，因此 FFM 沿用 MFM 的边界修正参数化形式，将连接任意起终点 $(x_0, x_1)$ 的候选曲线写成线性插值加上神经网络偏置：$x_{t,\eta}(x_0, x_1) = (1-t)x_0 + t x_1 + t(1-t)\varphi_\eta(t, x_0, x_1)$。因子 $t(1-t)$ 自动保证了 $t=0$ 和 $t=1$ 处的精确边界条件，曲线的时间导数 $\dot{x}_{t,\eta}$ 可直接解析求得。

由于 Finsler 能量泛函的极小值恰好是常速参数化的 Finsler 测地线，模型只需在独立采样的起终点对和均匀时间 $t \sim \mathcal{U}[0,1]$ 上最小化期望 Finsler 能量 $\mathbb{E}[F_P(x_{t,\eta}, \dot{x}_{t,\eta})^2]$。相比固定时间步的 Curly-FM 速度残差目标，该能量泛函源自参数化无关的几何 Freidlin-Wentzell 作用量，不需要预先指定外部转移总时长，也能自然适应不同长度和弯曲程度的细胞分化路径。

**3. Finsler 最优传输耦合：让源-目标细胞配对服从有向动力学代价**

在跨时间点或缺失中间群体的单细胞数据中，起终点之间的欧氏距离往往与真实的生物学分化路径不符，直接做欧氏最优传输容易产生跨分支的错误配对。FFM 利用上一阶段收敛的神经测地线插值器，沿曲线用数值求积（默认 8 个求积点）估算每对源、目标样本之间的平方测地线距离 $c_{\eta^*}(x_0, x_1) = \int_0^1 F_P(x_{t,\eta^*}, \dot{x}_{t,\eta^*})^2 \,\mathrm{d}t$，以此构造非对称代价矩阵。

随后，作者在该代价矩阵上求解熵正则化静态最优传输问题，利用 Sinkhorn 迭代高效得到耦合分布 $\pi_\varepsilon^*$（默认熵正则权重为代价中位数的 $0.1$ 倍）。这样得到的起终点配对既尊重细胞群的边际分布，又优先沿着转移核支持的有向低代价通道连接，在分岔场景下能有效减少跨分支错配。

**4. 各向异性随机流与分数匹配：用二阶矩塑造条件高斯桥与推理扩散几何**

非布朗参考过程的精确 Schrödinger Bridge 条件桥通常既非高斯也无闭式解。受 Föllmer 分解启发，FFM 将耦合采样的每对起终点沿其学得的确定性测地线 $\mu_t = x_{t,\eta^*}(x_0, x_1)$ 展开，并用局部正则化二阶矩 $C_{\rho,t} = C_\rho(\mu_t)$ 构造闭式各向异性高斯条件路径 $p_t(x \mid x_0, x_1) = \mathcal{N}(x; \mu_t, \sigma^2 t(1-t) C_{\rho,t})$。在确定性测地线点 $\mu_t$ 而非随机状态 $x$ 处评估协方差，使采样保持闭式且噪音优先沿转移核允许的流形切向注入。

作者在 Proposition 21 中推导出精确生成该高斯路径的条件概率流向量场：

$$u_t(x \mid x_0, x_1) = \dot{\mu}_t + \frac{1-2t}{2t(1-t)}(x - \mu_t) + \frac{1}{2}\dot{C}_{\rho,t} C_{\rho,t}^{-1}(x - \mu_t)$$

配合闭式条件分数 $s_t(x \mid x_0, x_1) = -(\sigma^2 t(1-t))^{-1} C_{\rho,t}^{-1}(x - \mu_t)$，模型通过无仿真的 $[\text{SF}]^2\text{M}$ 目标联合训练边际流网络 $\tilde{v}_\theta$ 和分数网络 $s_\psi$。推理时，既可直接积分确定性 ODE $\mathrm{d}X_t = v_\theta(t, X_t)\,\mathrm{d}t$，也可以引入各向异性扩散系数 $g(t) C_\rho(x)^{1/2}$ 积分带散度修正项 $\frac{1}{2}g(t)^2 \operatorname{div}(C_\rho(x))$ 的随机 SDE，在保持相同边际分布 $p_t$ 的前提下生成具有几何感知随机性的单细胞轨迹。

### 损失函数 / 训练策略
所有对比方法均采用统一的 4 层、宽度 64、SiLU 激活且带 32 维正弦时间嵌入的 MLP 架构，使用 Adam 优化器（学习率 $2 \times 10^{-3}$，批大小 256，梯度裁剪阈值 5）。训练分阶段执行：先训练测地线插值网络 2,500 步（最小化 $\mathcal{L}_{\text{geo}}$）；固定插值器并计算 Sinkhorn 耦合后，训练确定性流网络 1,500 步（最小化 $\mathcal{L}_{\text{CFM}}$）；若启用随机版本，则在复用相同测地线和耦合的基础上，额外联合训练流与分数网络 1,500 步（$\mathcal{L}_{[\text{SF}]^2\text{M}} = \mathcal{L}_{\text{CFM}} + \mathcal{L}_{\text{CSM}}$）。超参数（包括正则化系数 $\rho$ 和 $\lambda$）均在独立的 15% 验证集上按中点与终点 $W_2$ 的均值选取。

## 实验关键数据

### 主实验
作者在合成鞍面（Sheet，4,000 点）、小鼠胰腺内分泌分化（Pancreas，3,696 细胞，RNA velocity 转移核）、人类后脑类器官谱系追踪（iTracer，2,901 细胞，多模态转移核）、小鼠红系分化（Erythroid，9,815 细胞）以及合成二分岔（ForkSheet，3,000 点）上评估隐藏中间细胞群的恢复效果，核心指标为中点欧氏 Wasserstein-2 距离 $W_2(1/2)$（越低越好）。

| 基准与维度 | OT-CFM | MFM (LAND) | Curly-FM | FFM (确定性) | FFM (随机) | 相对最佳基线提升 |
|---|---|---|---|---|---|---|
| Sheet ($d=3$, mid $W_2$) | $0.7112 \pm 0.0233$ | $0.6843 \pm 0.0074$ | $0.5221 \pm 0.0016$ | $0.1588 \pm 0.0096$ | **$0.1449 \pm 0.0116$** | 降低 72.2% |
| Pancreas ($d=2$, mid $W_2$) | $1.8062 \pm 0.0197$ | $1.4682 \pm 0.0128$ | **$0.9773 \pm 0.1311$** | $1.6692 \pm 0.0154$ | $1.6957 \pm 0.0305$ | 低于 Curly-FM |
| Pancreas ($d=20$, mid $W_2$) | $12.3484 \pm 0.0485$ | $12.0705 \pm 0.0095$ | $12.2962 \pm 0.0414$ | $10.4319 \pm 0.0896$ | **$10.4036 \pm 0.0279$** | 降低 13.8% |
| Pancreas ($d=50$, mid $W_2$) | $13.5145 \pm 0.0466$ | $12.9526 \pm 0.0605$ | $13.3381 \pm 0.1482$ | $12.5784 \pm 0.0235$ | **$12.5732 \pm 0.0573$** | 降低 2.9% |
| Erythroid ($d=20$, mid $W_2$) | $6.260 \pm 0.066$ | $4.855 \pm 0.054$ | $6.271 \pm 0.058$ | **$4.782 \pm 0.014$** | $4.823 \pm 0.038$ | 降低 1.5% |
| Erythroid ($d=50$, mid $W_2$) | $7.974 \pm 0.016$ | $6.819 \pm 0.058$ | $7.864 \pm 0.025$ | $6.907 \pm 0.025$ | **$6.663 \pm 0.015$** | 降低 2.3% |

在 iTracer 后脑类器官多模态基准上，FFM 通过同一转移核接口融合基因表达、RNA velocity 与谱系条形码/疤痕信息，在所有测试维度均优于 OT-CFM 和 MFM：

| 方法 / 转移核配置 | $d=2$ mid $W_2 \downarrow$ | $d=20$ mid $W_2 \downarrow$ | $d=50$ mid $W_2 \downarrow$ |
|---|---|---|---|
| OT-CFM | $1.3631 \pm 0.0368$ | $15.9054 \pm 0.0804$ | $18.8807 \pm 0.1172$ |
| MFM / LAND | $1.3563 \pm 0.0537$ | $15.0519 \pm 0.2250$ | $18.2036 \pm 0.2663$ |
| FFM (仅表达) | $1.7162 \pm 0.9919$ | $12.8597 \pm 0.1007$ | **$16.6979 \pm 0.3020$** |
| FFM (+ velocity) | **$1.0204 \pm 0.1040$** | $12.7288 \pm 0.1253$ | $16.7371 \pm 0.2566$ |
| FFM (+ lineage) | $1.3074 \pm 0.1083$ | $12.7368 \pm 0.1455$ | $16.7415 \pm 0.2426$ |
| FFM (+ lineage + velocity) | $1.1773 \pm 0.1404$ | **$12.7121 \pm 0.1314$** | $16.9196 \pm 0.2700$ |

### 消融实验
作者在 Sheet（$d=3$）和 Pancreas（$d=20$，五种子均值）上分别验证了度量组件与等量信息目标的贡献：

| 基准与配置 | 关键指标 (mid $W_2 \downarrow$) | 说明 |
|---|---|---|
| Sheet: $G=I$, 无漂移 | $0.7165 \pm 0.0136$ | 退化为欧氏插值，无法贴合窄通道 |
| Sheet: $G=C_\rho^{-1}$, 无漂移 | $0.6672 \pm 0.0160$ | 仅保留二阶各向异性，改善有限 |
| Sheet: $G=I$, 有漂移 | $0.2541 \pm 0.0375$ | 仅保留一阶方向性，误差大幅下降 |
| Sheet: Full FFM ($G=C_\rho^{-1}$, 有漂移) | **$0.1588 \pm 0.0096$** | 方向性与各向异性协同达到最低误差 |
| Pancreas ($d=20$): Graph-drift FM (控制组) | $11.9223 \pm 0.0909$ | 仅用转移核一阶矩作 Curly 式漂移 |
| Pancreas ($d=20$): 各向异性固定时间 FM (Eq. 25) | $11.4344 \pm 0.1067$ | 给 Curly 目标同样喂入一、二阶矩 |
| Pancreas ($d=20$): 仅二阶矩 FFM ($m=0$) | $11.4967 \pm 0.0878$ | 去掉一阶方向矩后的对称黎曼特例 |
| Pancreas ($d=20$): 去掉 1-form 项的 FFM | $11.1183 \pm 0.0774$ | 仅保留校准后的对称项，缺失方向非对称性 |
| Pancreas ($d=20$): Full FFM (ours) | **$10.3960 \pm 0.1396$** | 完整 Randers 几何显著优于同信息控制组 |

### 关键发现
- **方向性与各向异性缺一不可，且几何形式本身带来增益**：Sheet 消融表明去掉方向性误差从 $0.1588$ 暴增至 $0.6672$，去掉各向异性二阶矩也升至 $0.2541$。更关键的是，Pancreas ($d=20$) 的同信息消融显示，即使给固定时间 Curly 目标同时提供相同的一阶矩和二阶矩（$11.4344$），仍明显落后于完整的参数化无关 Randers 几何目标（$10.3960$），说明 Freidlin-Wentzell 几何形式本身是核心增益来源。
- **高维表征下优势显著，低维嵌入下受限于图构建**：在 Pancreas 和 Erythroid 的 2D 嵌入上 Curly-FM 表现更优，但在更具生物学保真度的 $d=20$ 与 $d=50$ PCA 空间中，Curly-FM 退化明显（接近甚至不如纯 OT-CFM），而 FFM 凭借二阶矩对高维流形可达方向的约束稳定领先，且在 $[1/3, 2/3]$ 时间网格均值 $\overline{W}_2$ 上保持一致优势。
- **多模态融合收益随维度变化，且计算开销可控**：iTracer 上 2D 最优为 velocity、20D 最优为 lineage+velocity、50D 则是仅表达略优，说明额外模态并非无条件增益，取决于其对转移核的信噪比。在 Tesla V100 上，确定性 FFM 耗时与 MFM 基本持平（Pancreas $d=20$ 约 109 秒，仅为 Curly-FM 190 秒的 57%）。
- **分岔命运保持能力强**：在 ForkSheet 不同比例（50/50 至 10/90）的分支分配下，Curly-FM 在 10/90 极端不平衡时下分支召回率崩塌至 $0.0\%$，而 FFM 仍保持 $77.8\%$（确定性）与 $79.6\%$（随机）的召回率。

## 亮点与洞察
- **用马尔可夫转移核打通离散先验与连续几何**：单细胞领域长期割裂于离散图分析（如 CellRank）与连续生成模型（如 Flow Matching）之间。FFM 将转移核的一、二阶矩直接映射到 Freidlin-Wentzell 作用量诱导的 Randers 度量，既统一了 RNA velocity、谱系追踪等异构实验数据，又在理论与实现上同时兼容了 MFM（对称特例）和 Curly-FM（一阶向量场特例）。
- **参数化无关的几何作用量优于固定时间速度残差**：通过在 Pancreas 上构造等量信息的各向异性固定时间控制组，作者证明了 FFM 的领先不只是因为多用了二阶矩，还因为将转移时长隐式最优化掉后的 Randers 测地线能量比固定时间残差更适合刻画异步发育过程。
- **可迁移的设计思路**：这种「离散转移图局部矩 $\to$ 正则化 Randers 度量 $\to$ 神经测地线 + 几何感知条件高斯桥」的范式不局限于单细胞数据，可直接迁移到分子构象马尔可夫状态模型（MSM）、强化学习离线状态转移图上的连续轨迹插值，以及任何可构造有向转移核的非平衡随机动力学推断任务。

## 局限与展望
- **依赖给定转移核的质量，未解决快照不可辨识性**：作者明确指出，FFM 继承了输入马尔可夫转移矩阵的全部信息与偏差；当转移核受限于低维投影失真或噪声模态（如 50D 下 iTracer 额外模态反而略降性能）时，生成动力学也会随之退化。
- **高斯条件桥与理论假设的差距**：将测地线解释为最大似然转移路径依赖于扩散一致性与小噪声假设，而对于常见的余弦 RNA velocity 核，其渐近极限是一阶输运而非二阶扩散（此时 $C$ 只能视作有限尺度的各向异性可达性）；此外，随机训练所用的各向异性高斯路径仍是可计算的近似，而非精确的非线性扩散桥。
- **超参数与扩展方向**：$\rho$ 和 $\lambda$ 对表征维度敏感，需要按维度独立调参；另外在 Pancreas $d=20$ 的随机路径消融中，各向异性与各向同性推理噪声差异很小，说明随机项的实际收益在不同数据集上仍有待深挖。未来可探索显式建模转移图不确定性，以及以扰动或实验协变量为条件的 Conditional FFM。

## 相关工作与启发
- **vs Metric Flow Matching (MFM, Kapusniak et al., 2024)**：MFM 学习数据依赖的对称黎曼度量（如 LAND）并训练神经测地线插值器，但无法表达有向动力学；FFM 将其推广至由转移核诱导的非对称 Randers 度量，使 MFM 成为省略一阶矩时的对称特例。
- **vs Curly Flow Matching (Curly-FM, Petrović et al., 2025)**：Curly-FM 直接以单点速度场作为非零漂移参考，适合低维清晰速度场，但缺乏二阶流形可达性约束且采用固定时间残差；FFM 通过转移核对含噪速度场起到局部去噪效果，并在高维表征与分岔不平衡场景下显著更稳健。
- **vs Lineage-guided Finsler Geodesics (Zweig et al., 2026)**：Zweig 等人同样使用 Finsler 几何，但依赖离散细胞类型间的分类谱系树先验来惩罚逆向移动；FFM 则直接从细胞级概率转移图推导平滑度量，无需预先离散化细胞类型邻接图，同时保留局部扩散各向异性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将马尔可夫转移核的局部矩经由 Freidlin-Wentzell 理论自然转化为 Randers 型 Finsler 度量，优雅统一了有向性与流形各向异性。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖合成鞍面/分岔与三个真实单细胞基准，并补足了同信息控制组消融、时间网格稳健性与运行时间分析，但随机扩散项的增益边界尚不够突出。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨且直觉清晰，正文与附录的理论假设、适用范围及与前人工作的联系交代得非常坦诚。
- 价值: ⭐⭐⭐⭐☆ 为单细胞多模态轨迹推断提供了高度通用的连续生成接口，且方法本身对分子动力学等图到连续流任务具备良好迁移潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Interpolation-Based Conditioning of Flow Matching Models for Bioisosteric Ligand Design](../../ICLR2026/computational_biology/interpolation-based_conditioning_of_flow_matching_models_for_bioisosteric_ligand.md)
- [\[NeurIPS 2025\] Curly Flow Matching for Learning Non-gradient Field Dynamics](../../NeurIPS2025/computational_biology/curly_flow_matching_for_learning_non-gradient_field_dynamics.md)
- [\[ICLR 2027\] KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots](koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d.md)
- [\[NeurIPS 2025\] Energy Matching: Unifying Flow Matching and Energy-Based Models for Generative Modeling](../../NeurIPS2025/computational_biology/energy_matching_unifying_flow_matching_and_energy-based_models_for_generative_mo.md)
- [\[ICML 2026\] LineageFlow: Flow Matching for High-Fidelity Family-Aware Protein Sequence Generation](../../ICML2026/computational_biology/lineageflow_flow_matching_for_high-fidelity_family-aware_protein_sequence_genera.md)

</div>

<!-- RELATED:END -->
