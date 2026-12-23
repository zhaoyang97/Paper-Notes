---
title: >-
  [论文解读] Martingalized U-statistics-based sequential inference: a blessing of degeneracy
description: >-
  [ICLR 2027][学习理论][退化 U 统计量] 本文通过对二阶退化 U 统计量做行归一化构造鞅，在调和方差时钟上建立强高斯逼近与在线方差/协方差估计，从而无需估计核特征谱即可获得渐近时间一致的标量置信序列、单侧序贯检验及多维 Mahalanobis 置信椭球。 许多经典的非参数核检验与距离检验——如最大均值差异（MM…
tags:
  - "ICLR 2027"
  - "学习理论"
  - "退化 U 统计量"
  - "序贯推断"
  - "置信序列"
  - "鞅化"
  - "核检验"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Martingalized U-statistics-based sequential inference: a blessing of degeneracy

**会议**: ICLR 2027  
**arXiv**: [2611.00753](https://arxiv.org/abs/2611.00753)  
**OpenReview**: [https://openreview.net/forum?id=3AaAwSvSXV](https://openreview.net/forum?id=3AaAwSvSXV)  
**领域**: 学习理论  
**关键词**: 退化 U 统计量, 序贯推断, 置信序列, 鞅化, 核检验  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/](https://papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/)  

## 一句话总结
本文通过对二阶退化 U 统计量做行归一化构造鞅，在调和方差时钟上建立强高斯逼近与在线方差/协方差估计，从而无需估计核特征谱即可获得渐近时间一致的标量置信序列、单侧序贯检验及多维 Mahalanobis 置信椭球。

## 研究背景与动机
许多经典的非参数核检验与距离检验——如最大均值差异（MMD）、Hilbert-Schmidt 独立性准则（HSIC）、能量统计量与距离协方差——都基于二阶 U 统计量，且在原假设下呈现一阶退化（canonical degeneracy）。与非退化情形的高斯极限不同，普通退化二阶 U 统计量的渐近分布是依赖于核积分算子特征谱的二次高斯混沌（quadratic Gaussian chaos）。在需要随每个新样本到来持续监控的序贯推断（sequential inference）中，这一谱依赖问题尤为棘手：现有直接面向退化 U 统计量的时间一致方法要么像 SAGE（Cai et al., 2026）那样反复对经验 Gram 矩阵做特征分解以估计谱权重，在密集监控下计算代价高且边界偏保守；要么像 Boot-AVT（Liu et al., 2026）那样维护多条二次乘子自助法轨迹，在有限样本和密集监控下不仅增加额外计算开销，还可能出现经验覆盖率低于名义水平的问题。

这一困境的核心矛盾在于：退化性原本被视为序贯校准的最大障碍，因为非高斯混沌极限迫使算法要么承担高昂的谱估计成本，要么牺牲校准精度；但若想完全绕开谱估计、恢复高斯边界校准，又必须在不改变目标参数且不大幅损失 $O(n^{-1})$ 收敛速率的前提下，重新赋予统计量可处理的序贯随机结构。Chatterjee and Ramdas (2026) 最近在固定样本两样本 MMD 检验中引入行加权构造以恢复高斯极限，但固定样本极限并不能直接保证跨所有监控时刻的渐近时间一致覆盖。

本文的切入角度恰恰把「退化性」转化为「祝福」：当每一新观测与此前全部历史观测配对的核值先按行取平均再累加时，一阶退化性恰好让中心化后的行均值构成一个鞅差序列（martingale-difference sequence），且方差按调和数时钟 $T_n = H_{n-1} \asymp \log n$ 增长。**核心 idea：对一般二阶退化核统计量做行归一化以构造调和时钟上的鞅，仅付出对数级方差膨胀的代价，即可借助强高斯逼近与在线标量方差/协方差估计，结合高斯混合（GM）与拼接重对数律（LIL）边界，实现完全免谱估计的渐近时间一致置信序列、单侧序贯检验与多维 Mahalanobis 置信椭球。**

## 方法详解

### 整体框架
给定独立同分布数据流 $X_1, X_2, \dots$ 与对称二阶核 $h$（或 $d$ 维向量核 $\bm{h}$），当中心化核在目标参数 $\theta = \mathbb{E}h(X_1, X_2)$ 下满足一阶退化条件时，系统在每个新样本 $X_n$ 到达时仅计算该样本与所有历史样本的核均值 $a_n$，再用递推公式在线更新行归一化统计量 $\widetilde{U}_n$、调和方差时钟 $T_n = \sum_{r=1}^{n-1} r^{-1}$ 以及行内插件方差估计 $\widehat{\tau}_n^2$（向量情形为协方差矩阵 $\widehat{\bm{\Omega}}_n$）。从监控起点 $m$ 开始，在每个时刻 $n \ge m$ 将在线估计出的尺度代入标准的布朗运动时间一致边界（GM 或 stitched LIL；多维情形为径向 GM 或 LIL 边界），直接输出标量置信序列、单侧序贯拒绝决策或多维 Mahalanobis 置信椭球。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["数据流到达新样本 Xn<br/>与对称退化核 h"] --> B["行归一化鞅化构造<br/>计算行均值 an 与调和时钟 Tn"]
    B --> C["在线插件方差与协方差估计<br/>Welford 递推更新 Un 与尺度估计"]
    C --> D["调和时钟强高斯逼近<br/>耦合至标准布朗运动 W(Tn)"]
    D -->|标量双侧/单侧监控| E["GM / 拼接 LIL 边界校准<br/>输出置信序列或单侧序贯检验"]
    D -->|d 维向量核监控| F["多维扩展与径向边界<br/>输出 Mahalanobis 置信椭球"]
```

### 关键设计

**1. 行归一化鞅化构造：把退化性转化为调和时钟上的鞅结构**

普通二阶 U 统计量对所有样本对等权平均，退化条件下会收敛到依赖核特征谱的二次高斯混沌，导致无法直接套用高斯边界。本文保留相同的目标参数 $\theta$，但改为先对第 $i$ 个样本与所有历史样本 $j < i$ 的核值取平均，再对 $i=2,\dots,n$ 求和平均：

$$\widetilde{U}_n = \frac{1}{n-1}\sum_{i=2}^{n}\frac{1}{i-1}\sum_{j<i} h(X_i, X_j) = \frac{M_n}{n-1} + \theta$$

当中心化核 $h_0(x,y) = h(x,y) - \theta$ 满足一阶退化条件 $\mathbb{E}\{h_0(X_1, x)\} = 0$ 时，中心化行均值 $Y_i = (i-1)^{-1}\sum_{j<i} h_0(X_i, X_j)$ 关于历史信息流 $\mathcal{F}_i = \sigma(X_1,\dots,X_i)$ 条件期望为零，因而 $M_n = \sum_{i=2}^{n} Y_i$ 天然是鞅。行均值的方差为 $\mathbb{E}Y_i^2 = \tau^2/(i-1)$，使统计量方差从普通 U 统计量的 $2\tau^2 / (n(n-1))$ 变为 $\tau^2 T_n / (n-1)^2$，其中 $T_n = H_{n-1} = \sum_{r=1}^{n-1} r^{-1} \asymp \log n$。这一设计仅引入对数级的方差膨胀，却把原本复杂的特征谱难题彻底消解为单个标量方差 $\tau^2$。

**2. 在线插件方差与协方差估计：无需存储历史核矩阵的 $O(1)$ / $O(d^2)$ 递推**

要把鞅的渐近分布转化为可落地的置信序列，必须一致估计未知尺度 $\tau^2 = \mathbb{E}h_0^2(X_1, X_2)$，同时避免像特征分解或自助法那样带来高昂的在线开销。作者利用中心化平方和的递推恒等式，在收到新行均值 $a_n$ 后计算增量 $\Delta = a_n - \widetilde{U}_{n-1}$，用类 Welford 公式以 $O(1)$ 算术操作精确更新统计量 $\widetilde{U}_n$、中心化平方和 $S_n = S_{n-1} + \frac{n-2}{n-1}\Delta^2$ 以及插件方差估计 $\widehat{\tau}_n^2 = S_n / T_n$，从而无需存储过往核值并避免大数相减带来的数值误差。

在四阶矩条件 $\mathbb{E}|h_0(X_1, X_2)|^4 < \infty$ 与 $\tau^2 > 0$（条件 A1）下，Theorem 1 证明了可预测二次变差 $\langle M \rangle_n$ 与可选二次变差 $[M]_n$ 按 $T_n$ 归一化后均几乎必然收敛到 $\tau^2$，且 $\langle M \rangle_n - \tau^2 T_n = o_{a.s.}(T_n / \log T_n)$，由此保证插件方差估计 $\widehat{\tau}_n^2 \xrightarrow{\mathrm{a.s.}} \tau^2$。整个在线算法在时刻 $n$ 仅需 $n-1$ 次核求值，前 $N$ 步总时间复杂度为 $O(N^2)$。

**3. 调和时钟强高斯逼近与 GM / 拼接 LIL 边界校准：从布朗运动边界导出渐近时间一致推断**

即便有了鞅结构与一致方差估计，要对无界监控区间 $n \ge m$ 给出同时覆盖保证，仍需过程级别的耦合控制。基于鞅 Skorokhod 嵌入与方差时钟的精确收敛速度，Theorem 2 在扩充概率空间上建立了调和时钟上的强高斯逼近：$M_n = \tau W(T_n) + o_{a.s.}(\sqrt{T_n})$，等价于 $\widetilde{U}_n - \theta = \tau W(T_n)/(n-1) + o_{a.s.}(\sqrt{T_n}/n)$。由于逼近误差与方差估计误差在 $n \ge m$ 上可被统一控制，直接将 $\widehat{\tau}_n$ 与标准布朗运动边界 $u_{\alpha, T_m}(T_n)$ 代入即可构造置信序列：

$$C_{m,n}^{\mathrm{MG}}(\alpha) = \left[\widetilde{U}_n \pm \widehat{\tau}_n \frac{u_{\alpha, T_m}(T_n)}{n-1}\right], \qquad n \ge m$$

文章给出了两类边界：Robbins 高斯混合边界（GM，半径阶为 $O_{a.s.}(\sqrt{\log n \log\log n}/n)$）与拼接重对数律边界（stitched LIL，半径阶为 $O_{a.s.}(\sqrt{\log n \log\log\log n}/n)$），两者均保留了接近 $n^{-1}$ 的收缩速度。Theorem 3 与 Remark 1 表明，该置信序列不仅满足随 $m \to \infty$ 的渐近时间一致覆盖，而且对任意固定 $m$ 也满足 Waudby-Smith et al. (2024) 意义下的渐近置信序列等价性。针对 MMD、HSIC 等非负差异检验，Remark 2 与 Corollary 1 给出单侧上边界 $u_{\alpha, t_0}^{+,\mathrm{GM}}$ 和 $u_{\alpha, t_0}^{+,\mathrm{LIL}}$，Proposition 1 进一步证明在固定备择假设 $\theta > \theta_0$（无需退化性）下，单侧序贯检验几乎必然在有限时间内拒绝。

**4. 多维扩展与径向边界：面向向量退化核的 Mahalanobis 置信椭球**

实际应用中常需同时检验多个差异分量（例如三样本齐性检验中同时监控三对两样本 MMD）。作者将框架推广至固定维度 $d$ 的对称向量核 $\bm{h}: \mathcal{X}^2 \to \mathbb{R}^d$：在各分量退化且满足四阶矩与协方差矩阵 $\bm{\Omega} = \mathbb{E}\{\bm{h}_0\bm{h}_0^\mathsf{T}\}$ 正定（条件 A2）时，行归一化向量鞅 $\bm{M}_n$ 同样在线维护 $O(d^2)$ 复杂度的协方差插件估计 $\widehat{\bm{\Omega}}_n = \mathbf{S}_n / T_n$，并在 Proposition 2 中借助多维鞅强逼近得到 $\|\bm{M}_n - \bm{\Omega}^{1/2}\bm{W}(T_n)\|_2 = O_{a.s.}(T_n^{1/2-\kappa})$。

结合 $d$ 维标准布朗运动的径向边界 $b_{d,\alpha,T_m}(T_n)$（包括 de la Peña et al. 的径向 GM 边界与 Whitehouse et al. 的径向 LIL 边界），构造 Mahalanobis 置信椭球：

$$C_{m,n}^{\mathrm{ell}}(\alpha) = \left\{\bm{\vartheta} \in \mathbb{R}^d : (n-1)^2 (\widetilde{\bm{U}}_n - \bm{\vartheta})^\mathsf{T} \widehat{\bm{\Omega}}_n^{-1} (\widetilde{\bm{U}}_n - \bm{\vartheta}) \le \{b_{d,\alpha,T_m}(T_n)\}^2 \right\}$$

当 $\widehat{\bm{\Omega}}_n$ 奇异时令椭球为 $\mathbb{R}^d$，正定时通过 Cholesky 分解在 $O(d^3)$ 时间内计算统计量。Theorem 4 与 Remark 3 证明了该椭球序列同样具备渐近时间一致覆盖以及多维 Lebesgue 测度意义下的渐近置信序列等价性。

## 实验关键数据

### 主实验
作者在名义显著性水平 $\alpha = 0.05$ 下评估了标量单侧序贯检验（RBF-MMD 均值偏移与总体中心化 HSIC 相关性检验，监控区间 $\mathcal{G}=\{400, \dots, 2000\}$，原假设 2000 次重复、备择假设 500 次重复）以及计算耗时（Apple M4，10 条独立轨迹中位耗时）。基线为基于普通 U 统计量与谱估计的 SAGE-GM 和 SAGE-LIL（Cai et al., 2026）。

| 任务与指标 | MG-GM（本文） | SAGE-GM | MG-LIL（本文） | SAGE-LIL |
|------------|---------------|---------|----------------|----------|
| RBF-MMD 累计 I 类错误（$\delta=0$） | 0.0100 | 0.0000 | 0.0015 | 0.0000 |
| HSIC 累计 I 类错误（$\rho=0$） | 0.0100 | 0.0000 | 0.0025 | 0.0000 |
| RBF-MMD 检验功效（$\delta=0.15$） | **0.754** | 0.512 | 0.648 | 0.356 |
| RBF-MMD 平均截断拒绝时间（$\delta=0.15$） | **1239.8** | 1606.9 | 1460.6 | 1766.1 |
| HSIC 检验功效（$\rho=0.15$） | **0.952** | 0.546 | 0.912 | 0.292 |
| HSIC 平均截断拒绝时间（$\rho=0.15$） | **881.9** | 1675.6 | 1068.8 | 1847.9 |
| 单步更新中位耗时（MMD，$n=2000$，ms） | **0.043** | 19.197 | **0.043** | 19.197 |
| 单步更新中位耗时（HSIC，$n=2000$，ms） | **0.035** | 33.734 | **0.035** | 33.734 |

注：Table 1 中 MG 与 SAGE 的单步耗时均统计同时更新 GM 与 LIL 两个决策所需时间。

### 消融实验
在多维核检验中，作者系统对比了不同监控起点 $m \in \{20, 30, 40\}$（监控至 $N=2000$，2000 次重复）、不同径向边界（VEC-GM vs VEC-WWR-LIL）以及多核自助法基线 Boot-AVT-Multi（Liu et al., 2026）在三样本齐性检验（$d=3$ 维成对 MMD 向量核）和乘积核（高斯与重尾标准化 $t_5$ 观测）下的同时覆盖率。

| 实验场景 | 监控起点 $m$ | VEC-GM（本文） | VEC-WWR-LIL（本文） | Boot-AVT |
|----------|--------------|----------------|---------------------|----------|
| 三样本齐性检验（$H_0: P_1=P_2=P_3$） | 20 | 0.9620 | 1.0000 | 0.8750 |
| 三样本齐性检验（$H_0: P_1=P_2=P_3$） | 30 | 0.9780 | 1.0000 | 0.8980 |
| 三样本齐性检验（$H_0: P_1=P_2=P_3$） | 40 | 0.9810 | 1.0000 | 0.9125 |
| 向量乘积核（Gaussian） | 20 | 0.9640 | 1.0000 | 0.8705 |
| 向量乘积核（Gaussian） | 30 | 0.9795 | 1.0000 | 0.8895 |
| 向量乘积核（Gaussian） | 40 | 0.9875 | 1.0000 | 0.9065 |
| 向量乘积核（标准化 $t_5$） | 20 | 0.9750 | 1.0000 | 0.8660 |
| 向量乘积核（标准化 $t_5$） | 30 | 0.9855 | 1.0000 | 0.8855 |
| 向量乘积核（标准化 $t_5$） | 40 | 0.9885 | 1.0000 | 0.9005 |

### 关键发现
- **更少保守性换来显著更高的中等效应检测功效与速度**：在 $\alpha=0.05$ 下，SAGE 在 MMD 和 HSIC 原假设下均出现 0.0000 的过度保守拒真率，而 MG-GM/MG-LIL 在严格低于 0.05 的同时，在效应量 0.15 时将 MMD 的拒绝概率从 0.512 提升至 0.754（平均提前约 367 个样本拒绝），将 HSIC 的拒绝概率从 0.546 跃升至 0.952（平均提前约 794 个样本拒绝）；当效应量增至 0.25 时，四种方法功效均接近 1。
- **数量级的在线计算加速**：由于彻底摆脱了经验 Gram 矩阵的特征分解，在 $n=2000$ 时本文单步更新耗时仅为 0.043 ms（MMD）和 0.035 ms（HSIC），较热启动子空间特征求解的 SAGE（19.197 ms 和 33.734 ms）快约 450 至 960 倍。
- **有限窗口内 GM 边界显著优于 LIL 边界，而 Boot-AVT 欠覆盖**：尽管 LIL 边界具有更锐利的渐近阶，但在 $n=2000$ 的有限监控窗口内，VEC-WWR-LIL 边界值高达约 42.76（VEC-GM 仅为 10.65），导致其在 $\delta \le 0.4$ 时几乎不拒绝，而 VEC-GM 在 $\delta=0.2$ 时即几乎全部拒绝。另一方面，Boot-AVT 在所有测试起点、以及高斯和重尾 $t_5$ 设定下经验覆盖率均落于 0.8660–0.9125 之间，明显低于 0.95 名义水平。

## 亮点与洞察
- **「退化性的祝福」视角反直觉且优雅**：传统文献总把二阶 U 统计量的退化性当作破坏正态性的麻烦，本文却利用退化条件让行均值天然成为鞅差序列，以极小的对数级方差代价把无限维特征谱校准压缩成单标量方差估计。
- **调和时钟上的强逼近打通了固定样本与序贯推断的鸿沟**：Chatterjee and Ramdas (2026) 的行加权技巧原本只给出固定样本渐近正态性；本文通过证明可预测二次变差具有 $o_{a.s.}(T_n / \log T_n)$ 的快收敛速度并耦合至调和时钟布朗运动，使任意现有标量或径向布朗边界都能即插即用。
- **递推中心化平方和兼顾速度与数值稳定性**：Algorithm 1 用类似 Welford 的单遍更新精确维护行均值的均值与方差/协方差，无需保留 $O(n^2)$ 核矩阵，这一在线实现模式可直接迁移至各类需要实时流式监控的双样本漂移检测与独立性检测系统。

## 局限与展望
- **仅覆盖固定核，未涵盖经验中心化核**：如作者在 Section 7 所指出的，HSIC 实验采用了解析可得的总体中心化核 $\widetilde{k}$，而实际应用中通常使用样本经验中心化，后者会引入需要时间一致控制的估计误差，目前仍在本文理论范围之外。
- **多维理论局限于固定维度 $d$ 且要求协方差矩阵严格正定**：当向量核维度 $d$ 随样本量增长时，固定维强逼近常数与普通插件协方差估计会失效，作者指出未来需结合维度显式的鞅耦合（如 Cattaneo et al., 2025）与正则化协方差估计。
- **仅保证渐近时间一致覆盖且需保留全部历史观测**：本文的覆盖保证是渐近的（$m \to \infty$），在大尺度或重尾分布下早期监控点 $m$ 的选择仍具实践敏感性；此外虽然无需存储核矩阵，每步计算 $a_n$ 仍需保留全部历史原始观测并做 $n-1$ 次核求值，超长流场景下可探索低秩核近似或随机特征加速。

## 相关工作与启发
- **vs SAGE（Cai et al., 2026）**：SAGE 直接将普通退化 U 统计量耦合到二次高斯混沌并估计核特征谱来校准边界，理论上无对数方差膨胀；本文则主动对统计量做行归一化以换取高斯鞅极限与免谱校准，在有限样本中等备择下反而因更少保守性获得更高功效、更短检测时间与数百倍的计算加速。
- **vs Boot-AVT（Liu et al., 2026）**：Boot-AVT 通过维护 $B$ 条二次乘子自助法轨迹绕开显式谱分解，但总计算量放大为 $O(BN^2)$，且在本文的多维齐性检验与乘积核实验中均出现低于 0.95 名义水平的欠覆盖；本文完全无需重采样，以 $O(N^2)$ 总复杂度保持超名义水平的同时覆盖。
- **vs 行加权 MMD（Chatterjee and Ramdas, 2026）与 Cross U-statistics（Kim and Ramdas, 2024）**：这两类工作分别通过行加权或样本分割在固定样本设置下恢复渐近正态性；本文把行加权构造推进到一般二阶退化核与多维向量核的任意时刻序贯推断，并补齐了在线方差估计与过程级强逼近理论。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 在行加权鞅化思想上建立了调和时钟强高斯逼近与多维 Mahalanobis 置信椭球，把退化性转化为免谱序贯推断优势的视角很巧妙。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖标量 MMD/HSIC、单步耗时、多维三样本齐性检验及高斯/$t_5$ 乘积核，但未包含真实世界数据流与经验中心化核的实证检验。
- 写作质量: ⭐⭐⭐⭐⭐ 数学结构清晰克制，理论定理、在线算法与实验设计环环相扣，局限性交代坦诚准确。
- 价值: ⭐⭐⭐⭐☆ 为流式分布漂移检测、在线独立性检验与多组齐性监控提供了兼具理论保证与亚毫秒级更新速度的实用工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2027\] Beyond Point Predictions: Distribution-Informed Prediction-Powered Inference](beyond_point_predictions_distribution-informed_prediction-powered_inference.md)
- [\[ICLR 2026\] Memory-Statistics Tradeoff in Continual Learning with Structural Regularization](../../ICLR2026/learning_theory/memory-statistics_tradeoff_in_continual_learning_with_structural_regularization.md)
- [\[ICLR 2026\] Variational Inference for Cyclic Learning](../../ICLR2026/learning_theory/variational_inference_for_cyclic_learning.md)

</div>

<!-- RELATED:END -->
