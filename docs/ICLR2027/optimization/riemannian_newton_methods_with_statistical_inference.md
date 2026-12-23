---
title: >-
  [论文解读] Riemannian Newton Methods with Statistical Inference
description: >-
  [ICLR 2027][优化/理论][黎曼牛顿法] 本文为黎曼流形上基于 Polyak-Ruppert 平均的非精确随机牛顿法建立了一套局部渐近理论与单遍在线统计推断框架，精确刻画了当步随机求解器带来的协方差膨胀、$1/m$ 副本缩减律以及可预测预处理器的抵消机制，并在病态流形优化中同时实现了优于 RSGD 的有限样本收敛与有效 Wald 置信域覆盖。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "黎曼牛顿法"
  - "统计推断"
  - "Polyak-Ruppert 平均"
  - "随机线性求解器"
  - "在线协方差估计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Riemannian Newton Methods with Statistical Inference

**会议**: ICLR 2027  
**arXiv**: [2611.00949](https://arxiv.org/abs/2611.00949)  
**OpenReview**: [https://openreview.net/forum?id=gDRLZbhBji](https://openreview.net/forum?id=gDRLZbhBji)  
**领域**: 优化/理论  
**关键词**: 黎曼牛顿法, 统计推断, Polyak-Ruppert 平均, 随机线性求解器, 在线协方差估计  
**网页版**: [https://papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/](https://papernotes.org/ICLR2027/optimization/riemannian_newton_methods_with_statistical_inference/)  

## 一句话总结
本文为黎曼流形上基于 Polyak-Ruppert 平均的非精确随机牛顿法建立了一套局部渐近理论与单遍在线统计推断框架，精确刻画了当步随机求解器带来的协方差膨胀、$1/m$ 副本缩减律以及可预测预处理器的抵消机制，并在病态流形优化中同时实现了优于 RSGD 的有限样本收敛与有效 Wald 置信域覆盖。

## 研究背景与动机
方向数据的均值、协方差矩阵中心以及主子空间等统计参数天然带有内蕴几何结构，通常需要在黎曼流形上通过随机近似求解估计方程或优化问题。虽然黎曼随机梯度下降（RSGD）结合 Polyak-Ruppert 平均能够将较慢的迭代序列转化为正则的 $\sqrt{n}$ 渐近正态估计量，但在目标曲率病态（高条件数）的场景下，原始一阶梯度步长受限于最陡方向，导致初始偏差在有限样本窗口内衰减极慢，不仅拉高估计误差，更会令常规置信域的覆盖率严重失真。

为了改善病态条件，使用估计的 Hessian 构造随机牛顿方向并借助随机草图（sketch-and-project）或固定预算迭代求解器降低求解开销是自然选择。然而，计算层面的随机性在不同时间点介入会产生截然不同的统计推断后果：如果预处理器完全由历史信息构造（可预测增益）且单步变化足够缓慢，分部求和会将其从一阶渐近分布中完全消去；但若求解器在当前步抽取独立新随机种子，求解器与当前随机得分（score）的乘积本身构成鞅增量，若仍套用传统的得分三明治（score-sandwich）协方差，就会丢弃真实的求解器抽样方差，导致置信域覆盖率系统性偏低。换言之，随机求解器的优化近似精度并不直接决定平均估计量的统计推断规律。

本文针对有限维黎曼流形上的随机牛顿平均估计量，在统一参考切空间中显式分离观测噪声、求解器随机化与累积实现误差，区分“当前步独立随机求解”与“缓变可预测预处理器”两种推断机制。**核心 idea：在公共锚点切空间内建立局部影响函数表示，针对当步随机求解器以“实际执行方向”的在线 Welford 协方差替代传统得分协方差以完整捕获 $1/m$ 可缩减的求解器方差膨胀，并在可预测预处理器情形下切换回原始得分三明治估计，从而在不要求求解器误差消失的前提下实现单遍渐近有效的 Wald 统计推断。**

## 方法详解

### 整体框架
算法面向 $d$ 维黎曼流形 $\mathcal{M}$ 上总体切向量场 $G(x)$ 的根 $x_\star$（优化问题即 $G = \operatorname{grad} F$），依托通用 $C^2$ 收缩映射 $R$ 与光滑正交标架诱导出的一致切空间传输映射 $\mathcal{T}_{x\to y} = \mathfrak{e}_y \mathfrak{e}_x^*$（避免直接依赖未知的 $x_\star$ 或复杂的 Levi-Civita 平行移动）。在线流程固定一个公开锚点 $a \in U$，每一步根据历史曲率信息构造预处理器或当步独立随机求解器 $P_{k+1}$，施加在当前随机得分 $\widehat{G}_{k+1}(x_k)$ 上，经步长截断与局部化安全机制更新流形迭代点 $x_{k+1}$；同时在线维护 Polyak-Ruppert 平均 $\bar{x}_n$、谱截断保护的 Hessian/Jacobian 均值 $\widehat{\mathrm{H}}_n^a$ 以及分支选择的 Welford 协方差累积器，最终在 $\bar{x}_n$ 的切空间输出渐近有效的 Wald 置信域或标量泛函置信区间。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["流式观测与历史状态<br/>当前点 x_k + 锚点 Hessian 均值"] --> B["双轨预处理器与牛顿步更新<br/>当步随机求解器 P_{k+1} 或可预测增益"]
    B --> C["流形平均与切空间传输<br/>更新锚点/递推平均 x̄_n 与谱保护 Ĥ_n^a"]
    C -->|当步独立随机求解| D["执行方向协方差跟踪<br/>累积实际方向 D_{k+1} 与均值求解器 P̂_n^a"]
    C -->|缓变可预测预处理器| E["原始得分协方差跟踪<br/>累积原始得分 Ĝ_{k+1}(x_k)"]
    D --> F["单遍 Wald 统计推断<br/>构造置信域或偏差校正中心 x̄_n^bc"]
    E --> F
```

### 关键设计

**1. 双轨预处理器与牛顿步更新：在流形上分离曲率调节与两类计算随机性**

面对高条件数流形问题，RSGD 的最坏方向收缩率受制于 $\kappa(\mathrm{H})$，导致初始偏差在有限样本中难以消除。本文在局部线性化二次模型中证明（Proposition 3.5），对自伴正定预处理器 $\mathrm{P}$，在 $\mathrm{P}^{-1}$ 能量范数下的最优最坏方向收缩因子为 $(\kappa_{\mathrm{P}}-1)/(\kappa_{\mathrm{P}}+1)$，其中 $\kappa_{\mathrm{P}}$ 是 $\mathrm{P}^{1/2}\mathrm{H}\mathrm{P}^{1/2}$ 的条件数；精确牛顿缩放可将其降至 $1$，一步消除线性确定性误差。在具体实现上，每一步先将锚点处的谱截断 Hessian 均值映射回当前切空间 $T_{x_k}\mathcal{M}$，再分两条路径生成求解算子：在“当步随机求解”模式下，独立抽取 $m_k$ 个与当前观测无关的随机种子，对零初值固定步数线性求解器（如 rank-1 sketch-and-project）取平均作为 $P_{k+1}$；在“可预测预处理器”模式下，则直接使用基于历史信息的确定性可逆算子（例如当前估计 Hessian 的精确逆）。随后计算含内部求解误差的候选方向，经径向步长截断与局部化映射 $\mathcal{L}$ 得到实际更新点 $x_{k+1} = \mathcal{L}(R_{x_k}[-\eta_{k+1} D_{k+1}^{\mathrm{cap}}])$，并反解出实际执行方向 $D_{k+1} = -\eta_{k+1}^{-1} R_{x_k}^{-1}(x_{k+1})$ 供后续推断使用。

**2. 流形平均与切空间传输：在统一参考坐标下分离噪声、随机化与累积偏差**

为了在不依赖精确测地指数映射和平行移动的前提下处理流形曲率误差，本文采用通用 $C^2$ 收缩映射 $R$ 配合局部光滑正交标架诱导的传输算子 $\mathcal{T}_{x\to y}$，将所有迭代点的切向量和算子统一映射到公共锚点 $a$（理论分析中映射到真值 $x_\star$）。在线平均支持固定锚点图平均 $\bar{x}_k^a = R_a(k^{-1}\sum_{t=1}^k R_a^{-1}(x_t))$ 与递推黎曼平均两种形式，二者在 $\sqrt{n}$ 尺度下具有相同的一阶渐近分布，且允许在按比例 burn-in 后重启统计累积器而不改变渐近律。在参考切空间 $E = T_{x_\star}\mathcal{M}$ 中，通过将坐标递推除以步长 $\eta_k = \eta_0 k^{-\alpha}$（$\alpha \in (1/2, 1)$）并做分部求和，本文建立了统一的局部影响函数表示（Theorem 3.1）：当累积实现偏差 $n^{-1/2}\sum_{k<n}\beta_{k+1} \xrightarrow{p} b$ 时，平均估计量满足

$$\sqrt{n}\,R_{x_\star}^{-1}(\bar{x}_n) = -\mathrm{A}^{-1}\frac{1}{\sqrt{n}}\sum_{k=1}^n \zeta_k - \mathrm{A}^{-1}b + o_p(1) \xrightarrow{d} N_E(-\mathrm{A}^{-1}b,\; \mathrm{V}), \qquad \mathrm{V} = \mathrm{A}^{-1}\mathrm{Q}(\mathrm{A}^{*-1}),$$

其中 $\mathrm{A} = \bar{\mathrm{P}}\mathrm{H}$ 是平均漂移算子，$\zeta_k = \widetilde{\mathrm{P}}_k \xi_k - b_k^\xi$ 是中心化的“求解器-目标得分”乘积。该表示直接揭示了非精确实现误差不会在协方差估计中自动消失，而当步随机求解的方差膨胀必然保留在渐近协方差 $\mathrm{V}$ 中。

**3. 执行方向协方差跟踪与 $1/m$ 副本缩减律：捕获当步随机求解器的真实抽样方差**

传统随机近似推断直接用得分三明治 $\mathrm{V}_{\mathrm{sand}} = \mathrm{H}^{-1}\mathrm{S}(\mathrm{H}^{*-1})$ 构造置信域，但当求解器 $\widetilde{\mathrm{P}}$ 在当前步独立于得分 $\xi$ 随机生成时，Theorem 3.4 证明乘积协方差严格分解为 $\mathrm{Q} = \bar{\mathrm{P}}\mathrm{S}\bar{\mathrm{P}}^* + \mathrm{R}$，从而令渐近协方差产生一项半正定的求解器方差膨胀：

$$\mathrm{V} = \mathrm{V}_{\mathrm{sand}} + \mathrm{H}^{-1}\bar{\mathrm{P}}^{-1}\mathbb{E}\{(\widetilde{\mathrm{P}}-\bar{\mathrm{P}})\mathrm{S}(\widetilde{\mathrm{P}}-\bar{\mathrm{P}})^*\}(\bar{\mathrm{P}}^{*-1})(\mathrm{H}^{*-1}).$$

该附加项当且仅当 $(\widetilde{\mathrm{P}}-\bar{\mathrm{P}})\mathrm{S}^{1/2}=0$ 几乎必然成立时才为零；若每步平均 $m$ 个条件独立的求解器副本，附加项严格按 $1/m$ 比例缩小，在 Loewner 序与任意线性对比方差上单调改善。据此，在当步随机求解分支中，算法不在 Welford 累积器中输入原始得分，而是输入传输到锚点的实际执行方向 $Y_{k+1} = \mathcal{T}_{x_k\to a} D_{k+1}$ 以直接估计 $\widehat{\mathrm{Q}}_n^a = \mathrm{W}_n/n$，同时在线平均求解器算子得到 $\widehat{\mathrm{P}}_n^a$ 并合成 $\widehat{\mathrm{A}}_n^a = \widehat{\mathrm{P}}_n^a \widehat{\mathrm{H}}_n^a$，最终以单遍 $O(d^2)$ 内存构造一致的协方差估计 $\widehat{\mathrm{V}}_n^a = (\widehat{\mathrm{A}}_n^a)^{-1}\widehat{\mathrm{Q}}_n^a((\widehat{\mathrm{A}}_n^a)^{*-1})$。

**4. 原始得分协方差跟踪与单遍 Wald 推断：可预测增益抵消与显式切空间偏差校正**

与当步随机求解相反，当预处理器 $\mathrm{C}_k$ 是 $\mathcal{F}_k$-可预测且逆增益 $\mathrm{M}_k = \mathrm{C}_k^{-1}$ 满足缓慢变化条件（如 $\|\mathrm{C}_k^{-1}-\mathrm{C}_{k-1}^{-1}\|_{L^2(\mathrm{op})} = O(k^{-\beta})$ 且 $\beta > (1+\alpha)/2$）时，Theorem 3.6 通过逆增益加权分部求和证明 $\mathrm{C}_k$ 会从一阶渐近分布中完全抵消，即使 $\mathrm{C}_k$ 本身没有收敛到固定极限，平均估计量仍精确恢复经典得分三明治协方差 $\mathrm{V}_{\mathrm{sand}}$。因此，在可预测分支中，算法切换为对原始传输得分 $\mathcal{T}_{x_k\to a}\widehat{G}_{k+1}(x_k)$ 做 Welford 累积，输出 $(\widehat{\mathrm{H}}_n^a)^{-1}\widehat{\mathrm{S}}_n^a((\widehat{\mathrm{H}}_n^a)^{*-1})$，无需假定预处理器收敛。最终，算法将锚点协方差传回 $\bar{x}_n$ 的切空间构造联合 Wald 置信域 $\mathcal{C}_{n,1-\gamma}$；若存在非零但可一致估计的局部实现偏差 $\widehat{b}_n^a \xrightarrow{p} b_a$，则通过切空间显式校正中心 $\bar{x}_n^{\mathrm{bc}} = R_{\bar{x}_n}[n^{-1/2}\mathcal{T}_{a\to \bar{x}_n}(\widehat{\mathrm{A}}_n^a)^{-1}\widehat{b}_n^a]$ 消除非中心卡方偏移，恢复标称覆盖率 $1-\gamma$。

## 实验关键数据

### 主实验
论文在乘积环面 $\mathbb{S}^1 \times \mathbb{S}^1$ 上设计了可控条件数 $\kappa \in \{1, 30, 300\}$ 与样本量 $n \in \{256, 1024, 4096\}$ 的配对仿真（每组 500 次重复，保留 burn-in 后 $7n/8$ 个样本，目标联合 Wald 置信域标称覆盖率 95%，Proposed 采用 $m=4$ 独立坐标 sketch-and-project 求解器）。

| 条件数 $\kappa$ | 样本量 $n$ | RSGD 覆盖率 (%) / RMSE ($\times 10^3$) | 本文 ($m=4$) 覆盖率 (%) / RMSE ($\times 10^3$) | 精确牛顿 覆盖率 (%) / RMSE ($\times 10^3$) |
|---|---|---|---|---|
| 1 | 256 | 95.8 / 18.99 | 95.2 / 21.00 | 95.8 / 18.99 |
| 1 | 4096 | 96.2 / 4.63 | 94.4 / 5.38 | 96.2 / 4.63 |
| 30 | 256 | 75.4 / 29.60 | 96.4 / 21.60 | 96.6 / 18.85 |
| 30 | 4096 | 95.4 / 4.67 | 93.2 / 5.53 | 95.8 / 4.66 |
| 300 | 256 | 0.0 / 347.57 | 95.4 / 20.68 | 95.8 / 18.88 |
| 300 | 1024 | 0.0 / 114.03 | 94.8 / 10.86 | 95.4 / 9.65 |
| 300 | 4096 | 41.2 / 9.55 | 96.2 / 5.25 | 95.4 / 4.70 |

### 消融实验
下表对比了同一随机牛顿估计量（$m=1$）在“执行方向协方差（含求解器方差）”与“仅得分协方差（忽略求解器方差）”下的 95% 覆盖率，以及增大副本数 $m \in \{1, 4, 16\}$ 对测地 RMSE ($\times 10^3$) 的缩减效果（每组 500 次重复）。

| 配置 ($\kappa, n$) | 方向协方差覆盖率 (%, $m=1$) | 仅得分覆盖率 (%, $m=1$) | RMSE ($m=1$) | RMSE ($m=4$) | RMSE ($m=16$) |
|---|---|---|---|---|---|
| $\kappa=1, n=256$ | 95.8 | 76.2 | 27.01 | 21.00 | 19.57 |
| $\kappa=1, n=4096$ | 95.6 | 80.0 | 6.61 | 5.38 | 4.85 |
| $\kappa=30, n=256$ | 95.4 | 78.4 | 26.94 | 21.60 | 19.21 |
| $\kappa=30, n=4096$ | 95.4 | 77.8 | 6.62 | 5.53 | 4.81 |
| $\kappa=300, n=256$ | 94.4 | 79.0 | 27.19 | 20.68 | 19.29 |
| $\kappa=300, n=4096$ | 93.4 | 74.0 | 6.88 | 5.25 | 4.80 |

在真实数据方面，附录 A.3 将 Grassmann 流形上的流式主子空间推断应用于 Wisconsin Diagnostic Breast Cancer（WDBC，569 条样本、30 维特征，169 条校准 + 400 条流式更新、50 步 burn-in）数据集，利用执行方向协方差与 delta 方法给出了第一主成分投影算子在 5 类形态学特征组上的质量估计及 95% 置信区间：边界不规则性占比最大（0.455，[0.390, 0.521]），尺寸特征次之（0.392，[0.254, 0.530]），而纹理特征贡献最小（0.023，[0.005, 0.041]）。

### 关键发现
- **牛顿缩放显著压缩病态瞬态**：当 $\kappa=300$ 时，RSGD 为稳定刚性坐标被迫采用 $1/\kappa$ 步长上限，导致弱曲率方向的初始误差在整个平均窗口内缓慢残留——即便在 $n=4096$ 时 RSGD 覆盖率仍只有 41.2%，而在 $n=256$ 和 $1024$ 时更是跌至 0.0%；本文方法（$m=4$）在所有样本量下均稳定保持 94.8%–96.2% 的覆盖率，RMSE 也逼近精确牛顿基准。
- **忽略求解器方差会导致无法靠增加样本消除的覆盖率崩溃**：在 $m=1$ 时，理论预测“仅得分协方差”的渐近覆盖率为 $1 - 0.05^{m/(m+1)} = 77.6\%$，实测 74.0%–80.0% 与理论高度吻合，且把样本量从 256 增至 4096 并不能缓解欠覆盖；改用执行方向协方差后覆盖率立即恢复到 93.0%–95.8%。
- **副本数 $m$ 精确验证 $1/m$ 方差缩减律与算力权衡**：随着 $m$ 从 1 增至 4 再到 16，所有条件数下的 RMSE 均稳定逼近精确牛顿下界（例如 $\kappa=300, n=4096$ 时从 6.88 降至 5.25 再降至 4.80，接近精确牛顿的 4.70）；但在该二维对角基准上单条路径串行耗时（Table 7）高于对角精确求解（$n=256$ 时 $m=4$ 为 0.104 ms vs 精确牛顿 0.045 ms），说明其优势体现于固定观测预算下的统计效率，以及高维不可直接求逆场景。

## 亮点与洞察
- **以“随机性介入时机”统一解释两类随机预处理器**：论文精准区分了“当前步独立随机求解（保留乘积鞅方差，需方向协方差）”与“历史可预测缓变增益（分部求和完全抵消，回归得分三明治）”，澄清了为何仅凭优化收敛性或可预测性本身都不足以推出正确的平均 CLT。
- **通用 $C^2$ 收缩与公共锚点标架解耦了几何与统计分析**：不依赖精确指数映射和 Levi-Civita 平行移动，只需固定公开锚点与一致标架即可在 $O(d^2)$ 内存内完成单遍流式平均与协方差跟踪，使理论同时覆盖内蕴 Fréchet 均值、仿射不变协方差中心和 Grassmann 主子空间三大非欧几何应用。
- **条件乘积中心化与显式切空间纠偏**：明确指出决定 $\sqrt{n}$ 偏差是否为零的是 $\mathbb{E}(\widetilde{\mathrm{P}}_{k+1}\xi_{k+1}\mid \mathcal{F}_k)$ 而非各自单独无偏，并给出可计算的切空间纠偏中心 $\bar{x}_n^{\mathrm{bc}}$，这一思想可直接迁移到带截断、提前终止或异步噪声的流式估计方程推断中。

## 局限与展望
- **依赖局部不变邻域与独立流假设**：定理假设迭代轨迹几乎必然停留在真值 $x_\star$ 的局部正常邻域 $U$ 内且观测流满足鞅差分条件，作者明确指出相依数据流（如马尔可夫或时间序列流）以及基于残差的自适应停止求解器留待未来工作。
- **需要显式估计均值求解器算子与 $O(d^2)$ 存储**：在当步随机求解分支中，完整协方差估计不仅要求能做矩阵-向量乘积，还要求能一致估计均值算子 $\widehat{\mathrm{P}}_n^a$ 并存储常数个 $d \times d$ 算子，在高维流形上如何结合无矩阵（matrix-free）低秩/对比特定追踪是一大实用扩展方向。
- **数值实验的曲率覆盖偏理想化**：主仿真在乘积环面 $\mathbb{S}^1 \times \mathbb{S}^1$ 的不变矩形内进行，传输映射退化为恒等映射、局部完全线性化，虽然干净地隔离了条件数与求解器方差效应，但未能充分压力测试强非零曲率、非线性收缩余项以及高维非对角 Hessian 下的有限样本覆盖表现。

## 相关工作与启发
- **vs Tripuraneni et al. (2018)**：后者为黎曼随机梯度平均建立了渐近正态性，但仅覆盖一阶梯度且依赖更紧的几何与状态速率耦合；本文拓展至二阶随机牛顿与通用估计方程，保留任意 $C^2$ 收缩并将状态速率证明与几何/平均余项清晰解耦。
- **vs Du et al. (2025, 2026) / Na & Mahoney (2025) / Kuang et al. (2026)**：这批欧氏空间草图牛顿与草图 SQP 推断工作大多聚焦末次迭代或依赖随机缩放（random scaling）避免显式协方差求逆；本文面向黎曼流形平均迭代，显式处理切空间求解器-得分乘积、完整实现误差以及单遍执行方向协方差估计，在理论机制上形成互补。
- **vs An & Huo (2026a, 2026b)**：后者在欧氏空间中提出了动态预处理器的逆增益分解与稳定化阈值；本文将其抵消机制推广到黎曼流形的统一局部切空间表示中，并与当步随机求解器的协方差膨胀分支并列纳入同一算法框架。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 清晰刻画了黎曼流形随机牛顿平均中“当步随机求解膨胀”与“可预测增益抵消”的双轨统计推断机制，理论视角锐利。
- 实验充分度: ⭐⭐⭐☆☆ 乘积环面配对仿真与 WDBC 流式 PCA 干净地验证了理论预测，但缺乏高维强曲率流形及非对角 Hessian 的综合数值对比。
- 写作质量: ⭐⭐⭐⭐☆ 主文结构紧凑、假设与定理分工清楚，附录对证明与三大几何应用的展开非常扎实。
- 价值: ⭐⭐⭐⭐☆ 为流形上的二阶随机优化补齐了在线不确定性量化基础，对流式几何统计与随机线性代数推断具有较高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)
- [\[ICLR 2026\] Adaptive gradient descent on Riemannian manifolds and its applications to Gaussian variational inference](../../ICLR2026/optimization/adaptive_gradient_descent_on_riemannian_manifolds_and_its_applications_to_gaussi.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)

</div>

<!-- RELATED:END -->
