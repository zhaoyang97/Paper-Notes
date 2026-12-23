---
title: >-
  [论文解读] Split Conformal Interval Length under Huber Contamination
description: >-
  [ICLR 2027][学习理论][分裂共形预测] 本文在训练与校准双阶段 Huber 污染下建立了分裂共形预测（Split Conformal Prediction, SCP）区间长度偏离干净总体预言机的一致有限样本上界与匹配的极小极大下界，并精确刻画了校准污染的最坏情况区间膨胀/收缩及其崩溃阈值 $\alpha$，同时将结论推广至 CQR 与自适应残差分数。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "分裂共形预测"
  - "Huber 污染"
  - "预测区间长度"
  - "极小极大下界"
  - "鲁棒不确定性量化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Split Conformal Interval Length under Huber Contamination

**会议**: ICLR 2027  
**arXiv**: [2610.15458](https://arxiv.org/abs/2610.15458)  
**OpenReview**: [https://openreview.net/forum?id=CZAYiyPA34](https://openreview.net/forum?id=CZAYiyPA34)  
**领域**: 学习理论  
**关键词**: 分裂共形预测, Huber 污染, 预测区间长度, 极小极大下界, 鲁棒不确定性量化  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/](https://papernotes.org/ICLR2027/learning_theory/split_conformal_interval_length_under_huber_contamination/)  

## 一句话总结
本文在训练与校准双阶段 Huber 污染下建立了分裂共形预测（Split Conformal Prediction, SCP）区间长度偏离干净总体预言机的一致有限样本上界与匹配的极小极大下界，并精确刻画了校准污染的最坏情况区间膨胀/收缩及其崩溃阈值 $\alpha$，同时将结论推广至 CQR 与自适应残差分数。

## 研究背景与动机
分裂共形预测（SCP）通过在训练集上拟合点预测模型、在留出校准集上计算非一致性分数的经验分位数，为任意黑盒回归模型提供无分布假设的有限样本边际覆盖保证。在回归任务中，预测区间的信息量（效率）通常由区间长度衡量：在满足目标覆盖率 $1-\alpha$ 的前提下，区间越短越有价值。然而，现有关于共形预测区间长度与效率的理论分析（如 Lei et al., 2018; Sesia & Candes, 2020）主要局限于干净且可交换的数据；另一条关于数据污染与非可交换性的研究脉络（如 Barber et al., 2023）则侧重于覆盖率失效或修改共形算法，尚未系统刻画污染如何改变区间长度。

这一研究空白背后的核心问题在于：训练阶段污染与校准阶段污染作用于区间长度的机理截然不同。训练污染（比例 $\delta_1$、污染分布 $Q_1$）通过扰动拟合预测器间接改变所有校准样本的分数，而校准污染（比例 $\delta_2$、污染分布 $Q_2$）直接改变分数的混合分布并推移经验分位数。现有最相关的校准污染分析（Clarkson et al., 2024）给出的期望阶统计量误差界依赖于干净分数与污染分数之间的 1-Wasserstein 距离且包含 $\Theta(\sqrt{n_2})$ 因子——当污染分布 $Q_2$ 任意且无界时，Wasserstein 距离可能发散，导致界在最坏情况下失去信息量，也无法分离随样本量消失的抽样波动与渐近残留的污染偏差。

本文的目标是在不对污染分布 $Q_1, Q_2$ 施加有界矩或支持集限制的前提下，定量刻画标准未修改 SCP 的区间长度相对于干净总体预言机的有限样本偏差。**核心 idea：将联合污染下的分位数偏差拆解为「训练污染、训练抽样、校准抽样、校准污染」四个正交误差项，借助算法一致替换稳定性与干净分数局部密度下界推导对任意 $(Q_1, Q_2)$ 一致成立的有限样本上界，并用非对称位置子模型上的极小极大下界与精确最坏情况分析证明速率和崩溃阈值的紧致性。**

## 方法详解

### 整体框架
给定干净分布 $P_0$ 与目标误覆盖率 $\alpha \in (0, 1/2)$，训练样本 $\mathcal{D}_1 \sim P_1^{n_1}$ 和校准样本 $\mathcal{D}_2 \sim P_2^{n_2}$ 分别服从 Huber 混合分布 $P_1 = (1-\delta_1)P_0 + \delta_1 Q_1$ 与 $P_2 = (1-\delta_2)P_0 + \delta_2 Q_2$。本文围绕「联合污染一致上界 → 极小极大下界验证 → 校准端精确最坏情况与覆盖修正 → 多分数及集合差异推广」四条主线展开分析，系统量化拟合区间与干净总体预言机区间 $C_\alpha^0(x)$ 之间的长度偏离。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["训练与校准双阶段<br/>Huber 污染样本"] --> B["四项分位数误差分解<br/>与一致有限样本上界"]
    B --> C["位置子模型<br/>联合极小极大下界"]
    B --> D["校准污染精确最坏情况<br/>与名义水平修正"]
    B --> E["多分数推广与<br/>集合对称差度量"]
    C --> F["速率紧致性结论"]
    D --> G["崩溃阈值与覆盖保证"]
    E --> H["CQR/Adaptive 区间界"]
```

### 关键设计

**1. 四项分位数误差分解与一致有限样本上界：解耦训练与校准两阶段机制并消除对 $Q_1, Q_2$ 的分布依赖**

为了在污染分布 $Q_1, Q_2$ 完全任意的情况下分离有限样本波动与渐近污染偏差，本文在共同概率空间上通过 Bernoulli 替换耦合出干净训练集 $\mathcal{D}_0 \sim P_0^{n_1}$ 与污染训练集 $\mathcal{D}_1 \sim P_1^{n_1}$（两者至多相差 $K \sim \mathrm{Binomial}(n_1, \delta_1)$ 个样本），并将校准分位数误差 $|\widehat{q}(\mathcal{D}_1; \mathcal{D}_2) - q(P_0; P_0)|$ 拆成四项之和：训练污染误差 $|\widehat{q}(\mathcal{D}_1; \mathcal{D}_2) - \widehat{q}(\mathcal{D}_0; \mathcal{D}_2)|$、训练抽样误差 $|\widehat{q}(\mathcal{D}_0; \mathcal{D}_2) - \widehat{q}(P_0; \mathcal{D}_2)|$、校准抽样误差 $|\widehat{q}(P_0; \mathcal{D}_2) - q(P_0; P_2)|$ 以及校准污染偏差 $|q(P_0; P_2) - q(P_0; P_0)|$。

训练端引入 $L$-一致替换稳定性（Definition 4.1）：任意相差至多 $k$ 个样本的训练集导致的预测器无穷范数变化不超过 $Lk/n_1$（论文证明 $\ell_2$-正则化线性分位数回归满足该性质且给出显式常数 $L = 2B_x^2\max\{\tau, 1-\tau\}/\lambda$），配合 Hoeffding 界与阶统计量 1-Lipschitz 扰动性质，无需限制 $Q_1$ 的响应有界性即可得到 $L(\delta_1 + \sqrt{\log n_1 / n_1})$ 的一致上界；训练抽样误差则由标准抽样稳定性 $\eta_{n_1}(P_0)$ 控制。校准端利用混合分布恒等式 $F_{P_0, P_2}(t) = (1-\delta_2)F_{P_0, P_0}(t) + \delta_2 F_{P_0, Q_2}(t)$ 与 $0 \le F_{P_0, Q_2} \le 1$ 夹逼出总体分位数区间 $[q_-(\delta_2), q_+(\delta_2)]$，再结合干净分数密度局部下界 $r_0 > 0$ 与 DKW 不等式，将校准抽样与污染偏差合并为对 $Q_2$ 一致成立的有限样本上界（Theorem 4.1）：

$$2\bigl|\widehat{q}(\mathcal{D}_1;\mathcal{D}_2)-q(P_0;P_0)\bigr| \le 2\eta_{n_1}(P_0) + 2L\left(\delta_1+\sqrt{\frac{\log n_1}{n_1}}\right) + \frac{2}{(1-\delta_2)r_0}\left(\sqrt{\frac{\log(2/\gamma)}{2n_2}}+\frac{2}{n_2}+\delta_2(1-\alpha)\right)$$

与 Clarkson et al. (2024) 依赖可能发散的 1-Wasserstein 距离及 $\Theta(\sqrt{n_2})$ 因子不同，该上界在 $n_1, n_2 \to \infty$ 时使抽样项按 $n_1^{-1/2}, n_2^{-1/2}$ 归零，同时清晰暴露出由 $L\delta_1$ 与 $\delta_2/((1-\delta_2)r_0)$ 主导的渐近非零污染偏差。

**2. 位置子模型联合极小极大下界：检验四项误差速率的结构最优性**

为了验证上述上界中的四个分量（训练抽样、训练污染、校准抽样、校准污染）并非分析松弛造成的冗余项，本文构造了一个正则非对称位置子模型 $X=0, Y=\theta+\varepsilon$（$\theta \in [-h_0/2, h_0/2]$，噪声密度 $g$ 满足局部 KL/TV 界及非对称性导致 $q_g'(0) \neq 0$）。在标准绝对残差 SCP 架构下，任何可测（含随机化）估计器 $\widehat{\theta}(\mathcal{D}_1)$ 都无法在最坏情况下逃避长度偏离。

证明采用概率尾部极小极大准则（因为无界 $Q_2$ 会以 $\delta_2^{n_2}$ 概率使期望区间长度发散），分四步构造最不利实例：训练抽样项通过 Le Cam 两点 KL 不可区分性得到 $\Omega(L_\star n_1^{-1/2})$；训练污染项利用两个 Huber 邻域在 $\mathrm{TV}(P_{\theta_-}, P_{\theta_+}) \le \delta_1/(1-\delta_1)$ 时存在公共混合分布的重叠引理得到 $\Omega(L_\star \delta_1)$；校准抽样项利用 Beta 阶统计量的一致反集中性得到 $\Omega(n_2^{-1/2}/r_\star)$；校准污染项通过耦合低分与高分点质量污染得到 $\Omega(\delta_2/r_\star)$。汇总后得到局部极小极大下界（Theorem 4.2 / B.1）：

$$\Omega\!\left(L_\star\bigl(n_1^{-1/2}+\delta_1\bigr)+\frac{n_2^{-1/2}+\delta_2}{r_\star}\right)$$

论文进一步在附录 B.9 中构造了一个基于 $\tanh(y/\sigma)$ 有界变换的 M-估计器，证明在固定置信度下该子模型上可达到与下界同阶的上界，从而在常数因子意义下确立了绝对残差 SCP 区间长度偏离速率的局部紧致性。

**3. 校准污染精确最坏情况与名义水平修正：锁定崩溃阈值 $\alpha$ 与覆盖修正的渐近紧致性**

上界只给出了由局部密度下界 $r_0$ 控制的一阶放大因子，未能说明当 $\delta_2$ 逼近 $\alpha$ 时究竟如何崩溃。本文直接求解 $\mathfrak{D}_\alpha(\delta_2) := \sup_{Q_2} 2|q(P_0; P_2) - q(P_0; P_0)|$（Proposition 4.1）：当 $0 \le \delta_2 < \alpha$ 时，精确最坏情况偏离等于 $2\max\{q_+(\delta_2) - q(P_0; P_0),\, q(P_0; P_0) - q_-(\delta_2)\}$，且最大收缩由零分数点质量 $M=0$ 达到，最大膨胀由任意高于 $q_+(\delta_2)$ 的点质量达到；一旦 $\delta_2 \ge \alpha$，令污染分数 $M \to \infty$ 即可使最大膨胀发散到 $+\infty$，而收缩始终有界。由此证明 $\alpha$ 是区间长度鲁棒性的精确崩溃阈值，且崩溃完全由膨胀驱动。

在覆盖率一侧，针对低分污染导致的区间收缩与干净测试集欠覆盖问题，Barber et al. (2023) 曾给出乘法名义水平修正 $\alpha'_{\mathrm{tight}} = \alpha(1-\delta_2)$。本文通过 Proposition 4.2 证明该修正是渐近紧致的：对任意严格大于 $\alpha(1-\delta_2)$ 的名义水平 $\alpha'$，都存在标准正态干净分布与零点质量污染分布，使得当 $n_2$ 足够大时，在污染分布 $P_2$ 上仍满足 $1-\alpha'$ 覆盖，但在干净分布 $P_0$ 上必然跌破 $1-\alpha$。

**4. 多分数推广与集合对称差度量：覆盖 CQR、自适应残差及区间中心位移**

单纯比较区间长度可能忽略预测器中心偏移带来的集合错位，同时实际应用常使用异方差感知的 CQR 或自适应残差分数（Adaptive）。对于集合级差异，论文用对称差的 Lebesgue 测度 $\sup_x \mathrm{Leb}(C_{\mathrm{cont}}(x) \triangle C_{\mathrm{clean}}(x))$ 衡量污染区间与预言机区间的整体偏差，发现中心位移复用同一训练事件即可控制，不增加额外失败概率（Corollary 4.1，仅训练项系数从 2 变为 4）。

对于 CQR，分数 $R^{\mathrm{CQR}} = \max\{\ell(x)-y, y-u(x)\}$ 对上下分位数回归器 $(\ell, u)$ 呈 1-Lipschitz，只需假设双回归器分量一致替换稳定即可得到与绝对残差平行的加法界（长度偏离含 $4\varepsilon_{\mathrm{train}}^{\mathrm{CQR}} + 2\varepsilon_{\mathrm{cal}}^{\mathrm{CQR}}$）。对于自适应残差 $R^{\mathrm{Adaptive}} = |y-\mu(x)|/\sigma(x)$，任意校准污染下不存在一致加法分数扰动界；论文在全局正尺度下界 $\sigma \ge \underline{\sigma} > 0$ 下改用**乘法-加法阶统计量比较**（Lemma B.2），直接将扰动绑定在目标经验分位数而非最大残差上，避免了要求响应或残差有界的强假设。

## 实验关键数据

### 主实验
论文在合成回归数据（$d=5$，36 个固定基函数的 $\ell_2$-正则化中位数/分位数回归，$n_1=n_2=5000$，$n_{\mathrm{test}}=10000$，$\alpha=0.1$，20 次重复）和四个 LIBSVM 真实数据集（Abalone, California Housing, CPU Small, YearPredictionMSD，3 层 ReLU MLP）上验证了训练/校准污染机制与名义水平修正效果。下表汇总了低分校准污染下采用乘法修正 $\alpha' = \alpha(1-\delta_2)$ 在 191 个污染水平（$\delta_2 \in [0, 0.95]$）和三种分数（Absolute, Adaptive, CQR）上的平均干净测试覆盖率范围（来自附录 C.5 与 Table 5）：

| 数据集 | 特征维数 $d$ | 校准集大小 $n_{\mathrm{cal}}$ | 乘法修正 $\alpha(1-\delta_2)$ 平均覆盖率范围 | 说明（目标覆盖率 $0.90$） |
|--------|--------------|-----------------------------|---------------------------------------------|--------------------------|
| Synthetic ($\sigma=3$) | 5 | 5,000 | 0.897 – 0.904 | 紧贴目标 0.90，无发散 |
| Abalone | 8 | 1,670 | 0.916 – 0.934 | 全网格高于 0.90 |
| California Housing | 8 | 8,256 | 0.888 – 0.899 | 接近 0.90，略有小幅波动 |
| CPU Small | 12 | 3,276 | 0.886 – 0.908 | 围绕 0.90 保持稳定 |
| YearPredictionMSD | 90 | 5,000 | 0.887 – 0.897 | 接近 0.90，高维下稳定 |

### 消融实验
论文在合成与真实数据上系统对照了不同污染阶段、污染族、修正规则及替换方式（Bernoulli 替换 vs. 固定比例替换）对区间长度偏差的影响（综合正文字段 §5.1–§5.2 与附录 C–E）：

| 对照配置 | 关键指标 / 现象 | 说明 |
|----------|----------------|------|
| 仅训练污染（点质量 $Q_1 = \mathrm{Dirac}(x^\star, -80)$） | 预测器最大扰动斜率 $56.37 \pm 5.28$ | 长度偏离随 $\delta_1$ 近似线性平稳增长，无 $\alpha$ 处突变 |
| 仅校准污染（同一点质量 $Q_2$） | $\delta_2 \uparrow \alpha=0.1$ 时长度偏离急剧陡增 | 干净分数局部密度最小值 $\widehat{r}_0(\delta_2)$ 随 $\delta_2$ 单调下降，印证 $r_0^{-1}$ 放大效应与 $\alpha$ 崩溃阈值 |
| 联合污染 $(\delta_1, \delta_2)$ | 两阶段效应叠加放大 | 增大 $\delta_1$ 抬高所有 $\delta_2$ 下的基线偏离，靠近 $\delta_2 \approx \alpha$ 时仍由校准端主导陡升 |
| 乘法修正 $\alpha(1-\delta_2)$ vs. 加法修正 $\alpha-\delta_2$ | 加法规则在 $\delta_2 = 0.1$ 处区间长度发散至 $+\infty$ | 乘法规则在 $\delta_2 \in [0, 0.95]$ 全区间保持有限长度与近 0.90 覆盖，加法规则过于保守且 $\delta_2 > \alpha$ 无定义 |
| Bernoulli 替换 vs. 固定比例替换（$k=\lfloor n\delta \rfloor$） | 固定比例消除了 $\delta_2$ 接近 $\alpha$ 前的提前抬头 | 验证理论差异：固定比例去除训练/校准替换计数的随机二项波动，保留相同的渐近污染项 |

### 关键发现
- **两阶段敏感度截然不同**：训练污染通过稳定性常数 $L$ 产生随 $\delta_1$ 线性增长的温和偏差；校准污染通过 $1/((1-\delta_2)r_0)$ 在 $\delta_2$ 接近 $\alpha$ 时触发非线性陡升，是导致区间长度崩溃的主导来源。
- **不同非一致性分数的抗污染表现因污染族而异**：在合成数据的「协变量偏移 + 异方差噪声」复合污染下，Adaptive 分数的最大长度变化远小于 Absolute 和 CQR；而在四个真实数据集上，四种结构化污染族中「均值偏移（Mean shift）」在所有数据集和所有分数上都造成了最大的平均长度偏离，且大多数前崩溃区间的结构化污染都低于有限高分（$M=200$）Dirac 参考曲线。
- **乘法名义水平修正实用性显著优于朴素加法修正**：在低分污染导致严重欠覆盖时，$\alpha' = \alpha(1-\delta_2)$ 在 $\delta_2$ 高达 $0.95$ 时依然维持接近 $0.90$ 的干净测试覆盖率且区间长度有限，而朴素加法修正 $\alpha - \delta_2$ 在 $\delta_2 = \alpha$ 即彻底退化为无穷长区间。

## 亮点与洞察
- **对任意污染分布一致成立的干净分解**：用 Bernoulli 耦合把训练污染与抽样误差隔离，并借助 CDF 夹逼直接规避了污染分数分布 $Q_2$ 的尾部与矩假设，彻底解决了既有 Wasserstein 界在无界离群点下发散的问题。
- **自适应分数的乘法-加法阶统计量比较技巧**：针对 Adaptive 分数除以拟合尺度 $\sigma(x; \mathcal{D}_1)$ 后无法在任意校准离群点上获得一致加法误差的难题，通过双向不等式 $R(\mathcal{D}_1) \le (1+\kappa)R(P_0) + \beta$ 直接约束第 $k_{n_2}$ 阶统计量，使界只依赖目标分位数 $q_{\mathrm{Adaptive}}(P_0; P_0)$ 而非最大残差，这一思路可直接迁移到其他带归一化尺度的鲁棒分位数分析中。
- **极小极大下界采用概率尾部准则而非期望损失**：作者敏锐指出当 $\delta_2 > 0$ 且 $Q_2$ 无界时，全部校准点落入污染分量的 $\delta_2^{n_2}$ 小概率事件会使期望长度损失直接无穷大，因此转向固定概率尾部极小极大准则才让上下界真正可比，这是一个非常严谨的统计理论洞察。

## 局限与展望
- **仅分析标准未修改的分裂共形回归**：论文未涵盖交叉共形（cross-conformal）、全共形或近年兴起的直接优化区间长度/体积的共形方法，也未分析高维多变量预测集体积在污染下的表现。
- **理论假设与深度网络实验存在一定落差**：一致替换稳定性（Definition 4.1）虽然在 $\ell_2$-正则化线性分位数回归和构造的 $\tanh$ 位置估计器上被严格验证，但真实数据实验使用的 3 层 ReLU 神经网络并未给出显式 $L$ 常数，且局部密度下界 $r_0$ 在实际未知分布中难以预先估计。
- **固定子模型常数与实际非对抗污染的保守性**：极小极大下界建立在 1 维截距非对称位置子模型上，其常数依赖固定子模型；实证结果也显示，实际结构化污染造成的长度偏离远小于最坏情况 Dirac 参考曲线，未来可研究在受限污染类（如次高斯或有界偏移）下更紧的自适应界以及抗污染长度优化算法。

## 相关工作与启发
- **vs Lei et al. (2018)**：Lei et al. 建立了干净数据下分裂共形区间长度收敛到总体预言机的有限样本分析；本文将其拓展至训练与校准双阶段 Huber 污染，当 $\delta_1 = \delta_2 = 0$ 时退化为 Lei et al. 的干净抽样误差分解。
- **vs Clarkson et al. (2024)**：Clarkson et al. 用 1-Wasserstein 距离和 $\Theta(\sqrt{n_2})$ 因子界定校准污染下期望阶统计量偏差，在无界污染下可能发散；本文给出的高概率界对任意 $Q_2$ 一致成立，且清晰分离出 $O(n_2^{-1/2})$ 抽样项与 $O(\delta_2 / ((1-\delta_2)r_0))$ 渐近污染项。
- **vs Barber et al. (2023)**：Barber et al. 在非可交换框架下推导出 Huber 校准污染的干净覆盖乘法修正 $\alpha' = \alpha(1-\delta_2)$；本文不仅证明了该修正在渐近意义下的紧致性（Proposition 4.2），还补齐了区间长度效率与崩溃阈值 $\alpha$ 的系统理论刻画。
- **vs Yang et al. (2026, EnCP)**：EnCP 通过集成划分与投票修改共形算法以防御有界数据投毒；本文则剖析未经修改的标准 SCP 在任意分布污染下的固有效率退化边界，为后续设计鲁棒共形算法提供基准。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次在双阶段 Huber 污染下系统刻画分裂共形区间长度的一致上界、匹配极小极大下界与精确崩溃阈值，问题切入精准。
- 实验充分度: ⭐⭐⭐⭐☆ 合成与 4 个真实回归数据集上系统验证了三类分数、四种结构化污染族、覆盖修正与固定比例替换，但正文未给出主结果汇总数值表，多以曲线呈现。
- 写作质量: ⭐⭐⭐⭐⭐ 符号体系规范、假设与适用范围边界交代极为诚实清晰，主文脉络与附录完整证明衔接顺畅。
- 价值: ⭐⭐⭐⭐☆ 为高风险回归场景中评估共形预测区间在脏数据下的效率退化与崩溃风险提供了清晰的理论标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Quantitative Bounds for Length Generalization in Transformers](../../ICLR2026/learning_theory/quantitative_bounds_for_length_generalization_in_transformers.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2027\] Classification with Abstention under Class-Conditional Error Constraints: Minimax Rate and Algorithm](classification_with_abstention_under_class-conditional_error_constraints_minimax.md)
- [\[AAAI 2026\] A Switching Framework for Online Interval Scheduling with Predictions](../../AAAI2026/learning_theory/a_switching_framework_for_online_interval_scheduling_with_pr.md)
- [\[ICLR 2026\] Singleton-Optimized Conformal Prediction](../../ICLR2026/learning_theory/singleton-optimized_conformal_prediction.md)

</div>

<!-- RELATED:END -->
