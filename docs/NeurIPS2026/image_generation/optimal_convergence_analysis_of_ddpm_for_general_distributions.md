---
title: >-
  [论文解读] Optimal Convergence Analysis of DDPM for General Distributions
description: >-
  [NeurIPS 2026][图像生成][扩散模型] 本文针对一般数据分布建立了DDPM采样器的细粒度收敛性理论，在松弛的非均匀Lipschitz光滑性条件下证明了TV距离收敛速度为 $\widetilde{O}(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T})$（当 $L \le \mathrm{poly}(\log(dT))$ 时达到最优的 $\widetilde{O}(\frac{\sqrt{d}}{T})$），首次在理论上证明DDPM享有与确定性DDIM相同的 $\sqrt{d}$ 维度依赖，并建立了紧匹配的理论下界。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "扩散模型"
  - "DDPM"
  - "采样收敛速度"
  - "非均匀Lipschitz条件"
  - "维度依赖下界"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Optimal Convergence Analysis of DDPM for General Distributions

**会议**: NeurIPS 2026  
**arXiv**: [2510.27562](https://arxiv.org/abs/2510.27562)  
**领域**: 图像生成  
**关键词**: 扩散模型, DDPM, 采样收敛速度, 非均匀Lipschitz条件, 维度依赖下界  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/](https://papernotes.org/NeurIPS2026/image_generation/optimal_convergence_analysis_of_ddpm_for_general_distributions/)  

## 一句话总结
本文针对一般数据分布建立了DDPM采样器的细粒度收敛性理论，在松弛的非均匀Lipschitz光滑性条件下证明了TV距离收敛速度为 $\widetilde{O}(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T})$（当 $L \le \mathrm{poly}(\log(dT))$ 时达到最优的 $\widetilde{O}(\frac{\sqrt{d}}{T})$），首次在理论上证明DDPM享有与确定性DDIM相同的 $\sqrt{d}$ 维度依赖，并建立了紧匹配的理论下界。

## 研究背景与动机
基于分数的扩散生成模型（Diffusion Models）在图像、音频及多模态生成中取得了惊人的经验成功。在两类主流采样流派中，基于反向随机微分方程离散化的随机采样器DDPM（Ho et al., 2020）与基于概率流常微分方程的确定性采样器DDIM（Song et al., 2021）占据了核心地位。然而，现有关于离散时间DDPM采样收敛速率的理论保障仍显著滞后于实践表现。此前针对DDPM收敛性的前沿工作（如Li & Yan, 2024b）在总变差（TV）距离下仅能建立 $\widetilde{O}(d/T)$ 的线性维度依赖速率，而针对DDIM的分析在全局Lipschitz光滑假设 $\widetilde{L}$ 下已经能够实现 $\widetilde{O}(\widetilde{L}^2\sqrt{d}/T)$ 的 $\sqrt{d}$ 维度收敛。这导致理论界长期存在一种直觉性推测：DDPM由于每一步引入随机高斯扰动累积噪声，在维度 $d$ 上可能本质上慢于确定性DDIM。

这种理论差距的核心矛盾在于：高维连续图像与多模态数据通常不满足严苛的全局Lipschitz连续性条件（即要求全空间上分数函数梯度有界，$\|\nabla s_\tau^\star(x)\|_{\mathsf{op}} \le \widetilde{L}$ 对所有 $x$ 成立），对于常见的高斯混合模型（GMM）等实际多模态分布，其全局Lipschitz常数往往发散到无穷（$\widetilde{L}=\infty$）。更为严峻的是，以往分析在离散化误差控制中采用粗粒度的泰勒展开或统一加权，未能精准捕捉反向过程中分数演化与前向高斯微扰方差之间的代数对齐机制，从而凭空放大了对环境维度 $d$（在现代生成任务中常高达 $10^4 \sim 10^6$）的依赖阶数。

本文的切入角度是：通过构建一个与前向扩散具有相同单步边缘分布且精确对齐高斯协方差的连续时间辅助反向过程，将离散化误差转化为分数时间导数的积分分析，并引入以噪声时间尺度归一化的非均匀Lipschitz条件。**核心 idea：引入噪声归一化非均匀Lipschitz光滑性条件 $\mathbb{P}(\tau\|\nabla \bar{s}_\tau^\star(\bar{X}_\tau)\|_{\mathsf{op}} \le L) \ge 1-d^{-4}$，通过构造边缘分布严格对齐的概率流ODE辅助反向过程拆解离散化与得分估计误差，首次证明DDPM达到与DDIM完全一致的 $\widetilde{O}(\sqrt{d}/T)$ 维度收敛率，并证明该收敛阶在多项式对数因子下不可改进。**

## 方法详解

### 整体框架
DDPM采样分析的目标是衡量离散化逆向采样链 $Y_T \sim \mathcal{N}(0, I_d) \to Y_{T-1} \to \cdots \to Y_0$ 所生成的分布 $p_{Y_1}$ 与前向加噪过程边缘分布 $p_{X_1}$（及其极限真实数据分布 $p_{\mathsf{data}}$）之间的统计距离（TV距离或KL散度）。为跨越离散高斯扰动与真实扩散轨迹之间的鸿沟，作者构造了一个连续-离散混合的辅助反向过程 $\widehat{X}_t$：在每一个离散区间内利用概率流ODE（Probability Flow ODE）做连续时间确定性推演，随后注入与DDPM完全相等的条件高斯噪声。利用KL散度的链式法则，总变差误差被精确拆解为初始高斯截断误差、单步高斯条件分布均值偏差（离散化误差）以及分数网络估计误差三部分。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["目标分布前向加噪 X_0 ~ p_data 到 X_T"] --> B["时间归一化非均匀光滑性刻画<br/>高概率界约束 tau * ||nabla s_tau||_op <= L"]
    B --> C["构造边缘分布严格对齐的辅助反向过程<br/>概率流ODE推演 + 离散高斯噪声对齐"]
    C --> D["单步条件分布高斯KL散度精确展开<br/>误差分解为均值偏差 xi_{t-1} 与得分误差"]
    D --> E["精确积分恒等式与条件协方差分析<br/>将离散化差分转化为分数时间导数积分"]
    E --> F["匹配理论下界证明 KL >= c_low * d / T^2<br/>确立 DDPM 最优 d^{1/2} 维度依赖与理论紧性"]
```

### 关键设计

**1. 非均匀Lipschitz光滑性条件：摆脱全局光滑性假定**

以往扩散模型理论通常假设分数函数全局梯度有界，即存在常数 $\widetilde{L}$ 使得对全空间所有 $x \in \mathbb{R}^d$ 均有 $\|\nabla \bar{s}_\tau^\star(x)\|_{\mathsf{op}} \le \widetilde{L}$。然而在扩散初期（$\tau \to 0$ 阶段，即接近原始数据流形时），由于未被充分高斯模糊，数据分数的梯度容易急剧爆炸，且多高斯混合模型（GMM）在全空间的全局Lipschitz常数往往为无穷大。为此，本文提出了度量噪声尺度归一化梯度的非均匀Lipschitz条件：

$$\mathbb{P}\left(\tau \|\nabla \bar{s}_\tau^\star(\bar{X}_\tau)\|_{\mathsf{op}} \le L\right) \ge 1 - \frac{1}{d^4}$$

该条件不仅放宽为前向轨迹分布下的高概率界（允许低概率稀疏区域出现奇异性），而且引入了时间衰减因子 $\tau$，允许物理梯度 $\|\nabla \bar{s}_\tau^\star(X_\tau)\|_{\mathsf{op}}$ 在 $\tau \to 0$ 处以 $O(L/\tau)$ 的速率发散。作者严格证明：对于任意有限分量的高斯混合模型，该参数满足 $L \lesssim \log(d)\log(H)$；对于独立坐标分布，满足 $L \lesssim \log d$；对于单高斯分布，恒有 $L = 1$。这表明对于绝大多数常用实际分布，非均匀光滑常数 $L$ 仅为多项式对数阶，彻底化解了传统理论中假设过强与现实脱节的问题。

**2. 边缘对齐的辅助反向过程：消除离散化方差累积**

为了在无需追踪完整连续扩散轨迹耦合的前提下控制离散化步进误差，本文构造了一个巧妙的辅助反向序列 $\{\widehat{X}_t\}_{t=1}^T$。设 $\Phi_{\tau_1 \to \tau_2}(x)$ 表示由概率流ODE $\mathrm{d}\frac{x_\tau}{\sqrt{1-\tau}} = -\frac{\bar{s}_\tau^\star(x_\tau)}{2(1-\tau)^{3/2}}\mathrm{d}\tau$ 定义的确定性映射。辅助反向过程从 $\widehat{X}_T \sim p_{X_T}$ 出发，按如下规则递推：

$$\widehat{X}_{t-1} = \frac{\sqrt{\overline{\alpha}_{t-1}}}{\sqrt{1-\widehat{\tau}_{T-t+2}}} \Phi_{\tau_{T-t+1} \to \widehat{\tau}_{T-t+2}}(\widehat{X}_t) + \frac{\sigma_t}{\sqrt{\alpha_t}} Z_t$$

其中精细选取内插时刻 $\widehat{\tau}_{T-t+2} = 1 - \frac{\overline{\alpha}_t}{2\alpha_t - 1}$，并注入高斯扰动 $Z_t \sim \mathcal{N}(0, I_d)$。作者通过数学归纳法证明了核心引理（Lemma 1）：在所有离散时间步 $1 \le t \le T$ 上，辅助变量严格保持边缘同分布特性，即 $\widehat{X}_t \stackrel{\rm d}{=} X_t$。这一设计的精妙之处在于：给定当前状态 $x_t$，辅助过程 $\widehat{X}_{t-1}$ 与真实的DDPM采样器 $Y_{t-1}$ 的条件分布均为协方差完全同构的高斯分布，其KL散度严格退化为纯均值向量之间的欧氏距离，一举消除了随机离散化导致的复杂高阶协方差交叉失配。

**3. 精确积分恒等式与条件协方差分析：斩断高阶维度膨胀**

在展开条件均值差 $\xi_{t-1}(x_t)$ 时，DDPM参数采用标准步长配比 $\eta_t = 1 - \alpha_t$ 与 $\sigma_t^2 = 1 - \alpha_t$。传统分析直接对分数做粗略一阶差分，会导致 $O(d)$ 尺度的迹项累加。本文利用代数分解，构造恒等式将步长系数 $\eta_t s_t^\star(x)$ 严格写成核积分的形式：

$$\eta_t s_t^\star(x) = \sqrt{\overline{\alpha}_t} \int_{\widetilde{\tau}_{T-t+2}}^{\tau_{T-t+1}} \frac{\sqrt{\tau_{T-t+1}}\bar{s}_{\tau_{T-t+1}}^\star(x)}{2(1-\tau)^{3/2}\tau^{1/2}} \mathrm{d}\tau$$

这使得差分向量 $\xi_{t-1}(x_t)$ 可以通过微积分基本定理表达为分数对时间变化率 $\frac{\partial \sqrt{\tau}\bar{s}_\tau^\star(x_\tau)}{\partial \tau}$ 在小区间上的精确积分。通过进一步将时间偏导展开为分数梯度与高斯后验协方差 $\Sigma_\tau(x) = \mathsf{Cov}(Z \mid \sqrt{1-\tau}X_0 + \sqrt{\tau}Z = x)$ 的复合结构，作者证明了高阶项对期望算子范数的可控性：

$$\sum_{t=2}^T \frac{\overline{\alpha}_t}{1-\overline{\alpha}_t} \int_{\widetilde{\tau}_{T-t+2}}^{\tau_{T-t+1}} \frac{\mathbb{E}_{x_\tau \sim \bar{X}_\tau}\|\Sigma_\tau(x_\tau)\|_{\mathsf{op}}^2}{(1-\tau)^2}\mathrm{d}\tau \lesssim \min\{L^2, d\} \log T$$

当 $L < \sqrt{d}$ 时，该项被非均匀Lipschitz常数 $L^2$ 控制；即使在极端无光滑性假设下（$L = \infty$），该项仍能利用方差迹恒等式被 $d$ 控制。由此，单步误差在全步求和下仅产生 $O(d \min\{L^2, d\} / T^2)$ 的KL误差，开平方后得到紧致的 $\widetilde{O}(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T})$ TV收敛界。

**4. 渐近紧致理论下界：确立 $\sqrt{d}$ 收敛速度的不可超越性**

为证明本文理论结果的不可改进性，作者针对经典球对称高斯目标分布 $p_{\mathsf{data}} = \mathcal{N}(0, \lambda I_d)$（$\lambda \ge 2$）推导了oracle精确分数下的分析下界。由于逆向过程每一步均保持高斯性质，反向离散方差序列 $\widehat{\lambda}_t$ 满足严密的非线性递推式。作者通过对递推式做全局解耦展开，证明了最终生成协方差相对真实边缘方差的漂移满足 $|\frac{\widehat{\lambda}_1}{\lambda_1} - 1| \ge \frac{C}{T}$。代入高斯KL散度精确解析式后，得到不可逾越的理论下界：

$$\mathsf{KL}(p_{X_1} \| p_{Y_1}) \ge \frac{c_{\mathsf{low}} d}{T^2} \implies \mathsf{TV}(p_{X_1}, p_{Y_1}) \ge \Omega\left(\frac{\sqrt{d}}{T}\right)$$

该下界直接证实：即使面对最简单的高斯分布（此时 $L=1$），任何多项式学习率退火策略下的标准DDPM采样器在TV距离下的收敛速度都不可能优于 $\Omega(\sqrt{d}/T)$。这证明了本文上界的维度依赖与步数依赖同时达到了渐近紧致（Tightness）。

### 损失函数 / 训练策略
本文重点分析采样推理阶段的收敛行为，但对训练侧得分函数的估计误差给出了极具包容性的加权刻画。传统理论要求无加权平均 $L_2$ 误差 $\widetilde{\varepsilon}_{\mathsf{score}}^2 = \frac{1}{T}\sum_{t=1}^{T-1} \mathbb{E}[\|s_t - s_t^\star\|_2^2] \le \epsilon^2$。本文放宽为时间加权得分误差：

$$\varepsilon_{\mathsf{score}}^2 := \frac{1}{T}\sum_{t=1}^{T-1} (1-\overline{\alpha}_t) \mathbb{E}_{x_t \sim p_{X_t}}\left[\|s_t(x_t) - s_t^\star(x_t)\|_2^2\right]$$

在所采用的步长退火策略（式10/11，即早期 $\beta_1 = T^{-c_0}$，递增步长满足 $\overline{\alpha}_{t-1} - \overline{\alpha}_t \le \frac{c\log T}{T}\overline{\alpha}_t(1-\overline{\alpha}_t)$）下，扩散早期步数（$t$ 较小，$1-\overline{\alpha}_t \approx 0$）所对应的权重极其微小。这意味着采样器能够容忍在近纯净数据流形附近（高频细节区域）存在较大的神经网络预估误差，进一步降低了对得分网络全局拟合能力的理论苛求。

## 实验关键数据

### 主实验
论文通过具有对角协方差的多元高斯目标分布（$p_{\mathsf{data}} = \mathcal{N}(0, \mathrm{diag}(\sigma_1^2, \dots, \sigma_d^2))$，其中 $\sigma_i^2 \stackrel{\rm i.i.d.}{\sim} \mathrm{Unif}[0, 10]$）在精确分数假设下，对理论收敛阶数与渐近界进行数值验证，并将本文建立的收敛率与现有代表性理论成果进行系统对比：

| 理论工作 / 方法 | 采样器类型 | 关键假设条件 | TV收敛速率 | KL收敛速率 | 目标维度依赖 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chen et al. (2024) | DDIM (ODE) | 全局Lipschitz $\widetilde{L}$，有界二阶矩 | $\widetilde{O}\left(\frac{\widetilde{L}^2 \sqrt{d}}{T}\right)$ | - | $O(\sqrt{d})$ |
| Li & Yan (2024b) | DDPM (SDE) | 有界二阶矩，无额外光滑性 | $\widetilde{O}\left(\frac{d}{T}\right)$ | - | $O(d)$ |
| Jain & Zhang (2025) | DDPM (SDE) | 最小二阶矩假定 | - | $\widetilde{O}\left(\frac{d^2}{T^2}\right)$ | $O(d)$ (TV等价) |
| **本文 (Theorem 1, 一般L)** | **DDPM (SDE)** | **非均匀Lipschitz $L$** | $\widetilde{O}\left(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T}\right)$ | $\widetilde{O}\left(\frac{d\min\{L^2,d\}}{T^2}\right)$ | **$O(\sqrt{d})$ (当 $L \le \sqrt{d}$)** |
| **本文 (常见分布/GMM)** | **DDPM (SDE)** | **$L \le \mathrm{poly}(\log(dT))$** | $\widetilde{O}\left(\frac{\sqrt{d}}{T}\right)$ | $\widetilde{O}\left(\frac{d}{T^2}\right)$ | **$\Theta(\sqrt{d})$ (达到紧致下界)** |
| **本文 (极端情况 $L=\infty$)** | **DDPM (SDE)** | **仅二阶矩 (Assumption 1)** | $\widetilde{O}\left(\frac{d}{T}\right)$ | $\widetilde{O}\left(\frac{d^2}{T^2}\right)$ | $O(d)$ (匹配此前最优) |

### 消融实验
为验证理论定理中对迭代步数 $T$ 与维度 $d$ 的幂律渐近标度（Scaling Law），作者在实验中固定单变量并扫描另一变量，记录真实高斯输出与前向边缘分布之间的精确KL散度：

| 实验配置 | 变化参数范围 | 控制固定参数 | 经验拟合收敛率 | 理论预测收敛率 | 结论吻合度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **步数敏感度测试** | $T \in [100, 10000]$ (对数扫描) | 维度固定 $d = 100$ | $\mathrm{KL} \propto T^{-2.01} \log^2 T$ | $\Theta\left(\frac{d \log^4 T}{T^2}\right)$ | 强吻合（斜率严格贴合 $T^{-2}$） |
| **维度扩展度测试** | $d \in [10, 1000]$ (线性/对数) | 步数固定 $T = 1000$ | $\mathrm{KL} \propto d^{0.99}$ | $\Theta\left(\frac{d \log^4 T}{T^2}\right)$ | 强吻合（KL随 $d$ 严格线性增长） |
| **方差调度对比 (下界)** | $\sigma_t^2$ 选取三类标准调度 | $\lambda = 2.0, d = 50$ | $\mathrm{KL} \ge c_{\mathrm{low}} d/T^2$ | $\Omega(d/T^2)$ | 证实三种方差配置均不可突破下界 |

### 关键发现
- 在固定维度 $d=100$ 下改变迭代次数从 $100$ 到 $10000$ 时，实测KL散度曲线与理论预测曲线 $O(\log^2 T / T^2)$ 严丝合缝重合，证实采样总变差距离确实以 $T^{-1}$ 速率下降，消除了任何高阶步数衰减假象。
- 在固定步数 $T=1000$ 下将环境维度从 $10$ 放大到 $1000$ 时，KL散度呈现极为标准的正比例线性扩张（斜率截距稳定），因 $\mathrm{TV} \le \sqrt{\mathrm{KL}/2}$，该实验无可辩驳地验证了DDPM的真实TV误差对环境维度的依赖必然为 $\sqrt{d}$，此前文献的线性 $d$ 依赖纯粹是理论证明技术的松弛所致。
- 理论结果对DDIM与DDPM的比较带来了全新洞见：在维度依赖层面上，DDPM与DDIM均为 $\sqrt{d}$；在光滑度常数上，DDPM仅线性依赖于更小的非均匀常数 $L$，而DDIM二次依赖于全局常数 $\widetilde{L}^2$。因此，DDIM在少步数下的经验性优势并非源自维度诅咒的差异，而应归结于更高阶的离散化求解器结构。

## 亮点与洞察
- **将全局光滑性替换为非均匀高概率界**：采用时间归一化参数 $\tau\|\nabla \bar{s}_\tau^\star(X_\tau)\|_{\mathsf{op}} \le L$ 刻画真实数据分布，不仅使理论能覆盖具有无穷全局Lipschitz常数的多高斯混合模型，而且巧妙地把数据内在几何与加噪时间尺度的交互纳入收敛框架。
- **构造边缘对齐的连续-离散辅助反向链**：通过在离散区间嵌入概率流ODE映射并配比注入精确协方差高斯噪声，保证辅助变量 $\widehat{X}_t \stackrel{\rm d}{=} X_t$ 始终成立，彻底将复杂的概率分布距离化简为纯条件高斯均值偏差积分。
- **消除对扩散采样机制的认知偏见**：从理论上证伪了“DDPM由于高斯随机扰动必然比DDIM遭受更严重的维度惩罚”的普遍直觉，证明随机性扰动只要方差调度正确，其在积分路径上具有自均值化（Self-averaging）效应，不会恶化维度阶数。

## 局限与展望
- **收敛界包含对数冗余因子**：理论上推导的KL散度上界包含 $\log^4 T$ 等多项式对数因子，与实验中观测到的微弱对数依赖仍有细微差距，完全消解这些对数项需要更精细的随机积分局部浓度不等式。
- **依赖预设的学习率调度与方差结构**：当前定理和匹配下界严格依赖于多项式收敛学习率调度与经典的三种 $\sigma_t^2$ 形式，对于任意自由调度的通用理论推广仍有待探索。
- **未结合数据低维流形假设**：实际图像数据往往位于低内蕴维数（Low Intrinsic Dimension）的紧致流形上，本工作以环境维度 $d$ 为基准，未来若能将非均匀Lipschitz条件与内蕴维度流形几何相结合，有望将收敛率进一步压缩至与内蕴维度相关。

## 相关工作与启发
- **vs Li & Yan (2024b)**: 该工作给出了无光滑性假设下的最佳DDPM TV收敛率 $O(d/T)$；本文引入非均匀Lipschitz条件后将维度阶数从 $d$ 大幅降低为 $\sqrt{d}$，并在 $L \to \infty$ 的极端退化情况下仍能严格退回匹配其 $O(d/T)$ 的基准速率。
- **vs Chen et al. (2024)**: 该工作为确定性DDIM建立了 $\widetilde{O}(\widetilde{L}^2 \sqrt{d}/T)$ 的收敛界，高度依赖全局光滑常数 $\widetilde{L}$；本文针对随机性DDPM实现了同等的 $\sqrt{d}$ 维度依赖，并将光滑性依赖从全局二次项 $\widetilde{L}^2$ 优化至局部时间归一化的线性项 $L$。
- **vs Jain & Zhang (2025)**: 该工作建立了最小假定下的DDPM KL散度收敛速率 $\widetilde{O}(d^2/T^2)$；本文在非均匀Lipschitz条件下将KL散度显著收敛至 $\widetilde{O}(d/T^2)$，并通过高斯目标下界证明了 $\frac{d}{T^2}$ 的最优性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次打破DDPM线性维度壁垒，引入非均匀Lipschitz条件与边缘对齐反向过程极具理论创见。
- 实验充分度: ⭐⭐⭐⭐ 提供了对角多元高斯分布下KL散度的闭式解析数值验证，严格对齐了维度与步数的渐近幂律，若有真实图像生成定量对比则更佳。
- 写作质量: ⭐⭐⭐⭐⭐ 数学论证严谨优雅，引理层层递进，主定理与下界互为印证，结构高度自洽。
- 价值: ⭐⭐⭐⭐⭐ 为扩散模型采样加速与误差理论奠定了坚实的理论基石，澄清了DDPM与DDIM的理论维度本质。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Diffusion Models Are Statistically Optimal for Learning Low-Dimensional Multi-Modal Distributions](../../ICML2026/image_generation/diffusion_models_are_statistically_optimal_for_learning_low-dimensional_multi-mo.md)
- [\[ICML 2026\] Learning General Causal Structures with Hidden Dynamic Process for Climate Analysis](../../ICML2026/image_generation/learning_general_causal_structures_with_hidden_dynamic_process_for_climate_analy.md)
- [\[CVPR 2026\] Flow Matching for Multimodal Distributions](../../CVPR2026/image_generation/flow_matching_for_multimodal_distributions.md)
- [\[ICLR 2026\] Multi-Subspace Multi-Modal Modeling for Diffusion Models: Estimation, Convergence and Mixture of Experts](../../ICLR2026/image_generation/multi-subspace_multi-modal_modeling_for_diffusion_models_estimation_convergence_.md)
- [\[AAAI 2026\] SAGA: Learning Signal-Aligned Distributions for Improved Text-to-Image Generation](../../AAAI2026/image_generation/saga_learning_signal-aligned_distributions_for_improved_text-to-image_generation.md)

</div>

<!-- RELATED:END -->
