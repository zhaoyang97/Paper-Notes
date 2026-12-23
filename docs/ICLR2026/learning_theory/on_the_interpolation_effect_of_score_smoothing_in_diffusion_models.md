---
title: >-
  [论文解读] On the Interpolation Effect of Score Smoothing in Diffusion Models
description: >-
  [ICLR 2026][学习理论][分数平滑] 本文用解析推导加上数值实验论证：扩散模型之所以能"创造"训练集里没有的新样本，是因为神经网络在拟合经验分数函数（ESF）时学到了它的一个**平滑版本**，这个平滑直接驱动去噪轨迹生成在训练数据之间做插值的样本，从而避开了精确 ESF 必然导致的记忆化。
tags:
  - "ICLR 2026"
  - "学习理论"
  - "扩散模型"
  - "分数平滑"
  - "记忆化"
  - "泛化机理"
  - "去噪动力学"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/learning_theory/on_the_interpolation_effect_of_score_smoothing_in_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/learning_theory/on_the_interpolation_effect_of_score_smoothing_in_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On the Interpolation Effect of Score Smoothing in Diffusion Models

**会议**: ICLR 2026  
**OpenReview**: [https://openreview.net/forum?id=O33LAUliUF](https://openreview.net/forum?id=O33LAUliUF)  
**代码**: https://github.com/google-research/diffusion-score-smoothing  
**领域**: 学习理论 / 扩散模型  
**关键词**: 分数平滑, 扩散模型, 记忆化, 泛化机理, 去噪动力学  
**网页版**: [https://papernotes.org/ICLR2026/learning_theory/on_the_interpolation_effect_of_score_smoothing_in_diffusion_models/](https://papernotes.org/ICLR2026/learning_theory/on_the_interpolation_effect_of_score_smoothing_in_diffusion_models/)  

## 一句话总结
本文用解析推导加上数值实验论证：扩散模型之所以能"创造"训练集里没有的新样本，是因为神经网络在拟合经验分数函数（ESF）时学到了它的一个**平滑版本**，这个平滑直接驱动去噪轨迹生成在训练数据之间做插值的样本，从而避开了精确 ESF 必然导致的记忆化。

## 研究背景与动机

**领域现状**：基于分数的扩散模型（score-based diffusion models）训练一个神经网络去拟合一族随时间变化的分数函数 $\nabla\log p_t$，推理时按概率流 ODE $\dot{x}_t = -\tfrac12 s_t(x_t)$ 反向去噪，从高斯噪声采样出图像、分子等高质量样本。它最迷人的地方在于能生成训练集里不存在的新数据——某种意义上的"创造力"。

**现有痛点**：理论上，训练目标（分数匹配损失）的唯一最优解就是**经验分数函数**（empirical score function, ESF），即由训练集 $S=\{y_k\}$ 决定的、可以闭式写出的精确分数 $\nabla\log p_t^{(n)}$。但如果真用这个精确 ESF 去做去噪动力学，反向过程恰好逆转了"给训练样本加噪"的前向过程，终点必然回到训练集本身的经验分布 $p_0^{(n)}$——也就是**记忆化**（memorization）。实践中当模型容量相对训练集过大时，确实会观察到这种"学得太好反而只会背训练集"的现象。

**核心矛盾**：要让扩散模型生成新样本，关键在于神经网络**不能**完美学到 ESF。但"恰到好处的不完美"到底是什么样的不完美？这种不完美又凭什么能转化为有意义的创造力？这正是本文要回答的理论问题。

**切入角度**：作者受 Scarvelis et al. (2025) 启发——对分数函数做平滑能让扩散模型生成训练数据的"重心"。本文进一步主张：神经网络训练中的正则化效应**天然地**会让它学到 ESF 的平滑版本，而平滑后的分数会定量地把去噪轨迹引向训练数据之间的插值点，这是"有意义的创造力"最简单的形态。

**核心 idea**：用一个解析可控的"平滑 ESF"代替精确 ESF，证明（1）带正则的两层 ReLU 网络确实近似学到这个平滑版本，（2）这个平滑版本驱动的去噪动力学会沿数据子空间做插值而非塌缩到训练点。

## 方法详解

### 整体框架

这是一篇机理分析型论文，没有可训练的新模块，"方法"是一条环环相扣的理论链条。作者把问题压缩到最干净的一维双点设定：$d=1$、训练集 $S=\{y_1=-1,\,y_2=+1\}$，在这里 ESF、平滑分数、去噪轨迹都能写出闭式解，从而把"平滑→插值"的因果链彻底讲透，再逐步推广到高维子空间与非线性流形。

整条链条分四步：① 写出精确 ESF，指出它在小 $t$ 时近似为分段线性的 PL-ESF，会把样本吸向 $\pm1$（记忆化）；② 构造一个由 $\delta$ 参数化的**平滑分段线性 ESF**（Smoothed PL-ESF, S-PL-ESF），并通过一个"分数匹配损失 + 非光滑惩罚"的变分问题证明：它正是带正则的两层 ReLU 网络会逼近的对象；③ 把 S-PL-ESF 代入去噪 ODE，解析求出 flow map 和终点分布，证明终点是一个在 $[-1,1]$ 上有正密度的插值分布而非两个 Dirac 点；④ 推广到训练数据躺在 $\mathbb{R}^d$ 的一维子空间时的"子空间恢复"，并用 $d=2,4,20$ 维及圆周/球面流形上的数值实验验证神经网络学到的分数确实表现出同样的平滑插值效应。这四步分别对应下面四个关键设计。

### 关键设计

**1. Smoothed PL-ESF：把精确分数的"硬跳变"磨成一段斜坡**

在 $d=1,n=2$ 设定下，精确 ESF 为 $\frac{d}{dx}\log p_t^{(n)}(x) = (\hat{x}_t^{(n)}(x)-x)/t$，其中后验均值 $\hat{x}_t^{(n)}(x)=\frac{p_N(x-1;\sqrt{t})-p_N(x+1;\sqrt{t})}{p_N(x-1;\sqrt{t})+p_N(x+1;\sqrt{t})}$ 取值落在 $\pm1$ 之间且与 $x$ 同号。当 $t\to0$ 时高斯峰变尖，$\hat{x}_t^{(n)}(x)\to\mathrm{sgn}(x)$，于是 ESF 退化为分段线性的 **PL-ESF** $\bar{s}_t^{(n)}(x)=(\mathrm{sgn}(x)-x)/t$——它在 $x=0$ 处有一个符号跳变，正是这个跳变把所有轨迹拽向 $\pm1$，造成记忆化。

作者的关键构造是把这个跳变换成一段有限斜率的斜坡，得到由 $\delta\in(0,1]$ 参数化的 S-PL-ESF：

$$\hat{s}_{t,\delta}^{(n)}(x)=\begin{cases}-(x+1)/t, & x\le \delta-1,\\[2pt] -(x-1)/t, & x\ge 1-\delta,\\[2pt] \dfrac{\delta}{1-\delta}\cdot\dfrac{x}{t}, & x\in(\delta-1,\,1-\delta).\end{cases}$$

它在两侧仍与 PL-ESF 完全一致（$\hat{s}_{t,1}^{(n)}\equiv\bar{s}_t^{(n)}$），只在中间区间 $[\delta-1,1-\delta]$ 用一段缓和的正斜率线段取代了跳变；$\delta$ 越小平滑越强。作者在附录中说明这个形状恰好等价于把 PL-ESF 在局部窗口上做平均。这个看似简单的修改是全文的支点：它既能解析求解，又把"创造力来自不完美的分数"具体化成一个可调参数。

**2. NN 正则 ≈ 非光滑惩罚：用变分问题证明网络会偏向平滑分数**

为什么带正则的网络偏偏学到形如 S-PL-ESF 的东西？作者借助 Savarese et al. (2019) 的结论：对两层 ReLU 网络的权重范数做正则（等价于 weight decay），在一维拟合中本质上等价于惩罚函数的**非光滑度** $R[f]=\int_{-\infty}^{\infty}|f''(x)|\,dx$（$f''$ 为弱二阶导）。据此把网络学习近似为一个变分问题：

$$r_{t,\epsilon}^* := \inf_f R[f]\quad \text{s.t.}\quad L_t^{(n)}[f]<\epsilon,$$

即在所有与 ESF 的分数匹配损失小于 $\epsilon$ 的函数里，找最光滑的那个。**Proposition 1** 给出了核心答案：取 $\delta_t=\kappa\sqrt{t}$，则对所有足够小的 $t$，S-PL-ESF 同时满足 $L_t^{(n)}[\hat{s}_{t,\delta_t}^{(n)}]<\epsilon$（落在可行集内）且 $R[\hat{s}_{t,\delta_t}^{(n)}]<(1+8\sqrt{\epsilon})\,r_{t,\epsilon}^*$（非光滑度几乎最优）。支撑它的 **Lemma 2** 说明，小 $t$ 时 $p_t^{(n)}$ 集中在 $\pm1$ 附近，损失主要由 $\pm1$ 邻域贡献，因此可以让 $\delta_t$ 随 $\sqrt{t}$ 一起缩小而保持损失在常数水平。这一步把"网络的隐式/显式正则"和"具体的平滑分数"严格挂上了钩。

**3. 去噪动力学的解析解：三区域 flow map 直接读出插值效应**

把 S-PL-ESF 代入去噪 ODE $\dot{x}_t=-\tfrac12\hat{s}_{t,\delta_t}^{(n)}(x_t)$，由于分段线性，反向轨迹可以闭式解出 flow map $\phi_{s|t}$。S-PL-ESF 的可微性把 $x$–$\sqrt{t}$ 平面切成三块（$x\le\delta_t-1$、$x\ge1-\delta_t$、中间区），轨迹不跨区域边界。落在两侧区域的点沿直线收敛到 $y=\pm1$，而落在**中间区域**的点沿直线收敛到 $x$ 轴上一个介于 $-1$ 与 $1$ 之间的终值：

$$\phi_{0|t}(x)=\begin{cases}x/(1-\delta_t), & x\in[\delta_t-1,\,1-\delta_t],\\ \mathrm{sgn}(x), & \text{otherwise}.\end{cases}$$

用 push-forward 的换元公式可解析写出整段去噪过程中边缘分布 $\hat{p}_s^{(n,t_0)}$ 的演化，终点分布分解为 $\hat{p}_0^{(n,t_0)}=a_+\delta_1+a_-\delta_{-1}+(1-a_+-a_-)\tilde{p}_0^{(n,t_0)}$，其中 $\tilde{p}_0^{(n,t_0)}$ 在 $[-1,1]$ 上有**正密度**，对应两个训练点之间的光滑插值。对照之下，精确 ESF 的终点 $p_0^{(n)}$ 是完全奇异的、与任何 $[-1,1]$ 上的光滑密度的 KL 散度为无穷——这就把"平滑→非奇异插值分布"的因果讲死了。

**4. 高维子空间恢复：切向平滑、法向塌缩的解耦**

把训练点放到 $\mathbb{R}^d$ 的一维子空间（如 $[x]_1$ 轴）上，ESF 在**切向**（第一维）与一维情形完全一致，在**法向**（其余维）则是纯线性函数，对应去噪时朝子空间的均匀塌缩。作者把非光滑度推广为旋转平移不变的 $R^{(d)}[f]=\sup_{(w,b)}\int\|\nabla_w^2 f(wx+b)\|\,dx$，并定义只在切向做平滑、法向保持线性的高维 S-PL-ESF。**Proposition 4/5** 证明：法向分量是线性的、不额外贡献非光滑惩罚，所以高维 S-PL-ESF 同样近似最优；去噪动力学按维度解耦，法向以 $\sqrt{t}$ 速率塌缩到子空间、切向则像一维那样做插值。一个重要对照是：这与"用精确 ESF 但在 $t_{\min}>0$ 提前停止"不同——提前停止的终点仍支撑在全部 $d$ 维、相当于给训练数据加了点高斯噪声，并不会产生真正的泛化。

### 损失函数 / 训练策略
理论分析针对时间平均的分数匹配损失 $\min_\theta \tfrac1T\int_0^T L_t^{(n)}[s_\theta(\cdot,t)]\,dt$，其中 $L_t^{(n)}[f]=t\cdot\mathbb{E}_{x\sim p_t^{(n)}}[\,\|f(x)-\nabla\log p_t^{(n)}(x)\|^2\,]$。数值实验里训练两层 / 三层 ReLU 网络拟合该损失，分别在加 weight decay 与不加的设定下观察分数是否被平滑。

## 实验关键数据

### 主实验
论文以可视化与解析曲线吻合度为主，核心是三种分数函数（精确 ESF / S-PL-ESF / 网络学到的 SF）驱动去噪后的分布对比。

| 实验（设定） | 对比对象 | 关键观察 |
|--------------|----------|----------|
| 6.1（$d=2,n=4$） | ESF vs S-PL-ESF vs 网络 SF | ESF 沿切向方差也塌到 0（记忆化）；S-PL-ESF 切向方差全程为正（插值），直方图与解析预测 $\hat{p}_t^{(n,t_0)}$、$\tilde{p}_0^{(n,t_0)}$ 紧密吻合；网络 SF 的演化明显更接近 S-PL-ESF 而非 ESF |
| 6.2（圆周上均匀采样） | 网络 SF（无 weight decay）vs ESF | 网络学到的分数在切（极角）向明显更光滑，去噪生成的样本在相邻训练点间近似线性插值，形成逼近圆的正多边形，点数越多越接近圆 |
| 6.3（$d=20$ 球面型流形） | 两/三层网络 SF | 通过立体投影到隐空间可视化，生成样本沿数据流形插值，说明插值效应在非线性、高维流形上依然成立 |

### 关键发现
- **网络天然学到平滑分数**：6.1 中网络 SF 在分布演化和分数本身两个层面都远比精确 ESF 接近 S-PL-ESF，直接支撑了"NN 学习 ≈ 分数平滑"的理论。
- **隐式正则就够了**：6.2 的圆周实验**没有加 weight decay**，网络分数依然比 ESF 光滑并产生插值，说明基于梯度训练的隐式正则足以诱导平滑效应，不必依赖显式权重衰减。
- **平滑 ≠ 提前停止**：理论与实验都强调，提前停止只是给训练数据加噪、仍占满全维，无法产生子空间上的真正泛化；平滑才是把切向"撑开成插值密度"的机制。
- $\delta_t\propto\sqrt{t}$ 是贯穿全文的关键标度：它让平滑窗口随噪声尺度同步收缩，既保证损失受控又使非光滑度近似最优。

## 亮点与洞察
- **把"创造力"还原成一个可解析的标量参数**：用 $\delta$ 参数化的 S-PL-ESF 把"分数学得不完美"这件模糊的事，变成可调、可求解、可证明近优的具体对象，这是全文最漂亮的一步抽象。
- **三方互证的闭环**：变分最优性（网络会学它）、ODE 解析解（它产生插值）、数值实验（网络确实这么干）三者互相印证，逻辑链没有断点。
- **切向/法向解耦的视角可迁移**：把分数在数据子空间的切向与法向分开看——切向负责插值、法向负责塌缩到流形——这个分解对理解高维流形假设下扩散模型的泛化是一个可复用的思维框架。
- **澄清了一个常见误解**：很多人以为推理时提前停止就能避免记忆化，本文明确指出那只是加噪、不是泛化，真正起作用的是分数被平滑。

## 局限与展望
- **设定高度简化**：核心定理建立在一维 / 一维子空间、均匀分布的训练点、两层 ReLU 网络之上，距离真实图像扩散模型的复杂数据流形与深层 UNet/Transformer 架构很远，作者自己也承认推广到一般分布、随机间距、复杂流形仍是开放问题。
- **平滑与隐式偏置的联系只探到表层**：尤其在高维设定下，梯度训练的隐式正则为何、以何种强度诱导平滑，本文只给了实验证据而非完整理论。
- **只覆盖一种正则机制**：分析聚焦于"非光滑度惩罚"这一种平滑形式，对其他正则机制、其他扩散变体（flow matching、stochastic interpolants 等）是否成立未作论证。
- 可改进方向包括把变分刻画推广到多层网络、把切向/法向解耦扩展到弯曲流形的局部坐标，以及探索非神经网络的平滑分数估计器（如 Scarvelis 等人的方案）作为可控泛化的替代路线。

## 相关工作与启发
- **vs 记忆化研究（Yi et al. 2023 / Li et al. 2024 / Kamb & Ganguli 2025）**：这些工作指出精确 ESF 必然记忆训练集，本文承接这个出发点，但正面回答了"恰当的不完美长什么样"——给出了平滑这一具体机制与可解析的终点分布。
- **vs Scarvelis et al. (2025)**：他们提出平滑分数能让模型生成训练数据的重心，本文把这一思想从"重心"推进到"沿子空间的连续插值"，并补上了"网络为何天然会平滑"的变分论证。
- **vs 提前停止 / 早停式去噪**：本文明确划清界限——早停只是加噪、占满全维、不泛化；平滑才在子空间内撑出插值密度，二者机制本质不同。
- **vs 两层 ReLU 网络正则理论（Savarese et al. 2019 / Chizat & Bach 2020）**：本文把"权重范数正则 ≈ 二阶导非光滑惩罚"这一已知结论，创造性地接到分数匹配损失上，搭起从网络正则到扩散泛化的桥梁。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次把"分数平滑→插值→避免记忆化"做成可解析、可证明近优的完整因果链。
- 实验充分度: ⭐⭐⭐⭐ 数值实验从一维到圆周到 20 维流形逐级验证，但都是小规模合成数据，缺真实图像验证。
- 写作质量: ⭐⭐⭐⭐⭐ 从最简设定一路推到高维，公式、相图与实验互相印证，思路清晰。
- 价值: ⭐⭐⭐⭐ 为理解扩散模型泛化机理提供了干净的理论支点，但与实战架构尚有距离。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Provable Separations between Memorization and Generalization in Diffusion Models](provable_separations_between_memorization_and_generalization_in_diffusion_models.md)
- [\[ICLR 2026\] Quotient-Space Diffusion Models](quotient-space_diffusion_models.md)
- [\[ICLR 2026\] Polynomial Convergence of Riemannian Diffusion Models](polynomial_convergence_of_riemannian_diffusion_models.md)
- [\[ICLR 2026\] Score-Based Density Estimation from Pairwise Comparisons](score-based_density_estimation_from_pairwise_comparisons.md)
- [\[ICLR 2026\] A Sharp KL Convergence Analysis for Diffusion Models under Minimal Assumptions](a_sharp_kl_convergence_analysis_for_diffusion_models_under_minimal_assumptions.md)

</div>

<!-- RELATED:END -->
