---
title: >-
  [论文解读] Alternating Diffusion for Proximal Sampling with Zeroth Order Queries
description: >-
  [ICLR2026][采样理论][近端采样] 把近端采样（proximal sampling）里那一步靠拒绝采样实现的"逆向去噪"换成直接模拟 SDE——用当前粒子构成的高斯混合当替身分布、只靠 $f$ 的函数值（零阶）做蒙特卡洛分数估计，于是得到一个无需梯度、无需拒绝采样、无需训练模型、运行时间固定的采样器，理论上继承了近端采样在等周条件下的指数收敛，实验上比基于 RGO 的近端采样快近一个量级。
tags:
  - "ICLR2026"
  - "采样理论"
  - "概率方法"
  - "MCMC"
  - "近端采样"
  - "零阶查询"
  - "交替扩散"
  - "高斯混合"
  - "朗之万采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/learning_theory/alternating_diffusion_for_proximal_sampling_with_zeroth_order_queries/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/learning_theory/alternating_diffusion_for_proximal_sampling_with_zeroth_order_queries/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Alternating Diffusion for Proximal Sampling with Zeroth Order Queries

**会议**: ICLR2026  
**OpenReview**: [https://openreview.net/forum?id=NjjRuJuMTd](https://openreview.net/forum?id=NjjRuJuMTd)  
**代码**: 待确认  
**领域**: 采样理论 / 概率方法 / MCMC  
**关键词**: 近端采样, 零阶查询, 交替扩散, 高斯混合, 朗之万采样  
**网页版**: [https://papernotes.org/ICLR2026/learning_theory/alternating_diffusion_for_proximal_sampling_with_zeroth_order_queries/](https://papernotes.org/ICLR2026/learning_theory/alternating_diffusion_for_proximal_sampling_with_zeroth_order_queries/)  

## 一句话总结
把近端采样（proximal sampling）里那一步靠拒绝采样实现的"逆向去噪"换成直接模拟 SDE——用当前粒子构成的高斯混合当替身分布、只靠 $f$ 的函数值（零阶）做蒙特卡洛分数估计，于是得到一个无需梯度、无需拒绝采样、无需训练模型、运行时间固定的采样器，理论上继承了近端采样在等周条件下的指数收敛，实验上比基于 RGO 的近端采样快近一个量级。

## 研究背景与动机
**领域现状**：从 $\pi(x)\propto e^{-f(x)}$ 中采样是统计与机器学习的基本任务（贝叶斯后验、score-based 生成模型都需要）。主流是朗之万类方法（ULA、MALA），在强凸或泛函不等式条件下有锐利的非渐近收敛保证。近几年兴起的**近端采样**（proximal sampling, Lee et al. 2021；Liang & Chen 2023）引入一个与目标接近的辅助分布——通常是 $\pi$ 的高斯卷积 $\pi_Y=\pi_X*\mathcal N(0,hI_d)$——在目标变量 $x$ 和辅助变量 $y$ 之间交替做条件更新。Chen et al. (2022) 进一步把这两步解读成**前向热流**（forward heat flow，加高斯噪声）和**后向去噪**（reverse denoising SDE），证明在目标满足对数 Sobolev 不等式（LSI）时有指数收敛。

**现有痛点**：近端采样虽然理论漂亮，但**可扩展的实现一直很难**。后向那一步依赖一个"受限高斯预言机"（Restricted Gaussian Oracle, RGO），现有实现几乎都是"局部优化 $f$ + 拒绝采样"。拒绝采样要保持可观的接受率，就必须把步长 $h$ 取得很小（卷积很弱），导致需要大量外层迭代、而且因为随机性计算开销还会上下波动。

**核心矛盾**：步长 $h$ 越大、收敛越快（理论上需要的外层迭代数约为 $\tilde O(C_{\mathrm{LSI}}/h)$），但拒绝采样给 $h$ 设了一个上限——$h$ 只能反映 $f$ 的**局部光滑性**，没法反映 $\pi$ 的**全局结构**（比如多个模态之间的距离）。另一边，扩散类蒙特卡洛能直接模拟去噪 SDE 避开拒绝采样，但要么得训练分数模型、要么得从高斯初始出发、要么得嵌套一个辅助采样器。同时，近端采样原本是**单粒子**迭代框架，和实际中"并行采很多粒子"的需求脱节。

**本文目标**：能不能把近端采样按它**理论上的形态**（直接走高斯卷积 + 扩散过程）实现出来，而且可扩展、不靠拒绝采样、还能多粒子并行？

**切入角度**：注意到后向 SDE 的漂移项是分数 $\nabla\log(\pi_X P_{h-t})$，而真正卡住实现的就是这个未知分数。作者的观察是：当前这一批辅助粒子 $\{y_j\}$ 本身就构成一个**高斯混合**的经验近似，可以拿它当 $\pi_X$ 的替身，从而把分数估计变成"从可直接采样的高斯混合里做蒙特卡洛"。

**核心 idea**：用粒子构成的高斯混合替身分布代替真实目标，把后向去噪的分数估计变成只用 $f$ 函数值的蒙特卡洛估计，于是整个近端采样器变成"前向加噪 + 后向去噪"交替的零阶扩散算法。

## 方法详解

### 整体框架
方法叫 **Zeroth-Order Diffusive Proximal Sampler**（零阶扩散近端采样器，Algorithm 1）。它维护 $N$ 个粒子 $\{x^{(i)}_k\}$，每个外层迭代 $k$ 做两件事，正好对应近端采样的前向/后向两步：

- **第 1 步：前向热流**。对每个粒子加一份高斯噪声 $y^{(j)}_{k+1/2}=x^{(j)}_k+\sqrt h\,\xi^{(j)}$，这就是精确的高斯卷积 $\pi_Y=\pi_X*\mathcal N(0,hI_d)$，无近似、无需任何预言机。
- **第 2 步：后向去噪（替身版）**。从 $z_T=x^{(i)}_k+\sqrt h\,\xi'$ 出发，用 $T$ 个子步反向积分一条去噪 SDE，把粒子从"加噪后的分布"拉回目标 $\pi_X$。这一步原本需要真实分数 $\nabla\log(\pi_X P_{h-t})$，作者用当前粒子构造的高斯混合替身分布的分数来代替，并用 Euler–Maruyama 离散。

理想的近端采样里，前向走 $\pi_X\to\pi_Y$、后向走 $\pi_Y\to\pi_X$；虽然单步都到不了对方，但反复交替会向目标收缩（Theorem 1 给出指数收敛）。本文把这套"交替"原样保留，只是把后向那步从"拒绝采样"换成"直接模拟 SDE + 高斯混合分数估计"。关键性质：因为是**反复**走有限时间的加噪/去噪循环（方差扩张 VE 扩散），**不需要**像标准扩散模型那样从高斯平衡态初始化。

### 关键设计

**1. 粒子高斯混合替身：把分数估计变成零阶蒙特卡洛**

后向 SDE (5) 的漂移项是 $\nabla\log(\pi_X P_{h-t})$，里头的 $\pi_X$ 未知，这是过去只能靠拒绝采样的根源。作者把 $\pi_X$ 换成由**当前粒子**构造的替身分布：
$$\hat q_{k+1}(x\mid Y_{k+1/2},X_k)\propto\frac1N\sum_{j=1}^N\frac{\pi_{X\mid Y=y_j}(x)}{\pi_Y(y_j)}\,\hat q_{k+1/2}(y_j\mid X_k),\quad \hat q_{k+1/2}(y\mid X_k)=\frac1N\sum_i\mathcal N(y;x_i,hI_d).$$
代入 $\pi_{X\mid Y=y_j}\propto\exp(-f(x)-\tfrac1{2h}\|x-y_j\|^2)$ 与 $\pi_Y$ 的显式形式后，替身分布化简成 $\hat q_{k+1}(x)\propto g^{k+1/2}_N(x)\,e^{-f(x)}$，其中 $g^{k+1/2}_N$ 是一个**未归一化的加权高斯混合**（$N$ 个分量）。再用贝叶斯公式，可以把替身分数写成对高斯混合后验的期望：
$$\hat s_t(z)=\mathbb E_{g^{k+1/2}_N(x_0\mid z)}\!\Big[\frac{x_0-z}{\sigma_t^2}\,e^{-f(x_0)}\big/C_t\Big],\quad \sigma_t^2=h-t,$$
而后验 $g^{k+1/2}_N(x_0\mid z)$ 本身又是高斯混合（分量参数 $\bar\sigma^2=(h^{-1}+\sigma_t^{-2})^{-1}$、$m_j(z)=\bar\sigma^2(h^{-1}y_j+\sigma_t^{-2}z)$、权重 $w_j(z)$ 由 $\mathcal N(z;y_j,(h+\sigma_t^2)I)$ 决定）。这意味着分数估计**只需要**：从一个可直接采样的高斯混合里抽 $M$ 个样本、用 $e^{-f}$ 加权——全程只查 $f$ 的函数值，不需要梯度、不需要训练任何模型、也不需要拒绝。这就是"零阶"的来源。

**2. 逆重加权：抑制粒子塌缩、鼓励探索**

替身分布 (9) 里带了一个对 $\hat q_{k+1/2}(y_j\mid X_k)$ 的**逆向重加权**项。它的作用是：当某个 $y_j$ 落在 $X_k$ 过度聚集的区域时压低它的权重，落在稀疏区域时放大它的重要性。直观上这是一种基于经验粒子系统的"反拥挤"机制，能防止所有粒子塌到同一个模态、推动它们去探索没被覆盖的区域。这一项让粒子之间产生**交互**（不是各自独立采），实验里被证明是加速混合的关键——去掉交互（$N=1$ 的独立并行链）收敛明显变慢。

**3. VE 交替扩散：反复循环、不必从高斯出发、收敛界可继承**

和"单向 pushforward"的扩散蒙特卡洛不同，本方法在两个固定分布 $\pi_X,\pi_Y$ 之间**反复**施加同一套 SDE 动力学。它用的是**方差扩张**（variance-expanding, VE）扩散：每轮只加有限时间的噪声、再去噪，永远不要求过程跑到高斯平衡态。这恰好是近端采样的本来面目，所以理论分析能直接套用近端采样的前向/后向收缩引理（见下文收敛界），从而保证"加噪—去噪"反复循环会收缩到目标。相比之下，方差保持（VP）扩散的采样误差有一部分来自"有限时间混合后的分布"和"高斯平衡态"之间的差距，而 VE 这套交替框架绕开了这个问题。

**4. 固定运行时 + 多粒子并行**

整个算法的所有粒子运算（对 $i,j,l$）都设计成可并行。朴素实现需要 $KTMN$ 次 $f$ 求值（$K$ 个外层迭代、$T$ 个去噪子步、$M$ 个蒙特卡洛样本、$N$ 个粒子）；若有能同时在多样本上评估 $f$ 的**并行预言机**，可降到 $KT$。和拒绝采样"接受率波动导致开销不定"相反，本方法的运行时间是**确定的**（步数固定），天然适配现代并行计算环境。

### 损失函数 / 训练策略
本方法**无需训练**：没有可学习的分数模型，没有损失函数。唯一的"超参"是步长 $h$、外层迭代数 $K$、去噪子步数 $T$、蒙特卡洛样本数 $M$、粒子数 $N$，以及噪声日程 $\{\sigma_t^2\}$（$\sigma_T^2=h$、$\sigma_0^2=\sigma_{\min}^2$）。关键约束是 $T=O(h)$ 以控制时间离散化误差。

## 实验关键数据

理论保证（核心收敛界）：在 $\pi_X$ 满足 LSI（常数 $C_{\mathrm{LSI}}$）下，Proposition 1 给出含离散化误差 $\Lambda_1^{(k)}$ 和分数估计误差 $\Lambda_2^{(k)}$ 的单步界，展开后得
$$H_{\pi_X}(\rho^X_k)\le \frac{1}{r^k}H_{\pi_X}(\rho^X_0)+\frac{\alpha_u r}{r-1}\Lambda,\qquad r=(1+h/C_{\mathrm{LSI}})^{\,2-1/(2u^2)}>1,$$
其中 $\Lambda_1=O(h/T)$（取合适的 $T$ 即可压住）、$\Lambda_2=O(1/N+1/M)$（蒙特卡洛误差，分别来自有限的 $N$、$M$）。要达到 $H_{\pi_X}(\rho_k)\le\varepsilon$，迭代复杂度为 $k=O\!\big(\log(H_{\pi_X}(\rho_0)/\varepsilon)/\log r\big)$，即继承了理想近端采样的指数收敛速率。当 $C_{\mathrm{LSI}}\gg h$ 时这个因子约为 $\tilde O(C_{\mathrm{LSI}}/h)$，说明 $h$ 越大越好——而本方法允许大 $h$（只要 $T=O(h)$），这是相对 RGO 的关键优势。

### 主实验：高斯 Lasso 混合（$d=5$）

复现 Liang & Chen (2023) 的设定，目标是高斯 + Lasso 的混合分布。基线 RGO 用 100 条链、步长 $h=1/135$；本方法用步长 $h=1/10$（**大 13.5 倍**），两个设置：$N=100$ 个交互粒子，或 $N=1$ 跑 100 条链。用 KL 散度衡量收敛。

| 方法 | 步长 $h$ | 达到相当 KL 所需迭代 | 备注 |
|------|---------|----------------------|------|
| RGO（近端采样基线） | $1/135$ | ~950 迭代（≈9500 次 RGO 更新） | 受拒绝采样限制，步长被卡小 |
| **本方法**（100 交互粒子） | $1/10$ | **~100 迭代** | ~10× 更少迭代；计入 thinning 约 100× 更快 |
| 本方法 w/o 交互（$N=1$ 独立链） | $1/10$ | 明显更慢 | 消融：去掉粒子交互 |

边缘分布上，本方法 ~100 迭代就接近目标（RGO 需 ~950），~250 迭代已与长跑参考分布高度吻合。

### 消融与第二组实验：有界域上的均匀采样

第二个实验是在 $\mathbb R^3$ 中**非凸、不连通**的域 $K$（两个不相交的实心环面 $T_1\cup T_2$）上做均匀采样，用势函数 $f(x)=0$（$x\in K$）/ $100$（否则），即只需一个**成员资格预言机**。对比 In-and-Out（Kook et al. 2024，凸体上的近端采样）。

| 方法 | $k=3$ | $k=200$ | 结论 |
|------|-------|---------|------|
| In-and-Out | 找到近端环面 $T_1$ | 仍停在 $T_1$，**到不了** $T_2$ | 依赖凸体假设 |
| **本方法** | 先填满 $T_1$ | 逐渐把粒子驱往远端 $T_2$ | 能跨越不连通模态 |

### 关键发现
- **粒子交互是加速混合的关键**：去掉交互（独立并行链）后收敛明显变慢，验证了逆重加权的"反拥挤/促探索"作用。
- **大步长带来近一个量级的加速**：放宽 RGO 对步长的苛刻限制，本身就把收敛速度提升近 10 倍；再叠加多粒子交互，效果进一步放大。
- **零阶 + 噪声分数有助于跨模态**：在两环面实验里，带噪的分数近似反而帮助粒子从近端模态跳到远端模态（类似扩散式黑盒优化里的现象），而精确近端步会卡住。

## 亮点与洞察
- **"把粒子本身当替身分布"这个视角很巧**：过去近端采样的后向步只能靠拒绝采样，是因为真实分数未知；作者意识到当前粒子天然构成高斯混合，于是分数估计退化成"从可采样混合里抽样 + $e^{-f}$ 加权"，一举把梯度、训练、拒绝三件事全省掉。
- **逆重加权一举两得**：既是数学上保证 $N\to\infty$ 时 $y\sim\hat q_{k+1/2}$ 恢复 $\pi_X$ 的必要项，又在有限粒子下扮演"反拥挤"角色防塌缩，理论需要和实践收益对齐。
- **VE 而非 VP 的选择有讲究**：正因为用方差扩张、反复有限时间循环，才不必从高斯平衡态出发、也才能套用近端采样的收缩引理拿到可证明的收敛——把"扩散采样"和"近端采样"两套理论缝在了一起。
- **可迁移点**："用经验粒子高斯混合做零阶分数估计"这套思路，可迁移到任何只能查函数值、拿不到梯度的采样/优化场景（如黑盒、约束域只有成员资格预言机的情形）。

## 局限与展望
- **理论假设较强**：收敛保证依赖目标满足 LSI、分数的时间/空间变化有 Lipschitz 界、子步路径上有一致熵界等一系列正则性假设；并且分析在 $N,M\to\infty$（精确分数）和有限 $N,M$ 之间分层处理，多粒子**交互项**本身的完整理论刻画作者承认尚未给出。
- **成本随维度/粒子数增长**：朴素实现是 $KTMN$ 次 $f$ 求值，强依赖"并行预言机"才能降到 $KT$；高斯混合的分量数等于粒子数 $N$，高维或大 $N$ 下每步分数估计的常数开销不小。
- **实验规模有限**：主实验只到 $d=5$，第二组实验在 $\mathbb R^3$，缺少高维真实任务（如贝叶斯神经网络后验）的验证；KL 估计依赖一条长跑 RGO 提供参考，存在评估循环依赖。
- **改进方向**：给多粒子交互项补上严格收敛刻画；研究自适应步长/噪声日程；把分量数与粒子数解耦以降本。

## 相关工作与启发
- **vs RGO 实现的近端采样（Liang & Chen 2023 等）**：他们用"局部优化 + 拒绝采样"实现后向步，步长被接受率卡死、开销随机波动；本文直接模拟 SDE、用高斯混合做分数估计，步长可大、运行时间固定，约 10× 更少迭代。
- **vs ZOD-MC（He et al. 2024）**：同是零阶扩散，但 ZOD-MC 的外层做单向 pushforward、内层嵌套一个近端采样器估分数，且需要势函数的极小点（实践中要梯度定位）；本文把结构**反过来**——直接模拟近端式 SDE，全程只用零阶信息。
- **vs SLIPS（Grenioux et al. 2024）**：都在去噪与更新辅助变量之间交替，但 SLIPS 是随时间跨度增大而收敛的单向动力学；本文是反复循环的固定时长交替。
- **vs DiGS（Chen et al. 2024）**：都靠"加噪—去噪"交替做类 Gibbs 更新，但 DiGS 用 VP 扩散 + MALA 等辅助采样器、且**没有**收敛保证；本文用与近端采样一致的 VE 扩散、有可证明的收缩界、并利用多粒子并行做轻量分数估计。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ "粒子高斯混合 + 零阶蒙特卡洛分数"把近端采样从拒绝采样里解放出来，视角新颖且把两套理论缝合
- 实验充分度: ⭐⭐⭐ 两个实验设计得当、消融清晰，但维度低（$d\le5$）、缺高维真实任务验证
- 写作质量: ⭐⭐⭐⭐ 理论推导完整、动机交代清楚，前向/后向与扩散的对应关系讲得明白
- 价值: ⭐⭐⭐⭐ 为"只有函数值、无梯度"的采样场景提供了有理论保证、可并行的实用算法

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Poly-attention: a general scheme for higher-order self-attention](poly-attention_a_general_scheme_for_higher-order_self-attention.md)
- [\[ICLR 2026\] Sampling Complexity of TD and PPO in RKHS](sampling_complexity_of_td_and_ppo_in_rkhs.md)
- [\[ICLR 2026\] Diffusion Bridge Variational Inference for Deep Gaussian Processes](diffusion_bridge_variational_inference_for_deep_gaussian_processes.md)
- [\[ICLR 2026\] A Unification of Discrete, Gaussian, and Simplicial Diffusion](a_unification_of_discrete_gaussian_and_simplicial_diffusion.md)
- [\[ICLR 2026\] Stable Coresets: Unleashing the Power of Uniform Sampling](stable_coresets_unleashing_the_power_of_uniform_sampling.md)

</div>

<!-- RELATED:END -->
