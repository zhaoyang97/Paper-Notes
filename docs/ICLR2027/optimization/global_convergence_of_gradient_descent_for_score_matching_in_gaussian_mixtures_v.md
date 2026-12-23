---
title: >-
  [论文解读] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence
description: >-
  [ICLR 2027][优化/理论][分数匹配] 本文证明在高斯混合模型（GMM）的分数匹配问题中，将训练目标从标准的前向 Fisher 散度替换为以学生分布取期望的反向 Fisher 散度后，梯度下降在单峰目标下可从任意初始化全局收敛，在多峰目标下配合大球面随机初始化与对数级分离条件也能以高概率实现全局收敛并给出总变差距离界。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "分数匹配"
  - "反向 Fisher 散度"
  - "梯度下降"
  - "高斯混合模型"
  - "全局收敛"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence

**会议**: ICLR 2027  
**arXiv**: [2606.19876](https://arxiv.org/abs/2606.19876)  
**OpenReview**: [https://openreview.net/forum?id=WynVXMD98I](https://openreview.net/forum?id=WynVXMD98I)  
**领域**: 优化/理论  
**关键词**: 分数匹配, 反向 Fisher 散度, 梯度下降, 高斯混合模型, 全局收敛  
**网页版**: [https://papernotes.org/ICLR2027/optimization/global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v/](https://papernotes.org/ICLR2027/optimization/global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v/)  

## 一句话总结
本文证明在高斯混合模型（GMM）的分数匹配问题中，将训练目标从标准的前向 Fisher 散度替换为以学生分布取期望的反向 Fisher 散度后，梯度下降在单峰目标下可从任意初始化全局收敛，在多峰目标下配合大球面随机初始化与对数级分离条件也能以高概率实现全局收敛并给出总变差距离界。

## 研究背景与动机
分数匹配（Score Matching）是扩散模型、未归一化统计模型拟合以及反问题求解中的核心训练目标，其目标是通过最小化学生分布与教师分布对数密度梯度（即分数函数）之间的差异来对齐两个分布。在理论与实践中，默认采用的是前向 Fisher 散度（Forward Fisher Divergence），即在教师分布上对分数误差的平方范数取期望，并借助梯度下降（GD）或 Adam 等一阶方法优化。然而，尽管扩散模型与基于分数的生成方法在经验上取得了巨大成功，梯度下降在分数匹配非凸目标上的优化动力学和全局收敛性依然缺乏充分理解。

近期针对高斯混合模型（GMM）的理论分析揭示了前向 Fisher 散度令人意外的病态优化行为：哪怕在最简单的设置下——教师分布只是一个单峰高斯、学生分布是多分量等权单位协方差 GMM——前向 Fisher 散度的优化景观仍高度依赖初始化与噪声水平（Zhang et al., 2026）。GD 不仅可能停滞在非零损失的局部极值点，甚至可能只把一个学生分量拉向目标均值，而将其余分量推向发散方向。究其物理与统计原因，前向 Fisher 散度只在教师分布有概率质量的区域加权，对远离教师分布的学生模态几乎不施加惩罚，因而无法把偏离的学生分量稳定拉回目标区域。

面对这一优化瓶颈，本文提出从目标函数本身切入：将分数误差的期望从教师分布改到学生分布上，转而最小化反向 Fisher 散度（Reverse Fisher Divergence）。这一看似微小的改动使损失函数始终重点惩罚学生分布自身放置质量但分数不匹配的区域，从而在优化动力学中持续产生指向目标模态的牵引力。**核心 idea：用反向 Fisher 散度替代前向 Fisher 散度，并构建新的矩阵 Lyapunov 分析与两阶段误差控制框架，证明梯度下降在单峰与多峰 GMM 分数匹配中均具备全局收敛保证。**

## 方法详解

### 整体框架
本文研究固定均匀权重、单位协方差的 $d$ 维高斯混合模型分数匹配问题：学生分布为 $n$ 分量 GMM，教师分布为 $m$ 分量 GMM，优化变量为学生的 $n$ 个均值向量，使用精确梯度下降迭代更新。围绕反向 Fisher 散度的解析梯度结构，论文沿着「单峰全局收敛 → 多峰随机初始化两阶段收敛 → 总变差距离（TV）与非各向同性下界」的理论主线展开分析，并补充了数值轨迹验证与一般分布下的零阶梯度近似方案。由于本文核心是优化景观与收敛率的理论证明而非多模块工程流水线，下面按主要理论机制展开。

### 关键设计

**1. 反向 Fisher 散度目标与闭式梯度结构：把优化权重聚焦到学生分布支撑区**

针对前向 Fisher 散度忽视远离目标的学生模态这一痛点，本文采用反向 Fisher 散度作为优化目标，对学生与教师的分数函数之差在学生分布 $p_{\mu}$ 下取期望：

$$\mathcal{L}_{\mathrm{rev}}(\mu) = \mathbb{E}_{x \sim p_{\mu}}\left[\left\|\nabla_{x}\log p_{\mu}(x) - \nabla_{x}\log \bar{p}(x)\right\|^{2}\right]$$

与前向散度不同，反向散度对学生参数 $\mu$ 同时通过被积函数和期望分布产生依赖。论文在 Proposition 1.1 中推导出 GMM 下的精确梯度形式：对第 $\ell$ 个学生均值 $\mu_{\ell}$，其梯度是在以 $\mu_{\ell}$ 为中心的单位高斯下取期望，被积项由学生和教师的后验条件均值差 $m_{\mu}(x) - \bar{m}(x)$ 以及对应的后验协方差修正项 $\mathbf{C}_{\mu}(x)(\mu_{\ell} - m_{\mu}(x)) - \bar{\mathbf{C}}(x)(\mu_{\ell} - \bar{m}(x))$ 共同组成。这一闭式表达不仅让单步 GD 更新可以直接写成矩阵算子形式，也从结构上解释了为何学生每个分量都会持续受到指向最近教师模态的拉力。

**2. 单峰目标下的矩阵 Lyapunov 分析：任意初始化的全局收敛与两阶段速率**

当教师分布退化为单峰高斯（$m=1$）时，前向 Fisher 散度仍可能发散或卡在不良驻点，而反向 Fisher 散度展现出极其干净的动力学性质。论文把所有学生均值相对目标均值 $\bar{\mu}_{1}$ 的偏差堆叠为矩阵 $\mathbf{Z}^{k} \in \mathbb{R}^{n \times d}$，在 Lemma 2.2 中将 GD 迭代精确改写为线性算子迭代 $\mathbf{Z}^{k+1} = \left(\mathbf{I} - \frac{2\gamma}{n}\mathbf{B}^{k}\right)\mathbf{Z}^{k}$，其中状态依赖矩阵 $\mathbf{B}^{k} \in \mathbb{R}^{n \times n}$ 的元素由各分量的后验责任权重及其均值偏差内积给出。

随后，论文以 Frobenius 范数平方 $\|\mathbf{Z}^{k}\|_{F}^{2}$ 作为 Lyapunov 函数，借助两个核心引理完成全局收敛证明：Lemma 2.3 证明 $\mathbf{B}^{k}$ 恒为对称半正定矩阵且谱范数受控于 $1 + 128\log(n)$，因此在步长满足 $\gamma \leq n / (4 + 512\log(n))$ 时 Lyapunov 函数严格单调不增；Lemma 2.4 利用迹不等式 $(\mathrm{tr}(\mathbf{A}))^{2} \leq \mathrm{rank}(\mathbf{A})\mathrm{tr}(\mathbf{A}^{2})$ 与 Jensen 不等式，建立关键的下降下界：

$$\left\langle \mathbf{Z}^{k}, \mathbf{B}^{k}\mathbf{Z}^{k}\right\rangle \geq \min\left\{\frac{1}{4n\min\{n,d\}}\left\|\mathbf{Z}^{k}\right\|_{F}^{4},\;\frac{1}{2}\left\|\mathbf{Z}^{k}\right\|_{F}^{2}\right\}$$

这一分段下界直接导出「先线性、后次线性」的两阶段收敛行为：当距离较远时以指数速率收缩（因此对初始距离 $R^{0}$ 仅呈对数依赖），进入目标邻域后以 $\tilde{\mathcal{O}}(1/\varepsilon)$ 的次线性速率逼近 $\bar{\mu}_{1}$，且当维度 $d \geq n$ 时收敛速率与维度 $d$ 无关。

**3. 多峰目标下的大球面随机初始化与两阶段误差控制：高概率全局收敛到最近模态**

当教师分布包含多个分量（$m > 1$）时，确定性初始化无法保证全局收敛——论文在 Theorem 3.1 给出了简洁反例：对于对称双峰 $\bar{\mu}_{1}=-1, \bar{\mu}_{2}=1$，若所有学生均值都初始化在原点 $0$，则该点同时是前向与反向 Fisher 散度的驻点，GD 对任意步长都纹丝不动。为打破对称驻点，论文采用不依赖未知目标均值的全局随机初始化方案：在大半径 $R^{0}$ 的球面上独立均匀采样初始均值 $\mu_{\ell}^{0} = R^{0}\eta_{\ell}/\|\eta_{\ell}\|$，并在目标均值满足对数级最小分离度 $\delta_{\min} \geq \tilde{\Omega}(1)$ 与温和维度条件（主定理简化形式为 $d \geq \tilde{\Omega}(n)$，完整版 Theorem E.1 仅需 $d \geq \tilde{\Omega}(1)$）下，用两阶段证明建立高概率全局收敛。

第一阶段是全局线性收缩期：在大半径球面上，各初始学生均值彼此远离且到各自最近目标模态的归属清晰，此时跨分量耦合与非最近教师模态的影响均呈指数衰减，梯度近似为 $\frac{2}{n}(\mu_{\ell}^{k} - \bar{\mu}_{a_{\ell}^{*}})$，每个学生分量沿直线几乎独立地以线性速率奔向离它最近的教师均值 $\bar{\mu}_{a_{\ell}^{*}}$。第二阶段是局部协同收敛期：当所有学生分量进入各自目标邻域后，归属同一教师模态 $a$ 的分组 $I_{a}$ 内部分量开始强烈相互作用，论文通过精细的误差分解（将梯度拆为同组单峰主项与跨组扰动项 $\mathcal{E}_{\ell}^{k}(x)$），证明不同分组之间的串扰可控，从而对每个分组复用单峰情况的矩阵 Lyapunov 论证，最终在 $d \geq n$ 时以 $\tilde{\Theta}(n^{2}/\varepsilon)$ 的迭代复杂度让每个学生均值都收敛到最近目标均值的 $\varepsilon$-邻域内。

**4. 总变差距离保证与非各向同性条件数下界：刻画分布级恢复与步长瓶颈**

仅保证每个学生均值收敛到某个最近教师模态，还不足以保证整体分布匹配（例如 $n=m=2$ 时两个学生分量可能落向同一个教师模态）。论文在 Section 3.3 将参数收敛提升为分布级总变差距离（TV）界：定义 $p_{a}$ 为球面均匀随机点以 $\bar{\mu}_{a}$ 为最近邻的概率，结合 Hoeffding 集中界与高斯分布 TV 距离上界，证明在充分过参数化（$n \gg m$）时各模态分得的学生比例 $n_{a}/n$ 紧贴 $p_{a}$，总变差距离受控于 $\sqrt{\varepsilon} + \frac{1}{2}\sum_{a=1}^{m}|p_{a} - \frac{1}{m}|$；当目标均值几何对称（如正交等范数）时偏差项归零，直接实现 $\mathrm{TV}(p_{\mu^{k}}, \bar{p}) \leq \sqrt{\varepsilon}$。

此外，针对各向同性单组 GMM 中当步长恰好取 $\gamma = n/2$ 时大球面初始化竟能「一步逼近目标」的现象，论文在 Section 3.4 构造了由两个不同分量数（$n_{\min} < n_{\max}$）的乘积分布组成的非各向同性问题 $\mathcal{L}_{\mathrm{rev}}^{\mathrm{joint}}(\mu_{1}, \mu_{2}) = \mathcal{L}_{\mathrm{rev}}^{(1)}(\mu_{1}) + \mathcal{L}_{\mathrm{rev}}^{(2)}(\mu_{2})$。通过 Corollary 3.5 与下界 Theorem 3.6（完整版 Theorem F.1），论文证明此时步长上限被较小组卡死在 $\gamma \leq 2n_{\min}$（超出则以高概率发散），收敛步数至少需要 $\tilde{\Omega}(n_{\max}/n_{\min})$，从而严谨排除了非各向同性情形下「一步收敛」的可能，并揭示了分量数比值充当条件数的优化本质。

### 损失函数 / 训练策略
论文的理论分析围绕精确梯度下降 $\mu^{k+1} = \mu^{k} - \gamma \nabla_{\mu}\mathcal{L}_{\mathrm{rev}}(\mu^{k})$ 展开。单峰情形下步长需满足 $\gamma \leq n/(4 + 512\log(n))$；多峰完整定理（Theorem E.1）下步长满足 $\gamma \leq n/(36\tilde{z}^{2})$，初始化半径 $R^{0} = \tilde{\Theta}(\max\{nm^{2}\sqrt{d}\delta_{\max}^{2}/\rho, \sqrt{n}\bar{R}\})$。对于一般非 GMM 分布难以解析求梯度的实际场景，论文在 Section 4.1 讨论了基于球面随机方向 $u_{j}$ 的两点零阶梯度估计器，并结合 Langevin 采样器对反向 Fisher 散度值做蒙特卡洛近似，作为后续实用算法的切入点。

## 实验关键数据

### 主实验
本文以理论证明为核心，主要成果体现为不同设置下的收敛性定理与复杂度界，并在 Section 4 辅以二维数值轨迹实验直观对比前向与反向 Fisher 散度。下表汇总本文与代表性前向 Fisher 散度理论结果的核心收敛保证对比：

| 问题设置 | 优化目标与算法 | 初始化要求 | 步长 / 分离度条件 | 收敛保证与迭代复杂度 |
|---|---|---|---|---|
| 单峰教师 ($m=1$), 多峰学生 ($n \ge 1$) | 前向 Fisher + GD (Zhang et al., 2026) | 需接近目标（大噪声区） | 依赖噪声水平 | 无全局收敛；可卡在局部极值或部分分量发散 |
| 单峰教师 ($m=1$), 多峰学生 ($n \ge 1$) | 反向 Fisher + GD（本文 Theorem 2.1） | 任意初始化 | $\gamma \le \frac{n}{4+512\log n}$ | 全局收敛到 $\bar{\mu}_{1}$；对 $R^{0}$ 对数依赖，$d \ge n$ 时与 $d$ 无关，精度依赖 $\tilde{\mathcal{O}}(1/\varepsilon)$ |
| 多峰教师 ($m>1$), 多峰学生 ($n \ge 1$) | 前向 Fisher + GD (Shah et al., 2023) | $m=2$ 对称可随机；$m>2$ 需局部初始化 | 常数/对数分离 + 两阶段噪声调度 | 仅局部初始化下支持多分量收敛 |
| 多峰教师 ($m>1$), 多峰学生 ($n \ge 1$) | 反向 Fisher + GD（本文 Theorem 3.2 / E.1） | 半径 $R^{0}$ 球面均匀随机初始化 | $\delta_{\min} \ge \tilde{\Omega}(1)$, $d \ge \tilde{\Omega}(n)$ | 高概率收敛至最近目标 $\varepsilon$-邻域；$d \ge n$ 时 $\tilde{\Theta}(n^{2}/\varepsilon)$ |
| 非各向同性乘积 GMM ($n_{\min} < n_{\max}$) | 反向 Fisher + GD（本文 Cor. 3.5 & Thm. 3.6） | 球面均匀随机初始化 | 上界 $\gamma \le \tilde{\Theta}(n_{\min})$；下界分界 $\gamma = 2n_{\min}$ | 上界 $\tilde{\Theta}\!\left(\frac{n_{\max}^{3}}{n_{\min}\varepsilon}\right)$；下界 $\tilde{\Omega}\!\left(\frac{n_{\max}}{n_{\min}}\right)$，$\gamma > 2n_{\min}$ 发散 |

### 消融实验
本文为纯理论论文，未设置传统模块消融表，但通过二维数值模拟（Section 4，步长 $\gamma=0.01$，采用 Gauss-Hermite 数值求积计算期望，两种损失从完全相同的初始均值出发）以及多组理论情形对比，验证了目标函数选择、目标模态数与初始化几何对收敛行为的影响：

| 对比维度 / 实验配置 | 前向 Fisher 散度 | 反向 Fisher 散度（本文） | 说明 |
|---|---|---|---|
| 二维数值实验：单峰目标 ($m=1$)，双分量学生（Figure 1 & 2 第一行） | 收敛到错误分布，或学生分量朝任意/发散方向移动 | 所有学生分量轨迹稳定收敛至唯一目标均值附近，几乎完美恢复教师分布 | 相同初始化、$\gamma=0.01$、Gauss-Hermite 求积 |
| 二维数值实验：双峰目标 ($m=2$)（Figure 2 第二行） | 部分轨迹偏离目标或收敛到错误方向 | 所有学生分量收敛至各自最近目标模态的小邻域 | 直观印证 Theorem 3.2 的归属收敛行为 |
| 确定性对称初始化：$\bar{\mu}_{1}=-1, \bar{\mu}_{2}=1, \mu_{i}^{0}=0$（Theorem 3.1） | 停留在驻点，$\mu^{k}=\mu^{0}$ | 同样停留在驻点，$\mu^{k}=\mu^{0}$ | 说明多峰情形下随机初始化对两类散度均不可或缺 |
| 分布级恢复：TV 距离（Theorem 3.3 & 3.4） | 无同类全局 TV 保证 | $\mathrm{TV}(p_{\mu^{k}}, \bar{p}) \le \sqrt{\varepsilon} + \frac{1}{2}\sum_{a}|p_{a}-\frac{1}{m}|$（对称目标时偏差项为 $0$） | 需 $n \gg m$ 使各模态样本比例集中到 Voronoi 球面测度 $p_{a}$ |

### 关键发现
- **期望分布的方向决定了优化景观的全局良态性**：前向与反向 Fisher 散度仅相差期望所依分布，但反向散度把权重放在学生分布 $p_{\mu}$ 上，天然消除了「远离教师支撑区的学生分量不受惩罚甚至被推远」的病态现象，在单峰下实现了无条件全局收敛。
- **两阶段动力学带来对数初始距离依赖与维度无关性**：无论是单峰还是多峰，GD 在远离目标时呈线性（指数）收缩，因而极大半径 $R^{0}$ 只付出 $\log(R^{0})$ 的迭代代价；当 $d \ge n$ 时收敛复杂度不随维度 $d$ 恶化。
- **非各向同性问题打破一步收敛假象**：单组各向同性 GMM 在 $\gamma=n/2$ 时虽可在大球面初始化下几乎一步到位，但只要引入两组不同分量数 $n_{\min} < n_{\max}$，全局步长就必须受限于 $2n_{\min}$，条件数 $n_{\max}/n_{\min}$ 成为不可绕过的复杂度下界。
- **多峰分布恢复依赖模态几何对称性与过参数化**：即使所有学生均值都收敛到某个目标模态，若目标模态的球面 Voronoi 区域概率 $p_{a}$ 不均，最终混合权重仍会偏离 $1/m$；只有在几何对称且 $n \gg m$ 时，才能保证总变差距离任意小。

## 亮点与洞察
- **把非凸 GMM 分数匹配 GD 动力学线性算子化**：在单峰情形下，论文将极其复杂的后验均值与协方差梯度精准重写为 $\mathbf{Z}^{k+1} = (\mathbf{I} - \frac{2\gamma}{n}\mathbf{B}^{k})\mathbf{Z}^{k}$，并揭示 $\mathbf{B}^{k}$ 对称半正定且谱范数仅对数增长。这种把非凸动力学映射为状态依赖正定算子收缩的视角非常优雅，让全局收敛证明比前向散度简洁得多。
- **用迹与秩不等式打通两阶段 Lyapunov 下降界**：证明中最具「啊哈」感的一步是 Lemma 2.4 将 $\langle \mathbf{Z}^{k}, \mathbf{B}^{k}\mathbf{Z}^{k}\rangle$ 拆成后验均值误差与后验协方差矩阵 Frobenius 范数平方之和，再通过 $(\mathrm{tr}(\mathbf{A}))^{2} \le \mathrm{rank}(\mathbf{A})\mathrm{tr}(\mathbf{A}^{2})$ 化归为一个一维二次函数最小值问题，一举得到远距离二次、近距离四次的混合下降下界。
- **通过大半径球面初始化人为构造解耦窗口**：在多峰情形下，作者没有回避非局部初始化，反而主动将初始均值放在极大半径球面上，利用高维几何分离使前期各分量近似独立地线性滑向最近目标，再无缝衔接局部单峰 Lyapunov 分析。这一「先远距解耦线性收敛、后近距分组协同」的证明范式可迁移至其他混合模型（如 EM 变体、变分推断或能量模型）的全局收敛分析中。

## 局限与展望
- **作者承认的局限**：当前理论限定于固定均匀权重、单位协方差的高斯混合模型，且要求精确梯度（未分析随机梯度 SGD / 采样噪声影响）；多峰情形需要目标均值满足对数级分离度 $\delta_{\min} \ge \tilde{\Omega}(1)$，近零分离度下的收敛行为尚未解决。
- **实际可用性与实验局限**：反向 Fisher 散度在一般深度生成模型（如神经网络参数化的扩散模型）中难以直接计算，因为既需要对学生分布 $p_{\mu}$ 采样并穿透采样过程求导，又需要访问真实数据的分数函数 $\nabla_{x}\log \bar{p}(x)$（在标准数据驱动生成建模中并不可得，反而在变分推断、能量模型蒸馏或已知未归一化密度的逆问题中更现实）。此外，论文仅展示了 2D 合成轨迹定性图，缺乏高维数值验证和零阶估计器的实证评估。
- **改进方向**：一是将分析拓展到可学习混合权重、一般协方差矩阵及带噪随机梯度/蒙特卡洛梯度估计器；二是结合得分变分推断（Score-based VI）或重参数化/Stein 技巧设计低方差可微梯度算法，把反向 Fisher 散度的优化优势真正落地到高维非高斯任务中。

## 相关工作与启发
- **vs Zhang et al. (2026)**：对方研究同一套「单峰高斯教师 + 多峰 GMM 学生」设定下的前向 Fisher 散度 GD，证明了其会卡在局部极值或使多余分量发散；本文直接将目标换为反向 Fisher 散度，在同一设定下证明了任意初始化的全局收敛，形成了最直接的理论对照。
- **vs Shah et al. (2023)**：对方针对前向 Fisher / DDPM 目标提出大噪声到小噪声的两阶段算法，但随机初始化仅限于对称双峰，多峰情形需要初始均值已经靠近真值；本文利用反向 Fisher 散度在任意 $m, n$ 下实现了不依赖目标位置的大球面随机初始化全局收敛，但在数据驱动设定下仍受限于需要知道目标分数这一假设。
- **vs EM / Gradient EM 及 Score-based VI (Cai et al., 2024a,b)**：传统 GMM 拟合多基于最大似然（等价于前向 KL）与 EM 算法，而 Score-based VI（如 Batch and Match、EigenVI）已开始在变分推断中探索基于分数的反向散度。本文为反向 Fisher 散度补上了严格的一阶梯度下降全局收敛理论，为这类分数变分推断方法提供了坚实的优化理论支撑。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙转向反向 Fisher 散度并构建了简洁有力的矩阵 Lyapunov 与两阶段全局收敛证明。
- 实验充分度: ⭐⭐⭐☆☆ 数值实验仅停留在二维 Gauss-Hermite 轨迹示意，缺少高维验证与零阶估计实证，但作为纯理论论文尚可接受。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、主线流畅，单峰与多峰证明的直观拆解和非各向同性下界讨论都非常透彻。
- 价值: ⭐⭐⭐⭐☆ 深刻揭示了前向与反向 Fisher 散度的优化景观差异，对分数匹配理论与分数变分推断均有重要启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)
- [\[ICLR 2026\] On the Convergence Direction of Gradient Descent](../../ICLR2026/optimization/on_the_convergence_direction_of_gradient_descent.md)
- [\[ICLR 2027\] AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games](altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games.md)
- [\[ICLR 2027\] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent](broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen.md)
- [\[ICLR 2027\] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_.md)

</div>

<!-- RELATED:END -->
