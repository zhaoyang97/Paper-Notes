---
title: >-
  [论文解读] Gradient Descent with Large Step Sizes: Chaos and Fractal Convergence Region
description: >-
  [ICLR 2026][优化/理论][大学习率] 本文在矩阵分解问题上严格证明：当梯度下降使用接近临界的大步长时，参数空间会出现分形收敛边界与混沌动力学——最终收敛到哪个极小值（甚至是否收敛）对初始化极度敏感，常被假设的"平坦/最小范数/平衡"等隐式偏置统统失效。 - 领域现状：步长（学习率）是决定梯度下降动力学与泛化性能的…
tags:
  - "ICLR 2026"
  - "优化/理论"
  - "大学习率"
  - "矩阵分解"
  - "混沌动力学"
  - "分形收敛域"
  - "隐式偏置"
  - "拓扑熵"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/optimization/gradient_descent_with_large_step_sizes_chaos_and_fractal_convergence_region/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/optimization/gradient_descent_with_large_step_sizes_chaos_and_fractal_convergence_region/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Gradient Descent with Large Step Sizes: Chaos and Fractal Convergence Region

**会议**: ICLR 2026  
**OpenReview**: [https://openreview.net/forum?id=wsxGCaBjWC](https://openreview.net/forum?id=wsxGCaBjWC)  
**代码**: 待确认  
**领域**: optimization  
**关键词**: 大学习率, 矩阵分解, 混沌动力学, 分形收敛域, 隐式偏置, 拓扑熵  
**网页版**: [https://papernotes.org/ICLR2026/optimization/gradient_descent_with_large_step_sizes_chaos_and_fractal_convergence_region/](https://papernotes.org/ICLR2026/optimization/gradient_descent_with_large_step_sizes_chaos_and_fractal_convergence_region/)  

## 一句话总结
本文在矩阵分解问题上严格证明：当梯度下降使用接近临界的大步长时，参数空间会出现分形收敛边界与混沌动力学——最终收敛到哪个极小值（甚至是否收敛）对初始化极度敏感，常被假设的"平坦/最小范数/平衡"等隐式偏置统统失效。

## 研究背景与动机
- **领域现状**：步长（学习率）是决定梯度下降动力学与泛化性能的关键超参，近年研究普遍认为大步长会带来"好"的隐式偏置——倾向平坦极小值、平衡解、稀疏特征、最小范数解，并改善泛化（Edge of Stability、catapult 等现象都属此脉络）。
- **现有痛点**：这些结论大多局限在小步长或有界步长区间，对"接近临界的最大步长"缺乏严格理论。已有的混沌分析（Kong & Tao 2020；Chen et al. 2024b）只能处理一维标量损失，无法刻画高维优化中真正关心的"收敛到哪个极小值"。
- **核心矛盾**：实验上早有人观察到收敛的步长集合或初始化集合会形成分形（Sohl-Dickstein 2024；Zhu et al. 2023），但没人能严格证明分形从何而来、以及它对隐式偏置意味着什么。"大步长=好偏置"的乐观叙事与"分形/混沌=不可预测"的经验现象互相冲突。
- **本文目标**：在矩阵分解这一可解析的非凸过参数化模型上，回答两个根本问题——给定初始点，允许收敛的临界（最大）步长是多少？接近临界步长时梯度下降到底诱导出什么样的隐式偏置？
- **核心 idea**：**[严格刻画混沌]** 把梯度下降看作参数空间上的离散动力系统，证明在接近临界步长下它表现为一个"拉伸+多重折叠"的覆盖映射（covering map），由此推出收敛域边界的自相似（分形）结构、对初始化的敏感性、以及正的拓扑熵——这是机器学习优化中第一个对混沌与分形收敛域的严格刻画。

## 方法详解

### 整体框架
本文不是提出新算法，而是对"带 $\ell_2$ 正则的浅层矩阵分解 $\min_{U,V}\tfrac12\|U^\top V-Y\|_F^2+\tfrac{\lambda}{2}(\|U\|_F^2+\|V\|_F^2)$ 上的常数步长梯度下降"做精确动力学分析。论证路线是一条由简到繁的链：先在最简单的标量分解 $L=\tfrac12(u^\top v-y)^2$ 上算出临界步长闭式解并证明混沌与拓扑熵（无正则），再加入正则证明收敛边界变成分形，然后用对称约化把高维边界投影到平面研究自相似，接着把结论推广到正交初始化下的一般矩阵分解，最后揭示所有现象的统一机制——梯度下降更新映射的"折叠覆盖"行为。

```mermaid
flowchart TD
    A["标量分解 L=½(uᵀv−y)²<br/>无正则"] -->|临界步长闭式解 + 拓扑熵≥log3| B["混沌:对初始化敏感<br/>收敛域≈光滑椭球域"]
    A2["标量分解 + ℓ₂ 正则"] -->|对称约化 T(u,v)=(uᵀv,‖u‖²+‖v‖²)| C["平面映射 F<br/>投影边界 T(∂D'')自相似(度3)"]
    C -->|附回纤维| D["分形收敛边界<br/>盒维数≈1.249"]
    B --> E["正交初始化的一般矩阵分解<br/>动力学逐列解耦 → 结论原样成立"]
    D --> E
    E --> F["统一机制:GDη 是 3-覆盖映射<br/>拉伸+折叠 → 自相似 + 混合 → 敏感"]
    F --> G["多项式网络:GDη 几乎处处是覆盖映射<br/>实验:深度 ReLU 网也现分形/混沌"]
```

### 关键设计

**1. 临界步长闭式解与无正则下的混沌（Theorem 1–2）**：对无正则标量分解 $L=\tfrac12(u^\top v-y)^2$，作者给出对几乎所有初始化都成立的临界步长精确表达式 $\eta^*(\bar u,\bar v)=\min\big\{\tfrac{1}{|y|},\ \tfrac{8}{\|\bar u\|^2+\|\bar v\|^2+\sqrt{(\|\bar u\|^2+\|\bar v\|^2)^2-16y(\bar u^\top\bar v-y)}}\big\}$，$\eta<\eta^*$ 收敛、$\eta>\eta^*$ 几乎必发散。两项分别对应"$\eta|y|>1$ 时所有极小值失稳"和一个由椭球域 $D'_\eta$ 刻画的收敛区。关键在于敏感性：固定 $\eta|y|<1$，在收敛边界 $\partial D'_\eta$ 上任取一点的任意小邻域内，都同时存在收敛到任意大范数极小值、任意大不平衡度极小值、以及收敛到鞍点 $(0,0)$ 的初始化——这意味着无论把初始化指定得多精确，都无法预测收敛终点。Theorem 1 还证明拓扑熵 $h(\mathrm{GD}_\eta)\ge\log 3$（长度 $N$ 的不同轨迹数以约 $3^N$ 增长）且存在任意周期的周期轨道。Theorem 2 进一步说明：即便剔除那些测度为零的不稳定极小值吸引域，从边界邻域采样得到的极小值"尖锐度/范数"分布的支撑仍覆盖整个区间 $(\gamma_{\min},2/\eta)$，即混沌在分布层面依然存在。

**2. 正则诱导分形边界（Theorem 4）**：加入 $\ell_2$ 正则后全局极小值集合变得有界，按"大步长=正则=更可预测"的直觉收敛性该变好，结果却相反——不仅收敛终点不可预测，连"是否收敛"本身都不可预测。作者证明在 $0<\lambda\le\min\{1/\eta-|y|,1/(2\eta)\}$ 时，收敛域边界 $\partial D''_\eta$（其中 $D''_\eta=D_\eta\cup S_\eta$，$S_\eta$ 是鞍点吸引域）的投影 $T(\partial D''_\eta)$ 是度为 3 的自相似集，盒计数维数估计为 $1.249$（典型分形维数，介于 1 与 2 之间）。当 $y=0$ 时收敛域内部甚至是无界的：只要 $|u^\top v|$ 随范数平方指数衰减就能收敛，形成向外的"尖刺"，自相似又把尖刺在所有尺度上无限复制，产生图中那种多刺边界。敏感性体现在：算法总是要么选最近极小值 $p_-$、要么选最远极小值 $p_+$，但在边界附近这个选择不可预测（两种结果在任意小集合里都出现），与小步长下稳定的"最近距离偏置"形成鲜明对比。

**3. 对称约化把高维边界降到平面（Proposition 3）**：直接分析 $\partial D''_\eta\subset\mathbb R^{2d}$ 有两个困难——鞍点吸引域在收敛域"内部"制造无关边界，以及边界本身高维。作者引入映射 $T(u,v)=(u^\top v,\ \|u\|_2^2+\|v\|_2^2)$ 把参数压到 $\mathbb R^2$，并证明存在仅依赖 $\eta,\lambda,y$ 的平面映射 $F:\mathbb R^2\to\mathbb R^2$ 使 $(z_{t+1},w_{t+1})=F(z_t,w_t)$。由于 $T$ 的纤维（同一像点的原像）几乎处处是 $S^{d-1}\times S^{d-1}$ 这样的光滑流形，整个高维收敛边界的几何复杂度都被压缩进二维投影 $T(\partial D''_\eta)$，于是高维问题的分形性质可以在平面上完整研究——这是把不可视的高维混沌"看见"的核心技术手段。

**4. 折叠覆盖机制与向真实网络的推广（Proposition 6）**：所有现象被归因于一个统一机制——存在集合 $C$ 使 $\mathrm{GD}_\eta$ 在其上是 3-覆盖映射，即把 $C$ 拉伸并折叠三次覆盖到 $\mathrm{GD}_\eta(C)\supset C$；当 $C$ 含有满足 $\mathrm{GD}_\eta(\partial D_\eta)=\partial D_\eta$ 的不变边界时，边界被反复拉伸折叠覆盖自身从而自相似，同时折叠让 $\mathrm{GD}_\eta$ 在边界上"混合（mixing）"，产生对初始化的敏感。作者把这套机制推广到一般情形：对任意深度宽度的多项式激活网络与多项式损失，除有限个步长值外，总存在测度为零集 $K_\eta$ 使 $\mathrm{GD}_\eta$ 在 $\mathbb R^p\setminus K_\eta$ 每个连通分量上都是覆盖映射——说明"折叠"是梯度下降的普遍行为，为深层 ReLU 网络中观察到的分形提供了理论支撑。

## 实验关键数据

实验目的是验证理论刻画的混沌/分形现象确实出现在真实训练中，而非矩阵分解玩具模型的特例。

### 主实验：深度 ReLU 网络的两个步长区间
在 CIFAR-10 二分类子集上训练深度 3 的 ReLU 网络（MSE 损失，5000 步，固定初始化），扫描步长观察最终参数范数与尖锐度：

| 步长区间 | 最终范数/尖锐度行为 | 对应理论 |
|---|---|---|
| EoS 区间（较小步长） | 紧贴光滑曲线，尖锐度 ≈ $2/\eta$，可预测 | 与 Cohen et al. (2021) 一致 |
| 混沌区间（接近临界） | 范数/尖锐度对步长高度敏感，尖锐度几乎遍历 $2/\eta$ 以下所有值 | 验证本文 Theorem 2 |

加入 Polyak 动量后同样出现两区间现象，但小步长区的尖锐度形成聚簇，而非 Cohen et al. 预测的 $(2+2\beta)/\eta$。

### 分形结构：权重衰减下对初始化的敏感性
在同一网络上加权重衰减训练 3000 步，取参数空间的随机二维切片，按最终 loss / 最终尖锐度上色：

| 观察 | 结果 |
|---|---|
| 最终 loss 切片 | 出现分形吸引盆：全局极小值（深蓝）、次优解（白）、发散区（深红）相互交织 |
| 最终尖锐度切片 | 对初始化敏感，跨越 $2/\eta$ 以下大范围取值；无权重衰减时仍有类似分形（见附录） |

### 关键发现
- **混沌区临界步长下，最终尖锐度的"最佳预测"就是整个区间 $(\gamma_{\min},2/\eta)$**——无法用更精确的初始化把误差压小。
- **分形不是玩具模型专属**：深度 ReLU + 真实数据照样出现分形吸引盆边界，机制具有普遍性。
- **正则/权重衰减不消除反而放大不可预测性**：把"收敛终点不可预测"升级为"是否收敛也不可预测"。
- **EoS 与混沌是两个分离的区间**：随步长增大依次出现，前者可预测、后者不可预测，二者并非连续过渡。
- **动量改变小步长行为**：Polyak 动量下小步长区尖锐度聚簇而非贴合理论曲线，提示动量与大步长的交互仍有待研究。

## 亮点与洞察
- **第一个 ML 优化中分形收敛域 + 混沌的严格证明**：此前只有一维损失的混沌分析，本文做到高维、闭式临界步长、拓扑熵下界与盒维数估计，理论分量很重。
- **打破"大步长=好隐式偏置"的乐观叙事**：在接近临界步长下，平坦/最小范数/平衡/最近距离这些被广泛假设的隐式偏置全部失效，收敛域边界附近根本没有简单偏置可言。
- **对称约化 $T$ 把高维混沌"压成平面图像"**：用一个二维守恒型坐标把 $\mathbb R^{2d}$ 的边界几何完整保留在平面里，是让高维分形可解析、可画图的关键技巧。
- **折叠覆盖映射是统一根因**：把分形（自相似来自折叠覆盖自身）和敏感性（来自折叠引起的混合）归到同一个几何机制，并推广到多项式网络，解释力强。
- **直接质疑 Edge of Stability 的可预测性边界**：指出 EoS 之外还有一个被忽视的"混沌区间"，尖锐度不再贴 $2/\eta$，对理解大学习率训练的稳定性有实际意义。
- **理论自洽且可证伪**：闭式临界步长、拓扑熵下界、盒维数都是可被实验复现的定量预言，并在真实网络上得到验证，而非仅停留在定性观察。

## 局限与展望
- **理论严格结论限于矩阵分解 + 正交初始化子空间**：一般初始化、深度矩阵分解、真实网络中的混沌目前只有实验证据与"瞬态混沌（transient chaos）"的直觉论证，缺严格刻画。
- **覆盖映射机制不完整**：Proposition 6 只证明 $\mathrm{GD}_\eta$ 是覆盖映射，没证明 $\mathrm{GD}_\eta(C)\supset C$ 以及 $C$ 含吸引盆边界这两个产生混沌的必要条件在一般网络里成立。
- **不平衡量等动力学不变量在大步长下失效**：作者证明 $d=1$ 时任何连续不变量必为常数（小步长下近似守恒的 imbalance $u^2-v^2$ 彻底崩溃），但 $d\ge2$ 未严格推广。
- **未给出实用对策**：结论偏"警示"——告诉你接近临界步长危险，但如何在保留大步长加速优势的同时规避混沌区，留作开放问题。
- **激活与损失限于多项式**：覆盖映射推广依赖多项式结构，ReLU 等非多项式只能靠实验佐证。

## 相关工作与启发
- **大步长动力学**：Edge of Stability（Cohen et al. 2021 等）与 catapult（Lewkowycz et al. 2020 等）刻画 loss 非单调收敛；本文把视角推到"更大、接近临界"的步长，揭示 EoS 之外的混沌区间。
- **隐式偏置**：Wang et al. (2022) 称大步长在矩阵分解中诱导平衡偏置，Gunasekar et al. (2018)、Boursier et al. (2022) 讨论最近距离偏置——本文证明这些偏置在临界步长附近统统失效。
- **优化中的混沌**：Kong & Tao (2020)、Chen et al. (2024b) 给出一维损失的 Li-Yorke 混沌严格证明；本文推进到高维并刻画极限点对初始化的敏感性，更贴近实际优化关心的隐式偏置问题。
- **分形吸引盆**：动力系统里 Grebogi、McDonald 等早有研究，但依赖系统映射可逆等本文不满足的性质；本文给出 ML 优化场景下首个严格分形收敛域刻画。
- **启发**：调学习率时若发现结果对随机种子异常敏感、范数/尖锐度跳变剧烈，很可能落进了"混沌区间"而非真正的最优大步长；可把 $T$ 式对称约化与覆盖映射视角迁移到其他过参数化模型的稳定性分析。

## 评分
- **新颖性**: ⭐⭐⭐⭐⭐ 机器学习优化中第一个对分形收敛域与混沌的严格刻画，临界步长闭式解、拓扑熵下界、自相似度数、盒维数估计都是新结果，视角（折叠覆盖映射）原创性强。
- **实验充分度**: ⭐⭐⭐⭐ 标量/矩阵分解可视化 + 深度 ReLU 网真实数据验证两区间与分形，覆盖到位；但实验主要为佐证理论，规模与任务多样性有限。
- **写作质量**: ⭐⭐⭐⭐ 由简到繁的论证链条清晰，定理陈述精确，图示（收敛边界、维数估计）直观；理论密度高，附录依赖较重，对非动力系统背景读者门槛偏高。
- **价值**: ⭐⭐⭐⭐⭐ 直接挑战"大步长=好偏置"的主流叙事，为大学习率训练的不可预测性提供了首个严格理论基础，对理解 EoS、隐式偏置与学习率调参都有深远启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Flatland: The Adventures of Gradient Descent with Large Step Sizes](../../ICML2026/optimization/flatland_the_adventures_of_gradient_descent_with_large_step_sizes.md)
- [\[ICLR 2026\] On the Convergence Direction of Gradient Descent](on_the_convergence_direction_of_gradient_descent.md)
- [\[ICLR 2026\] On the Convergence Behavior of Preconditioned Gradient Descent Toward the Rich Learning Regime](on_the_convergence_behavior_of_preconditioned_gradient_descent_toward_the_rich_l.md)
- [\[ICLR 2026\] High-dimensional limit theorems for SGD: Momentum and Adaptive Step-sizes](high-dimensional_limit_theorems_for_sgd_momentum_and_adaptive_step-sizes.md)
- [\[ICML 2026\] Gradient Descent with Large Step Size Restores Symmetry in Deep Linear Networks with Multi-Pathway](../../ICML2026/optimization/gradient_descent_with_large_step_size_restores_symmetry_in_deep_linear_networks_.md)

</div>

<!-- RELATED:END -->
