---
title: >-
  [论文解读] PLADOS: A Parameter-free Landing Algorithm for Decentralized Optimization on the Stiefel Manifold
description: >-
  [ICLR 2027][优化/理论][去中心化优化] 本文提出了一种面向 Stiefel 流形去中心化随机优化的无参着陆算法 PLADOS，将固定系数 $\gamma=1/3$ 的多项式着陆映射与单轮邻域通信和局部随机梯度更新相结合，在无需收缩分解、无需梯度追踪、无需调优惩罚参数的条件下，证明了 $O(\sigma/\sqrt{nbK}+(n\xi^2)^{1/3}/K^{2/3})$ 的节点数线性加速收敛率。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "去中心化优化"
  - "Stiefel 流形"
  - "无收缩着陆算法"
  - "无参惩罚"
  - "线性加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# PLADOS: A Parameter-free Landing Algorithm for Decentralized Optimization on the Stiefel Manifold

**会议**: ICLR 2027  
**arXiv**: [2610.07750](https://arxiv.org/abs/2610.07750)  
**OpenReview**: [https://openreview.net/forum?id=HwXLxgDn5l](https://openreview.net/forum?id=HwXLxgDn5l)  
**领域**: 优化/理论  
**关键词**: 去中心化优化, Stiefel 流形, 无收缩着陆算法, 无参惩罚, 线性加速  
**网页版**: [https://papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/](https://papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/)  

## 一句话总结
本文提出了一种面向 Stiefel 流形去中心化随机优化的无参着陆算法 PLADOS，将固定系数 $\gamma=1/3$ 的多项式着陆映射与单轮邻域通信和局部随机梯度更新相结合，在无需收缩分解、无需梯度追踪、无需调优惩罚参数的条件下，证明了 $O(\sigma/\sqrt{nbK}+(n\xi^2)^{1/3}/K^{2/3})$ 的节点数线性加速收敛率。

## 研究背景与动机
去中心化优化允许由 $n$ 个节点构成的网络仅依靠邻居通信协同学习局部数据，广泛应用于分布式主成分分析（PCA）、低秩矩阵估计、正交表示学习以及低秩适配（LoRA）等任务。这些场景往往要求决策矩阵满足列正交约束，即位于 Stiefel 流形 $\operatorname{St}(p,r)=\{X\in\mathbb{R}^{p\times r}: X^\top X = I_r\}$ 上。然而，即使每个节点本地的矩阵都满足正交性，节点间加权平均后的矩阵也会偏离非凸的 Stiefel 流形。现有的去中心化流形优化方法（如 DRSGD、DRGTA、DPRGD）通常在每步迭代后调用基于 QR 分解或极分解的收缩（retraction）操作以恢复可行性，并常借助多轮共识或梯度追踪来控制节点分歧；这些矩阵分解与向量传输开销在 GPU 并行环境下会严重制约可扩展性。

为摆脱昂贵的正交化分解，集中式无收缩着陆（landing）和惩罚方法通过在更新中引入可行性修正项来逐步拉回流形，但在去中心化随机设定下面临更棘手的耦合矛盾：一方面，各节点独立采样小批量虽然能够将平均梯度方差缩减至 $\sigma^2/(nb)$，但异构数据产生的局部梯度差异会持续把节点推离共识子空间，而节点间的共识误差又会反过来破坏网络平均值的正交性与目标下降；另一方面，精确惩罚或着陆方法长期受困于惩罚系数的选取敏感性（早在 ICM 1998 就被 Byrd 与 Nocedal 提出为大规模惩罚法的核心瓶颈），如何在不依赖未知问题常数调参的前提下同时压制共识误差与正交误差，此前尚无带收敛保证的去中心化随机着陆方案。

本文从几何结构切入，发现共识子空间与乘积 Stiefel 流形的交集虽然整体非凸，但在局部管状邻域内，纯惩罚算子在法向丛上具备类凸的收缩性质。**核心 idea：将着陆系数全局固定为无参常数 $\gamma=1/3$，每轮迭代仅做一次本地多项式着陆、一次邻域加权通信和一步切空间投影随机梯度更新，并利用限制割线不等式（RSI）与保切向极投影展开统一控制共识误差、正交误差与随机方差，从而在无收缩、无梯度追踪下实现节点数的线性加速。**

## 方法详解

### 整体框架
PLADOS 面向 $n$ 个节点在连通无向图上协同最小化全局目标 $f(X) = \frac{1}{n}\sum_{i=1}^n f_i(X)$（约束 $X \in \operatorname{St}(p,r)$）的问题。在每一轮迭代中，各节点先基于本地独立采样的小批量数据计算切空间投影后的随机梯度，再对当前本地迭代矩阵施加固定系数 $\gamma=1/3$ 的多项式着陆映射以收缩正交偏差，随后与邻居交换着陆后的矩阵完成单轮共识聚合，最后减去步长缩放后的本地随机梯度得到下一轮迭代。在理论侧，作者通过分析纯惩罚通信算子的限制割线不等式与网络平均值的极投影二阶展开，确保迭代序列始终停留在共识 Stiefel 流形的管状邻域内并收敛至平稳点。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前本地矩阵与独立随机小批量"] --> B["无参多项式着陆映射<br/>固定 γ=1/3 收缩法向正交偏差"]
    B --> C["单轮无收缩通信与随机梯度融合更新<br/>邻域加权聚合后沿切空间梯度步进"]
    C --> D["限制割线不等式与切法向解耦分析<br/>管状邻域内联合收缩共识与正交误差"]
    D -->|下一轮迭代| B
    D -->|达到步数上限 K| E["近似共识且正交的平稳解"]
```

### 关键设计

**1. 无参多项式着陆映射：无需矩阵分解即可无调参收缩正交误差**

传统流形优化依赖 QR 或极分解将迭代点强行拉回 Stiefel 流形，在大规模和 GPU 场景下计算代价高昂；而常规惩罚或着陆方法往往需要根据问题平滑度或曲率手动调节惩罚权重。PLADOS 定义多项式着陆映射 $\phi_\gamma(X) = X - \gamma X(X^\top X - I_r)$，并将其系数全局固定为 $\gamma = 1/3$，即每轮本地先计算：

$$Y_{i,k} = \phi(X_{i,k}) = X_{i,k} - \frac{1}{3} X_{i,k}\bigl(X_{i,k}^\top X_{i,k} - I_r\bigr)$$

该映射只需两次矩阵乘法与加减法，单节点计算复杂度仅为 $O(pr^2)$，完全不含任何矩阵分解。从几何上看，在任意可行点 $Q \in \operatorname{St}(p,r)$ 处，该映射的微分在切空间上为恒等算子（不干扰优化方向），在法空间上则以因子 $|1 - 2\gamma| = 1/3$ 严格收缩正交偏差，并且对网络平均值的切向扰动仅为二阶小量（满足 $\|P_{\bar{X}_k}\widehat{F}_k\|_F^2 \le \frac{C_a}{n^2} d(\mathbf{X}_k)^4$），因此无需任何与问题常数绑定的惩罚超参就能稳定保持可行性。

**2. 单轮无收缩通信与随机梯度融合更新：去梯度追踪且保持单轮通信开销**

部分去中心化流形算法为了抑制异构数据带来的漂移，会引入多步共识内循环或额外的梯度追踪变量，既增加通信轮次也增加内存与实现复杂度。PLADOS 在每轮迭代中保持最简结构：节点 $i$ 抽取大小为 $b$ 的独立小批量，计算环境随机梯度并经由 $P_{X_{i,k}}(U) = U - X_{i,k}\operatorname{sym}(X_{i,k}^\top U)$ 投影到局部近似切空间得到 $S_{i,k}$；同时仅与邻居交换一次着陆后的矩阵 $Y_{j,k}$，按对称双随机权重矩阵 $W$ 聚合后直接迈出随机梯度步：

$$X_{i,k+1} = \sum_{j=1}^{n} w_{ij} Y_{j,k} - \alpha_k S_{i,k}$$

写成堆叠形式即为 $\mathbf{X}_{k+1} = \mathbf{W}\Phi(\mathbf{X}_k) - \alpha_k \mathbf{S}_k$。由于 $W$ 双随机，网络平均更新精确地保留了各节点独立小批量的方差平均效应，使平均采样噪声的方差缩减为 $\sigma^2/(nb)$；而所有节点共享的全局切向梯度分量只会引起 $O(\alpha_k^2)$ 阶的离流形弯曲，平方后在分歧递推中仅贡献 $O(\alpha_k^4)$ 的高阶项，从而在不需要梯度追踪的前提下依然把主导方差压低到线性加速所需量级。

**3. 限制割线不等式与切法向解耦分析：为非凸交集建立局部线性收缩与线性加速理论**

共识 Stiefel 流形 $\mathcal{C} = \{\mathbf{1}\otimes Q : Q \in \operatorname{St}(p,r)\}$ 是凸共识子空间与非凸乘积 Stiefel 流形的交集，如何联合证明共识误差与正交误差的同步衰减是去中心化无收缩算法的核心理论难点。作者考察纯惩罚算子 $F(\mathbf{X}) = \mathbf{W}\Phi(\mathbf{X})$ 及残差 $\Psi(\mathbf{X}) = \mathbf{X} - F(\mathbf{X})$，将其法空间正交分解为「共识法向」与「零均值分歧」两支：前者由着陆映射以 $1/3$ 收缩，后者由通信矩阵以谱半径 $\sigma_2(W) < 1$ 收缩。由此在距离 $d(\mathbf{X}) = \|\mathbf{X} - \bar{\mathbf{X}}\|_F \le R$ 的管状邻域内，对任意 $\rho \in (\max\{\sigma_2(W), 1/3\}, 1)$ 建立限制割线不等式（RSI）：

$$\langle \Psi(\mathbf{X}), \mathbf{X} - \bar{\mathbf{X}} \rangle \ge \frac{1}{2}\|\Psi(\mathbf{X})\|_F^2 + \frac{1-\rho^2}{2} d(\mathbf{X})^2$$

这一类凸性质直接推出纯惩罚迭代的局部 Q-线性收敛 $d(F(\mathbf{X})) \le \rho d(\mathbf{X})$。进一步地，作者利用极投影的法向纤维不变性给出带乘积余项的一阶展开 $P_{\operatorname{St}}(\widehat{X}+\Delta) - \bar{X} = \mathcal{L}_{\widehat{X}}[P_{\bar{X}}\Delta] + \mathcal{R}_{\widehat{X}}(\Delta)$（其中 $\|\mathcal{R}_{\widehat{X}}(\Delta)\|_F \le C_p \|P_{\bar{X}}\Delta\|_F \|\Delta\|_F$），纯法向扰动余项为零，从而将可行性控制干净地传递到目标函数一步下降界中，最终得到节点数线性加速收敛率。

### 损失函数 / 训练策略
PLADOS 针对平滑非凸目标 $f(X) = \frac{1}{n}\sum_{i=1}^n f_i(X)$（假设各 $f_i$ 在流形邻域有 $C^2$ 延拓、小批量梯度几乎必然有界且方差为 $\sigma^2/b$、跨节点梯度异构性以 $\xi^2$ 上界约束、通信图连通且 $W$ 对称双随机），支持两种步长策略（均要求 $\alpha_k \le \bar{\alpha}$ 且初始距离 $d(\mathbf{X}_0) \le R/2$ 以维持管状邻域不变性）：

- **平方根递减步长**：$\alpha_k = \alpha_0 / \sqrt{k+1}$，无需预先知道总迭代轮数 $K$，取得 $O\bigl(\frac{\mathcal{E}_0}{\alpha_0\sqrt{K}} + \frac{\alpha_0\sigma^2(1+\log K)}{nb\sqrt{K}} + \frac{n\alpha_0^2(\xi^2+\sigma^2/b)}{\sqrt{K}}\bigr)$ 的最优迭代收敛界，且迭代点渐近趋近于共识 Stiefel 流形。
- **依赖总轮数的常数步长**：取 $\alpha_K = \min\Bigl\{\bar{\alpha},\; \frac{c}{1 + \sigma\sqrt{K/(nb)} + (n\xi^2 K)^{1/3}}\Bigr\}$，取得平均平稳性界

$$\frac{1}{K}\sum_{k<K} \mathbb{E}\left\|\operatorname{grad} f(\bar{X}_k)\right\|_F^2 = O\!\left(\frac{\sigma}{\sqrt{nbK}} + \frac{(n\xi^2)^{1/3}}{K^{2/3}} + \frac{n^2}{K}\right)$$

当迭代轮数越过网络瞬态阈值（$\sigma>0$ 时 $K \gtrsim n^5 b/\sigma^2$；$\xi>0$ 时 $K \gtrsim n^5/\xi^2$）后，首项主导，恢复无追踪去中心化 SGD 的经典 $K^{-1/2}$ 与 $K^{-2/3}$ 指数，并实现随节点数 $n$ 的线性加速。

## 实验关键数据

### 主实验
论文在去中心化主成分分析（合成高斯数据与 MNIST）以及去中心化低秩矩阵补全（LRMC）两大任务上，将 PLADOS（固定 $\gamma=1/3$、单轮 Metropolis 权重通信）与基于极分解收缩的代表性去中心化算法 DRSGD 进行对比，并测试 8、16、32 个 MPI 节点的可扩展性（注：原文实验结果以收敛曲线与加速比图展示，下表汇总各主实验配置与原文报告的实证结论）。

| 任务与数据集 | 关键实验配置 | 评估指标与阈值 | PLADOS 实证表现 | 对比基线 / 参考 |
|---|---|---|---|---|
| 合成数据 PCA（对比与效率） | $n=8, p=10, r=5, m_i=1000, b=100$，ER(0.6) 图，60,000 步，$\alpha_0 \in \{0.01,0.03,0.05,0.08\}$ | 黎曼梯度范数 $\|\operatorname{grad} f(\bar{X}_k)\|_F$ 与子空间距离 $d_s(\bar{X}_k, X^\star)$ | 在匹配递减步长下达到与 DRSGD 相当的精度，且消耗更少的墙钟时间 | DRSGD（1 轮通信 + 极分解收缩） |
| 合成数据 PCA（可扩展性） | $p=100, r=5, m_i=60000/n, b=1$，环图，300 epoch（共 1,800 万样本评估），$n \in \{8,16,32\}$ | 达到 $d_s \le 0.01$ 的墙钟时间与配对加速比 $T_{8,s}/T_{n,s}$ | 墙钟时间随节点数显著加速，呈现接近线性的扩展趋势（个体运行方差相对较大） | 8 节点基准（MPI 单核/节点） |
| MNIST PCA（可扩展性） | 60,000 张图像（$p=784, r=5$），环图，$b=1$，300 epoch，$n \in \{8,16,32\}$ | 达到 $d_s \le 0.01$ 的墙钟时间与配对加速比 | 不同节点数下 epoch 曲线高度对齐，墙钟时间呈现接近线性的实际加速 | 8 节点基准（MPI 单核/节点） |
| 低秩矩阵补全 LRMC（可扩展性） | $p=100, m=12000, r=5$，观测率 $0.2$，噪声 $\text{std}=10^{-3}$，环图，$b=12$，800 epoch（960 万样本），$n \in \{8,16,32\}$ | 达到 $\|\operatorname{grad} f(\bar{X}_k)\|_F \le 10^{-3}$ 的墙钟时间与配对加速比 | Epoch 曲线对齐良好，8→16→32 节点墙钟时间呈现接近线性加速 | 8 节点基准（MPI 单核/节点） |
| 随机 LRMC（共识稳定性） | $p=100, m=1000, r=5, n=8$，观测率 $0.5475$，环图，$b=12$，3,000 步，$\alpha_0 \in \{0.04,0.06,0.08\}$ | 黎曼梯度范数与共识误差 $\|\mathbf{X}_k - \bar{\mathbf{X}}_k\|_F$ | 迅速压低共识误差并保持低分歧，墙钟时间效率较 DRSGD 略有优势，最终梯度范数相当 | DRSGD（1 轮通信 + 极分解收缩） |

### 消融实验
论文未对算法拆解出独立模块开关，而是围绕网络拓扑敏感性、步长缩放以及跨节点数据异构性开展了系统的控制变量分析：

| 控制变量维度 | 实验配置 | 观察到的核心现象 | 与理论的对应关系 |
|---|---|---|---|
| 网络拓扑敏感性 | 合成 PCA，$n=8$，固定 $\alpha_0=0.03$，比较完全图、星型图、ER(0.4)、ER(0.6)、ER(0.8) | 5 种拓扑的黎曼梯度范数与子空间距离轨迹几乎完全重合 | 只要图连通且满足步长上界，局部收缩因子 $\rho_\star = \max\{\sigma_2(W), 1/3\}$ 能稳定压制共识误差 |
| 递减步长敏感性 | 合成 PCA $\alpha_0 \in \{0.01,0.03,0.05,0.08\}$；随机 LRMC $\alpha_0 \in \{0.04,0.06,0.08\}$ | 较大 $\alpha_0$ 带来更快的初期下降，所有测试步长下均稳定收敛、无发散 | 验证固定 $\gamma=1/3$ 无需随步长或任务重新调参 |
| 数据异构性（非独立同分布） | MNIST PCA 平衡池 50,000 图像，8 节点环图，精确局部梯度（$\sigma=0$），固定 $\alpha = 7\times 10^{-4}$，标签保留比例 $\rho \in \{0,0.2,0.4,0.6,0.8,1\}$，15,000 轮 | 更大的 $\rho$（更强标签偏斜）导致 4,000–10,000 轮及末期的梯度范数和子空间距离平台值更高 | 与定步长无噪声残差界 $\frac{C_0\mathcal{E}_0}{\alpha K} + C_2 n \alpha^2 \xi^2$ 吻合：固定步长下收敛到与 $\xi^2$ 成正比的邻域 |

### 关键发现
- **免收缩带来直接的墙钟时间收益**：在合成 PCA 与随机 LRMC 上，PLADOS 与 DRSGD 使用完全相同的步长、数据流和单轮通信预算，去掉每步极分解收缩后仍保持同等甚至略优的共识精度，并明显缩短墙钟运行时间。
- **强拓扑鲁棒性与真正无参**：在从稀疏的 ER(0.4)、星型图到稠密的完全图上，固定 $\gamma=1/3$ 无需任何调整即可获得几乎重合的收敛轨迹，表明多项式着陆与单轮 gossip 的配合在实践中相当稳健。
- **异构数据下的固定步长残差与理论一致**：当关闭采样噪声（$\sigma=0$）并提高标签划分偏斜度 $\rho$ 时，算法在固定步长下会停留在非零平稳性平台上，清晰印证了无梯度追踪算法中 $O(n\alpha^2\xi^2)$ 异构残差项的存在。

## 亮点与洞察
- **全局固定的无参着陆系数 $\gamma=1/3$**：通过直接分析纯惩罚算子 $F_\gamma = \mathbf{W}\Phi_\gamma$ 在法向丛上的微分谱，作者证明只需将 $\gamma$ 固定为 $1/3$ 即可使法向收缩因子锁定在 $1/3$，从而彻底免去惩罚权重调参。这种从不动点算子线性化谱直接反推无参系数的思路，对其他可多项式表达的矩阵流形（如斜流形、正交群）上的惩罚法设计具有直接启发。
- **在非凸交集上建立限制割线不等式（RSI）**：共识子空间与 Stiefel 流形的交集本身非凸，但作者利用管状邻域内最近点投影的法向正交分解，证明了纯惩罚残差满足类似强凸情形的 RSI 不等式，进而一步导出 Q-线性收敛。这为分析「线性约束 + 非凸平滑流形」复合可行集的去中心化不动点算法提供了简洁有力的几何工具。
- **保切向极投影展开与乘积型余项**：借助极分解沿法向纤维保持不变的性质，作者将极投影的一阶泰勒余项从通常的 $O(\|\Delta\|_F^2)$ 锐化为 $O(\|P_{\bar{X}}\Delta\|_F \|\Delta\|_F)$，使得纯法向扰动完全不产生余项，从而避免可行性误差在目标下降界中放大为不可控的 $O(d^2)$ 常数项，这是推导节点数线性加速的关键技术支点。

## 局限与展望
- **局部管状邻域初始化假设与网络瞬态项较大**：理论收敛要求初始点满足 $d(\mathbf{X}_0) \le R/2$（实验中所有节点从同一高斯矩阵的极投影出发）且步长低于依赖网络谱隙与问题常数的上界 $\bar{\alpha}$；此外，线性加速界中的网络瞬态项为 $O(n^2/K)$，主导阈值需达到 $K \gtrsim n^5 b/\sigma^2$（或 $n^5/\xi^2$），在超大规模稀疏网络上渐近门槛较高。
- **无梯度追踪带来的异构数据残差**：为了维持单轮通信与极简结构，PLADOS 不包含梯度追踪或历史校正（如 $D^2$），因此在固定步长下面对高度异构的本地数据时只能收敛到 $O(n\alpha^2\xi^2)$ 邻域，精确收敛必须依赖递减步长。
- **实验规模与深度学习场景覆盖有限**：当前实验聚焦于 PCA（最大维度 $p=784$）和合成低秩矩阵补全（$p=100, r=5$），且代码仅应合理请求提供、尚未公开开源；未来将其扩展到大规模分布式正交神经网络训练或去中心化 Man-LoRA 微调，并结合通信压缩或轻量梯度追踪以消除异构残差，是极具价值的后续方向。

## 相关工作与启发
- **vs DRSGD（Chen et al., 2021）**：DRSGD 是 Stiefel 流形上去中心化随机优化的代表工作，通过黎曼随机步加每轮极/QR 收缩和多步共识实现线性节点加速；PLADOS 用固定 $\gamma=1/3$ 的多项式着陆替代收缩，仅需单轮通信且无额外约束参数，同时保持线性加速并在墙钟时间上更高效。
- **vs EF-Landing（Song et al., 2025）与 Man-LoRA（Zhang et al., 2026）**：两者均在 Stiefel 流形上采用无收缩着陆思想，但属于中心化协调框架（且 EF-Landing 的着陆参数需调优，Man-LoRA 未建立多节点线性加速）；PLADOS 将无参着陆推进到无中心节点的去中心化异构网络，首次给出了带线性加速保证的去中心化随机着陆收敛理论。
- **vs DRFGT（Sun et al., 2024）与 RF-EXTRA（Li & Hu, 2026）**：这两类工作在去中心化设定下结合无收缩方法与梯度追踪或原始-对偶校正（RF-EXTRA 针对确定性问题），虽能削弱数据异构影响但引入额外状态变量或通信/计算负担；PLADOS 展示了无需梯度追踪也能在独立小批量随机设定下取得 $O(\sigma/\sqrt{nbK} + (n\xi^2)^{1/3}/K^{2/3})$ 的经典去中心化 SGD 速率。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将无参着陆（$\gamma=1/3$）与单轮去中心化随机优化结合，并在非凸交集上建立 RSI 与线性节点加速理论。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖了合成/MNIST PCA、LRMC、多拓扑、异构划分和 8–32 节点 MPI 扩展性，但缺少大规模深度学习/LoRA 实测且基线仅对比了 DRSGD。
- 写作质量: ⭐⭐⭐⭐⭐ 数学结构极其清晰，几何直觉与完整证明（附录 A–C）严谨自洽，实验细节披露透明。
- 价值: ⭐⭐⭐⭐☆ 为去中心化流形优化提供了极简、免分解、免调惩罚参数的理论与算法基线，易于在 GPU 分布式训练中落地复用。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Problem-Parameter-Free Decentralized Bilevel Optimization](../../NeurIPS2025/optimization/problem-parameter-free_decentralized_bilevel_optimization.md)
- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[ICLR 2026\] Sign-SGD via Parameter-Free Optimization](../../ICLR2026/optimization/sign-sgd_via_parameter-free_optimization.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2027\] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent](broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen.md)

</div>

<!-- RELATED:END -->
