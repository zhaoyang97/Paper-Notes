---
title: >-
  [论文解读] Acceleration and its Limits in Gaussian Variational Inference
description: >-
  [ICLR 2027][优化/理论][高斯变分推断] 本文系统刻画了强对数凹目标下全协方差高斯变分推断（GVI）中动量加速的能力边界：在精确期望下可达到经典 $O(\sqrt{\kappa}\log(1/\varepsilon))$ 速率，但在仅能逐点查询导数时证明了任意随机算法都需要 $\kappa^{1-o(1)}$ 次查询的下界，并进一步在 Hessian Lipschitz 条件下构造出带方差缩减的随机加速算法以重新恢复 $\sqrt{\kappa}$ 复杂度。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "高斯变分推断"
  - "动量加速"
  - "查询复杂度下界"
  - "方差缩减"
  - "强对数凹分布"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Acceleration and its Limits in Gaussian Variational Inference

**会议**: ICLR 2027  
**arXiv**: [2610.21020](https://arxiv.org/abs/2610.21020)  
**OpenReview**: [https://openreview.net/forum?id=mKsRKa8Rbj](https://openreview.net/forum?id=mKsRKa8Rbj)  
**领域**: 优化/理论  
**关键词**: 高斯变分推断, 动量加速, 查询复杂度下界, 方差缩减, 强对数凹分布  
**网页版**: [https://papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/](https://papernotes.org/ICLR2027/optimization/acceleration_and_its_limits_in_gaussian_variational_inference/)  

## 一句话总结
本文系统刻画了强对数凹目标下全协方差高斯变分推断（GVI）中动量加速的能力边界：在精确期望下可达到经典 $O(\sqrt{\kappa}\log(1/\varepsilon))$ 速率，但在仅能逐点查询导数时证明了任意随机算法都需要 $\kappa^{1-o(1)}$ 次查询的下界，并进一步在 Hessian Lipschitz 条件下构造出带方差缩减的随机加速算法以重新恢复 $\sqrt{\kappa}$ 复杂度。

## 研究背景与动机
变分推断（VI）将概率推断转化为优化问题，其中全协方差高斯变分推断（GVI）因为目标函数在均值与协方差因子（如 Cholesky 因子或对称平方根）坐标下具有凸复合结构，成为了连接优化理论与贝叶斯推断的理想试验场。在确定性凸优化中，对 $\alpha$-强凸、$\beta$-光滑目标引入 Nesterov 动量，可将梯度下降对条件数 $\kappa=\beta/\alpha$ 的依赖从 $O(\kappa \log(1/\varepsilon))$ 加速到 $O(\sqrt{\kappa} \log(1/\varepsilon))$。与此同时，在概率推断的另一支柱 MCMC 采样领域，基于朗之万动力学与分裂格式的条件数次线性加速也取得了显著进展。

然而，将动量加速搬到 GVI 中存在一个容易被忽略的根本张力：虽然 GVI 的期望势能项完美继承了目标势能 $V$ 的强凸性与光滑性，但这仅在能够精确计算高斯期望时才直接带来 $\sqrt{\kappa}$ 加速。在实际算法中，目标势能 $V$ 往往只支持逐点查询（pointwise access）其值与导数，必须用蒙特卡洛等随机估计器近似期望梯度。此时，标准随机加速理论中的方差项 $\sigma^2/(\alpha\varepsilon)$ 成为主导瓶颈——如果直接套用普通重参数化梯度估计器，其方差随 $\beta^2\operatorname{tr}(\Sigma)$ 增长，导致总查询复杂度退化到 $\kappa^2$ 甚至更差，完全吞噬动量收益。

这就引出了一个比“某一种具体估计器能否加速”更本质的问题：在仅有标准曲率假设（强对数凹与对数光滑）和逐点导数查询的设定下，GVI 的总查询复杂度究竟能否达到 $\sqrt{\kappa}$ 加速？如果不能，又需要怎样的额外结构才能把加速找回来？**核心 idea：通过构造带有高维隐蔽帽区（hidden cap）的对抗性目标族，证明仅靠曲率界在逐点查询模型下无法避免 $\kappa^{1-o(1)}$ 的查询下界；随后引入 Hessian Lipschitz 条件并设计基于有限差分控制变量与高斯得分修正的方差缩减加速算法，在 Hessian 变化足够小时重新恢复 $O(\sqrt{\kappa}\log(2\Delta_0/\varepsilon))$ 的迭代与查询加速。**

## 方法详解

### 整体框架
本文围绕全协方差高斯变分推断目标 $F(m, A) = \mathbb{E}_{\xi \sim \mathcal{N}(0, I_d)}[V(m + A\xi)] - \log\det A$（其中协方差 $\Sigma = AA^\top$，$A$ 为下三角 Cholesky 因子 $L$ 或对称正定平方根 $C$），在统一框架下完成了“理想基准—信息论下界—结构化加速恢复”三步闭环。在精确期望的理想设定下，利用期望势能继承的 $\alpha$-强凸与 $\beta$-光滑性质直接套用加速近端梯度（APG）得到 $\sqrt{\kappa}$ 基准；在逐点查询的现实设定下，先通过高维球体削帽构造给出匹配下界，阐明仅有曲率假设不足以支持均匀加速；最后在附加 Hessian Lipschitz 常数 $L_H$ 的设定下，分别在 Cholesky 坐标和对称平方根坐标上构建四套带方差缩减的随机加速算法（一阶与二阶各两套），把随机梯度方差压低到与 $L_H^2$ 成正比，从而在小 Hessian 变化区间内恢复 $\sqrt{\kappa}$ 加速。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["强对数凹目标 V<br/>αI ⪯ ∇²V ⪯ βI"] --> B["精确期望基准<br/>凸复合 APG 达 √κ"]
    A -->|仅逐点导数查询| C["高维隐蔽帽下界<br/>任意算法需 κ^(1-o(1))"]
    C -->|附加 Hessian Lipschitz| D["Cholesky 有限差分与配对近端加速<br/>一阶 FD / 二阶 Paired"]
    C -->|附加 Hessian Lipschitz| E["对称平方根得分修正投影加速<br/>一阶 STL / 二阶 Price-STL"]
    D --> F["小 Hessian 变化下<br/>恢复 √κ 总查询加速"]
    E --> F
```

### 关键设计

**1. 精确期望基准：在协方差平方根坐标下确立凸复合加速基准**

在理想设定下，论文首先证明当目标势能 $V$ 满足 $\alpha I \preceq \nabla^2 V(x) \preceq \beta I$ 时，无论是 Cholesky 因子 $L$ 还是对称正定平方根 $C$，期望势能 $E(m, A) = \mathbb{E}_\xi[V(m + A\xi)]$ 在整个欧氏线性空间 $\mathbb{R}^d \times \mathcal{A}$ 上都严格继承 $\alpha$-强凸与 $\beta$-光滑性质（利用高斯各向同性恒等式 $\mathbb{E}\|u + U\xi\|^2 = \|u\|^2 + \|U\|_F^2$）。由于熵项 $h(A) = -\log\det A$ 是闭凸函数且其近端算子具有显式解析解（Cholesky 坐标下对对角线元素施加标量映射 $\phi_\eta(y)=(y+\sqrt{y^2+4\eta})/2$，对称平方根坐标下对特征值施加同一映射），即使动量外推点 $y_k$ 暂时走出正定锥，梯度 $\nabla E(y_k)$ 依然有定义，随后的近端步会自动把迭代拉回正定域。

由此，经典加速近端梯度（Algorithm 1）可直接应用于 GVI，无需任何流形几何修正，在 $T_\varepsilon = \lceil \sqrt{\kappa}\log(\Delta_0/\varepsilon) \rceil$ 步内使超额逆 KL 散度降到 $\varepsilon$ 以下。这一基准清晰地说明：GVI 在几何与优化结构上并不排斥 $\sqrt{\kappa}$ 加速，真正的障碍来自逐点查询下的期望估计方差。

**2. 高维隐蔽帽下界：证明仅靠曲率假设无法避免近线性条件数依赖**

为了回答“是否存在更聪明的随机估计器或算法能在仅假设 $\alpha I \preceq \nabla^2 V \preceq \beta I$ 时突破 $\kappa$ 瓶颈”，作者在维度 $d = \Theta((\log\kappa)^2)$ 中构造了一族由单位球面上未知方向 $v \in \mathbb{S}^{d-1}$ 索引的光滑势能 $V_v$。具体做法是先取半径为 $a=(1+R^{-1/2})\sqrt{d}$ 的闭球 $B$，再用半空间 $H_v = \{x: v^\top x \le R\}$ 削去球体在方向 $v$ 上的一个小帽得到凸集 $K_v = B \cap H_v$，随后将平方距离函数平滑化后以权重 $\kappa - 1$ 加到二次势能上：

$$V_v(x) = \frac{1}{2}\|x\|^2 + (\kappa - 1)\, e_{K_v}^{\tau}(x), \qquad V_B(x) = \frac{1}{2}\|x\|^2 + (\kappa - 1)\, e_B^{\tau}(x)$$

其中阈值 $R$ 由 $\frac{\kappa-1}{2}\mathbb{E}[(G-R)_+^2] = 1$（$G \sim \mathcal{N}(0,1)$）确定，使得从标准正态 $\gamma = \mathcal{N}(0, I_d)$ 出发的初始目标差距对所有 $v$ 一致有界（$1+o(1)$），排除了“初始差距随 $\kappa$ 爆炸”的平凡借口。这一构造最精妙之处在于局部不可区分性与全局敏感性的分离：在隐蔽帽外（$v^\top \Pi_B x \le R - \tau$），$V_v$ 与参考势能 $V_B$ 的函数值及任意有限阶导数完全一致；而随机方向 $v$ 落在单次查询能触及帽区的概率不超过 $O(\kappa^{-1}\exp(C(\log\kappa)^{3/4}))$。另一方面，任何不依赖 $v$ 的高斯分布 $q$ 想要同时保持与 $\gamma$ 的 KL 散度较小并压低沿 $v$ 方向的尾部惩罚，只能在指数小比例的方向上成功（概率 $\le e^{-cR^2}$）。结合联合界与 Markov 不等式，任意使用有限阶逐点导数的随机算法（包括所有一阶、二阶蒙特卡洛方法与自然梯度法）若要在该族上一致达到固定精度 $\varepsilon_0$，查询次数必然满足 $N \ge \kappa \exp(-C(\log\kappa)^{3/4}) = \kappa^{1-o(1)}$，从而彻底排除了仅靠曲率界获得 $\widetilde{O}(\operatorname{poly}(d)\kappa^p)$（$p<1$）加速的可能。

**3. Cholesky 有限差分与配对近端加速：用局部二阶信息抵消二次项方差**

下界构造之所以成立，是因为目标势能在隐蔽帽边界处存在剧烈的 Hessian 突变。为此，作者引入 Hessian Lipschitz 假设 $\|\nabla^2 V(x) - \nabla^2 V(y)\|_{\mathrm{op}} \le L_H \|x-y\|_2$（归一化后记 $\lambda_H = L_H/\alpha^{3/2}$），并在 Cholesky 坐标下设计了两种零方差于二次目标的控制变量估计器。在一阶情形，通过在均值 $m$ 处沿 $d$ 个坐标轴做有限差分 $D_\nu(m; e_j) = (\nabla V(m+\nu e_j)-\nabla V(m))/\nu$ 近似局部 Hessian，构造残差 $r_\nu(m,L;\xi) = \nabla V(m+L\xi) - \nabla V(m) - D_\nu(m)L\xi$，从而得到无偏梯度估计器 $G^{\mathrm{FD}}$：

$$G^{\mathrm{FD}}(m, L; \xi) = \bigl(\nabla V(m) + r_\nu(m,L;\xi),\ \operatorname{low}(D_\nu(m)L + r_\nu(m,L;\xi)\xi^\top)\bigr)$$

当 $V$ 为二次函数（即 $L_H=0$）时残差恒为零，估计器单样本即精确；一般情形下其方差严格受 $L_H^2$ 控制，且同一批 $b$ 个样本共享 $d+1$ 次校准梯度查询，每步仅需 $d+1+b$ 次一阶查询。为了防止迭代过程中 $\|L\|_F$ 漂移导致方差失控，作者将熵项限制在最优解所在的 Frobenius 球 $\|L\|_F \le \sqrt{d/\alpha}$ 内，其约束近端步可化简为一个单调一维方程求解（Algorithm 2）。在二阶情形，同样框架无缝兼容配对估计器 $G^{\mathrm{paired}}$（用独立样本分别算梯度与 Hessian-向量积），将方差的维度依赖从 $d^3$ 进一步降到 $d^2$。

**4. 对称平方根得分修正投影加速：免校准的高斯得分方差缩减与相对噪声控制**

有限差分每步需要 $d+1$ 次额外校准梯度；为了省去校准开销，作者在对称平方根坐标 $C \in \mathbb{S}_{++}^d$ 下转向基于高斯得分 $\nabla_x \log q(X) = -C^{-1}\xi$ 的 sticking-the-landing（STL）及其二阶 Stein/Price 版本（Price-STL）估计器：

$$G^{\mathrm{STL}}(m,C;\xi) = \bigl(\nabla V(X) - C^{-1}\xi,\ \operatorname{sym}((\nabla V(X)-C^{-1}\xi)\xi^\top)\bigr)$$

$$G^{\mathrm{Price\text{-}STL}}(m,C;\xi) = \bigl(\nabla V(X) - C^{-1}\xi,\ \operatorname{sym}(\nabla^2 V(X)C) - C^{-1}\bigr)$$

两者均直接对完整目标梯度 $\nabla F(m,C)$ 无偏。通过将迭代投影到包含最优解的谱区间 $K_C = \{(m,C): \frac{1}{2\sqrt{\beta}}I \preceq C \preceq \frac{2}{\sqrt{\alpha}}I\}$ 内，可确保 $C^{-1}$ 良定义且将原目标平滑延拓到全空间保持 $5\beta$-光滑。作者证明这两个估计器在 $K_C$ 上满足“相对噪声 + 绝对噪声”型二阶矩界：$\mathbb{E}\|g_k - \nabla F\|^2 \le \frac{c_1}{b}\|\nabla F\|^2 + \frac{c_2 L_H^2}{b}$（STL 中 $c_1 = O(d)$，Price-STL 中 $c_1 = O(1)$）。结合双序列投影加速格式（Algorithm 3，步长 $\eta = 1/(15\beta)$，动量参数 $s=\sqrt{15\kappa}$），当批量 $b$ 足够大以把相对噪声系数压到 $1/2$ 以下时，四类方法均保持 $T_\varepsilon = O(\sqrt{\kappa}\log(2\Delta_0/\varepsilon))$ 的加速迭代数；而当 Hessian 变化满足 $\lambda_H^2 d^2 \lesssim \varepsilon\sqrt{\kappa}$ 时，方差项被加速项主导，总查询复杂度正式恢复 $\sqrt{\kappa}$ 加速。此外，附录 C.4 还用全局曲率振幅 $\omega_H$ 和 Frobenius Hessian Lipschitz 常数 $L_{H,F}$ 对 Price-STL 给出了更紧的维度分析，将梯度查询的采样项维度依赖从 $d^2$ 降至线性 $d$。

## 实验关键数据

### 主实验
实验首先在 $d=8$、条件数 $\kappa \in [10, 3000]$ 的高斯目标上验证了理论标度律：使用 STL-proj（$b=64$）时，达到均值 KL 差距 $\le 10^{-6}$ 所需的迭代步数在动量加速下严格按 $\sqrt{\kappa}$ 增长，而无动量基线按 $\kappa$ 增长。随后作者在 5 个 OpenML 二分类数据集（Sonar $d=208$、Ionosphere $d=351$、WDBC $d=569$、Diabetes $d=768$、Banknote $d=1372$，固定 $\tau=49$ 对应 $\kappa \approx 69.4\text{--}75.6$）构造的图 Probit 后验上，将 6 对“加速 vs 非加速”方法与 5 个既有基线（DGG-Prox、DGG-STL、Price-SPGD、SVRGVI、FB-GVI）共 17 个算法对比（初始 $\mathcal{N}(0,I_d)$，600 步，5 个随机种子）。下表汇总 $b=64$ 时 6 对配对方法在 4 个相对误差阈值下率先达标的统计（格式：加速更快 / 非加速更快 / 同一检查点达标 / 均未达标，共 5 个数据集）：

| 配对方法 | 阶数与坐标 | 阈值 $10^{-2}$ | 阈值 $10^{-3}$ | 阈值 $10^{-4}$ | 阈值 $10^{-5}$ |
|---|---|---|---|---|---|
| FD-prox (Alg. 2) | 一阶, $L$ | 0 / 0 / 5 / 0 | 3 / 0 / 2 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 |
| FD-proj (Alg. 4) | 一阶, $L$ | 5 / 0 / 0 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 |
| STL-proj (Alg. 3) | 一阶, $C$ | 2 / 3 / 0 / 0 | 2 / 2 / 0 / 1 | 2 / 0 / 0 / 3 | 1 / 0 / 0 / 4 |
| Paired-prox (Alg. 2) | 二阶, $L$ | 0 / 0 / 5 / 0 | 3 / 0 / 2 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 |
| Paired-proj (Alg. 4) | 二阶, $L$ | 5 / 0 / 0 / 0 | 4 / 0 / 1 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 |
| Price-STL-proj (Alg. 3) | 二阶, $C$ | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 |

在补充的贝叶斯逻辑回归后验实验（5 个数据集 × 3 个批量 $b \in \{1,8,64\}$，共 90 组配对、$\kappa \in [403, 1890]$）中，加速版本在 90 组对比中有 65 组更早达到 $1\%$ 相对误差阈值，其中 Price-STL-proj 取得 15/15 全胜。

### 消融实验
理论预言 STL-proj 的相对噪声项要求批量 $b = \Omega(d)$ 才能稳定发挥动量优势。作者在图 Probit 后验上专门做了 $b \in \{8, 64, 256\}$ 的批量敏感性消融（记录 600 步后 5 种子平均目标差距 $F(q_{600}) - F_{\mathrm{ref}}$）：

| 数据集（维度 $d$） | $b=8$ 加速 | $b=8$ 非加速 | $b=64$ 加速 | $b=64$ 非加速 | $b=256$ 加速 | $b=256$ 非加速 |
|---|---|---|---|---|---|---|
| Sonar ($208$) | $1.01\times 10^{3}$ | $5.66\times 10^{-2}$ | $2.70\times 10^{-5}$ | $5.24\times 10^{-2}$ | $2.84\times 10^{-6}$ | $5.24\times 10^{-2}$ |
| Ionosphere ($351$) | $3.00\times 10^{3}$ | $9.27\times 10^{1}$ | $2.84\times 10^{-1}$ | $1.46\times 10^{0}$ | $1.09\times 10^{-5}$ | $1.46\times 10^{0}$ |
| WDBC ($569$) | $9.61\times 10^{3}$ | $1.28\times 10^{3}$ | $1.09\times 10^{1}$ | $2.56\times 10^{0}$ | $3.34\times 10^{-5}$ | $2.55\times 10^{0}$ |
| Diabetes ($768$) | $1.90\times 10^{4}$ | $9.95\times 10^{3}$ | $7.03\times 10^{2}$ | $2.33\times 10^{0}$ | $7.35\times 10^{-5}$ | $2.32\times 10^{0}$ |
| Banknote ($1372$) | $4.93\times 10^{4}$ | $3.71\times 10^{4}$ | $4.78\times 10^{3}$ | $3.61\times 10^{1}$ | $1.09\times 10^{0}$ | $3.57\times 10^{1}$ |

### 关键发现
- **批量阈值与理论高度吻合**：STL-proj 在小批量（$b=8$ 全部 5 个数据集，$b=64$ 高维数据集 WDBC/Diabetes/Banknote）上动量反而放大噪声导致严重劣于非加速版；一旦增大到 $b=256$，加速 STL-proj 在全部 5 个数据集上均大幅反超（30–40 步即过 $1\%$ 阈值，而非加速需 50–60 步，终值差距低 1–5 个数量级），精准印证了定理 4.2 中 $b_{\mathrm{STL}} = \Omega(d)$ 的要求。
- **二阶与一阶的成本权衡**：Price-STL-proj 在全部 5 个图 Probit 数据集上 $b=64$ 时即在全部 4 个阈值取得 5/5 全胜且终值误差低于 $6\times 10^{-6}$；一阶方法里 FD-prox/FD-proj 虽然迭代步数快，但每步需额外 $d+1$ 次校准梯度，按累计梯度查询次数衡量时在高维下存在明显平移成本。
- **图 Probit 模型的结构优势**：增大拉普拉斯权重 $\tau$ 会线性抬高条件数 $\kappa$，但 Hessian 变化常数 $L_H$ 与全局曲率振幅 $\omega_H \le 1/2$ 均与 $\tau$ 及维度 $d$ 无关，使得这类高维病态后验成为方差缩减动量加速的理想适用场景。

## 亮点与洞察
- **揭示采样与变分推断在加速条件上的本质分野**：近年朗之万与分段确定性 MCMC 在仅靠强对数凹假设下逐步逼近次线性 $\kappa$ 复杂度，而本文的隐蔽帽下界表明，以超额逆 KL 为度量的全协方差 GVI 却无法仅靠曲率假设获得均匀加速。这一负结果打破了“优化视角下 VI 应该比采样更容易加速”的直觉。
- **精巧的“常初始差距 + 局部零信息”下界构造**：在 $d=\Theta((\log\kappa)^2)$ 维中通过精确校准帽区阈值 $R$，作者同时实现了三件难兼顾的事——目标满足 $I_d \preceq \nabla^2 V_v \preceq \kappa I_d$、标准高斯初始化的客观差距仅 $O(1)$、且任意有限阶导数查询在帽外零信息。这一构造技巧可迁移至其他基于期望目标的高维随机优化下界分析。
- **两种互补的方差缩减路线与紧维度拓展**：FD/Paired 用外显局部二阶信息直接消除绝对方差，STL/Price-STL 用高斯得分结构把方差转化为相对噪声加 $L_H^2$ 项；附录 C.4 进一步表明用全局曲率振幅 $\omega_H$ 替代 $L_H$ 可在无需三阶光滑时将维度依赖降为线性，为后续结构化 GVI 分析提供了清晰范式。

## 局限与展望
- **算法假设与超参数依赖先验常数**：文中所有加速算法（Algorithm 2/3/4）的步长 $\eta$、动量参数 $\rho$ 或 $s$、可行域半径（$\sqrt{d/\alpha}$ 或 $K_C$）以及理论批量均需已知 $\alpha, \beta$（甚至 $L_H$），缺乏自适应步长、重启（restart）机制与针对非强对数凹多峰目标的推广。
- **固定批量带来的额外对数因子与高维依赖**：定理 4.1 与 4.2 为简洁起见采用固定批量，导致方差项多出 $\log(2\Delta_0/\varepsilon)$ 因子（作者在 Remark C.16 指出可用多阶段递增批量消除），且通用上界的维度依赖达到 $d^3$（一阶）与 $d^2$（二阶），尚未与低维/高维下界完全紧合。
- **未刻画自然梯度等几何方法的有利结构**：作者坦承自然梯度下降（NGD）等 Fisher-Rao / Bures-Wasserstein 几何方法同样受制于定理 3.1 的最坏情况下界，但实践中常表现优异；刻画这些几何方法究竟利用了何种额外的目标结构，以及如何在流形上结合方差缩减与动量，仍是重要开放问题。

## 相关工作与启发
- **vs Domke et al. (2023) / Kim et al. (2024, 2026)（标准随机 GVI 与 STL/Price 估计器）**: 前人已建立 Cholesky 坐标近端 SGD、STL 线性收敛以及 Price 梯度估计器的收敛保证，但条件数依赖均为线性或二次。本文将这些方差缩减估计器与 Nesterov 动量加速结合，并给出了严格的 $\sqrt{\kappa}$ 复杂度界与对应的信息论下界。
- **vs Lambert et al. (2022) / Diao et al. (2023) / Luu et al. (2025)（Bures-Wasserstein 几何 GVI）**: 这些工作在 Wasserstein 空间利用测地强凸性构造前向-后向或 SVRGVI 算法，条件数依赖仍为 $O(\kappa)$ 或 $O(\kappa^2)$。本文留在欧氏平方根因子坐标中直接利用全局强凸性与显式近端步避开了流形平行移动失真，并在实验中全面超越非加速几何基线。
- **vs Chewi et al. (2022, 2024) & Altschuler et al. (2026)（对数凹采样的下界与加速）**: 采样下界通常衡量总变差（TV）距离，而最新采样算法在强对数凹假设下已开始取得次线性 $\kappa$ 复杂度。本文首次针对 GVI 的超额逆 KL 目标建立逐点导数查询下界，明确了 VI 的随机加速对高阶光滑性（小 Hessian 变化）的独特依赖。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立全协方差 GVI 在逐点查询模型下的 $\kappa^{1-o(1)}$ 信息论下界，并与 Hessian Lipschitz 条件下的方差缩减加速上界形成完整闭环。
- 实验充分度: ⭐⭐⭐⭐☆ 高斯标度律验证、17 个算法在 5 个图 Probit 与 5 个逻辑回归真实后验上的全面对比及批量消融扎实充分，若能补充高维非线性深度学习后验会更具说服力。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事脉络极其清晰，主文直击核心定理与直觉，技术证明和实验细节条理分明地收束于附录，数学严谨且易读。
- 价值: ⭐⭐⭐⭐⭐ 为变分推断优化理论奠定了重要基石，直接指导实践者在什么结构下该用动量、该选多大批量以及如何权衡一阶校准与二阶得分估计器。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Adaptive gradient descent on Riemannian manifolds and its applications to Gaussian variational inference](../../ICLR2026/optimization/adaptive_gradient_descent_on_riemannian_manifolds_and_its_applications_to_gaussi.md)
- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)
- [\[ICLR 2027\] Riemannian Newton Methods with Statistical Inference](riemannian_newton_methods_with_statistical_inference.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)

</div>

<!-- RELATED:END -->
