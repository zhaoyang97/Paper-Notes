---
title: >-
  [论文解读] Multi-Task Learning of Conditional Mean Operators: applications to dynamical systems and uncertainty quantification
description: >-
  [ICLR 2027][学习理论][条件均值算子] 本文提出多任务条件均值算子学习框架 MTL-CMO 与闭式迁移估计器 T-CMO，在多个相关条件分布间联合学习共享的输入/输出神经函数空间并保留任务专属低秩算子，在不确定性量化、Langevin 势能动力系统谱恢复和湍流等离子体参数识别上显著优于单任务与领域专用基线。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "条件均值算子"
  - "多任务学习"
  - "迁移学习"
  - "动力系统"
  - "不确定性量化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/multi-task_learning_of_conditional_mean_operators_applications_to_dynamical_syst/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/multi-task_learning_of_conditional_mean_operators_applications_to_dynamical_syst/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Multi-Task Learning of Conditional Mean Operators: applications to dynamical systems and uncertainty quantification

**会议**: ICLR 2027  
**arXiv**: [2609.35429](https://arxiv.org/abs/2609.35429)  
**OpenReview**: [https://openreview.net/forum?id=amp4csaVmS](https://openreview.net/forum?id=amp4csaVmS)  
**领域**: 学习理论  
**关键词**: 条件均值算子, 多任务学习, 迁移学习, 动力系统, 不确定性量化  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/multi-task_learning_of_conditional_mean_operators_applications_to_dynamical_syst/](https://papernotes.org/ICLR2027/learning_theory/multi-task_learning_of_conditional_mean_operators_applications_to_dynamical_syst/)  

## 一句话总结
本文提出多任务条件均值算子学习框架 MTL-CMO 与闭式迁移估计器 T-CMO，在多个相关条件分布间联合学习共享的输入/输出神经函数空间并保留任务专属低秩算子，在不确定性量化、Langevin 势能动力系统谱恢复和湍流等离子体参数识别上显著优于单任务与领域专用基线。

## 研究背景与动机
刻画目标变量 $Y$ 给定条件变量 $X$ 时的完整条件分布，是统计学习中不确定性量化（如分位数、置信区间）和随机动力系统分析（如转移概率、弛豫时间与不变测度）的共同基础。条件均值算子（Conditional Mean Operator, CMO）将输出空间上的任意可观测量 $f$ 映射到其条件期望 $[\mathsf{E}_{Y|X} f](x) = \mathbb{E}[f(Y)\mid X=x]$，从而在统一算子视角下同时支撑条件统计量计算与动力系统无穷小生成元的谱分解。然而，现有 CMO 估计方法存在明显短板：基于核方法的条件均值嵌入（CME）受限于预先指定的再生核希尔伯特空间，而基于神经网络的 Neural Conditional Probability（NCP）虽然能学习函数表示，却只能对单个条件分布独立估计，在单任务观测样本有限时估计误差较大。

在许多实际科学与工程场景中，数据往往来自一组相关的条件分布族——例如不同物理参数下的动力系统、不同实验条件或不同个体。尽管各任务的边缘分布和条件依赖关系存在差异，它们的主导奇异函数往往张成相同的有限维输入和输出函数空间，任务之间的区别主要体现在这两个共享空间之间的线性映射。然而，直接把单任务 SVD 参数化搬到多任务场景会遇到根本障碍：每个任务的左右奇异函数必须在各自边缘分布定义的 $L^2_{\mu_k}$ 与 $L^2_{\nu_k}$ 空间中正交，逐任务施加不同的正交约束会让联合优化极其繁琐；同时，现有面向不确定性量化或 Koopman 动力系统的多任务方法往往只针对特定应用，缺乏统一的算子级框架与统计保证。

本文由此切入，将传统单侧多任务表示学习拓展为双侧算子表示学习，使所有任务共同分摊共享输入/输出神经字典的学习成本，同时让每个任务以无约束低秩矩阵表达自身算子，并在新任务上直接复用冻结字典获得闭式解。**核心 idea：假设相关条件均值算子共享有限维输入与输出神经函数空间，用无约束低秩双线性分解结合事后白化 SVD 联合训练多任务算子（MTL-CMO），并冻结共享空间对新任务通过闭式格拉姆逆求解目标算子（T-CMO）。**

## 方法详解

### 整体框架
MTL-CMO 与 T-CMO 将算子学习拆分为「多任务共享空间联合训练」与「面向新任务的闭式迁移」两个阶段。在多任务阶段，模型接收 $K$ 个相关任务的配对观测数据，通过两个跨任务共享的神经网络字典分别将输入 $x$ 和输出 $y$ 映射到 $d$ 维函数空间，每个任务仅维护一对低秩因子矩阵来参数化去中心化（deflated）算子，并以无偏 U-统计量 Hilbert-Schmidt 损失联合优化。训练完成后，既可通过任务专属格拉姆矩阵白化事后精确恢复各任务的正交奇异函数，也可冻结共享字典，在新任务上无需梯度更新、一步闭式求得目标算子并服务于条件 CDF 估计或动力系统生成元谱恢复。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多任务配对样本<br/>(X^(k), Y^(k)), k=1..K"] --> B["双侧共享神经函数空间<br/>Φ_θ(x) 与 Ψ_θ(y)"]
    B --> C["无约束低秩算子分解<br/>M^(k) = A^(k) B^(k)^T"]
    C --> D["无偏 Hilbert-Schmidt 损失<br/>U-统计量联合优化"]
    D --> E["事后中心化与白化 SVD<br/>恢复任务正交奇异函数"]
    B -->|冻结共享字典迁移| F["闭式迁移估计 T-CMO<br/>M* = G_Φ^(-1) C G_Ψ^(-1)"]
    F --> G["下游应用<br/>条件 CDF / 生成元谱恢复"]
```

### 关键设计

**1. 双侧共享神经函数空间与无约束低秩算子分解：解耦跨任务表示共享与任务专属正交约束**

给定 $K$ 个任务 $(X^{(k)}, Y^{(k)}) \sim \rho_k$，直接像单任务 NCP 那样把每个去中心化算子 $\mathsf{D}_{Y|X}^{(k)} = \mathsf{E}_{Y|X}^{(k)} - \mathbf{1}_{\mathcal{X}}\otimes\mathbf{1}_{\mathcal{Y}}$ 参数化为截断 SVD，会迫使优化器同时满足 $K$ 套互相依赖各自边缘测度 $\mu_k, \nu_k$ 的 $L^2$ 正交约束。MTL-CMO 改为用两个跨任务共享的神经网络字典 $\Phi_\theta(x) \in \mathbb{R}^d$ 与 $\Psi_\theta(y) \in \mathbb{R}^d$ 张成共享输入和输出函数空间，每个任务仅在共享坐标下维护一对无约束低秩矩阵 $\mathbf{A}^{(k)}, \mathbf{B}^{(k)} \in \mathbb{R}^{d \times r_k}$，将去中心化算子参数化为：

$$\mathsf{D}_{Y|X}^{(k),\theta} = \mathsf{S}_{\Phi_\theta}^{(k)} \mathbf{A}^{(k)} \mathbf{B}^{(k)\top} \mathsf{S}_{\Psi_\theta}^{(k)*}$$

其中合成算子 $\mathsf{S}_{\Phi_\theta}^{(k)}, \mathsf{S}_{\Psi_\theta}^{(k)}$ 的形式跨任务完全一致，但其伴随算子自动通过任务各自的边缘内积 $\langle \cdot, \cdot \rangle_{\nu_k}$ 定义。对于时间可逆的 Langevin 动力系统，算子自伴，还可直接令 $\Phi_\theta = \Psi_\theta$ 进一步减少参数量。这种双侧低秩分解彻底消除了训练期的正交正则化负担，同时把高维非线性特征学习的样本需求分摊到所有 $K$ 个任务上。

**2. 事后中心化与白化 SVD：无损恢复各任务 $L^2$ 正交奇异分解**

由于训练期未施加中心化与正交约束，直接取出 $\mathbf{A}^{(k)}\mathbf{B}^{(k)\top}$ 无法得到各任务在 $L^2_{\mu_k}(\mathcal{X})$ 和 $L^2_{\nu_k}(\mathcal{Y})$ 下的标准奇异函数。作者证明，只需在训练后按任务分别对字典输出做样本去均值 $\Phi_{\theta,c}^{(k)}, \Psi_{\theta,c}^{(k)}$（正交中心化投影是压缩映射，还能进一步降低 Hilbert-Schmidt 误差），并用经验格拉姆矩阵 $\mathbf{G}_{\Phi_{\theta,c}}^{(k)}, \mathbf{G}_{\Psi_{\theta,c}}^{(k)}$ 对低秩矩阵做白化 SVD：

$$\mathbf{G}_{\Phi_{\theta,c}}^{(k)\,1/2} \mathbf{A}^{(k)} \mathbf{B}^{(k)\top} \mathbf{G}_{\Psi_{\theta,c}}^{(k)\,1/2} = \mathbf{U}^{(k)} \operatorname{Diag}(\boldsymbol{\sigma}^{(k)}) \mathbf{V}^{(k)\top}$$

再将左右奇异向量映射回 $\widetilde{u}_i^{(k)} = \mathsf{S}_{\Phi_{\theta,c}}^{(k)} \mathbf{G}_{\Phi_{\theta,c}}^{(k)\,-1/2} \mathbf{u}_i^{(k)}$ 与 $\widetilde{v}_i^{(k)} = \mathsf{S}_{\Psi_{\theta,c}}^{(k)} \mathbf{G}_{\Psi_{\theta,c}}^{(k)\,-1/2} \mathbf{v}_i^{(k)}$，即可严格保证所得奇异函数在各任务专属的 $L^2$ 空间中两两正交。由此既能通过累计求和直接重构标量响应的条件 CDF（截断负质量并归一化），也能把前 $r$ 个正交奇异函数直接作为可观测量基输入无穷小生成元的 Laplace 预解式估计器。

**3. 闭式迁移估计器 T-CMO：冻结共享空间实现新任务零梯度适应**

面对未见过的新分布 $(X^{\text{new}}, Y^{\text{new}})$，重新端到端训练神经网络既耗时又在少样本下容易过拟合。T-CMO 冻结多任务阶段学到的共享字典 $\Phi_{\widehat{\theta}}, \Psi_{\widehat{\theta}}$，将目标去中心化算子表示为 $\mathsf{D}_{Y|X}^{\text{new}} = \mathsf{S}_{\Phi_{\widehat{\theta},c}}^{\text{new}} \mathbf{M} \mathsf{S}_{\Psi_{\widehat{\theta},c}}^{\text{new}*}$（$\mathbf{M}\in\mathbb{R}^{d\times d}$）。在固定字典下，目标任务的 Hilbert-Schmidt 损失退化为关于 $\mathbf{M}$ 的严格凸二次问题，直接存在唯一闭式解：

$$\mathbf{M}^* = \left(\mathbf{G}_{\Phi_{\widehat{\theta},c}}^{\text{new}} + \varepsilon \mathbf{I}_d\right)^{-1} \mathbf{C}_{\Phi_{\widehat{\theta},c}\Psi_{\widehat{\theta},c}}^{\text{new}} \left(\mathbf{G}_{\Psi_{\widehat{\theta},c}}^{\text{new}} + \varepsilon \mathbf{I}_d\right)^{-1}$$

其中 $\mathbf{C}_{\Phi_{\widehat{\theta},c}\Psi_{\widehat{\theta},c}}^{\text{new}}$ 为目标任务去中心化特征的经验互协方差矩阵，$\varepsilon \mathbf{I}_d$ 为数值稳定所需的格拉姆正则项。随后同样做一次白化并做秩-$r$ SVD 截断，即可无任何梯度下降地得到新任务的低秩条件均值算子或动力系统可观测量基。

**4. 双侧算子多任务统计保证：量化共享表示的样本效率增益**

为了从理论上验证多任务共享两个函数空间的收益，作者在有界字典和有界任务头矩阵的假设下，借助 U-统计量的 Hoeffding 置换分解与高斯复杂度链式法则，给出了 $K$ 个任务、每任务 $n$ 个样本时的平均超额 Hilbert-Schmidt 风险上界：

$$\frac{1}{K}\sum_{k=1}^{K}\left\|\mathsf{D}_{Y|X}^{(k),\widehat{\theta}}-\mathsf{D}_{Y|X}^{(k)}\right\|_{\mathrm{HS}}^{2}-\mathcal{A}_{K} \le \tilde{\mathcal{O}}\!\left(\frac{\sqrt{d}\big(\mathrm{Comp}(\Phi_{\Theta})+\mathrm{Comp}(\Psi_{\Theta})\big)}{\sqrt{nK}}+\frac{d}{\sqrt{n}}\right)$$

该界将单侧多任务表示学习理论（Maurer et al., 2016）推广到了算子估计：学习复杂神经字典的统计代价被全部 $nK$ 条跨任务样本分摊，而单任务只需为自身低维矩阵头支付 $d/\sqrt{n}$ 的代价。此外，附录 Proposition 2 进一步证明，在满足算子版任务多样性条件（$\lambda_\Phi, \lambda_\Psi > 0$）时，源任务的平均表示误差可直接控制新任务上 T-CMO 的逼近误差。

### 损失函数 / 训练策略
每个任务的目标是最小化估计去中心化算子与真实去中心化算子的平方 Hilbert-Schmidt 距离（减去常数项 $\|\mathsf{D}_{Y|X}^{(k)}\|_{\mathrm{HS}}^2$）。给定任务 $k$ 的 $L$ 个配对样本，令成对核矩阵 $\mathbf{Q}^{(k)} = \Phi_\theta(\mathbf{X}^{(k)})\mathbf{A}^{(k)}\mathbf{B}^{(k)\top}\Psi_\theta(\mathbf{Y}^{(k)})^\top$，中心化矩阵 $\mathbf{H}_L = \mathbf{I}_L - \frac{1}{L}\mathbf{1}\mathbf{1}^\top$，则数据拟合项的无偏 U-统计量经验估计为：

$$\widehat{\mathcal{L}^{(k)}} = \frac{\|\mathbf{Q}^{(k)}\|_{\mathrm{F}}^2 - \|\operatorname{Diag}(\mathbf{Q}^{(k)})\|_2^2}{L(L-1)} - \frac{2}{L-1}\operatorname{Tr}(\mathbf{H}_L \mathbf{Q}^{(k)})$$

矩阵 $\mathbf{Q}^{(k)}$ 的对角项对应联合分布 $\rho_k$ 的配对观测（动力系统中即时间滞后状态对），非对角项自然构成边缘乘积分布 $\mu_k \otimes \nu_k$ 的无偏估计。为消除低秩分解 $\mathbf{A}^{(k)}\mathbf{B}^{(k)\top} = (c\mathbf{A}^{(k)})(c^{-1}\mathbf{B}^{(k)})^\top$ 的尺度不可辨识性，最终对两因子施加 Frobenius 范数正则 $\lambda(\|\mathbf{A}^{(k)}\|_{\mathrm{F}}^2 + \|\mathbf{B}^{(k)}\|_{\mathrm{F}}^2)$。优化采用两级随机采样：每步抽取 $B$ 个任务，并在每个任务内采样 $L$ 对观测，使用 AdamW 联合更新共享字典参数 $\theta$ 与被采样任务的因子矩阵。

## 实验关键数据

### 主实验
实验覆盖三类任务：（1）合成条件分布族上的不确定性量化（CD1–CD4，分别涵盖单变量/10维双峰高斯混合、重尾 Student-$t$ 分布和偏态正态分布，$K=100$ 任务、每任务 $n=400$ 样本，10 个随机种子均值）；（2）2D Müller-Brown 过阻尼 Langevin 动力系统（750 源系统训练、50 验证、150 未见系统迁移，结合 Laplace 预解式估计器恢复前 3 个慢特征模态）；（3）Tokam2D 湍流等离子体双场仿真（320 源轨迹训练卷积 ResNet 共享字典，80 未见轨迹上用 T-CMO 提取 31 个慢特征值构造 62 维谱描述符，再经 RBF 核岭回归识别无监督物理控制参数 $g$ 与 $\kappa$）。

**表 1：不确定性量化多任务评测（CD1–CD4 条件 CDF 与真值的平均 1-Wasserstein 距离，越低越好）**

| 方法 | 类型 | CD1 | CD2 | CD3 | CD4 |
|------|------|-----|-----|-----|-----|
| **MTL-CMO (ours)** | 多任务 | **0.088 ± 0.004** | **0.102 ± 0.002** | **0.106 ± 0.003** | 0.070 ± 0.001 |
| Pooled-NCP | 多任务 | 0.091 ± 0.002 | 0.120 ± 0.009 | 0.139 ± 0.008 | 0.077 ± 0.008 |
| DeepJMQR | 多任务 | 0.091 ± 0.002 | 0.114 ± 0.005 | 0.125 ± 0.008 | 0.066 ± 0.004 |
| MTL-MDN | 多任务 | 0.110 ± 0.001 | 0.138 ± 0.005 | 0.216 ± 0.009 | 0.107 ± 0.005 |
| NCP | 单任务 | 0.096 ± 0.001 | 0.167 ± 0.037 | 0.185 ± 0.001 | 0.150 ± 0.002 |
| NSF | 单任务 | 0.109 ± 0.002 | 0.118 ± 0.013 | 0.129 ± 0.012 | 0.075 ± 0.006 |
| Engression | 单任务 | 0.143 ± 0.001 | 0.147 ± 0.001 | 0.129 ± 0.002 | 0.074 ± 0.001 |
| Nadaraya-Watson | 单任务 | 0.096 ± 0.001 | 0.152 ± 0.003 | 0.109 ± 0.002 | **0.064 ± 0.001** |

**表 2：Müller-Brown 动力系统迁移学习（150 个未见系统上的算子 Hilbert-Schmidt 重构误差，越低越好）**

| 方法 | $N=5\,000$ | $N=10\,000$ | $N=20\,000$ | $N=40\,000$ | $N=80\,000$ |
|------|-----------|------------|------------|------------|------------|
| **T-CMO (ours)** | **0.261 ± 0.148** | **0.190 ± 0.108** | **0.140 ± 0.075** | **0.099 ± 0.055** | **0.075 ± 0.039** |
| VAMPNet | 0.273 ± 0.145 | 0.205 ± 0.104 | 0.154 ± 0.071 | 0.110 ± 0.051 | 0.088 ± 0.034 |
| Pooled NCP | 0.306 ± 0.143 | 0.219 ± 0.102 | 0.163 ± 0.078 | 0.118 ± 0.058 | 0.087 ± 0.041 |
| RFF/Laplace | 0.296 ± 0.141 | 0.221 ± 0.100 | 0.172 ± 0.072 | 0.132 ± 0.051 | 0.106 ± 0.034 |
| RFF/EDMD | 0.295 ± 0.140 | 0.233 ± 0.123 | 0.177 ± 0.069 | 0.135 ± 0.045 | 0.109 ± 0.030 |
| MetaKoopman | 0.288 ± 0.142 | 0.220 ± 0.100 | 0.173 ± 0.070 | 0.136 ± 0.048 | 0.115 ± 0.034 |
| Single-task NCP | 0.297 ± 0.138 | 0.224 ± 0.098 | 0.176 ± 0.068 | 0.138 ± 0.047 | 0.115 ± 0.031 |

### 消融实验
作者在 CD4 迁移任务上系统分析了源任务数 $K$ 与每任务样本数 $n$ 的敏感性，并在 Tokam2D 等离子体任务上通过对比 T-CMO、Pooled NCP（去掉任务专属低秩分解）、RFF（去掉学习的神经函数空间）与 MIDST 拆分了各组件贡献。

**表 3：CD4 迁移性能对源任务样本数 $n$（固定 $K=200$）与源任务数 $K$（固定 $n=200$）的敏感性（1-Wasserstein，越低越好）**

| 配置 | T-CMO (ours) | 单任务 NCP | 相对误差降低 |
|------|--------------|------------|--------------|
| $n=50, K=200$ | 0.281 ± 0.015 | 0.283 ± 0.013 | 1% |
| $n=100, K=200$ | 0.169 ± 0.005 | 0.229 ± 0.007 | 26% |
| $n=200, K=200$ | 0.099 ± 0.003 | 0.186 ± 0.005 | 47% |
| $n=1000, K=200$ | 0.058 ± 0.001 | 0.128 ± 0.003 | 55% |
| $n=2000, K=200$ | 0.052 ± 0.001 | 0.118 ± 0.003 | 56% |
| $K=50, n=200$ | 0.135 ± 0.004 | 0.184 ± 0.005 | 27% |
| $K=100, n=200$ | 0.104 ± 0.003 | 0.183 ± 0.005 | 43% |
| $K=300, n=200$ | 0.095 ± 0.003 | 0.186 ± 0.006 | 49% |
| $K=500, n=200$ | 0.091 ± 0.003 | 0.181 ± 0.004 | 50% |

**表 4：Tokam2D 等离子体未见系统物理参数识别对比（80 条留出轨迹的 $R^2$，越高越好）**

| 方法 | 参数 $g$ ($T=256$) | 参数 $g$ ($T=878$) | 参数 $g$ ($T=4093$) | 参数 $\kappa$ ($T=256$) | 参数 $\kappa$ ($T=4093$) |
|------|--------------------|--------------------|---------------------|------------------------|-------------------------|
| **T-CMO (ours)** | **0.225** | **0.778** | **0.932** | **0.935** | **0.992** |
| MIDST | 0.178 | 0.421 | 0.763 | 0.722 | 0.973 |
| Pooled NCP | 0.172 | 0.438 | 0.700 | 0.808 | 0.920 |
| RFF (128) | -0.096 | 0.217 | 0.692 | 0.563 | 0.984 |

### 关键发现
- **条件分布越复杂，多任务共享收益越显著**：在 CD1–CD4 上，MTL-CMO 相对单任务 NCP 分别将 1-Wasserstein 误差降低了 8%、39%、43% 和 53%；在未见任务的 T-CMO 迁移上，CD4（偏态高维条件分布）在中等至充足样本下实现了约 2 倍误差下降（$n_{\mathrm{tr}}=350$ 时误差 0.0742 vs. 0.1587），而简单的单变量 CD1 上两者接近。
- **高阶慢模态恢复优势突出**：在 Müller-Brown 动力系统上，T-CMO 在 18 组（3 个特征函数 $\times$ 6 种轨迹长度）组合中拿下 17 项第一，全部 18 组特征值相对误差均为最优；对最难的第 3 个非平凡特征函数 $\psi_3$ 误差降幅最明显（约减半），显著压制了单任务 NCP 在高势能过渡区的空间畸变。
- **多任务低秩分解与可学习函数空间缺一不可**：在 Tokam2D 湍流等离子体实验中，仅用 256 帧短轨迹 T-CMO 就能以 $R^2=0.935$ 识别密度梯度驱动参数 $\kappa$，全轨迹下 $g$ 和 $\kappa$ 分别达到 $R^2=0.932$ 和 $0.992$；去掉任务专属算子（Pooled NCP）或去掉学习字典（RFF）均导致交换耦合参数 $g$ 的 $R^2$ 骤降至 0.70 左右。
- **极少样本下的格拉姆逆敏感性**：在 CD1–CD3 的极低样本区间（如 $n_{\mathrm{tr}}=50$），T-CMO 的表现略逊于单任务 NCP，主要原因是小样本经验格拉姆矩阵求逆的数值方差较大，而随样本增加误差迅速下降。

## 亮点与洞察
- **“训练期无约束低秩 + 事后白化 SVD”解耦设计**：直接在多任务训练中强加 $K$ 套随任务边缘分布变化的正交约束几乎不可行，本文改为无约束分解 $\mathbf{A}^{(k)}\mathbf{B}^{(k)\top}$ 并在事后通过经验格拉姆矩阵白化精确还原各任务 $L^2$ 正交奇异函数。这一技巧既简化了优化，又保留了算子谱分解的全部理论性质。
- **从单任务算子到闭式迁移的自然跃迁**：因为数据拟合损失对共享字典下的矩阵头 $\mathbf{M}$ 是纯二次凸函数，冻结预训练字典后，新任务估计直接退化为一步闭式矩阵求逆 $\mathbf{M}^* = \mathbf{G}_\Phi^{-1}\mathbf{C}\mathbf{G}_\Psi^{-1}$，在无需任何微调的情况下即可秒级适配新的物理系统或条件分布。
- **可迁移的通用范式**：凡涉及“同族多系统/多分布”的算子学习问题（如分子动力学不同温度/配体、偏微分方程不同边界或参数族、个性化医疗条件风险预测），都可以套用这种“双侧共享特征字典 + 任务专属低秩核矩阵 + 闭式格拉姆迁移”的结构。

## 局限与展望
- **小样本下闭式求逆的数值敏感性**：T-CMO 依赖对目标任务经验格拉姆矩阵 $\widehat{\mathbf{G}}_\Phi, \widehat{\mathbf{G}}_\Psi$ 求逆，当目标任务样本数 $n_{\mathrm{tr}}$ 与字典维度 $d$ 接近（如 $n_{\mathrm{tr}}=50, d=64$）时容易受病态条件数影响；未来可引入收缩协方差估计或贝叶斯先验以稳定极少样本迁移。
- **未利用任务算子矩阵的群体流形结构**：正如作者在结论中指出，当前各任务的低秩矩阵 $\mathbf{A}^{(k)}\mathbf{B}^{(k)\top}$ 是彼此独立估计的，尽管实验 t-SNE 可视化已显示它们在底层物理参数空间上呈光滑流形分布；未来可对任务算子施加流形或层级先验以进一步提升少样本估计精度。
- **不确定性量化实验限于合成低维标量响应**：UQ 评测目前集中在 4 组 1D 响应合成分布（CD1–CD4），尚未验证高维多输出 $Y$ 上的联合置信区域估计及真实世界表格/金融数据的非平稳迁移场景。

## 相关工作与启发
- **vs NCP (Kostic et al., 2024)**：NCP 提出用神经网络学习单个去中心化 CMO 的截断 SVD，并需要显式正交正则项；MTL-CMO 将其拓展到跨任务共享双侧函数空间，以无约束低秩分解配合事后白化 SVD 避开多套正交约束，并新增闭式迁移 T-CMO，在多任务和迁移场景下大幅降低样本需求。
- **vs 条件均值嵌入 CME (Song et al., 2009; Muandet et al., 2017)**：经典 CME 依赖预先固定的 RKHS 核函数且仅支持对 RKHS 内可观测量求条件期望；本文联合学习数据驱动的神经网络函数空间，同时适用于一般 $L^2$ 指示函数（条件 CDF）与动力系统谱分析。
- **vs 多任务 Koopman 方法 (MetaKoopman / MIDST)**：MetaKoopman、MIDST 等方法主要以状态轨迹重构或预测为训练目标，在潜空间拟合线性演化，难以保证对任意可观测量的条件期望与生成元谱精度；MTL-CMO 直接最小化算子级 Hilbert-Schmidt 误差，在未见动力系统的特征函数、特征值及物理参数识别上全面领先。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将多任务表示学习与闭式迁移自然拓展至双侧条件均值算子估计，理论界与无约束-白化 SVD 结合非常优雅。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖不确定性量化、Langevin 势能动力系统与 2D 湍流等离子体三类差异鲜明的基准，统计严谨；若能补充真实世界 UQ 数据集与高维响应评测会更完备。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰严谨，从背景、方法、统计保证到三组实验及详尽附录的组织逻辑严密。
- 价值: ⭐⭐⭐⭐☆ 为科学计算动力系统谱分析与多分布不确定性量化提供了统一且数据高效的算子学习框架，闭式迁移极具实用潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Consistent Learning-to-Defer with Expert-Conditional Advice](consistent_learning-to-defer_with_expert-conditional_advice.md)
- [\[ICLR 2026\] On learning linear dynamical systems in context with attention layers](../../ICLR2026/learning_theory/on_learning_linear_dynamical_systems_in_context_with_attention_layers.md)
- [\[ICLR 2026\] Epistemic Uncertainty Quantification To Improve Decisions From Black-Box Models](../../ICLR2026/learning_theory/epistemic_uncertainty_quantification_to_improve_decisions_from_black-box_models.md)
- [\[ICLR 2026\] A New Approach to Controlling Linear Dynamical Systems](../../ICLR2026/learning_theory/a_new_approach_to_controlling_linear_dynamical_systems.md)
- [\[NeurIPS 2025\] Diffusion Transformers for Imputation: Statistical Efficiency and Uncertainty Quantification](../../NeurIPS2025/learning_theory/diffusion_transformers_for_imputation_statistical_efficiency_and_uncertainty_qua.md)

</div>

<!-- RELATED:END -->
