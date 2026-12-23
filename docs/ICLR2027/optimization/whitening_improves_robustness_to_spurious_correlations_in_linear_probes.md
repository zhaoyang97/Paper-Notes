---
title: >-
  [论文解读] Whitening Improves Robustness to Spurious Correlations in Linear Probes
description: >-
  [ICLR 2027][优化/理论][线性探针] 本文从最大间隔分类器与 $\ell_2$ 正则化逻辑回归的协方差谱结构出发，证明线性探针天生偏向经验协方差矩阵的大特征值方向（即简单性偏置），并提出在拟合线性探针前使用非线性收缩白化预处理，无需任何分组标签或伪相关性先验即可显著提升多组伪相关性基准上的最差组鲁棒性。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "线性探针"
  - "白化"
  - "伪相关性"
  - "简单性偏置"
  - "最大间隔分类器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Whitening Improves Robustness to Spurious Correlations in Linear Probes

**会议**: ICLR 2027  
**arXiv**: [2609.39177](https://arxiv.org/abs/2609.39177)  
**OpenReview**: [https://openreview.net/forum?id=jyS8W0bWJR](https://openreview.net/forum?id=jyS8W0bWJR)  
**领域**: 优化/理论  
**关键词**: 线性探针, 白化, 伪相关性, 简单性偏置, 最大间隔分类器  
**网页版**: [https://papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/](https://papernotes.org/ICLR2027/optimization/whitening_improves_robustness_to_spurious_correlations_in_linear_probes/)  

## 一句话总结
本文从最大间隔分类器与 $\ell_2$ 正则化逻辑回归的协方差谱结构出发，证明线性探针天生偏向经验协方差矩阵的大特征值方向（即简单性偏置），并提出在拟合线性探针前使用非线性收缩白化预处理，无需任何分组标签或伪相关性先验即可显著提升多组伪相关性基准上的最差组鲁棒性。

## 研究背景与动机
深度神经网络在预测时普遍倾向于利用统计上更易学习的“简单特征”（simplicity bias），这种偏好经常导致模型依赖背景、纹理或特定词汇等伪相关性，在分布偏移或少数冲突样本组上性能骤降。近年来的代表性工作（如 Deep Feature Reweighting, DFR）表明，预训练或 ERM 训练得到的骨干网络内部往往已经编码了核心特征，仅对最后一层进行线性探针（linear probe）重训练就足以显著缓解伪相关性依赖。然而，绝大多数现有的最后一层重训练方法（如 DFR、AFR）都需要提前知晓伪相关性的存在，并依赖验证集上的全部或部分分组辅助标签来重采样或重加权；真正做到在训练与验证阶段完全无需任何分组标签的方法依然稀缺。

在另一条研究脉络中，已有理论工作指出，当线性可分数据上的 $\ell_2$ 正则化逻辑回归正则项趋近于零，或采用梯度下降优化时，其解的方向会收敛到最大间隔分类器（max-margin classifier）。与此同时，“简单特征”在谱视角下通常与表征经验协方差矩阵的大特征值方向高度重合。如果线性探针在标准坐标系下天然被拉向大特征值子空间，那么即使骨干网络表征中完整保留了核心特征，直接拟合线性探针（甚至带 $\ell_2$ 正则化的 ERM）仍然会优先利用高方差的伪相关特征，并用噪声维度去记忆少数反例。

基于上述观察，本文提出了一种无需重新训练骨干网络、无需伪相关先验、也无需任何分组标注的极简几何干预思路。**核心 idea：将最大间隔分类器与 $\ell_2$ 正则化逻辑回归改写到白化坐标系下，揭示其目标函数按特征值倒数对各主成分加权从而引发简单性偏置；通过在拟合线性探针前对表征施加基于 Ledoit-Wolf 非线性收缩估计器的白化变换，将所有非零特征值均衡化，即可直接消除这种谱偏好并大幅提升最差组鲁棒性。**

## 方法详解

### 整体框架
本文聚焦于在冻结或微调后的深度网络最终层表征上拟合 $\ell_2$ 正则化逻辑回归（即线性探针）的场景。给定已中心化的训练表征向量与二分类（或通过多项逻辑回归扩展至多分类）标签，方法在标准线性探针流程之前仅插入一个轻量的预处理步骤：首先在训练集表征上计算经验协方差矩阵，并利用 Ledoit-Wolf 解析非线性收缩估计器对特征值进行高维稳健估计；随后用该协方差估计的逆平方根将训练集、验证集与测试集表征映射到白化空间；最后在白化后的表征上按常规类别平衡策略拟合 $\ell_2$ 正则化逻辑回归，或直接与 DFR、AFR、NeuronTune 等现有最后一层去偏方法衔接。整体流程既不修改骨干网络参数，也不引入需要分组标签才能调优的新超参数。

### 关键设计

**1. 协方差谱视角下的简单性偏置与白化去偏**

为了量化线性分类器对“简单特征”的依赖程度，作者借助经验协方差矩阵 $\hat{\bm{\Sigma}} = \frac{1}{n-1}\sum_{i=1}^n \bm{x}_i \bm{x}_i^\top = \bm{U}\hat{\bm{\Lambda}}\bm{U}^\top$ 定义了分类器权重 $\bm{w}$ 的瑞利商（Rayleigh quotient）：

$$\mathrm{rq}(\bm{w}) := \frac{\bm{w}^\top \hat{\bm{\Sigma}} \bm{w}}{\bm{w}^\top \bm{w}} \in [0, \hat{\lambda}_1]$$

瑞利商越大，说明分类器权重越集中于协方差矩阵的大特征值方向，即分类器越“简单”。接着，作者将样本与权重变换至白化坐标 $\bm{z}_i := (\hat{\bm{\Lambda}}^\dagger)^{1/2}\bm{U}^\top \bm{x}_i$ 与 $\bm{v} := \hat{\bm{\Lambda}}^{1/2}\bm{U}^\top \bm{w}$（其中 $\dagger$ 为 Moore-Penrose 伪逆）。在张成空间 $\mathcal{S} = \operatorname{range}(\hat{\bm{\Sigma}})$ 内，每个样本的间隔 $y_i \bm{w}^\top \bm{x}_i = y_i \bm{v}^\top \bm{z}_i$ 保持不变，但原本的标准 $\ell_2$ 范数目标 $\|\bm{w}\|_2^2$ 变成了按特征值倒数加权的范数：

$$\|\bm{w}\|_2^2 = \bm{v}^\top \hat{\bm{\Lambda}}^\dagger \bm{v} = \sum_{k=1}^{r} \frac{v_k^2}{\hat{\lambda}_k}$$

这一重写直接暴露了简单性偏置的代数根源：无论是正则项趋近于零时的最大间隔分类器，还是带有固定正则系数 $\tau > 0$ 的 $\ell_2$ 正则化逻辑回归，其正则惩罚都会将第 $k$ 个主方向的分量除以对应的经验特征值 $\hat{\lambda}_k$。因此，大特征值方向受到的惩罚远小于小特征值方向，模型自然倾向于优先利用大特征值对应的简单特征——即便这些方向在白化空间中提供的分类间隔并不占优。一旦在拟合前对表征执行白化，所有非零经验特征值都被拉平为 1，优化目标退化为白化空间中的标准各向同性惩罚 $\|\bm{v}\|_2^2$，从而彻底消除由特征值尺度差异引发的简单性偏置。

**2. 与标准化、均匀间隔及谱解耦的几何等价关系**

白化并非孤立的启发式预处理，作者从几何和优化视角厘清了它与三类相关方法的本质区别与联系。首先是常见的逐维标准化（standardization）：虽然标准化将每一维特征缩放为单位方差，但它并未消除坐标之间的相关性，因此无法让协方差矩阵的特征值均匀化；此外标准化依赖特定坐标系，而白化对数据的仿射变换具有等变性，不随表征空间的旋转而改变决策边界。

其次，白化与 Puli 等人提出的“均匀间隔”（uniform margins）原则在数学上直接等价。记有符号训练间隔为 $m_i(\bm{w}) := y_i \bm{w}^\top \bm{x}_i$，由于 $y_i^2 = 1$ 且数据已中心化，有 $\bm{w}^\top \hat{\bm{\Sigma}} \bm{w} = \frac{1}{n-1}\sum_{i=1}^n m_i(\bm{w})^2$。因此，在白化数据上求解最大间隔分类器严格等价于：

$$\min_{\bm{w} \in \mathcal{S}} \frac{1}{n-1}\sum_{i=1}^{n} m_i(\bm{w})^2 \quad \text{s.t.} \quad m_i(\bm{w}) \ge 1,\ \forall i$$

该目标显式惩罚超出分类所需的过大间隔，迫使分类器在可行时为所有样本赋予趋近均匀的间隔 $m_i(\bm{w}) = 1$，避免多数群体的高方差伪特征挤压少数冲突样本的决策边界。最后，作者在附录中进一步证明，对中心化数据而言，当目标 logits 偏移量设为零（$\gamma_{y_i}=0$）时，Pezeshki 等人提出的谱解耦（Spectral Decoupling, SD）在线性模型下与“先白化再做 $\ell_2$ 正则化逻辑回归”完全等价，且白化无需额外引入目标 logit 超参数。

**3. 基于非线性收缩估计器的高维稳健白化**

直接使用经验协方差矩阵 $\hat{\bm{\Sigma}}$ 的伪逆平方根进行白化在实际深度表征中存在严重隐患：当特征维度 $p$ 接近甚至超过样本数 $n$ 时，经验协方差矩阵接近奇异，大量尾部微小特征值在求逆后会被剧烈放大，导致原本毫无信息量的噪声方向被过度拉伸并被分类器用来记忆训练标签。

为解决这一高维病态问题，本文采用 Ledoit 与 Wolf（2020）提出的解析非线性收缩（nonlinear shrinkage）协方差估计器。该估计器保留经验特征向量 $\bm{U}_r$，但对每个非零经验特征值分别施加渐近最优的收缩调整因子 $\hat{\delta}_i$：

$$\hat{\bm{\Sigma}}_{\mathrm{LW}} = \bm{U}_r \operatorname{diag}\!\left(\frac{\hat{\lambda}_1}{\hat{\delta}_1}, \dots, \frac{\hat{\lambda}_r}{\hat{\delta}_r}\right) \bm{U}_r^\top$$

在 $n, p \to \infty$ 且 $p/n$ 收敛至正常数的渐近体制下，$\hat{\bm{\Sigma}}_{\mathrm{LW}}$ 以 Frobenius 范数意义渐近最优地逼近真实协方差矩阵，且整个估计过程完全解析、无需额外的收缩超参数调节。当出现 $p > n - 1$ 的过参数化情形时，作者进一步转而在低维的 $n \times n$ Gram 矩阵上计算收缩调整量，再映射回经验协方差矩阵的非零特征值，从而在保持计算轻量的同时避免了样本数较少时（例如 Waterbirds 验证集微调子集）的数值不稳定。

**4. 合成伪相关性数据生成过程下的渐近与欠参数化理论保证**

为了严格刻画白化如何抑制高尺度伪特征，作者采用伪相关性文献中的标准合成数据生成过程（DGP）：特征向量 $\bm{x} = (x_c, x_s, \bm{\epsilon}) \in \mathbb{R}^{q+2}$ 由核心特征 $x_c \mid y \sim \mathcal{N}(y, \sigma^2)$、放大 $\gamma$ 倍的伪特征 $x_s = \gamma x_a$（其中属性 $a$ 以概率 $\kappa_{\mathrm{tr}}$ 与标签 $y$ 一致，相关性 $\rho_{\mathrm{tr}} = 2\kappa_{\mathrm{tr}} - 1$）以及 $q$ 维独立高斯噪声 $\bm{\epsilon} \sim \mathcal{N}(\bm{0}, \frac{\sigma_\epsilon^2}{q}\bm{I}_q)$ 组成。在标准 ERM 下，一旦伪特征尺度 $\gamma$ 足够大且噪声维度 $q$ 充足，最大间隔分类器便会依赖高方差的 $x_s$ 分类多数样本，并用噪声拟合少数冲突样本。

作者在过参数化高维渐近体制（$q, n \to \infty, q/n \to \psi > 1$）下证明了定理 1：经经验白化后的最大间隔分类器映射回原始坐标系后，其核心权重、伪特征权重与归一化噪声权重平方范数分别依概率收敛到解析极限：

$$\hat{w}_{\mathrm{whiten}, c} \xrightarrow{p} \frac{\zeta - \rho_{\mathrm{tr}}^2}{\zeta^2 - \rho_{\mathrm{tr}}^2}, \qquad \hat{w}_{\mathrm{whiten}, s} \xrightarrow{p} \frac{\rho_{\mathrm{tr}} \sigma^2}{\gamma(\zeta^2 - \rho_{\mathrm{tr}}^2)}, \qquad \frac{1}{n}\|\hat{\bm{w}}_{\mathrm{whiten}, \epsilon}\|_2^2 \xrightarrow{p} \frac{\psi}{\sigma_\epsilon^2(\psi - 1)}\tau^2$$

其中 $\zeta := 1 + \sigma^2$，$\tau^2 := \frac{\sigma^2(\zeta - \rho_{\mathrm{tr}}^2)}{\zeta^2 - \rho_{\mathrm{tr}}^2}$。这一结果清晰表明：白化彻底消除了分类器对伪特征尺度 $\gamma$ 的敏感性——当 $\gamma$ 增大时，伪特征系数按 $1/\gamma$ 成比例缩小，使实际贡献 $\hat{w}_{\mathrm{whiten}, s} x_s$ 与 $\gamma$ 无关；同时，噪声项极限中的 $\frac{\psi}{\psi - 1}$ 因子精确解释了为何在 $q/n = \psi \to 1$ 的临界点处，未经收缩的经验白化会剧烈放大噪声系数从而导致性能崩塌，为引入非线性收缩提供了直接理论依据。此外，在欠参数化无噪声核心/伪特征情形（$d = q+2 < n, \sigma_y = \sigma_a = 0$）下，作者结合均匀间隔定理证明命题 1：白化最大间隔分类器以概率 1 精确恢复纯核心解 $(1, 0, \bm{0})$。

### 损失函数 / 训练策略
在真实基准测试中，白化变换参数仅在训练集表征（对于 DFR/AFR/NT 则在对应验证适配子集）上拟合，并原样应用于验证集与测试集，不引入数据泄漏。线性探针采用 scikit-learn 的 $\ell_2$ 正则化逻辑回归（截距项不加惩罚）；对于二分类视觉任务，按类别频率倒数设置样本权重 $\omega_i = n / (2 n_{y_i})$ 以在不借助分组标签的前提下实现类别平衡，对类别基本均衡的 MultiNLI 则采用均匀权重多项逻辑回归。正则化强度 $\tau$ 在覆盖 24 个候选值的对数网格 $\{1, 5\} \times 10^k\ (k \in \{-5, \dots, 6\})$ 上搜索，并依据类别平衡验证准确率 $\operatorname{Acc}_{\mathrm{bal}}$ 选优（平局时取更大的 $\tau$）；全程完全不使用分组标签，且要求所有优化器求解至收敛。

## 实验关键数据

### 主实验
作者在 Waterbirds（目标：水鸟/陆鸟，伪属性：水/陆背景）、CelebA（目标：金发，伪属性：性别）与 MultiNLI（目标：自然语言推理三分类，伪属性：假设中的否定词）三个标准伪相关性基准上，使用微调后的 ResNet-50（视觉，10 个随机种子）与 BERT（文本，5 个随机种子）提取最终层表征，评估无预处理、逐维标准化与非线性收缩白化三种预处理方式。由于原文主结果主要以柱状图与 95% 置信区间配对差值图呈现（Figure 3、Figure 5、Figure 13），下表忠实汇总文中明确报告的数值变化及统计显著性结论：

| 基准与任务 | 方法 | 白化 vs 无预处理（最差组准确率） | 白化 vs 标准化（最差组准确率） | 关键结果说明 |
|---|---|---|---|---|
| Waterbirds（ResNet-50） | ERM 线性探针 | **+13.5 pp**（显著提升） | **+23.6 pp**（显著提升） | 等权组准确率同步显著提升，瑞利商大幅下降 |
| CelebA（ResNet-50） | ERM 线性探针 | 显著提升（见 Fig. 3） | 显著提升（见 Fig. 3） | 最差组与等权组准确率均显著优于两种基线 |
| MultiNLI（BERT） | ERM 线性探针 | 统计不显著 | 统计不显著 | 分类器瑞利商虽降低，但否定词并非单纯高特征值伪特征 |
| Waterbirds（ResNet-50） | DFR / AFR / NT | DFR 与 AFR 显著提升；NT 不显著 | DFR、AFR、NT 均显著提升 | DFR 在加白化后瑞利商降幅最大，对应最差组增益最明显 |
| CelebA（ResNet-50） | DFR / AFR / NT | 统计不显著 | 统计不显著 | 现有方法本身已大幅降低瑞利商；等权组上 AFR 略降 0.8 pp / 0.6 pp，NT 较标准化降 0.8 pp |
| MultiNLI（BERT） | DFR / AFR / NT | DFR/AFR 不显著；NT **-0.8 pp** | DFR/AFR 不显著；NT 略降 | 全部基准与方法组合中唯一出现显著退化的最差组对比 |

### 消融实验
作者进一步围绕高维噪声比 $q/n$、协方差估计器选择以及更现代的骨干网络（DINO ViT-B/16 与 DeBERTa-v3-base，3 个随机种子）进行了系统分析（对应论文 Figure 2、10、11、12 及 Table 1）：

| 实验维度 | 对比配置 | 观察结果与定量数据 | 说明 |
|---|---|---|---|
| 合成 DGP（$n=1000, \gamma=5, \kappa_{\mathrm{tr}}=0.9$） | 非线性收缩白化 vs ERM / 标准化 | $q < n$ 时白化达到接近满分的 OOD 总体与最差组准确率；$q \ge n$ 时仍大幅领先 ERM | 验证定理 1 与命题 1；随 $q$ 增大，ERM 利用噪声拟合少数群并依赖伪特征 |
| 协方差估计器（合成 DGP） | 经验白化 vs 非线性收缩白化 | 经验白化在 $q/n = 1$ 附近性能剧烈崩塌；非线性收缩完全消除该尖峰退化 | 印证 $\frac{\psi}{\psi-1}$ 在 $\psi \to 1$ 时的噪声放大效应 |
| 协方差估计器（真实基准） | 非线性收缩白化 vs 经验白化 | Waterbirds 与 CelebA 均值更优（未达统计显著）；MultiNLI 几乎无差异 | MultiNLI 样本量达 206,175，远大于特征维度，故 $\hat{\bm{\Sigma}}^{-1} \approx \hat{\bm{\Sigma}}_{\mathrm{LW}}^{-1}$ |
| 现代骨干网络（3 种子） | DINO ViT-B/16（视觉） / DeBERTa-v3-base（文本） | Waterbirds 上白化仍显著优于无预处理与标准化；CelebA 上白化显著优于无预处理且与标准化持平；MultiNLI 无显著差异 | 说明白化收益不局限于 ResNet-50，但不同架构的表征谱结构会影响标准化与白化的相对差距 |

### 关键发现
- **简单性降低程度决定白化增益大小**：在所有基准表征中，经验协方差矩阵的特征值分布都高度不均匀。Figure 4 与 Figure 6 显示，未预处理的 ERM 线性探针具有极高的归一化瑞利商，白化将其大幅拉低；而在 DFR/AFR/NT 等已经通过重采样或重加权显著降低了瑞利商的场景（如 CelebA）下，再叠加白化的边际收益随之收窄，只有在原有瑞利商仍偏高的 Waterbirds DFR 上才再度带来大幅提升。
- **标准化不如白化的机理验证**：标准化虽然能一定程度上降低分类器的瑞利商，但由于保留了维度间的相关性，其去偏幅度远不及白化，因此在 Waterbirds 上甚至落后白化达 23.6 pp。
- **高维临界点 $q/n \approx 1$ 对协方差正则化的刚性需求**：当特征维度与样本数相当时，朴素经验白化会因协方差矩阵近奇异而灾难性地放大噪声方向；引入解析非线性收缩后无需人工调参即可平稳过渡该临界区，而在样本量远大于维度的 MultiNLI 上两者自然趋同。
- **任务结构边界清晰**：MultiNLI 上白化同样成功降低了分类器的瑞利商，却未换来最差组准确率提升，反而在与 NeuronTune 结合时微降 0.8 pp——这直接说明“大特征值简单特征 = 伪相关特征”并非对所有任务都成立，在自然语言推理中否定词本身就深度参与蕴含/矛盾语义判定。

## 亮点与洞察
- **用一行坐标变换打通最大间隔、$\ell_2$ 正则化、均匀间隔与谱解耦**：作者仅通过白化坐标变换，就同时揭示了最大间隔与 $\ell_2$ 逻辑回归的谱简单性偏置，并顺理成章地建立起白化与均匀间隔（uniform margins）以及谱解耦（SD）的严格等价性。这种统一视角让看似不同的去偏技术落到了同一个表征几何框架下。
- **零分组标签、零骨干重训、近零开销的即插即用方案**：相较于需要验证集分组标注的 DFR/AFR 或需要修改预训练目标的谱正则化方法，非线性收缩白化只需在提取好的表征上做一次解析矩阵变换即可生效，既能独立大幅改善标准 ERM 线性探针，也能与现有最后一层去偏方法正交叠加且几乎没有负作用。
- **理论与实验的闭环呼应**：文章不仅用瑞利商把“简单性偏置”变成了可测量的实验指标，还通过高维渐近定理精确预测了经验白化在 $q/n \to 1$ 处的性能骤降，从而让 Ledoit-Wolf 非线性收缩的引入不是拍脑袋的工程技巧，而是顺理成章的理论对策。
- **对表示学习与迁移学习的直接启发**：当我们在冻结基础模型（如 CLIP、DINO、LLM）之上做下游线性探针或轻量适配器微调时，与其盲目采用逐维标准化，不如先检查表征协方差谱的偏斜度，并在存在潜在分布偏移或长尾子群风险时将非线性收缩白化作为默认基线预处理。

## 局限与展望
- **核心前提依赖“大特征值即伪特征”的假设**：作者坦承，白化隐含假设高方差主成分对应伪相关性；但在 MultiNLI 这类语言任务或部分视觉场景中，大特征值方向同样可能承载关键的核心语义，盲目拉平谱结构可能削弱有用信号或无济于事。
- **无法覆盖非谱来源的伪相关性**：白化只消除由协方差特征值不均导致的简单性偏置，而无法解决统计捷径中其他成因（例如样本量不平衡导致的几何偏移或非线性决策边界上的伪特征纠缠）。
- **适用范围限于线性探针与少量标准基准**：理论分析与实验均围绕冻结/微调骨干后的广义线性模型展开，基准数量仅覆盖 Waterbirds、CelebA、MultiNLI 三个经典数据集，且正文主实验未以表格形式提供绝对准确率数字，结论能否直接推广至非线性分类头或更复杂的真实分布偏移仍需验证。
- **值得探索的后续方向**：既然完全拉平特征值（各向同性白化）并非对所有任务都最优，一个自然的改进方向是探索“部分白化”或自适应幂次白化 $\hat{\bm{\Sigma}}^{-\alpha}\ (\alpha \in [0, 1/2])$，甚至结合无监督信号去寻找针对鲁棒泛化的最优表征几何。

## 相关工作与启发
- **vs Deep Feature Reweighting (DFR, Kirichenko et al., 2023) 与 Automatic Feature Reweighting (AFR, Qiu et al., 2023)**: 二者同样基于最后一层线性探针重训练来缓解伪相关性，但 DFR 需要完整的验证集分组标签做均衡子采样，AFR 仍依赖部分验证集分组标签来调优重加权超参；本文的白化完全不需要任何分组标签或伪相关先验，既可单独大幅提升 ERM 探针，又可在 Waterbirds 上进一步增强 DFR 与 AFR 的最差组准确率。
- **vs Spectral Decoupling (SD, Pezeshki et al., 2021) 与谱正则化对比学习 (Ghanooni et al., 2025)**: SD 通过在训练损失中加入预测 logit 平方惩罚来抑制梯度饥饿，Ghanooni 等人则通过重新训练半监督网络来获得均匀特征值表征；本文证明在中心化线性探针上，白化等价于免调目标 logit 超参的 SD，且无需代价高昂地重训骨干网络就能直接在表征层实现特征值均匀化。
- **vs Wadia et al. (2021)**: Wadia 等人曾指出白化会抹除数据的二阶矩信息从而损害分布内泛化；本文提供了互补的另一面——在存在伪相关性与分布偏移时，正是这些二阶矩信息诱导分类器偏向高方差简单特征，因此通过白化移除它们反而能够显著提升分布外最差组鲁棒性。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 用白化坐标变换简洁而深刻地统一了最大间隔简单性偏置、均匀间隔与谱解耦，理论洞察清晰，虽然白化本身是经典工具，但切入点十分精准。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖合成 DGP 数值验证、三大标准基准、多种骨干网络及三类主流去偏方法叠加，但基准范围仍较常规且正文未给出完整绝对数值表。
- 写作质量: ⭐⭐⭐⭐⭐ 行文克制清晰，从代数直觉、几何等价到高维渐近定理与实证归因层层递进，对方法失效边界（如 MultiNLI）的讨论非常诚实。
- 价值: ⭐⭐⭐⭐☆ 提供了一种零分组标签、极低计算成本且有坚实理论支撑的线性探针预处理基线，对鲁棒表示学习与最后一层微调实践具有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] OrthoGrad Improves Neural Calibration](../../NeurIPS2025/optimization/orthograd_improves_neural_calibration.md)
- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)
- [\[ICLR 2027\] Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets](lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets.md)
- [\[ICML 2025\] Generalization and Robustness of the Tilted Empirical Risk](../../ICML2025/optimization/generalization_and_robustness_of_the_tilted_empirical_risk.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)

</div>

<!-- RELATED:END -->
