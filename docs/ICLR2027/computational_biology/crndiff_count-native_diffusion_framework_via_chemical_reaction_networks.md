---
title: >-
  [论文解读] CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks
description: >-
  [ICLR 2027][计算生物][计数原生扩散模型] 本文提出基于随机化学反应网络（CRN）的计数原生扩散框架 CRNDiff，通过独立生灭过程获得闭式转移核、数据驱动的终止加噪时间与倾斜 Feynman-Kac（FK）推理时引导，在不重训冻结生成器的前提下显著提升了人类心脏单细胞 RNA 测序中稀有细胞群的条件生成保真度与谱系多样性。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "计数原生扩散模型"
  - "化学反应网络"
  - "单细胞 RNA 测序"
  - "Feynman-Kac 引导"
  - "稀有细胞群生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks

**会议**: ICLR 2027  
**arXiv**: [2609.31149](https://arxiv.org/abs/2609.31149)  
**OpenReview**: [https://openreview.net/forum?id=MIu0NmpXXq](https://openreview.net/forum?id=MIu0NmpXXq)  
**代码**: [https://anonymous.4open.science/r/CRNDiff-EDCA/](https://anonymous.4open.science/r/CRNDiff-EDCA/)  
**领域**: 计算生物  
**关键词**: 计数原生扩散模型, 化学反应网络, 单细胞 RNA 测序, Feynman-Kac 引导, 稀有细胞群生成  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/](https://papernotes.org/ICLR2027/computational_biology/crndiff_count-native_diffusion_framework_via_chemical_reaction_networks/)  

## 一句话总结
本文提出基于随机化学反应网络（CRN）的计数原生扩散框架 CRNDiff，通过独立生灭过程获得闭式转移核、数据驱动的终止加噪时间与倾斜 Feynman-Kac（FK）推理时引导，在不重训冻结生成器的前提下显著提升了人类心脏单细胞 RNA 测序中稀有细胞群的条件生成保真度与谱系多样性。

## 研究背景与动机
科学测量数据（尤其是单细胞 RNA 测序 scRNA-seq）天然表现为非负整数计数向量，不仅具有离散有序性，而且没有固定的数值上界。主流连续状态扩散模型把计数近似为连续坐标，容易破坏离散统计结构；而有限状态离散扩散模型（如 D3PM、MDLM）默认状态空间有限且无序，难以自然刻画计数格点上的邻近转移。近期虽然出现了 Blackout Diffusion、CountsDiff（纯消亡/稀释动力学）以及 Count Bridges、Count-FM（生灭动力学）等计数原生扩散模型，但它们大多围绕单一特定转移机制定制，缺少一种结构化、可组合的通用框架来系统描述允许的状态跳变及其状态依赖速率。

在单细胞生成场景中，另一个棘手矛盾在于稀有亚群的条件生成。真实细胞图谱的类别分布高度不均衡（例如人类心脏图谱中神经元细胞仅占极小比例）：若用传统潜变量生成模型（scVI、scANVI、CFGen）做条件生成，稀有类别往往出现分布偏移或纯度坍塌；若在冻结的无条件扩散生成器上直接采用标准序贯蒙特卡洛（SMC）或 Feynman-Kac（FK）推理时引导，当目标亚群在无条件先验下概率极低时，粒子重要性权重会严重集中到极少数轨迹上，引发严重的谱系退化（genealogical degeneracy）并损害样本多样性与分布保真度。

本文从随机化学反应网络（Stochastic Chemical Reaction Networks, CRNs）切入：CRN 天然定义在非负整数计数格点上，通过反应通道与质量作用倾向函数给出可组合的马尔可夫跳跃动力学，其主方程借助概率生成函数（PGF）在一阶反应下可精确求解。**核心 idea：用独立生灭 CRN 实例化计数原生扩散过程，利用其闭式转移核与阶乘累积量衰减规律同时解决精确桥采样、无验证搜索的终止时间标定，以及面向稀有亚群的两阶段倾斜 Feynman-Kac 推理时引导。**

## 方法详解

### 整体框架
CRNDiff 由无条件计数空间生成器与推理时条件引导两部分组成。在训练阶段，前向过程通过独立生灭化学反应网络将输入计数向量 $\mathbf{n}_0 \in \mathbb{Z}_{\geq 0}^S$ 逐步噪声化至乘积泊松平稳分布，依据二阶阶乘累积量（过剩协方差）的谱衰减自动确定终止加噪时间 $T_O$，并训练一个跨基因自注意力的 Transformer 后验网络 $Q_\theta(\mathbf{n}_0 \mid \mathbf{n}_t, t)$；在推理阶段，冻结生成器参数，针对目标亚群先用边际倾斜将反向提议拉向目标一维边际，再由残差判别器构造的 Feynman-Kac 势能沿反向链执行粒子加权与重采样，输出符合目标联合分布的计数样本。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始计数数据 n_0<br/>N 个细胞 x S 个基因"] --> B["独立生灭 CRN 前向扩散<br/>二项留存 + 泊松新生闭式核"]
    B --> C["谱终止时间标定<br/>广义特征值衰减至 MP 噪声底"]
    C --> D["训练冻结后验网络 Q_theta<br/>交叉熵拟合逐基因干净计数"]
    D --> E["边际倾斜反向提议<br/>一维密度比幂次重加权后验"]
    E --> F["残差判别器与 FK 粒子引导<br/>GBDT 似然比势能 + ESS 重采样"]
    F --> G["输出目标亚群计数样本<br/>按终端权重系统抽样"]
```

### 关键设计

**1. 独立生灭 CRN 前向扩散：在非负整数格点上获得闭式转移核与精确桥采样**

为避免连续近似或有限词表截断，作者用 CRN 建模计数空间上的连续时间马尔可夫跳跃过程，并以各基因维度独立的生灭反应作为核心实例：第 $i$ 维以常数速率 $k_i^+$ 发生“新生”（$+1$），以线性速率 $k_i^- n_i$ 发生“消亡”（$-1$）。令消亡速率 $k_i^- = 1$、新生速率 $k_i^+ = \mu_i = \mathbb{E}_{\mathcal{D}}[n_i]$，前向过程不仅全程保持各基因的经验均值不变，还收敛到解析的乘积泊松平稳分布 $\pi(\mathbf{n}) = \prod_i \operatorname{Pois}(\mu_i)(n_i)$。通过特征线法求解概率生成函数（PGF）偏微分方程，可直接得到任意时刻 $t$ 的闭式前向转移核：

$$\overrightarrow{q}(\mathbf{n}_t \mid \mathbf{n}_0) = \prod_{i=1}^{S} \left[\operatorname{Bin}(n_{0,i}, \beta_{t,i}) * \operatorname{Pois}\!\left(\mu_i(1 - \beta_{t,i})\right)\right](n_{t,i}), \quad \beta_{t,i} = e^{-k_i^- t}$$

这一核函数具有直观的物理解释：$t$ 时刻的计数等于原始计数中按存活概率 $\beta_{t,i}$ 二项留存的部分，加上独立泊松分布新生成的计数。正是因为前向核闭式可算，任意相邻时间步之间的马尔可夫桥 $B(\mathbf{n}_s \mid \mathbf{n}_0, \mathbf{n}_t)$ 同样解析可得，从而支持在任意离散时间网格上执行前向滤波后向采样（FFBS）：每步先由神经网络后验预测干净计数，再经精确桥分布采样上一时刻的中间计数，无需依赖大体积连续扩散近似。

**2. 谱终止时间标定：基于过剩协方差衰减免去验证集超参扫描**

扩散模型通常需要通过昂贵的验证扫描来确定前向加噪终点 $T$：太短会导致末端分布远离平稳先验，太长则会浪费采样步数。作者利用生灭过程 PGF 的精确解发现，任意 $m \geq 2$ 阶阶乘累积量在设定 $k_i^- = 1$ 后均以 $e^{-mt}$ 的速率严格指数衰减。特别地，二阶阶乘累积量即过剩协方差矩阵 $\Psi_{t,ij} = \operatorname{Cov}(n_i(t), n_j(t)) - \delta_{ij}\mathbb{E}[n_i(t)]$ 满足 $\Psi_t = e^{-2t}\Psi_0$，它刻画了数据偏离独立泊松统计的协方差与过离散信号。

据此，作者将归一化过剩协方差的最强正模式 $\sigma_1$（即广义特征值问题 $\Psi_0 \mathbf{w} = \sigma \widehat{\boldsymbol{\mu}}_0 \mathbf{w}$ 的最大特征值）与有限样本乘积泊松零假设下的 Marchenko-Pastur 谱上界 $\sigma_{\mathrm{noise}} = (1 + \sqrt{S/N})^2 - 1$ 对齐，直接闭式确定终止时间：

$$T_O = \frac{1}{2} \log \frac{\sigma_1}{\sigma_{\mathrm{noise}}} \quad (\sigma_1 > \sigma_{\mathrm{noise}})$$

当加噪到达 $T_O$ 时，数据中最强的二阶相关与过离散结构恰好衰减到有限样本泊松涨落噪声底之下。在人类心脏 scRNA-seq 数据上，该准则无需任何验证扫描即可直接给出 $T_O = 5.20$，将物理统计诊断转化为零搜索成本的超参选择。

**3. 边际倾斜反向提议：用一维密度比把冻结生成器的采样先拉向稀有目标**

在推理时对冻结生成器做条件采样时，若目标亚群（如神经元细胞）极其稀疏，直接沿无条件提议做粒子重要性重加权会导致绝大多数粒子落在非目标区域，权重迅速坍塌到少数粒子上。作者利用端点倾斜定理（endpoint tilting）指出：改变干净端点的目标分布不会改变前向核与马尔可夫桥，只需对后验乘以密度比并归一化即可。针对高维计数数据，网络后验采用逐基因条件分解 $\widehat{Q}_\theta(\mathbf{n}_0 \mid \mathbf{n}_t, t) = \prod_i Q_{\theta,i}(n_{0,i} \mid \mathbf{n}_t, t)$（每个因子仍以完整噪声向量 $\mathbf{n}_t$ 为条件，因此末端联合分布并不独立）。

基于这一分解结构，作者在每个反向步对逐基因后验施加幂次平滑的边际密度比倾斜：

$$\widehat{Q}_\theta^{\,\mathrm{tilt}}(\mathbf{n}_0 \mid \mathbf{n}_t, t) = \prod_{i=1}^{S} \frac{u_i(n_{0,i}) \, Q_{\theta,i}(n_{0,i} \mid \mathbf{n}_t, t)}{\sum_m u_i(m) \, Q_{\theta,i}(m \mid \mathbf{n}_t, t)}, \qquad u_i(n_i) = \left(\frac{\mathcal{D}_{R,i}(n_i)}{\mathcal{D}_{\theta,i}(n_i)}\right)^\tau$$

其中 $\mathcal{D}_{R,i}$ 与 $\mathcal{D}_{\theta,i}$ 分别由目标训练细胞与 20,000 个无条件生成样本的平滑直方图估计，温度指数 $\tau \in (0, 1]$ 控制倾斜强度（丰度高的内皮细胞取 $\tau=0.4$，更稀有的髓系和神经元细胞取更保守的 $\tau=0.2$ 以防小样本比率估计噪声过大）。边际倾斜不重训主干，就能显著把粒子云提前搬运到目标边际支撑集内，但正如文中 Proposition 3.1 所证明的，它仅利用一维边际信息，无法区分一维边际相同但联合相关性不同的分布。

**4. 残差判别器与 FK 粒子引导：校正剩余联合分布偏差并保持谱系多样性**

为补齐边际倾斜缺失的高阶联合依赖，作者在倾斜提议分布 $\mathcal{D}_\theta^{\,\mathrm{tilt}}$ 与目标分布 $\mathcal{D}_R$ 之间引入第二阶段残差校正。具体做法是用真实目标训练细胞作为正样本、倾斜提议生成的细胞作为负样本，在 log-CP10K 空间筛选最具区分度的前 256 个基因（神经元参考模型为 192 个）训练一个梯度提升树（GBDT）判别器 $r_\phi(\mathbf{n})$。在等类先验下，其最优几率比 $\rho_\phi(\mathbf{n}) = r_\phi(\mathbf{n}) / (1 - r_\phi(\mathbf{n}))$ 恰好估计了残差联合密度比 $\mathcal{D}_R(\mathbf{n}) / \mathcal{D}_\theta^{\,\mathrm{tilt}}(\mathbf{n})$。

随后，算法沿 $K=32$ 步的倾斜反向链执行 Feynman-Kac 粒子引导：在每个中间步，利用当前粒子从倾斜后验独立抽取 $J=16$ 个预测干净样本，平均其判别器几率比作为中间势能估计 $\widehat{\psi}_j(\mathbf{n}_{t_j})$，并按相邻势能比 $G_j = \widehat{\psi}_{j-1}/\widehat{\psi}_j$ 累乘更新粒子权重；由于势能比沿轨迹伸缩相消，最终端点权重精确收敛到 $\rho_\phi(\mathbf{n}_0)$。当有效样本量比值 $\mathrm{ESS}/M < 0.5$（且距上次重采样至少间隔 2 步）时触发系统重采样，最后从 $M=2n_{\mathrm{out}}$ 个终端粒子中按终端权重抽取目标数量的细胞。因为第一阶段已大幅缩小提议与目标的边际差距，残差权重方差显著降低，从而避免标准 FK 引导在稀有目标上的谱系坍塌。

### 一个完整示例
以二维八分量混合计数基准（格点 $\{0,\ldots,63\}^2$）为例可以直观看到两阶段引导的分工：训练分布中 4 个轴向分量各占 $24.5\%$，4 个对角稀有分量 $\{c_1, c_3, c_5, c_7\}$ 各占 $0.5\%$。目标分布等权聚焦在稀有对 $\{c_1, c_5\}$（合占训练集的 $1\%$），而干扰对 $\{c_3, c_7\}$ 与之拥有完全一致的一维边际。若只用边际倾斜，粒子会平均落到全部 4 个稀有分量上，无法区分 $\{c_1, c_5\}$ 与 $\{c_3, c_7\}$；若直接用标准 FK 引导（$M=10^4$ 粒子，$n_{\mathrm{out}}=10^3$），粒子虽能收敛到 $\{c_1, c_5\}$，但谱系多样性 `Anc.` 跌至 $0.116$，能量距离 `ED` 为 $0.255$；采用倾斜 FK 引导后，两阶段先压低非稀有轴向质量再靠判别器剔除 $\{c_3, c_7\}$，`ED` 降至 $0.036$，平均边际总变差 `mTV` 从 $0.352$ 降至 $0.117$，`Anc.` 提升至 $0.875$（接近 i.i.d. 理论参考的 $1.000$）。

### 损失函数 / 训练策略
后验网络 $Q_\theta$ 采用 3 层、宽度 128、4 注意力头的 Transformer 编码器，在 2,000 个高变基因 token 上做自注意力，输入编码包含缩放/对数计数特征、基因嵌入与时间 MLP，输出为 $0,\ldots,512$ 上的逐基因离散分类头（输入计数截断在 512）。训练时随机采样干净细胞 $\mathbf{n}_0 \sim \mathcal{D}$ 与均匀时间 $t \sim \mathcal{U}(0, T_O]$，用闭式前向核生成 $\mathbf{n}_t$，最小化逐基因负对数似然 $-\sum_i \log Q_{\theta,i}(n_{0,i} \mid \mathbf{n}_t, t)$。优化使用 AdamW（学习率 $2 \times 10^{-3}$，权重衰减 $10^{-4}$，500 步 warmup + 余弦退火），batch size 384，共训练 20,000 步，配合 0.999 的 EMA 衰减并按验证集损失选取 checkpoint。残差判别器为 GBDT（学习率 0.06，最多 180 棵树，31 叶节点，$L_2=1.0$，15% 内部验证集早停）。

## 实验关键数据

### 主实验
在成人心脏单细胞 RNA 测序图谱（8:1:1 划分，2,000 个高变基因）上，评估了丰度由高到低的三个目标细胞群：内皮细胞（Endothelial，80,463 训练细胞）、髓系细胞（Myeloid，18,422 训练细胞）与稀有神经元细胞（Neuronal，3,168 训练细胞）。指标包括外部固定 CellTypist 心脏分类器测得的纯度（Purity）、原始计数逐基因 Wasserstein-1 距离（$W_1$）、log-CP10K 空间最大均值差异平方（$\mathrm{MMD}^2$）与均值表达皮尔逊相关系数（PCC）；每项为 3 个独立训练种子的均值与标准差。

| 目标细胞群（训练样本数） | 方法 | Purity $\uparrow$ | $W_1$ $\downarrow$ | $\mathrm{MMD}^2$ $\downarrow$ | PCC $\uparrow$ |
|---|---|---|---|---|---|
| Endothelial (80,463) | Real cells | 0.944 | 0.011 | 0.0001 | 1.000 |
| Endothelial (80,463) | **CRNDiff** | **0.906** $\pm .005$ | **0.064** $\pm .003$ | **0.0011** $\pm .0001$ | **0.998** $\pm .000$ |
| Endothelial (80,463) | MDLM | 0.898 $\pm .026$ | 0.078 $\pm .029$ | 0.0058 $\pm .0010$ | 0.991 $\pm .003$ |
| Endothelial (80,463) | scANVI | 0.857 $\pm .016$ | 0.079 $\pm .007$ | 0.0016 $\pm .0001$ | 0.997 $\pm .000$ |
| Endothelial (80,463) | CFGen | 0.797 $\pm .009$ | 0.102 $\pm .001$ | 0.0036 $\pm .0000$ | 0.993 $\pm .000$ |
| Endothelial (80,463) | scVI | 0.423 $\pm .014$ | 0.241 $\pm .004$ | 0.0516 $\pm .0002$ | 0.862 $\pm .001$ |
| Myeloid (18,422) | Real cells | 0.929 | 0.037 | 0.0003 | 0.999 |
| Myeloid (18,422) | **CRNDiff** | **0.886** $\pm .014$ | **0.110** $\pm .017$ | **0.0032** $\pm .0010$ | **0.987** $\pm .005$ |
| Myeloid (18,422) | MDLM | 0.840 $\pm .072$ | 0.147 $\pm .012$ | 0.0060 $\pm .0027$ | 0.979 $\pm .014$ |
| Myeloid (18,422) | CFGen | 0.625 $\pm .027$ | 0.217 $\pm .011$ | 0.0052 $\pm .0003$ | 0.982 $\pm .001$ |
| Myeloid (18,422) | scANVI | 0.625 $\pm .018$ | 0.196 $\pm .009$ | 0.0056 $\pm .0008$ | 0.981 $\pm .004$ |
| Myeloid (18,422) | scVI | 0.482 $\pm .040$ | 0.268 $\pm .002$ | 0.0190 $\pm .0004$ | 0.919 $\pm .002$ |
| Neuronal (3,168, 稀有) | Real cells | 0.982 | 0.031 | 0.0019 | 0.993 |
| Neuronal (3,168, 稀有) | **CRNDiff** | **0.971** $\pm .012$ | **0.051** $\pm .003$ | **0.0102** $\pm .0018$ | **0.956** $\pm .005$ |
| Neuronal (3,168, 稀有) | MDLM | 0.784 $\pm .063$ | 0.059 $\pm .011$ | 0.0120 $\pm .0030$ | 0.944 $\pm .019$ |
| Neuronal (3,168, 稀有) | CFGen | 0.734 $\pm .004$ | 0.063 $\pm .003$ | 0.0130 $\pm .0003$ | 0.943 $\pm .006$ |
| Neuronal (3,168, 稀有) | scVI | 0.535 $\pm .073$ | 0.074 $\pm .003$ | 0.0394 $\pm .0062$ | 0.781 $\pm .037$ |
| Neuronal (3,168, 稀有) | scANVI | 0.269 $\pm .019$ | 0.079 $\pm .003$ | 0.0478 $\pm .0027$ | 0.719 $\pm .021$ |

在下游 11 类逻辑回归细胞分类任务中，用生成细胞替换上述三类的真实训练样本后，CRNDiff 取得最高的 Macro $F_1$（$0.941 \pm 0.001$，真实数据参考为 $0.951 \pm 0.002$），并在髓系（$0.943$）与稀有神经元（$0.915$，远高于 MDLM 的 $0.711$ 与 scANVI 的 $0.457$）上领先所有基线。

### 消融实验
在同一个冻结参考 CRNDiff 生成器上，拆解边际倾斜（Marginal tilt）、无倾斜 FK 引导（FK steering）与完整倾斜 FK 引导（Tilted FK steering）的效果及粒子谱系诊断（3 次采样运行均值 $\pm$ 标准差，来源原文 Table 6 与 Table 7）：

| 目标细胞群 | 配置 | Purity $\uparrow$ | $W_1$ $\downarrow$ | $\mathrm{MMD}^2$ $\downarrow$ | PCC $\uparrow$ | Anc. $\uparrow$ | $\mathrm{ESS}_{\mathrm{pre}}/M$ $\uparrow$ |
|---|---|---|---|---|---|---|---|
| Endothelial | Marginal tilt | 0.682 $\pm .000$ | 0.061 $\pm .002$ | 0.0055 $\pm .0002$ | 0.994 $\pm .000$ | — | — |
| Endothelial | FK steering | **0.909** $\pm .007$ | **0.043** $\pm .009$ | **0.0005** $\pm .0003$ | **0.999** $\pm .000$ | 0.300 $\pm .004$ | 0.379 $\pm .017$ |
| Endothelial | Tilted FK steering | 0.906 $\pm .002$ | 0.058 $\pm .002$ | 0.0010 $\pm .0001$ | 0.998 $\pm .000$ | **0.533** $\pm .005$ | **0.469** $\pm .010$ |
| Myeloid | Marginal tilt | 0.137 $\pm .004$ | 0.297 $\pm .002$ | 0.0504 $\pm .0011$ | 0.764 $\pm .008$ | — | — |
| Myeloid | FK steering | **0.889** $\pm .016$ | **0.115** $\pm .038$ | 0.0064 $\pm .0048$ | 0.987 $\pm .007$ | 0.059 $\pm .005$ | 0.051 $\pm .007$ |
| Myeloid | Tilted FK steering | 0.879 $\pm .019$ | 0.131 $\pm .007$ | **0.0045** $\pm .0029$ | **0.991** $\pm .008$ | **0.112** $\pm .010$ | **0.147** $\pm .004$ |
| Neuronal (稀有) | Marginal tilt | 0.063 $\pm .005$ | 0.131 $\pm .007$ | 0.0588 $\pm .0003$ | 0.629 $\pm .003$ | — | — |
| Neuronal (稀有) | FK steering | **0.990** $\pm .005$ | 0.062 $\pm .009$ | 0.0179 $\pm .0105$ | 0.923 $\pm .043$ | 0.013 $\pm .003$ | 0.022 $\pm .009$ |
| Neuronal (稀有) | Tilted FK steering | 0.984 $\pm .002$ | **0.053** $\pm .001$ | **0.0118** $\pm .0003$ | **0.954** $\pm .001$ | **0.045** $\pm .004$ | **0.053** $\pm .002$ |

### 关键发现
- **稀有亚群上的优势随丰度下降而扩大**：在内皮、髓系、神经元三类目标上，CRNDiff 相对次优基线的平均纯度领先幅度从 $+0.008$、$+0.046$ 扩大到 $+0.187$，稀有神经元纯度达到 $0.971$，逼近真实细胞参考 $0.982$。
- **两阶段引导缺一不可，且在稀有目标上体现出明显的谱系保护收益**：单独使用边际倾斜在髓系和神经元上的纯度仅有 $0.137$ 和 $0.063$，说明仅靠一维边际不足以恢复高维细胞联合结构；而在加入残差 FK 校正后，相比无倾斜 FK 引导，倾斜 FK 引导在全部三类目标上都显著提升了不同初始祖先比例 `Anc.`（神经元从 $0.013$ 提升至 $0.045$，提升超 3 倍）与重采样前中位 ESS，同时在稀有神经元上取得了更低的 $W_1$、$\mathrm{MMD}^2$ 与更高的 PCC。
- **倾斜温度 $\tau$ 需要适度平滑**：当 $\tau=1.0$（不加平滑的全边际比率）时，三类目标的分布距离均大幅恶化（例如髓系 $W_1$ 从 $0.131$ 恶化至 $0.839$，纯度跌至 $0.322$）；在稀有目标上采用更小的 $\tau=0.2$ 可以有效抑制小样本直方图比率方差。
- **无条件生成器本身的离散度存在局限**：在不做条件引导的无条件评估（Table 9）中，CRNDiff 取得了最低的 sliced-$W_1$（$0.0234$）与最接近真实测试集的检测基因数变异系数（$0.582$ vs $0.593$），但其中位 Fano 因子（$2.403$ vs $2.953$）与文库大小变异系数（$1.363$ vs $1.412$）低于真实细胞，说明推理时引导只能在已学到的计数分布内做筛选，无法修复生成器自身的过离散欠拟合。
- **对比其他冻结生成器推理引导方法**：在稀有神经元上，Best-of-$N$ 即使把候选池扩大到 $16\times$ 纯度也仅到 $0.604$；Value-guided resampling 在 $\gamma=4$ 时纯度升至 $0.968$ 但所有分布距离指标恶化，而倾斜 FK 引导在无需微调的前提下取得了更高的纯度（$0.984$）与更低的 $W_1$（$0.053$）。

## 亮点与洞察
- **把 CRN 与概率生成函数引入计数扩散**：将生灭过程视为更一般化学反应网络的特例，用 Doi-Peliti 风格的生成函数把转移核、马尔可夫桥和各阶阶乘累积量衰减统一到解析框架下。其巧妙之处在于自然导出了无须验证扫描的 Marchenko-Pastur 谱终止时间准则，把统计物理诊断直接变成了可落地的扩散调度工具。
- **面向稀有目标的“边际倾斜 + 残差 FK”解耦引导**：面对 SMC 引导在稀有区域权重坍塌的经典难题，作者巧妙利用逐维因子化后验的代数结构，把原本陡峭的联合密度比拆成“廉价解析的一维边际倾斜”与“较平缓的残差联合判别器”两步，在不改一行生成器权重的前提下大幅缓解谱系退化。
- **可迁移的设计思路**：二阶过剩协方差对齐 Marchenko-Pastur 噪声底的终止时间标定，可直接迁移到其他计数型科学数据（如空间转录组、ATAC-seq、天文光子计数、交通/事件计数流）的扩散模型中；两阶段倾斜 FK 引导也适用于任何支持因子化干净端点预测的离散或连续扩散模型，用来采样长尾罕见子分布。

## 局限与展望
- **作者指出的局限**：终止时间准则仅基于二阶过剩协方差衰减，无法单独保证高阶联合依赖或整体分布距离严格收敛到平稳先验；此外，有限粒子数、边际比率估计误差以及残差判别器误差都会影响稀有目标的纯度-保真度权衡，且推理引导无法修正无条件生成器偏低的文库大小变异与中位 Fano 因子。
- **实验与方法假设的局限**：当前实例化仅采用各基因独立的零/一阶生灭反应，且实验将单细胞输入计数截断在 512，忽略了超高表达基因的尾部计数信息；在差异表达指标上，神经元细胞的 Top-100 marker 重叠率（$0.820$）和全基因 Spearman 相关（$0.8355$）略低于 MDLM（$0.842$）或 CFGen（$0.8735$），说明极稀有亚群上的全基因排序仍有提升空间。
- **改进方向**：引入耦合反应通道（例如基因模块间的转化、分支或高阶催化反应）在保持可解或近似可解桥核的同时建模基因共表达与过离散；结合无截断参数化输出头（如负二项/混合计数头）修复 Fano 因子偏低的问题。

## 相关工作与启发
- **vs Blackout Diffusion / CountsDiff**：这两类方法在计数格点上采用纯消亡或二项稀释前向过程，终态退化到全零或极低计数态；CRNDiff 基于生灭 CRN 保持经验均值不变并收敛到乘积泊松分布，同时纳入更通用的反应网络视角，提供了闭式桥采样与谱终止时间标定。
- **vs Count Bridges / Count-FM**：它们同样在计数空间引入生灭跳跃动力学，但主要聚焦于特定桥或流匹配动力学本身；CRNDiff 进一步结合 PGF 阶乘累积量分析与两阶段倾斜 FK 推理引导，重点解决了冻结生成器在稀有亚群上的条件采样与谱系退化问题。
- **vs Twisted Diffusion Sampling / 标准 FK Steering**：现有推理时 SMC 引导直接从无条件反向提议出发，在目标分布极稀有时容易发生权重集中与少数祖先主导输出；CRNDiff 先用平滑边际密度比倾斜提议再施加残差 FK 势能，在保持正式目标分布不变的前提下显著改善了有效样本量与祖先多样性。
- **vs scVI / scANVI / CFGen / MDLM**：scVI、scANVI 和 CFGen 依赖连续潜变量与计数解码器（且常需借用真实测试集文库大小），MDLM 将计数视为无序离散词元并依赖带掩码的条件微调；CRNDiff 直接在非负整数计数空间建模并同时生成文库大小，且单次无条件训练即可通过推理引导服务不同丰度的细胞群。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将化学反应网络与概率生成函数系统引入计数扩散，并提出谱终止时间与倾斜 FK 稀有亚群引导，理论与算法衔接紧密。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖受控二维匹配边际混合实验、人类心脏 scRNA-seq 多丰度细胞群主实验、下游分类、差异表达、粒子谱系诊断及多维度消融，但真实生物数据仅验证了一个心脏图谱数据集。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨清晰，命题与局限讨论坦诚克制，附录细节与超参记录完整。
- 价值: ⭐⭐⭐⭐☆ 对单细胞组学及广义计数科学数据的原生生成建模与长尾稀有样本推理时引导具有很高的参考与复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Neural Petri flows for chemical reactions](neural_petri_flows_for_chemical_reactions.md)
- [\[ICML 2026\] CountsDiff: A Diffusion Model on the Natural Numbers for Generation and Imputation of Count-Based Data](../../ICML2026/computational_biology/countsdiff_a_diffusion_model_on_the_natural_numbers_for_generation_and_imputatio.md)
- [\[NeurIPS 2025\] Beyond Chemical QA: Evaluating LLM's Chemical Reasoning with Modular Chemical Operations](../../NeurIPS2025/computational_biology/beyond_chemical_qa_evaluating_llms_chemical_reasoning_with_modular_chemical_oper.md)
- [\[CVPR 2026\] Hyperbolic Busemann Neural Networks](../../CVPR2026/computational_biology/hyperbolic_busemann_neural_networks.md)
- [\[AAAI 2027\] MolREA: Reaction-Effect Augmented Molecular Representation Learning for Property Prediction](../../AAAI2027/computational_biology/molrea_reaction-effect_augmented_molecular_representation_learning_for_property_.md)

</div>

<!-- RELATED:END -->
