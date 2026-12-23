---
title: >-
  [论文解读] From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows
description: >-
  [ICLR 2027][自监督学习][无监督解耦] 本文提出熵排序流（EOFlows），通过将随机 Hadamard 正交正则与噪声膨胀引入标准化流，在像素级图像尺度下实现无需预设瓶颈维度的无监督几何解耦与流形熵排序，在 CelebA 上跨随机种子稳定复现高达 154 个稀疏且可解释的特征（比调优后的 $\beta$-VAE 变体多一个数量级）。
tags:
  - "ICLR 2027"
  - "自监督学习"
  - "无监督解耦"
  - "标准化流"
  - "独立机制分析"
  - "流形熵"
  - "非线性主成分分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Core to Detail: Unsupervised Disentanglement with Entropy-Ordered Flows

**会议**: ICLR 2027  
**arXiv**: [2602.06940](https://arxiv.org/abs/2602.06940)  
**OpenReview**: [https://openreview.net/forum?id=gXi2tEYJiw](https://openreview.net/forum?id=gXi2tEYJiw)  
**领域**: 自监督/表示学习  
**关键词**: 无监督解耦, 标准化流, 独立机制分析, 流形熵, 非线性主成分分析  
**网页版**: [https://papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/](https://papernotes.org/ICLR2027/self_supervised/from_core_to_detail_unsupervised_disentanglement_with_entropy-ordered_flows/)  

## 一句话总结
本文提出熵排序流（EOFlows），通过将随机 Hadamard 正交正则与噪声膨胀引入标准化流，在像素级图像尺度下实现无需预设瓶颈维度的无监督几何解耦与流形熵排序，在 CelebA 上跨随机种子稳定复现高达 154 个稀疏且可解释的特征（比调优后的 $\beta$-VAE 变体多一个数量级）。

## 研究背景与动机
无监督地发现既具语义意义又能在不同随机种子下稳定复现的潜变量特征，是表示学习的核心难题。经典理论（Hyvärinen & Pajunen, 1999；Locatello et al., 2019）早已指出，在没有任何归纳偏置的纯无监督设定下，解耦表示是不可识别的：例如采用标准正态先验的生成模型具有旋转不变性，对潜空间做任意正交旋转都不会改变生成分布，因此数据内在的变化因子没有任何理由对齐到特定坐标轴。现有的主流无监督解耦方法大多基于 $\beta$-VAE 及其变体（如 $\beta$-TCVAE、FactorVAE、AnnealedVAE），它们依赖低维瓶颈强制压缩信息，往往在重构质量与解耦效果之间陷入两难，而且即使仔细调参，在 CelebA 等自然图像上也只能稳定发现约 10–20 个有效特征。

近年的独立机制分析（Independent Mechanism Analysis, IMA）指出，解码器雅可比矩阵的列向量几乎处处两两正交，是打破旋转对称性、实现几何解耦的关键归纳偏置——在线性情形下这恰好对应主成分分析（PCA），在非线性情形下则诱导数据空间中的正交曲线坐标系。然而，将 IMA 正则（即 Hadamard 对比项）引入标准化流（Normalizing Flows, NFs）的早期尝试（如 Principal Component Flows, PCF）受限于计算开销与高维流形过拟合，仅停留在低于 10 维的合成数据上；另一方面，现有的流形流（如 $\mathcal{M}$-flows、Rectangular Flows）或嵌套丢弃流（NDFlows）都需要在训练期显式引入重构损失并预先设定瓶颈维度或排序规则，缺乏统一的信息论依据。

本文的切入角度是让双向可逆的标准化流同时承担密度估计与几何解耦，把「解耦约束」与「维度排序」彻底解耦：**核心 idea：在噪声膨胀后的图像数据上，用单列随机雅可比-向量积（JVP）高效估计 Hadamard 正交正则项，训练具备可学习 $D \times D$ 混合层的全连接标准化流，并在训练后依据各潜维度的 1 维流形熵（manifold entropy）从「核心」到「细节」排序，从而在不引入重构损失的前提下，使双射流成为 PCA 的非线性推广并支持推理期动态调节瓶颈维度。**

## 方法详解

### 整体框架
EOFlows 基于双射标准化流，学习数据空间 $\bar{\bm{x}} \in \mathbb{R}^D$ 与标准正态潜空间 $\bar{\bm{z}} \in \mathbb{R}^D$ 之间的可逆映射 $\bar{\bm{z}} = \bar{\bm{f}}(\bar{\bm{x}})$ 和 $\bar{\bm{x}} = \bar{\bm{g}}(\bar{\bm{z}}) = \bar{\bm{f}}^{-1}(\bar{\bm{z}})$。训练时，每张输入图像先施加各向同性高斯噪声膨胀以防止流形过拟合，再通过含可学习 QLU 混合矩阵的耦合流完成编码与最大似然估计，同时通过单列随机 JVP 在解码方向施加 Hadamard 正交正则，迫使解码器诱导的曲线坐标系几乎处处正交。训练完成后，无需任何重构损失或重训练，直接计算每个潜维度的流形熵 $H_i$ 进行降序排列，并在推理期任意截断前 $C$ 个高熵「核心」维度（将后 $D-C$ 个「细节」维度置零），即可实现类似自编码器的压缩、去噪与可控生成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["干净图像 x"] --> B["噪声膨胀与反过拟合<br/>每步重采样 σ_ε 高斯噪声"]
    B --> C["可学习 QLU 混合耦合流<br/>12 层仿射耦合 + W=QLU 混合"]
    C --> D["随机 Hadamard 正交正则<br/>MLE + 单列 JVP 估计正交间隙"]
    D -->|训练完成| E["流形熵排序与推理期动态瓶颈<br/>按 H_i 降序排列并截断前 C 维"]
    E --> F["解耦特征、压缩重构与去噪输出"]
```

### 关键设计

**1. 噪声膨胀与反过拟合：消除双射流的流形塌缩与训练记忆**

自然图像通常分布在低维流形上，而有限训练集本质上是一个零维点集；对于双射标准化流，最大似然目标会激励模型在垂直于流形的方向无限收缩体积或直接记忆训练样本，导致似然发散与训练崩溃。为此，EOFlows 在每个训练步对输入图像重新采样各向同性高斯噪声 $\bar{\bm{x}}_{\bm{\epsilon}} = \bar{\bm{x}} + \sigma_{\bm{\epsilon}} \bm{\epsilon}$（主实验取 $\sigma_{\bm{\epsilon}} = 0.05$），将训练目标转化为拟合训练集的高斯核密度估计 $\frac{1}{N}\sum_n \mathcal{N}(\bar{\bm{x}}_n, \sigma_{\bm{\epsilon}}^2 \bm{I}_D)$，从而使真实密度光滑且有界。

与依赖卷积等空间局部偏置来防止过拟合的做法不同，各向同性噪声对数据空间的任意正交旋转保持不变，不预设像素邻域结构。同时，噪声方差自然在流形熵谱中形成一个明确的下界 $H_{\sigma_{\bm{\epsilon}}} = \frac{1}{2}\log(2\pi e\,\sigma_{\bm{\epsilon}}^2)$：高于该噪声底线的坐标携带真实数据信号，落入噪声底线的坐标则变为垂直于数据流形的直线噪声维度，可在推理期通过零截断轻松剥离。

**2. 可学习 QLU 混合耦合流：赋予模型自由旋转潜基的能力**

最大似然目标对潜空间的旋转完全不敏感，但 Hadamard 正交正则却依赖潜空间坐标基的选择。普通的 Real NVP / GLOW 仿射耦合层每次只对一半维度做条件逐元素变换，若层间仅使用固定随机置换或冻结混合矩阵，正则项就无法将表示旋转到使雅可比列正交的坐标系，不同随机种子只能收敛到各自局部折中。因此，EOFlows 在 12 个全连接仿射耦合块（两层 1024 宽 MLP）之间及末尾共插入 12 个可学习的稠密 $D \times D$ 线性混合层，并且故意不引入卷积层，确保所有局部稀疏特征都源自数据分布本身而非卷积偏置。

为了避免每步计算稠密矩阵的行列式与求逆，同时避开对随机正交矩阵直接做 LU 分解带来的病态条件数问题，作者将每个混合矩阵参数化为 $W = QLU$：其中 $Q$ 为固定不变的随机正交矩阵，$L$ 为单位对角下三角矩阵，$U$ 为对角元取 $\exp(s_i)$ 的上三角矩阵，且 $L, U$ 均初始化为单位阵。这样对数行列式直接等于 $\sum_i s_i$，逆变换只需两次三角求解，兼具良好条件数与双向高效性。

**3. 随机 Hadamard 正交正则：让 IMA 在图像维度下可计算且可证明退化为 PCA**

要使解码器 $\bar{\bm{g}}(\bar{\bm{z}})$ 诱导的曲线坐标系几乎处处正交，等价于要求其雅可比矩阵 $\bar{\bm{J}}(\bar{\bm{z}}) = \partial \bar{\bm{g}} / \partial \bar{\bm{z}}$ 的列向量两两正交。依据 Hadamard 不等式 $|\bm{A}| \le \prod_{i=1}^D \|\bm{A}_i\|_2$（当且仅当列两两正交时取等号），EOFlows 在负对数似然损失 $\bar{\mathcal{L}}_{\text{ML}}$ 之外加入软正交正则项：

$$\bar{\mathcal{L}}_{\text{EO}}(\bar{\bm{x}}) = \bar{\mathcal{L}}_{\text{ML}}(\bar{\bm{x}}) + \bar{\lambda}\cdot\bar{\mathcal{L}}_{\text{H}}(\bar{\bm{x}}), \qquad \bar{\mathcal{L}}_{\text{H}}(\bar{\bm{x}}) = \sum_{i=1}^D \log \big\|\bar{\bm{J}}_i(\bar{\bm{f}}(\bar{\bm{x}}))\big\|_2 - \log \big|\bar{\bm{J}}(\bar{\bm{f}}(\bar{\bm{x}}))\big| \ge 0$$

精确计算 $\bar{\mathcal{L}}_{\text{H}}$ 需要对每个样本求全部 $D$ 列雅可比向量，在 $D=2352$ 或 $12288$ 时完全不可行。作者注意到对数行列式项已由最大似然前向免费给出，而列范数之和可通过对批内每个样本 $j$ 均匀随机抽取单个列索引 $i_j \sim \mathcal{U}\{1,\dots,D\}$、调用一次前向模式自动微分 $\texttt{jvp}(\bar{\bm{g}}, \bar{\bm{z}}^j, \hat{\bm{e}}_{i_j})$ 来构造无偏估计量 $\widehat{\mathcal{L}}_{\text{H}} = \frac{1}{B}\sum_{j=1}^B (D \log \|\bar{\bm{J}}_{i_j}(\bar{\bm{z}}^j)\|_2 - \log |\bar{\bm{J}}(\bar{\bm{z}}^j)|)$。该估计对任意批大小 $B$ 严格无偏，单步训练耗时仅为普通流的 $2.5\times$（全连接模型）或 $4.2\times$（卷积模型）。理论上，作者在附录 C 中证明：当解码器退化为仿射映射 $\bar{\bm{g}}(\bar{\bm{z}}) = A\bar{\bm{z}} + b$ 时，对任意 $\bar{\lambda}>0$，$\bar{\mathcal{L}}_{\text{EO}}$ 的全局最优解精确等价于 PCA（仅差置换与符号翻转），且目标函数对数据空间的正交基变换严格等变。

**4. 流形熵排序与推理期动态瓶颈：无需重构损失的非线性压缩与去噪**

当解码器雅可比近似正交时，模型的总熵可近似分解为各 1 维坐标曲线 $\mathcal{U}_i$ 的流形熵之和，即 $H(q) = \sum_{i=1}^D H_i - \mathcal{I}$，其中交叉冗余项 $\mathcal{I} = \mathbb{E}[\bar{\mathcal{L}}_{\text{H}}]$ 已被正则项压得很小。每个潜维度 $i$ 的流形熵定义为：

$$H_i = \mathbb{E}_{\bar{\bm{z}} \sim p(\bar{\bm{z}})}\!\left[\frac{1}{2}(1 + \log 2\pi) + \log \big\|\bar{\bm{J}}_i(\bar{\bm{z}})\big\|_2\right]$$

这与 PCA 按特征值（解释方差）排序完全类比（在线性情形下二者严格等价）。训练结束后，只需按 $H_i$ 从大到小重排潜坐标，便自然将高熵的「核心」语义维度与低熵的「细节/噪声」维度分开。推理时任意选定阈值 $C < D$，保留前 $C$ 维编码并将后 $D-C$ 维置零再解码，即得到自适应瓶颈重构 $\widehat{\bm{x}}_{\downarrow C} = \bar{\bm{g}}([\bar{\bm{f}}_{\le C}(\bar{\bm{x}}), \mathbf{0}])$。由于垂直于数据流形的噪声坐标近似为直线且与流形正交，截断操作等价于向数据流形做近似正交投影，从而在不包含任何重构损失的前提下实现优异的压缩率-失真权衡与去噪效果。

### 损失函数 / 训练策略
- **总损失**：按样本与维度归一化的 $(\bar{\mathcal{L}}_{\text{ML}} + \bar{\lambda}\widehat{\mathcal{L}}_{\text{H}})/(BD)$，主实验默认 $\bar{\lambda}=1$（亦扫描 $\bar{\lambda} \in \{0, 0.01, 0.1, 1, 3, 10\}$）。
- **优化与架构配置**：CelebA $28\times 28\times 3$（$D=2352$）使用 12 层全连接 GLOW 耦合块 + 12 个 QLU 混合矩阵（有效参数 178M，存储 245M），批大小 512，schedule-free AdamW（学习率 $6\times 10^{-4}$，100 步 warmup），训练 300–500 epoch，使用权重平均评估；高分辨率验证（CelebA $64\times 64$，$D=12288$）采用 3 阶段 Haar 小波 + 卷积耦合 + 顶层 768 维全连接流（69.1M 参数，$\sigma_{\bm{\epsilon}}=0.1$）。

## 实验关键数据

### 主实验
在 CelebA（$28\times 28$，全连接架构，300 epoch）及 dSprites / Shapes3D（$64\times 64$，卷积架构，100 epoch）上的跨种子稳定性、正交性、像素稀疏度（ENZ：有效非零像素比例）与解耦指标对比（表 1）：

| 模型 | CelebA 稳定特征数 $\uparrow$ | CelebA 正交间隙 $\downarrow$ | CelebA 稀疏度 min/mean $\downarrow$ | CelebA TAD $\uparrow$ | dSprites MIG / DCI $\uparrow$ | Shapes3D MIG / DCI $\uparrow$ |
|------|------|------|------|------|------|------|
| **EOFlow ($\bar{\lambda}=1$)** | **121 ± 5** (500ep: **154 ± 10**) | **0.041 ± .001** | **0.03 / 0.20** | 0.72 ± .01 | 0.14 / 0.07 | 0.15 / **0.52** |
| **EOFlow ($\bar{\lambda}=0.1$)** | 25.0 ± 3.6 | 0.17 ± <.01 | 0.09 / 0.32 | **1.00 ± .01** | **0.26** / 0.19 | 0.17 / 0.41 |
| NDFlow ($\nu=1$) | 8.5 ± 1.8 | 0.29 | 0.30 / 0.40 | 0.24 ± .01 | – | – |
| NDFlow ($\nu=0.1$) | 1.7 ± 1.2 | 0.46 ± <.01 | 0.32 / 0.41 | 0.58 ± .07 | – | – |
| Plain NF ($\bar{\lambda}=0$) | 0 | 1.6 ± <.1 | 0.37 / 0.41 | 0.00 ± .00 | – | – |
| FactorVAE | 15.7 ± 1.2 | 0.38 ± .07 | 0.28 / 0.37 | 0.72 ± .12 | 0.15 / 0.14 | 0.13 / 0.14 |
| $\beta$-TCVAE | 10.3 ± 1.2 | 0.55 ± .01 | 0.33 / 0.41 | 0.44 ± .01 | **0.26 / 0.25** | 0.31 / 0.42 |
| $\beta$-VAE | 9.7 ± 2.5 | 0.50 ± .01 | 0.32 / 0.41 | 0.46 ± .03 | 0.06 / 0.06 | 0.22 / 0.25 |
| AnnealedVAE (100ep) | 5.4 ± 1.4 | 0.77 ± .05 | 0.36 / 0.43 | 0.40 ± .10 | 0.06 / 0.04 | **0.35** / 0.20 |
| Noisy PCA（线性基准） | (653 ± 9) | (0) | 0.30 / 0.47 | 0.52 | – | – |

在推理期动态瓶颈的压缩与去噪率-失真测试中（表 F.2，验证集含噪输入 $\sigma_{\bm{\epsilon}}=0.05$ 对干净目标的 MSE，$\times 10^{-3}$），从未见过重构损失的单一 EOFlow 在 $C \ge 100$ 时全面超越为每个 $C$ 单独训练的专用去噪自编码器：

| 模型 | $C=10$ | $C=20$ | $C=50$ | $C=100$ | $C=200$ | $C=500$ |
|------|------|------|------|------|------|------|
| 小型去噪 AE（9M，逐 $C$ 单独训练） | **11.95** | **7.98** | **4.76** | 3.17 | 2.02 | 1.65 |
| 大型去噪 AE（122M，逐 $C$ 单独训练） | 18.58 | 13.41 | 8.68 | 6.12 | 4.21 | 3.14 |
| **EOFlow ($\bar{\lambda}=1$，单模型推理截断)** | 14.66 | 9.40 | 4.96 | **3.00** | **1.77** | **0.99** |

### 消融实验
混合矩阵架构消融（表 G.1，CelebA 100 epoch，每组 3 个随机种子；稳定特征数按极因子余弦平方 $\ge 0.5$ 经匈牙利匹配统计）：

| 配置 | 验证集 NLL $\downarrow$ | Hadamard 间隙 $\bar{\mathcal{L}}_{\text{H}}/D \downarrow$ | $C=100$ 先验 FID $\downarrow$ | 稳定特征数（每对种子） | 说明 |
|------|------|------|------|------|------|
| `ref`（12 层可学习 QLU 混合） | **-1.291** | **0.012** | 29 | **54 / 46 / 40** (均值 46.7) | 39.0 个位于前 100 高熵核心维度 |
| `last1`（仅最后一层混合可学习） | -1.285 | 0.017 | **28** | 9 / 11 / 7 (均值 9.0) | 似然与 FID 接近，但复现性暴跌 5 倍 |
| `frozen`（全部混合矩阵冻结） | -1.262 | 0.030 | 42 | 2 / 3 / 5 (均值 3.3) | 无法自由旋转潜基，种子间难复现 |
| `nomix`（仅随机置换） | -1.251 | 0.027 | 37 | *1827 / 1828 / 1824* | 伪稳定：仅像素噪声尾复现，前 100 维仅 9.3 个 |
| `noperm`（仅耦合层） | -1.247 | 0.025 | 38 | *1834 / 1838 / 1843* | 伪稳定：贴合像素轴，前 100 维仅 4.0 个 |

### 关键发现
- **可学习混合层换来的是「复现性」而非「似然」**：仅保留最后一层可学习混合（`last1`）就能把 NLL 和 FID 追平到接近完整模型，但跨种子稳定特征数从 46.7 暴跌至 9.0；而去掉所有混合层（`nomix`/`noperm`）之所以出现 1800+ 的高匹配数，是因为恒等初始化的耦合层把后 2000 维噪声死锁在单像素轴上，前 100 个核心维度几乎无法复现。
- **正则强度 $\bar{\lambda}$ 存在明确的甜点（$\bar{\lambda}=1$）**：随着 $\bar{\lambda}$ 从 0 增至 10，正交性与坐标系线性度单调上升；验证集似然、跨种子稳定性与像素稀疏度均在 $\bar{\lambda}=1$ 达到峰值，而 $\bar{\lambda}=10$ 时随机 Hadamard 估计器的方差在梯度中占比超过似然项 4000 倍，反而损害训练与生成质量（FID 与稳定性均下降）。
- **像素稀疏性源自数据分布与正交偏置，而非架构局部性**：将 CelebA 图像的所有像素按固定随机置换打乱后训练全连接 EOFlow，再将学到的坐标逆置换回图像空间，仍能精确复现眼神、眼镜、嘴巴等仅占 3%–6% 像素的局部特征，跨种子稳定特征数（65.6 vs 63）与未打乱模型完全一致。
- **噪声膨胀水平与高分辨率扩展性**：将 $\sigma_{\bm{\epsilon}}$ 降至 0.01 或 0.002 会导致绝大多数训练发散或严重过拟合（验证集-训练集 NLL 间隙从 0.035 飙升至 0.214）；而在 $64\times 64$ CelebA（$D=12288$）上，多尺度卷积 EOFlow 同样展现出紧贴噪声 PCA 范围的熵谱（4.81 nats）、极低正交间隙（0.0079）以及比无正则流低 13.5 倍的 $C=100$ 去噪误差。

## 亮点与洞察
- **用单列前向 JVP 与极因子匹配解决 IMA 的两大工程与评估瓶颈**：用一次前向自动微分无偏估计全部 $D$ 列的 Hadamard 间隙，使 IMA 首次可扩展至 $D=12288$ 的图像维度；在评估跨种子复现性时，作者发现直接用原始雅可比余弦平方会被数据方差谱严重虚增（随机旋转的 PCA 也能“匹配”出 338 个伪稳定维），改为先取雅可比极因子再做匈牙利匹配，彻底消除了谱偏差。
- **「先学完整几何，再按流形熵事后切瓶颈」的范式转换**：传统自编码器与 $\beta$-VAE 必须在训练前赌定潜维度 $C$ 并承受重构-解耦权衡，而 EOFlows 证明双射流配合正交正则可以在没有任何重构损失的情况下自然把信号浓缩进前几百维、把噪声隔离在直线上，让瓶颈大小变成推理期随需求调节的滑块。
- **像素打乱等变实验给出强有力的科学证据**：用全连接网络在完全打乱像素的图像上依然“重新发现”眼睛、嘴巴等局部语义因子，直接说明图像中的局部稀疏结构并非卷积网络强加的幻觉，而是数据分布结合几何正交性后自然涌现的内在结构。

## 局限与展望
- **多模态拓扑失配（作者承认）**：双射标准化流很难将含多个不连通簇的数据分布（如 MNIST 多类别数字或 ImageNet 多物体类别）映射到单峰高斯先验，因为簇间空白区域需要雅可比行列式发散，这与 Hadamard 正则维持坐标系平滑正交的目标直接冲突。CelebA 因同属「人脸」单一连通流形而表现良好，但如何扩展到多类别数据仍是开放难题。
- **高 $\bar{\lambda}$ 下的估计器方差与全连接扩展瓶颈**：单列随机 JVP 在 $\bar{\lambda}=10$ 时方差过大（文中 Remark B.1 指出当 $B \ge D$ 时分层抽样可将方差降 24–380 倍，但在高维图像上 $B \ll D$ 难以直接适用）；同时，全连接 QLU 混合矩阵的参数量按 $O(D^2)$ 增长，难以直接用于 $64\times 64$ 以上分辨率，而转向卷积架构又会部分破坏像素无关的旋转等变性。
- **后续改进方向**：可探索结合条件流、混合高斯先验或连续归一化流（CNF / Flow Matching）以缓解多峰拓扑限制；或在估计器侧引入控制变量（control variates）与多列采样，降低大 $\bar{\lambda}$ 下的梯度方差。

## 相关工作与启发
- **vs $\beta$-VAE / FactorVAE / $\beta$-TCVAE**：这些注入式变分自编码器隐式利用了近似正交偏置，但受限于固定低维瓶颈与后验塌缩，在 CelebA 上仅能稳定学出 10–16 个特征；EOFlows 将正交偏置显式化并放入双射流中，无需预设瓶颈即可稳定发现 150+ 个跨种子一致的特征，同时在 dSprites / Shapes3D 基准上保持竞争力。
- **vs Principal Component Flows (PCF)**：PCF 率先将 IMA 对比项引入标准化流，但使用编码器行向量的 VJP 估计且未引入噪声膨胀与熵排序，仅验证于 $D < 10$ 的低维合成数据；EOFlows 改用与流形熵直接挂钩的解码器列向量 JVP 估计，并配合 QLU 混合层与噪声膨胀，将其推进到 $D=2352$–$12288$ 的自然图像尺度。
- **vs Nested Dropout Flows (NDFlows)**：NDFlows 通过训练期随机截断的重构损失主动强迫重要信息进入靠前维度，不仅训练易发散、在高 $C$ 处去噪饱和，且跨种子稳定特征不足 9 个；EOFlows 不含任何重构损失，仅靠局部正交正则即可让流形熵事后自然排序，在稳定性（121 vs 8.5）与全区间压缩去噪上均显著胜出。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 IMA 正交正则、单列 JVP 无偏估计、QLU 混合层、噪声膨胀与流形熵动态瓶颈有机整合，给出了 PCA 非线性推广的清晰几何与信息论图景。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 CelebA（28×28 与 64×64）、dSprites、Shapes3D、像素打乱/旋转等变检验、率-失真对比及详尽的混合层与噪声消融，评估指标（极因子稳定性、ENZ 稀疏度）设计严谨。
- 写作质量: ⭐⭐⭐⭐⭐ 理论直觉清晰，正文与附录（含线性退化为 PCA 的严格证明与极简 PyTorch 实现）结构紧凑、诚实剖析失败案例与边界条件。
- 价值: ⭐⭐⭐⭐⭐ 为无监督解耦表示学习提供了超越 $\beta$-VAE 范式的双射流新路线，其随机正交估计与事后流形熵排序思路对表示学习与流形压缩均有较高启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Disentanglement of Variations with Multimodal Generative Modeling](../../ICLR2026/self_supervised/disentanglement_of_variations_with_multimodal_generative_modeling.md)
- [\[ICLR 2026\] Maximizing Incremental Information Entropy for Contrastive Learning](../../ICLR2026/self_supervised/maximizing_incremental_information_entropy_for_contrastive_learning.md)
- [\[ICLR 2026\] ZeroSiam: An Efficient Asymmetry for Test-Time Entropy Optimization without Collapse](../../ICLR2026/self_supervised/zerosiam_an_efficient_asymmetry_for_test-time_entropy_optimization_without_colla.md)
- [\[AAAI 2026\] BCE3S: Binary Cross-Entropy Based Tripartite Synergistic Learning for Long-tailed Recognition](../../AAAI2026/self_supervised/bce3s_binary_cross-entropy_based_tripartite_synergistic_learning_for_long-tailed.md)
- [\[ECCV 2024\] Rethinking Unsupervised Outlier Detection via Multiple Thresholding](../../ECCV2024/self_supervised/rethinking_unsupervised_outlier_detection_via_multiple_thresholding.md)

</div>

<!-- RELATED:END -->
