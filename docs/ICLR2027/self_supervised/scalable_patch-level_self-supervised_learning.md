---
title: >-
  [论文解读] Scalable Patch-Level Self-Supervised Learning
description: >-
  [ICLR 2027][自监督学习][Patch 级表示学习] 本文从多视角 InfoMax 信息论目标出发，提出纯 Patch 级学生-教师自监督方法 JEM，通过跨视角 KL 对齐与全局、结构两项显式防坍塌正则，首次将纯潜空间 Patch 级 SSL 稳定扩展至 7B 参数规模，在多项分割与稠密预测基准上超越 DINOv2，并在全景分割上以 12 倍更少数据超越 DINOv3。
tags:
  - "ICLR 2027"
  - "自监督学习"
  - "Patch 级表示学习"
  - "多视角 InfoMax"
  - "视觉基础模型"
  - "稠密预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Scalable Patch-Level Self-Supervised Learning

**会议**: ICLR 2027  
**arXiv**: [2610.10013](https://arxiv.org/abs/2610.10013)  
**OpenReview**: [https://openreview.net/forum?id=BA5DBUsGbS](https://openreview.net/forum?id=BA5DBUsGbS)  
**领域**: 自监督/表示学习  
**关键词**: 自监督学习, Patch 级表示学习, 多视角 InfoMax, 视觉基础模型, 稠密预测  
**网页版**: [https://papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/](https://papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/)  

## 一句话总结
本文从多视角 InfoMax 信息论目标出发，提出纯 Patch 级学生-教师自监督方法 JEM，通过跨视角 KL 对齐与全局、结构两项显式防坍塌正则，首次将纯潜空间 Patch 级 SSL 稳定扩展至 7B 参数规模，在多项分割与稠密预测基准上超越 DINOv2，并在全景分割上以 12 倍更少数据超越 DINOv3。

## 研究背景与动机
大规模视觉自监督学习（SSL）已经成为构建通用视觉编码器的主流范式，DINOv2 与 DINOv3 等前沿模型在分类和稠密预测上均已达到甚至超过有监督预训练的水平。然而，这种性能高度依赖经验性的多目标拼装与复杂的稳定化机制：例如 DINOv2 同时组合了作用于 `[CLS]` token 的全局 DINO 损失、作用于掩码 patch 的 iBOT 损失以及 KoLeo 熵正则，并辅以 Sinkhorn-Knopp 均衡、教师温度调度和原型层冻结等技巧；DINOv3 在超大规模长程训练时甚至还需额外引入后期的 Gram 锚定（Gram anchoring）与高分辨率精调阶段，以挽救稠密特征逐渐丧失空间局部性的问题。

这种复杂性背后隐藏着一个根本张力：强视觉表示既需要跨视角的语义一致性，又必须同时避免全局分布坍塌和空间结构退化，但现有方法往往通过彼此耦合的启发式组件去“打补丁”，导致不同目标之间难以自然协同，也让人怀疑多目标拼装与全局 `[CLS]` 分支究竟是不是大规模视觉 SSL 的必要条件。如果退一步回到第一性原理，多视角假设（multi-view assumption）指出：只要每个视角都包含下游任务所需的充分信息，理想表示就应当保留不同视角之间的共享互信息。

本文正是从这一信息论原则切入，通过对多视角 InfoMax 变分下界的系统分解，将跨视角对齐与两种不同层次的防坍塌需求直接转化为可解释的损失项，彻底摒弃全局 `[CLS]` token 与启发式均衡技巧。**核心 idea：提出 JEM（Joint-Embedding Multi-view）纯 Patch 级自监督框架，在共享 Patch 网格上统一裁剪与掩码视角构造，联合优化多深度 Patch 跨视角 KL 对齐、逐位置互信息全局防坍塌正则以及跨层相似度结构防坍塌正则，实现从 300M 到 7B 参数的稳定扩展与卓越稠密表示。**

## 方法详解

### 整体框架
JEM 采用不含 `[CLS]` token 的 Vision Transformer（ViT）作为学生编码器与指数移动平均（EMA）教师编码器（配备 4 个 register token 与 Axial RoPE）。训练时，系统首先在共享 Patch 网格上从同一图像采样部分重叠、独立增强且带掩码的学生与教师视角；随后，学生与教师在多个网络深度输出离散类别分布，在所有几何重叠的可见与掩码 Patch 上计算跨视角 KL 对齐损失 $\mathcal{L}_{\text{align}}$；同时，对学生各位置分布施加全局防坍塌正则 $\mathcal{R}_{\text{global}}$ 以维持单 Patch 信息量，并在最终层施加结构防坍塌正则 $\mathcal{R}_{\text{struct}}$ 以对齐教师早中层的 Patch 间相似度几何，从而在不依赖任何后期精调阶段的情况下稳定训练至 7B 规模。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入图像"] --> B["统一多视角网格构造<br/>重叠裁剪 + 独立增强 + 掩码"]
    B --> C["ViT 学生编码器<br/>无 CLS + 4 Registers"]
    B --> D["EMA ViT 教师编码器<br/>无掩码目标视角"]
    C --> E["多深度 Patch 级跨视角对齐<br/>重叠 Patch 逐层 KL 损失"]
    D --> E
    C --> F["逐 Patch 全局防坍塌正则<br/>逐位置边际熵 - 条件熵"]
    C --> G["跨层结构防坍塌正则<br/>非线性投影匹配教师早中层相似度"]
    D --> G
    E --> H["加权总损失优化学生参数"]
    F --> H
    G --> H
```

### 关键设计

**1. 统一多视角网格构造：在共享整数 Patch 网格上融合裁剪与掩码**

现有密集 SSL 方法要么只做无掩码的重叠裁剪（并通过 RoIAlign 或插值对齐特征，容易模糊局部细节），要么像 MAE/I-JEPA 一样要求学生与教师视角完全重合而仅靠掩码制造差异。JEM 从多视角假设出发，将裁剪与掩码视为控制视角共享信息的互补手段：先从原图提取超裁剪并缩放到 Patch 尺寸的整数倍，再在同一离散 Patch 网格上按整数偏移随机截取教师视角（面积比例 $[0.32, 1.0]$）与部分重叠的学生全局/局部视角（保证至少 10% 重叠），确保重叠区域内的学生与教师 Patch 精确一一对应而无需任何插值。

在此基础上，所有学生与教师视角均施加彼此独立的色彩抖动、灰度、高斯模糊与曝光等光度增强（区别于 DINO 中教师复用学生全局增强的做法），迫使模型忽略低层像素捷径；同时对 80% 的学生视图施加掩码（全局视图采用带循环移位的多块掩码、比例 65%，局部视图采用随机掩码、比例 50%）。这种构造既自然兼容传统的完全重合掩码预测特例，又通过局部到全局的跨尺度重叠赋予 Patch 特征更强的上下文不变性。

**2. 多深度 Patch 级跨视角对齐：由多视角 InfoMax 变分下界导出的纯 Patch 对齐目标**

为了摆脱 DINOv2 中独立维护 `[CLS]` 全局头与 iBOT 掩码头的复杂配方，作者从最大化学生表示 $R$ 与教师离散目标 $T$ 的互信息 $I(R; T)$ 出发，利用 Barber-Agakov 变分下界得到 $I(R; T) \ge I(X_T; T) - \mathbb{E}[D_{\mathrm{KL}}(p(T \mid X_T) \| q(T \mid X_S))]$。其中对齐项要求学生预测分布逼近教师目标分布。JEM 将目标建模为按空间 Patch 与网络深度联合索引的 $K=4096$ 类离散分布集合，在每个受监督层（如 ViT-L 的第 8、16、24 层，ViT-g/7B 的第 10、20、30、40 层）用单一投影头直接对齐几何匹配的 Patch 对：

$$\mathcal{L}_{\text{align}}(x_S, x_T) = \frac{1}{|\mathcal{O}_S|} \sum_{\ell \in \mathcal{O}_S} D_{\text{KL}}\!\left(p(T^{(m(\ell))} \mid x_T) \,\|\, q(T^{(\ell)} \mid x_S)\right)$$

其中 $\mathcal{O}_S$ 是学生视图中与教师视图存在几何重叠的 Patch-层索引集合，$m(\ell)$ 映射到教师中对应的同一物理位置。与仅在掩码位置计算损失的 iBOT/CAPI 不同，JEM 对所有重叠的**可见与掩码 Patch** 统一计算 KL 对齐（分别赋权 $w_{\text{vis}}=0.2$、$w_{\text{msk}}=0.8$）。消融表明，包含可见 Patch 至关重要，能防止未掩码特征在训练中漂离空间对齐。

**3. 逐 Patch 全局防坍塌正则：以显式互信息最大化替代启发式均衡技巧**

由于教师参数通过学生 EMA 更新、不直接参与反向传播，变分下界中的防坍塌项 $I(X_T; T)$ 若无显式约束就会退化为零，导致所有输入映射到相同类别或均匀分布。DINO 系列依赖中心化、Sinkhorn-Knopp 均衡、非对称温度调度与原型冻结等经验技巧隐式维持熵值；JEM 则利用分解 $I(X_T; T) = \sum_{\ell=1}^L I(X_T; T^{(\ell)}) - \mathrm{TC}(T)$，直接在学生侧显式最大化每个元素的批内经验互信息，再经 EMA 传递至教师：

$$\hat{I}(\mathbf{x}; \mathbf{z}^{(\ell)}) = -\sum_{j=1}^{K}\bar{q}_j\log\bar{q}_j + \frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{K}q_j(z_i^{(\ell)})\log q_j(z_i^{(\ell)})$$

全局正则项 $\mathcal{R}_{\text{global}} = -\frac{1}{L}\sum_{\ell=1}^L \hat{I}(\mathbf{x}; \mathbf{z}^{(\ell)})$ 同时拉高批平均分布的边际熵并压低单样本的条件熵，从而使学生与教师可以共享恒定温度 $0.1$，无需任何温度调度或原型冻结。尤为关键的是，边际熵按**每个 Patch 空间位置独立计算**（等价于估计 $I(X_T; T \mid \text{Pos})$），从根源上杜绝了模型通过给不同网格坐标分配固定类别来刷高边际熵的“位置坍塌（positional collapse）”。

**4. 跨层结构防坍塌正则：借由教师早中层几何约束抑制大模型空间同质化**

仅最大化单 Patch 互信息无法抑制分解式中的总相关性冗余项 $\mathrm{TC}(T)$：当图像内所有 Patch 都编码相同的全局图像语义时，每个单 Patch 的互信息依然很高，但空间分辨能力完全丧失（作者称之为“结构坍塌”），这一现象在 1B 以上大模型长程训练中尤为剧烈。由于直接估计高维离散变量的总相关性不可行，JEM 将教师早中层（ViT-L 取 $\{0, 8, 16\}$ 层，ViT-g/7B 取 $\{0, 10, 20, 30\}$ 层，经无仿射参数的 LayerNorm）的 Patch 间余弦相似度矩阵作为输入空间依赖结构的代理目标，要求学生最终层表示 $r$ 经过可学习的 3 层非线性 MLP 投影 $g_k$（输出维度 1024）后能够重构这些成对相似度：

$$\mathcal{R}_{\text{struct}}(x_S, x_T) = \frac{1}{|\mathcal{K}||\mathcal{O}_S|(|\mathcal{O}_S|-1)} \sum_{k \in \mathcal{K}} \sum_{i \in \mathcal{O}_S} \sum_{\substack{j \in \mathcal{O}_S \\ i \neq j}} \left(\cos(g_k(r^{(i)}), g_k(r^{(j)})) - \cos(h_k^{(m(i))}, h_k^{(m(j))})\right)^2$$

与 DINOv3 在训练 100 万步后才冻结历史检查点做直接 Gram 锚定不同，JEM 的结构正则从训练第 0 步起便在全局与局部裁剪、可见与掩码 Patch 上全程生效；且相似度匹配发生在非线性投影 $g_k$ 之后，使得最终层不必生硬复刻浅层几何，而是在自由演化高层语义的同时保留可恢复细粒度空间结构的信息。

### 损失函数 / 训练策略
总损失由可见与掩码 Patch 的对齐损失以及两项正则项加权组成：

$$\mathcal{L} = w_{\text{vis}}\mathcal{L}_{\text{align}}^{\text{vis}} + w_{\text{msk}}\mathcal{L}_{\text{align}}^{\text{msk}} + w_{\text{global}}\mathcal{R}_{\text{global}} + w_{\text{struct}}\mathcal{R}_{\text{struct}}$$

其中 $w_{\text{vis}}=0.2$、$w_{\text{msk}}=0.8$，最终层权重为 $1$，中间层每层权重为 $0.25$（ViT-L）或 $0.166$（ViT-g/7B）。$w_{\text{global}}$ 在前 12.5k 步内从 $1.0$ 线性衰减至 $0.1$；$w_{\text{struct}}$ 在前 12.5k 步从 $0$ 线性预热至 $0.05$，随后在整个训练周期线性增至 $1.0$。每张图像采样 2 组视角，每组含 1 个 $256\times 256$ 全局学生视图、4 个 $112\times 112$ 局部学生视图与 1 个 $256\times 256$ 教师视图（全局/局部权重比 $0.2:0.8$）。ViT-L/g/7B 均采用 $16\times 16$ patch、AdamW 优化器、BF16/FP32 混合精度与 50k 步学习率预热；在 A140M（复现 LVD-142M 协议构建的 1.4 亿图像精选集）上训练 500k 步，全局 batch size 分别为 2048、3072、4096，ViT-g 与 ViT-7B 使用恒定学习率与固定 EMA 动量 $0.994$。

## 实验关键数据

### 主实验
所有模型均冻结骨干网络，采用统一的轻量探针评估（ImageNet-1k 用单层注意力探针 Top-1，语义分割用线性探针 mIoU，实例/全景分割用双分支轻量探针 mAP/PQ，单目深度用线性分箱探针 RMSE 越低越好）。`DINOv2*` 为作者在完全相同架构、数据与训练步数下复现的严格对照基线；`†` 表示包含高于 256px 的训练或高分辨率精调阶段。

| 模型 | 规模 | 数据集 | 训练 Tokens (T) | IN1k (Acc) | ADE (mIoU) | VOC (mIoU) | City. (mIoU) | COCO (mAP) | ADE (PQ) | COCONut (PQ) | NYU (RMSE↓) | KITTI (RMSE↓) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | ViT-L | IN-1k | 0.40 | 78.4 | 31.6 | 66.1 | 53.1 | 6.0 | 6.5 | 9.7 | 0.489 | 2.903 |
| CAPI | ViT-L | IN-1k | 2.10 | 82.9 | 31.9 | 66.0 | 50.6 | 10.7 | 12.7 | 14.7 | **0.361** | **2.604** |
| DINOv2* | ViT-L | IN-1k | 0.23 | **83.8** | 45.7 | 83.3 | 66.5 | 12.1 | 18.0 | 22.1 | 0.408 | 2.718 |
| **JEM** | **ViT-L** | **IN-1k** | **0.23** | 82.8 | **46.4** | **84.9** | **67.4** | **13.5** | **20.1** | **24.3** | 0.396 | 2.627 |
| I-JEPA | ViT-g | IN-22k | 0.12 | 78.8 | 34.2 | 73.6 | 52.4 | 6.3 | 7.4 | 10.0 | 0.471 | 2.994 |
| Franca | ViT-g | IN-22k | 1.74 | 86.0 | 45.9 | 81.9 | 67.0 | 11.9 | 13.9 | 16.4 | 0.355 | 2.505 |
| DINOv2* | ViT-g | IN-22k | 1.39 | **86.5** | 50.0 | 83.6 | 68.5 | 13.0 | 18.1 | 21.1 | **0.343** | 2.494 |
| **JEM** | **ViT-g** | **IN-22k** | **1.39** | 85.5 | **51.2** | **85.9** | **69.6** | **14.7** | **22.4** | **25.7** | 0.363 | **2.472** |
| DINOv2* | ViT-g | A140M | 1.39 | 86.9 | 50.5 | 83.6 | 69.4 | 12.7 | 18.7 | 21.4 | 0.339 | 2.455 |
| LingBot-Vision† | ViT-g | Unk.-163M | 1.86 | 86.5 | 53.6 | 85.9 | 74.1 | 15.2 | 22.2 | 25.0 | 0.287 | 2.127 |
| **JEM** | **ViT-g** | **A140M** | **1.39** | 85.6 | 52.3 | 86.1 | 71.2 | 14.7 | 22.9 | 26.1 | 0.329 | 2.324 |
| WebSSL | ViT-7B | MC-8B | 7.23 | 87.5 | 42.2 | 75.7 | 61.5 | 9.3 | 9.9 | 13.7 | 0.460 | 2.945 |
| DINOv2* | ViT-7B | A140M | 1.85 | 87.7 | 51.9 | 84.5 | 71.1 | 14.0 | 17.9 | 22.0 | 0.289 | 2.218 |
| DINOv3† | ViT-7B | LVD-1689M | 4.06 | **89.0** | **55.9** | 86.7 | **75.2** | **16.0** | 21.6 | 27.0 | **0.278** | 2.242 |
| **JEM** | **ViT-7B** | **A140M** | **1.85** | 86.9 | 54.4 | **87.1** | 73.6 | 15.6 | **23.9** | **27.3** | 0.297 | **2.125** |

### 消融实验
以下消融均采用 ViT-L 在 ImageNet-22k 上训练 250k 步，报告 ImageNet-1k 注意力探针准确率与 ADE20k 语义分割 mIoU：

| 分组 | 配置 | IN1k (Acc) | ADE20k (mIoU) | 说明 |
|---|---|---|---|---|
| 基准 | Full JEM model | 82.8 | 48.1 | 完整模型 |
| 视角构造 | w/o local crops | 81.2 | 46.2 | 去掉局部裁剪，IN1k -1.6 / ADE -1.9 |
| 视角构造 | w/o masking | 82.3 | 45.3 | 仅靠重叠裁剪仍保持强性能，ADE -2.8 |
| 视角构造 | w/o stud.-teach. shift | 82.8 | 46.6 | 视角完全重合，分类不变但分割 -1.5 |
| 视角构造 | w/o independ. aug. | 74.8 | 31.4 | 去掉独立光度增强导致像素捷径，大幅退化 |
| KL 对齐 | w/o multi-layer loss | 81.7 | 48.3 | 去掉中间层监督，IN1k -1.1，ADE 略升 0.2 |
| KL 对齐 | w/o visible-patch loss | 70.8 | 28.1 | 去掉可见 Patch 损失，ADE 暴跌 20.0 点 |
| KL 对齐 | w/o masked-patch loss | 81.3 | 46.0 | 去掉掩码 Patch 损失仅小幅下降 |
| KL 对齐 | w/o EMA | 83.0 | 47.0 | 去掉 EMA 教师仍可稳定训练（需调高全局正则） |
| 总目标 | w/o $\mathcal{L}_{\text{align}}$ | 63.1 | 22.4 | 跨视角对齐提供核心学习信号 |
| 总目标 | w/o $\mathcal{R}_{\text{global}}$ | 10.3 | 0.5 | 发生灾难性全局坍塌 |
| 总目标 | w/o $\mathcal{R}_{\text{struct}}$ | 82.3 | 48.0 | ViT-L 影响小，但 ViT-g 500k 步时导致 ADE 掉 2.7 点 |

### 关键发现
- **纯 Patch 级方法首次稳定扩展至 7B 且优势随规模扩大**：在同等数据与算力的受控对比中，JEM 在 ViT-L、ViT-g 与 ViT-7B 三个规模的所有分割指标上全面超越 DINOv2*；在更具挑战的实例与全景分割上，ViT-g 与 ViT-7B 的 PQ 领先幅度高达 +4.0 至 +6.0 点。在 7B 规模下，JEM 仅用 12 倍更少数据量（A140M vs LVD-1689M）和不到一半的训练 token（1.85T vs 4.06T），且没有任何 Gram 精调与高分辨率微调阶段，就在 VOC（87.1 vs 86.7）、ADE 全景（23.9 vs 21.6）、COCONut 全景（27.3 vs 27.0）及 KITTI 深度（2.125 vs 2.242）上超越 DINOv3 7B。
- **结构正则在大模型长程训练中决定成败**：虽然 $\mathcal{R}_{\text{struct}}$ 在 250k 步的 ViT-L 上仅带来微弱收益（ADE +0.1），但在 ViT-g（A140M，500k 步）上，去掉该正则会在 250k 步后引发显著的 Patch 空间同质化（各 Patch 到图像均值的平均 $\ell_2$ 距离持续骤降），最终导致 ADE20k mIoU 下降 2.7 点。
- **颠覆若干传统 SSL 经验直觉**：JEM 对 $\mathcal{R}_{\text{global}}$ 权重极不敏感（只要非零即在宽区间内表现接近）；更出人意料的是，掩码预测甚至 EMA 教师都不是 JEM 运转的必要前提（无掩码仍达 82.3/45.3，无 EMA 调整正则权重后达 83.0/47.0），而**独立光度增强**与**可见 Patch 对齐损失**才是防止捷径与空间漂移的真正命门。

## 亮点与洞察
- **信息论第一性原理与工程极简主义的罕见统一**：作者将 DINO 家族长期积累的诸多启发式技巧（Sinkhorn-Knopp、中心化、温度退火、原型冻结、KoLeo）全部归约到多视角 InfoMax 变分下界的对齐项与防坍塌项，用数学上透明且超参鲁棒的显式正则替代黑箱技巧，极大降低了大规模 SSL 的调参门槛。
- **精准识别并拆解 Patch 级 SSL 的三类坍塌模式**：从图像级走向 Patch 级并非简单套用原损失，本文清晰区分了全局分布坍塌、网格位置坍塌（通过逐位置计算边际熵解决）与空间结构坍塌（通过非线性投影重构教师早中层相似度解决），这套分析框架可直接迁移至视频时空 Patch、3D 点云或多模态 token 级自监督预训练。
- **整数 Patch 网格对齐避免插值失真**：将学生与教师裁剪严格对齐到同一底层 Patch 晶格，既融合了多尺度裁剪与随机掩码的互补增益，又消除了 RoIAlign/双线性插值带来的稠密监督模糊，是一个开销极低但收益显著的通用工程实践。

## 局限与展望
- **全局图像分类略逊于 DINOv2/DINOv3**：由于彻底移除 `[CLS]` token 与全局目标，JEM 在 ImageNet-1k 注意力探针上较同配置 DINOv2* 低约 0.8–1.3 个百分点（如 7B 上 86.9 vs 87.7，对比 DINOv3 为 89.0）；未来可按本文附录提出的统一视角，将 `[CLS]` token 作为目标集合 $T$ 中的额外元素纳入同一 InfoMax 框架，探索全局与稠密性能的双赢。
- **尚未探索高分辨率精调与超十亿级数据扩展**：本文 7B 模型仅在 1.4 亿图像的 A140M 上以 256px 分辨率训练 500k 步，尚未验证在 10B+ 图像与高分辨率阶段（如 512px）下的上限，也未评估在目标检测微调、视频理解或作为多模态 VLM 视觉编码器时的下游表现。
- **结构正则引入额外计算与超参选择**：$\mathcal{R}_{\text{struct}}$ 需要计算所有重叠 Patch 对的成对余弦相似度矩阵及多层 MLP 投影，在高分辨率训练时具有 $O(N^2)$ 复杂度；如何用子采样或线性复杂度近似降低其显存与计算开销，是后续向更高分辨率扩展的直接改进方向。

## 相关工作与启发
- **vs DINOv2 / DINOv3**：DINOv2 组合 `[CLS]` 全局损失、iBOT 掩码损失与 KoLeo 正则，DINOv3 进一步在 100 万步后引入历史检查点 Gram 锚定与高分辨率精调；JEM 则以单一纯 Patch 级 InfoMax 目标从头端到端训练，用显式互信息正则和非线性跨层相似度正则取而代之，在分割上全面反超 DINOv2 并在全景分割上超越 DINOv3，仅在纯分类指标上略有差距。
- **vs I-JEPA / CAPI / V-JEPA 2.1**：I-JEPA 与 CAPI 同样属于单家族潜空间 Patch 预测方法，但主要依赖完全重合视图上的掩码预测且此前未在 7B 规模验证；JEM 统一了部分重叠裁剪与掩码，并显式引入可见 Patch 对齐与结构防坍塌正则，在语义/实例/全景分割上大幅领先 I-JEPA 与 CAPI，且与 V-JEPA 2.1 的多层特征回归不同，JEM 在各监督深度独立对齐离散分布并仅借早中层几何约束最终层。
- **vs TWIST / SimDINO**：TWIST 在图像级使用类似的对齐加边际/条件熵正则，SimDINO 用编码率正则简化连续向量空间中的 DINO；JEM 将显式互信息最大化推进到 Patch 级与 7B 规模，并补充了图像级方法不存在的位置防坍塌与结构防坍塌机制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 从多视角 InfoMax 第一性原理推导出纯 Patch 级 SSL 完整配方，精准拆解位置与结构两类 Patch 级坍塌模式。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 300M/1B/7B 三档规模、9 项全局与稠密评测及严格受控的 DINOv2 复现与细致消融，结论扎实可信。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导、动机演进、方法实现与附录细节浑然一体，逻辑克制清晰，极易复现与借鉴。
- 价值: ⭐⭐⭐⭐⭐ 首次证明纯 Patch 级潜空间 SSL 可稳定扩展至 7B 并匹敌甚至超越顶级多目标基础模型，为下一代视觉预训练奠定简洁基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] ExPLoRe: Expert Patch-Level Loss Routing for Multi-Objective Masked Image Modeling](../../ECCV2026/self_supervised/explore_expert_patch-level_loss_routing_for_multi-objective_masked_image_modelin.md)
- [\[ICLR 2027\] Predictive Closure: A Set-Level Characterization of JEPA’s Feature Selection](predictive_closure_a_set-level_characterization_of_jepas_feature_selection.md)
- [\[CVPR 2026\] Franca: Nested Matryoshka Clustering for Scalable Visual Representation Learning](../../CVPR2026/self_supervised/franca_nested_matryoshka_clustering_for_scalable_visual_representation_learning.md)
- [\[NeurIPS 2025\] Self-Supervised Contrastive Learning is Approximately Supervised Contrastive Learning](../../NeurIPS2025/self_supervised/self-supervised_contrastive_learning_is_approximately_supervised_contrastive_lea.md)
- [\[ICLR 2026\] On the Alignment Between Supervised and Self-Supervised Contrastive Learning](../../ICLR2026/self_supervised/on_the_alignment_between_supervised_and_self-supervised_contrastive_learning.md)

</div>

<!-- RELATED:END -->
