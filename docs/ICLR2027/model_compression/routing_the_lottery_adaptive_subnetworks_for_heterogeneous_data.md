---
title: >-
  [论文解读] Routing the Lottery: Adaptive Subnetworks for Heterogeneous Data
description: >-
  [ICLR 2027][模型压缩][自适应剪枝] 本文提出自适应剪枝框架 Routing the Lottery (RTL)，从同一随机初始化权重中为不同类别、语义簇或声学环境分别提取并联合重训练多个专用稀疏子网络，在图像分类、隐式神经表示和语音增强任务上全面超越单模型及多模型 IMP 基线，且参数量较独立多模型减少近 10 倍。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "自适应剪枝"
  - "彩票假说"
  - "异质数据"
  - "上下文路由"
  - "子网络坍缩"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Routing the Lottery: Adaptive Subnetworks for Heterogeneous Data

**会议**: ICLR 2027  
**arXiv**: [2601.22141](https://arxiv.org/abs/2601.22141)  
**OpenReview**: [https://openreview.net/forum?id=L4heLJVter](https://openreview.net/forum?id=L4heLJVter)  
**领域**: 模型压缩  
**关键词**: 自适应剪枝, 彩票假说, 异质数据, 上下文路由, 子网络坍缩  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/](https://papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/)  

## 一句话总结
本文提出自适应剪枝框架 Routing the Lottery (RTL)，从同一随机初始化权重中为不同类别、语义簇或声学环境分别提取并联合重训练多个专用稀疏子网络，在图像分类、隐式神经表示和语音增强任务上全面超越单模型及多模型 IMP 基线，且参数量较独立多模型减少近 10 倍。

## 研究背景与动机
深度神经网络在参数量与推理算力上的持续膨胀，使其在资源受限或实时场景中难以部署。剪枝是压缩模型的核心手段之一，而彩票假说（Lottery Ticket Hypothesis, LTH）通过迭代幅值剪枝（Iterative Magnitude Pruning, IMP）进一步表明，大型随机初始化网络内部存在可以独立训练并达到稠密模型精度的稀疏子网络（即“中奖彩票”）。尽管后续研究在初始化、学习率回退（rewinding）以及动态稀疏训练（如 SET、RigL）方向上不断推进，几乎所有方法仍隐含同一个前提：在整个数据集上寻找并共享唯一一个全局稀疏掩码。

这一“单一通用子网络”假设与真实数据的异质性存在根本冲突。不同图像类别、语义区域或声学噪声环境所依赖的特征表示往往差异显著，强行用同一套静态稀疏拓扑压缩所有输入，会迫使异质模式在有限的非零权重上互相竞争，从而牺牲表示能力与泛化性能。另一方面，虽然混合专家模型（MoE）或条件卷积可以通过动态激活不同子结构来应对数据异质性，但它们通常需要复杂的门控路由网络、庞大的额外参数以及高昂的训练开销；而为每个数据子集独立剪枝训练多个模型虽然避免了特征冲突，却会带来成倍增长的存储成本并丢失跨子集的共享知识。

因此，本文试图仅依靠剪枝本身，在不引入任何辅助路由网络或额外参数的前提下，将模型稀疏结构与数据的内在异质性对齐。**核心 idea：将彩票假说从“单一通用彩票”扩展为“多张自适应彩票（adaptive tickets）”，在共享同一稠密主干初始化的条件下为每个数据子集提取专用二值掩码，并通过均衡批采样与掩码梯度联合重训练保持子网络专业化与参数共享，推理时仅按上下文切换掩码即可完成轻量级自适应计算。**

## 方法详解

### 整体框架
Routing the Lottery (RTL) 的目标是在共享同一套主干参数 $\theta$ 的前提下，为数据集中的 $K$ 个异质子集分别学习对应的二值稀疏掩码 $\{m_1, \dots, m_K\}$，从而在推理时依据输入所属的上下文（类别、语义簇、图像区域或声学环境）直接路由到对应的稀疏子网络 $f(x; m_k \odot \theta)$。整个流程由四个核心环节串联而成：首先将数据集按监督标签或无监督聚类划分为 $K$ 个子集；随后进入自适应彩票提取阶段，在同一随机初始化 $\theta_0$ 上对各子集迭代执行短程训练、幅值剪枝与权重回退，直至达到目标稀疏度；接着采用均衡批采样与掩码梯度更新进行联合重训练，在固定拓扑结构的同时精调各子网络权重；同时在剪枝过程中通过计算子网络间的掩码 Jaccard 相似度进行无标签坍缩诊断，避免过度稀疏导致专业化失效。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入数据集 D 与随机初始化网络 f(x; θ₀)"] --> B["数据子集划分与多掩码目标<br/>按标签或无监督聚类拆分为 K 个子集"]
    B --> C["自适应彩票提取<br/>按子集短程训练 → 幅值剪枝 → 回退至 θ₀"]
    C -->|计算成对掩码 IoU| D["子网络坍缩无标签诊断<br/>监测 IoU 陡升以确定安全稀疏度上限"]
    D -->|未达目标稀疏度且未坍缩| C
    D -->|锁定稀疏掩码集合 M| E["均衡批采样与掩码梯度联合重训练<br/>循环补齐批次 + 交错执行掩码梯度更新"]
    E --> F["上下文路由推理<br/>按子集 k 选择 f(x; mₖ ⊙ θ)"]
```

### 关键设计

**1. 数据子集划分与多掩码目标：将单一全局稀疏放宽为子集专属拓扑**

标准剪枝只寻找唯一一个二值掩码 $m^*$ 应用于全部样本，忽视了不同类别或环境对网络通道与连接的不同需求。RTL 首先将训练集 $\mathcal{D}$ 划分为 $K$ 个互斥子集 $\{\mathcal{D}_1, \dots, \mathcal{D}_K\}$，且对划分方式完全解耦：既可以直接使用有监督的类别标签、图像语义分割区域或声学场景标注，也可以通过无监督聚类自动生成（例如在 CIFAR-100 上先用 CLIP 文本编码器提取类别名称嵌入，再经 UMAP 降维和 HDBSCAN 聚成 8 个粗粒度语义簇）。

在此划分基础上，RTL 为每个子集 $\mathcal{D}_k$ 分配独立的二值掩码 $m_k \in \{0,1\}^d$，所有子网络共享同一份稠密参数张量 $\theta$，仅通过逐元素乘积激活各自的稀疏子集。优化目标定义为在所有子集上联合最小化期望损失，同时约束每个子网络的非零参数数量不超过预算 $s$：

$$\mathcal{L}_{\mathcal{M}^*} = \min_{m_k \in \mathcal{M}^*} \sum_{k=1}^{K} \mathbb{E}_{(x,y)\sim \mathcal{D}_k}\left[\ell\left(y, f(x; m_k \odot \theta)\right)\right], \quad \text{s.t. } \|m_k\|_0 \le s\ \forall k$$

这种建模方式使模型能够在不扩增主干规模的情况下，为不同数据分布分配差异化的结构容量，同时天然允许相似子集在底层共享通用权重。

**2. 自适应彩票提取：共享初始化上的子集迭代幅值剪枝与回退**

如果直接为每个子集独立随机初始化并剪枝，不仅参数量随 $K$ 线性爆炸，还会丧失跨子集的公共表示空间。为此，RTL 从同一份 Kaiming 随机初始化 $\theta_0$ 出发，将 $K$ 个掩码全部初始化为全 1 向量。在每一轮剪枝迭代中，算法按顺序遍历所有子集 $k=1,\dots,K$：先在子集 $d_k$ 上将当前网络训练 $T$ 步得到临时参数 $\theta_T^{(k)}$，随后按比例 $p$（实验中每轮固定移除 4,096 个最小幅值权重）更新对应掩码 $m_k$，最后立即将剩余活跃权重回退重置为初始值 $\theta_0$。

通过反复执行“子集短程训练—幅值剪枝—权重回退”循环直至各掩码达到目标稀疏度 $s$，RTL 能够为每个数据子集定位其专属的中奖彩票 $f(x; m_k \odot \theta_0)$。由于所有子网络都锚定在同一初始化 $\theta_0$ 的流形上，它们既能在深层针对各自任务分化出不同连接，又能在浅层自然重叠出可复用的低层滤波器，为后续单主干联合训练奠定基础。

**3. 均衡批采样与掩码梯度联合重训练：防止子网络间梯度冲突与灾难性遗忘**

提取出稀疏掩码集合 $\mathcal{M}$ 后，若直接用标准随机小批量在共享参数 $\theta$ 上训练，数据量更大的子集会主导梯度方向，且非活跃连接的更新会破坏其他子网络已经学到的特征。RTL 在联合重训练阶段首先执行均衡数据集构造：将每个子集 $d_k$ 切分为 $M_k$ 个小批量，取最大批次数 $M = \max(M_1, \dots, M_K)$，对样本较少的子集循环重复其小批量直至所有子集批次数一致，确保每个 epoch 内各子网络获得完全相同的梯度更新次数。

在参数更新时，算法按批次交错遍历所有子网络 $k=1,\dots,K$，仅用子集 $d_k$ 的数据前向计算 $f_k(\cdot; \theta_k) = f(\cdot; m_k \odot \theta)$，并在反向传播时用对应掩码 $m_k$ 屏蔽被剪掉权重的梯度：

$$\theta_k \leftarrow \theta - \eta \left(\nabla_\theta \mathcal{L}(f_k(x^k; \theta_k), y^k) \odot m_k\right)$$

掩码梯度更新严格固定了各子网络的稀疏拓扑，将参数修改限制在当前子集的活跃权重内部，有效抑制了不同子网络之间的相互干扰与特征抵消，同时在共享权重区域促进跨子集知识协同。

**4. 子网络坍缩无标签诊断：利用成对掩码相似度预警过度稀疏**

在极高稀疏度下，作者发现自适应子网络会出现一种显著的退化现象——**子网络坍缩（subnetwork collapse）**：当剪枝过于激进时，原本相互区分的各子网络被迫收敛到高度重叠的少数残余权重上，结构专业化彻底丧失，进而引发平衡准确率或重建质量断崖式下跌。为了在不依赖验证集标签的情况下监测这一临界点，本文引入成对二值掩码的 Jaccard 相似度（IoU）作为结构指标：

$$J(M_i, M_j) = \frac{|M_i \cap M_j|}{|M_i \cup M_j|}$$

通过计算每个子网络与其余所有子网络的平均 Jaccard 相似度，作者在 CIFAR-10、CIFAR-100 以及 ADE20K 隐式神经表示任务上一致观察到：掩码相似度的急剧上升总是先于或同步于性能骤降。因此，该指标可直接作为无需标签的早停信号，在子网络坍缩发生前终止剪枝，同时也为逐层分析网络内部语义对齐程度提供了量化工具。

### 损失函数 / 训练策略
- **视觉分类（CIFAR-10 / CIFAR-100）**：采用截断版 GhostNet（保留 Stem 与前 9 个 Ghost Bottleneck，约 126K 可剪枝卷积参数；BN、SE 模块与最终线性分类头保持稠密）。使用 Adam 优化器，学习率 $1\times 10^{-4}$，无权重衰减；CIFAR-10 批大小 320，CIFAR-100 批大小 256。每轮剪枝迭代包含 10 个 epoch 的剪枝与 10 个 epoch 的联合重训练，每 epoch 移除 4,096 个权重。RTL 与多模型 IMP 子网络均以均衡小批量的二分类方式训练，单模型 IMP 基线相应训练 20 个 epoch 以对齐总数据曝光量。
- **隐式神经表示（ADE20K INR）**：使用带傅里叶位置编码的 5 层 ReLU MLP（维度 $[128,34]\rightarrow[128,128]\times 3\rightarrow[3,128]$），Adam 学习率 $0.01$，每轮训练 10,000 步后剪枝 4,096 个权重并回退；对比基线在首层额外拼接类别嵌入（输入维 50），并共享相同的初始权重。
- **语音增强（DNS 2020 + TAU 2020）**：使用 5 阶段复数 STFT U-Net（时间轴步长 $(1,2)$ 下采样，预测 2 通道复数比率掩码），以加权源失真比（wSDR）为损失函数，Adam 学习率 $1\times 10^{-4}$，剪枝与重训练各 10 个 epoch。所有实验均在单张 NVIDIA H100 GPU 上完成。

## 实验关键数据

### 主实验

表 1：CIFAR-10（10 个类别子网络）与 CIFAR-100（8 个无监督语义簇子网络）在不同稀疏度下的分类性能与参数量对比。

| 数据集 | 方法 | Balanced Acc (25% / 50% / 75%) | Precision (25% / 50% / 75%) | Recall (25% / 50% / 75%) | #Params (25% / 50% / 75%) |
|--------|------|--------------------------------|-----------------------------|--------------------------|---------------------------|
| CIFAR-10 | IMP (single model) | 0.711 / 0.711 / 0.732 | **0.479** / **0.478** / **0.515** | 0.480 / 0.480 / 0.518 | 94K / 63K / 31K |
| CIFAR-10 | IMP (multiple models) | 0.712 / 0.710 / 0.760 | 0.233 / 0.222 / 0.262 | 0.701 / 0.702 / 0.766 | 944K / 629K / 314K |
| CIFAR-10 | **RTL (ours)** | **0.781** / **0.778** / **0.772** | 0.282 / 0.276 / 0.257 | **0.821** / **0.810** / **0.816** | 103K / 72K / 38K |
| CIFAR-100 | IMP (single model) | 0.722 / 0.707 / 0.742 | **0.450** / **0.463** / **0.522** | 0.420 / 0.421 / 0.463 | 94K / 63K / 31K |
| CIFAR-100 | IMP (multiple models) | 0.712 / 0.700 / 0.744 | 0.276 / 0.271 / 0.286 | 0.660 / 0.637 / 0.732 | 944K / 629K / 314K |
| CIFAR-100 | **RTL (ours)** | **0.765** / **0.751** / **0.759** | 0.298 / 0.290 / 0.289 | **0.764** / **0.729** / **0.754** | 108K / 76K / 40K |

表 2：跨模态任务验证——ADE20K 图像隐式神经表示（10 张图像平均 PSNR）与真实声学环境语音增强（3 类场景平均 SI-SNRi）。

| 任务 / 数据集 | 指标 | 方法 | 25% 稀疏度 | 50% 稀疏度 | 75% 稀疏度 | #Params (25% / 50% / 75%) |
|---------------|------|------|------------|------------|------------|---------------------------|
| INR (ADE20K) | PSNR ↑ | IMP (single model) | 15.94 | 14.72 | 12.69 | 40.5K / 27.0K / 13.5K |
| INR (ADE20K) | PSNR ↑ | **RTL (ours)** | **18.86** | **17.25** | **14.87** | 48.0K / 36.5K / 22.0K |
| Speech Enhancement | SI-SNRi ↑ | IMP (single model) | 6.885 | 6.970 | 6.967 | 28.0K / 18.6K / 9.3K |
| Speech Enhancement | SI-SNRi ↑ | IMP (multiple models) | 5.295 | 5.775 | 5.899 | 84.1K / 56.1K / 28.0K |
| Speech Enhancement | SI-SNRi ↑ | **RTL (ours)** | **7.248** | **7.178** | **6.992** | 32.0K / 22.8K / 12.3K |

### 消融实验
原论文未按模块开关设计传统消融表，而是通过“单掩码共享 vs. 独立多模型 vs. RTL 共享主干专业化”的受控对比，以及逐层掩码相似度与语义对齐分析，系统拆解了参数共享与结构分化的作用。

| 分析维度 / 配置 | 关键指标与观测数值 | 说明 |
|----------------|--------------------|------|
| 参数共享效应（CIFAR-10, 50% 稀疏度） | RTL 0.778 (72K) vs. IMP-multi 0.710 (629K) | 共享初始化与联合重训练以 1/9 参数量反超独立多模型 +6.8% Balanced Acc |
| 噪声划分鲁棒性（CIFAR-100 8 簇, 75% 稀疏度） | RTL 0.759 (40K) vs. IMP-single 0.742 (31K) | 即使文本聚类与视觉边界不完全对齐，RTL 在高稀疏度下仍保持领先 |
| 浅层 vs. 深层掩码重叠（CIFAR-10） | 浅层均值 IoU $\approx 0.86$ vs. 深层均值 IoU $\approx 0.31$ | 浅层自然共享通用边缘/纹理滤波器，深层分化出与 WordNet 语义一致的块对角结构 |
| 语义相关性（WordNet vs. 掩码 IoU） | 动物类（cat/deer）$\rho \in [0.6, 0.7]$ vs. 交通工具类 $\rho \in [0.2, 0.3]$ | 语义相近类别（cat-dog、deer-horse）保留更高掩码重叠，远缘类别独立演化 |
| 坍缩预警（ADE20K 15 区域 INR, 50% 稀疏度） | 区域 PSNR 与掩码 IoU 呈强单调相关（Spearman $\rho \approx 0.982$） | 过度剪枝（CIFAR-10 约 70–80% 以上）触发 IoU 陡升并与性能暴跌同步 |

### 关键发现
- **共享主干下的专业化显著优于独立多模型**：在 CIFAR-10/100 上，RTL 仅需比单模型 IMP 多约 10%–25% 的总非零参数（38K–108K），便在所有稀疏度下大幅超越独立多模型 IMP（314K–944K）；在语音增强任务中，多模型 IMP 甚至劣于单模型 IMP（5.295–5.899 vs. 6.885–6.970），而 RTL 在仅 12.3K 参数的 75% 稀疏度下仍以 6.992 SI-SNRi 胜出，说明共享初始化与跨子集参数复用对防止小容量模型过拟合至关重要。
- **高召回与低精确率的权衡**：在分类任务中，RTL 的 Recall 显著高于单模型 IMP（如 CIFAR-10 50% 稀疏度下 0.810 vs. 0.480），但 Precision 偏低（0.276 vs. 0.478）。这源于二分类子网络更倾向于提高对目标类别弱信号的敏感度，适合召回优先或配合下游阈值校准/集成的上下文路由场景。
- **从浅层共享到深层语义分化**：RTL 无需任何语义监督正则，就能在深层自发涌现与 WordNet 概念层级对齐的块对角掩码结构——动物类子网络（cat/dog/horse/deer）深层重叠度达 0.33–0.36，高于非相关类别的 0.27–0.31，证明自适应剪枝本身是一种结构化的表示组织机制。
- **跨模态一致性与高稀疏度韧性**：在 ADE20K INR 任务中，RTL 在 10 张测试图和 25%/50%/75% 稀疏度上无一例外全部优于单模型 IMP（平均领先 2.18–2.92 dB）；即使在 90% 极端稀疏度下，定性重建结果也仍能保持可辨识的物体边界与色彩一致性，而单模型 IMP 已严重模糊坍缩。

## 亮点与洞察
- **零额外路由参数的“轻量化 MoE”范式**：RTL 不依赖可学习的门控网络或成倍扩张的专家参数，仅靠在单一稠密权重上叠加不同二值掩码就实现了条件计算。这种设计在边缘设备或已知运行上下文（如环境传感器触发声学模式、给定分割掩码重建局部图像）的场景中具有极高的部署友好度。
- **用掩码 Jaccard 相似度实现无标签早停诊断**：论文将高稀疏度下的性能悬崖归因于“子网络坍缩”而非单纯的参数量不足，并证明成对掩码 IoU 的跃升可以无需验证集标签提前预警坍缩。这一洞察很容易迁移到多任务剪枝、持续学习子网络隔离或 MoE 专家坍缩监测中，作为通用的结构多样性健康度指标。
- **剪枝即语义组织（Pruning as Semantic Structuring）**：传统视角把剪枝视为纯压缩工具，而本文通过 WordNet 相关性分析揭示，面向异质子集的剪枝过程会自动把网络组织成“浅层共享通用特征、深层按概念聚类分化”的层级拓扑，为可解释稀疏网络和模块化架构设计提供了新思路。

## 局限与展望
- **推理阶段依赖外部上下文先验**：RTL 假设测试时已知输入所属的子集 $k$（例如类别、簇或声学环境），因此不直接适用于测试时上下文完全未知且缺乏轻量级分类器/环境检测器的通用分类场景；作者也指出这是结构效率与动态路由灵活性之间的权衡。
- **分类精确率偏低且实验主干规模较小**：在 CIFAR-10/100 上，RTL 采用按类/按簇二分类训练，虽然 Balanced Accuracy 与 Recall 突出，但 Precision 显著低于单模型基线（约 0.26–0.30 vs. 0.45–0.52），实际端到端多类部署还需结合分数校准或集成机制；此外，实验主干均为轻量级网络（126K GhostNet、5 层 MLP、小型 U-Net），尚未在 ResNet/ViT 或大语言模型规模上验证可扩展性。
- **可改进方向**：一是结合超轻量级特征路由器或无监督测试时聚类，使 RTL 摆脱对显式上下文标签的依赖；二是将成对掩码 IoU 引入训练正则项或动态早停控制器，主动抑制深层子网络坍缩，并探索结构化剪枝（如通道/块级掩码）以将理论稀疏度转化为真实硬件加速。

## 相关工作与启发
- **vs IMP / 传统彩票假说（Frankle & Carbin, 2019）**：传统 IMP 在全数据集上寻找单一通用中奖彩票，难以兼顾异质数据分布；RTL 将其拓展为共享初始化上的多掩码自适应提取与联合重训练，在略增总参数量的代价下显著提升多域/多类表示能力。
- **vs 动态稀疏训练（SET / RigL, Evci et al., 2020）**：动态稀疏训练在训练期在线剪枝并再生长连接，但最终仍只维护唯一一张全局稀疏网络；RTL 则显式保留多个面向不同数据子集的静态专用掩码，实现输入/上下文相关的拓扑切换。
- **vs Mixture-of-Experts（Switch Transformer, Fedus et al., 2022）与 CondConv**：MoE 与条件卷积通过独立专家和可学习门控实现条件计算，表达灵活但参数与路由开销大；RTL 放弃了复杂的动态门控，换取了单主干参数共享与无额外路由参数的极高紧凑度，更契合资源受限和上下文可知的边缘部署。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将彩票假说从单一通用掩码自然推广到上下文自适应多掩码，并提出“子网络坍缩”与无标签 IoU 诊断指标，立意清晰且有启发。
- 实验充分度: ⭐⭐⭐☆☆ 覆盖图像分类、无监督聚类、INR 与语音增强四个跨模态场景且细节透明，但网络规模均较小（~10K–126K 参数）且缺乏未知上下文路由的端到端多类评测。
- 写作质量: ⭐⭐⭐⭐☆ 动机阐述流畅，算法伪代码、附录架构表与可视化分析完整，仅正文中 ADE20K 25% 稀疏度 PSNR 文字引用（18.58）与表 2/表 6 数值（18.86）存在一处轻微笔误。
- 价值: ⭐⭐⭐⭐☆ 为边缘端轻量级条件计算、多任务稀疏共享及子网络坍缩监测提供了简洁可复用的方法论与结构诊断工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Adaptive Depth Lightweight RGB-T Tracking with Holistic Token Routing](../../CVPR2026/model_compression/adaptive_depth_lightweight_rgb-t_tracking_with_holistic_token_routing.md)
- [\[ICLR 2026\] A universal compression theory for lottery ticket hypothesis and neural scaling laws](../../ICLR2026/model_compression/a_universal_compression_theory_for_lottery_ticket_hypothesis_and_neural_scaling_.md)
- [\[NeurIPS 2026\] HiLoRA: Adaptive Hierarchical LoRA Routing for Training-Free Domain Generalization](../../NeurIPS2026/model_compression/hilora_adaptive_hierarchical_lora_routing_for_training-free_domain_generalizatio.md)
- [\[CVPR 2025\] PrunNet: Learning Compatible Multi-Prize Subnetworks for Asymmetric Retrieval](../../CVPR2025/model_compression/learning_compatible_multi-prize_subnetworks_for_asymmetric_retrieval.md)
- [\[ICML 2025\] Predictive Data Selection: The Data That Predicts Is the Data That Teaches](../../ICML2025/model_compression/predictive_data_selection_the_data_that_predicts_is_the_data_that_teaches.md)

</div>

<!-- RELATED:END -->
