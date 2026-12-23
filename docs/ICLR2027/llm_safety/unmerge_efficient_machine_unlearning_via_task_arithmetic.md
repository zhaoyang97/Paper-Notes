---
title: >-
  [论文解读] Unmerge: Efficient Machine Unlearning via Task Arithmetic
description: >-
  [ICLR 2027][安全][机器遗忘] 本文将近似机器遗忘重构为模型合并的逆问题，通过前向激活构建遗忘与保留子空间基，在低秩投影空间内无梯度地求解并减去遗忘任务向量，在 ResNet-50、ViT-S/16 及 Llama-3.2-3B 上以极低耗时实现更优的遗忘-保留权衡与表征保真度。 在隐私法规（如 GDPR 被遗忘…
tags:
  - "ICLR 2027"
  - "安全"
  - "机器遗忘"
  - "任务算术"
  - "激活子空间"
  - "模型合并逆问题"
  - "无梯度权重编辑"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unmerge: Efficient Machine Unlearning via Task Arithmetic

**会议**: ICLR 2027  
**arXiv**: [2609.38895](https://arxiv.org/abs/2609.38895)  
**OpenReview**: [https://openreview.net/forum?id=i7Qt8F1GO0](https://openreview.net/forum?id=i7Qt8F1GO0)  
**领域**: LLM 安全  
**关键词**: 机器遗忘, 任务算术, 激活子空间, 模型合并逆问题, 无梯度权重编辑  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/](https://papernotes.org/ICLR2027/llm_safety/unmerge_efficient_machine_unlearning_via_task_arithmetic/)  

## 一句话总结
本文将近似机器遗忘重构为模型合并的逆问题，通过前向激活构建遗忘与保留子空间基，在低秩投影空间内无梯度地求解并减去遗忘任务向量，在 ResNet-50、ViT-S/16 及 Llama-3.2-3B 上以极低耗时实现更优的遗忘-保留权衡与表征保真度。

## 研究背景与动机
在隐私法规（如 GDPR 被遗忘权）、版权保护以及大模型安全治理的推动下，机器遗忘需要从已训练模型中高效清除特定概念或数据子集的影响，而无需承担从头重训的高昂代价。当前主流近似遗忘方法——包括梯度上升类（NegGrad+、SCRUB）、随机重标类（Random Label）、师生蒸馏类以及显著性/Fisher 阻尼类（SalUn、SSD）——本质上都依赖在训练数据上反向传播遗忘损失来重塑权重，并通过繁琐的超参数调节在遗忘彻底度与保留集性能之间艰难妥协。

这种基于标量损失的梯度微调范式面临三重根深蒂固的瓶颈：首先是脆弱性，梯度上升与重标训练极易在多跑一个 epoch 时从遗忘不足滑向灾难性崩溃，且对每个任务都需反复调参；其次是纠缠盲视，标量损失无法表达遗忘知识与保留知识在网络内部共享特征的几何结构，导致在二者高度重叠时必然误伤保留集；最后是不透明性，现有方法只输出准确率或成员推理攻击分数，既无法定位遗忘实际发生在哪些层，也无法在修改权重前判断一个遗忘请求是否具备可分离性。

本文跳出数据梯度微调框架，将视角转向任务算术与无数据模型合并：如果把在完整训练集（保留集加遗忘集）上微调得到的权重增量视作一个已合并的任务向量，那么机器遗忘就是它的逆操作——在激活子空间中识别出其中的遗忘分量并将其减去。**核心 idea：利用每层遗忘激活的低秩结构将遗忘任务向量参数化为低秩投影，通过逐层凸二次目标显式匹配遗忘子空间、软惩罚向保留子空间的泄漏并约束更新幅度，实现优化阶段完全无梯度且可逐层诊断的「反合并」遗忘算法 Unmerge。**

## 方法详解

### 整体框架
Unmerge 将近似遗忘拆解为三个阶段，整个过程仅需一次（CAV 模式下对保留集两次）前向传播收集激活统计量，优化阶段完全不接触训练样本、不计算数据梯度。首先，算法计算微调权重与初始权重的差值作为已合并任务向量，并在目标层提取遗忘集与保留集的输入激活来构建正交子空间基及基重叠矩阵；接着，利用逐层低秩参数化将原目标归约为仅含 $mk$ 参数的严格凸二次问题，在投影空间内以固定步数 Adam 求解（或使用闭式解）遗忘任务向量；最后，结合由逐层几何诊断确定的深层范围与缩放系数，从微调权重中直接减去该遗忘分量得到遗忘后模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：微调权重与初始权重<br/>遗忘集与保留集前向激活"] --> B["低秩遗忘任务向量与双模式子空间基<br/>构建 PCA / CAV 遗忘基与保留基"]
    B --> C["反合并逐层凸二次目标<br/>匹配遗忘、抑制保留泄漏、约束幅度"]
    C --> D["固定预算早停求解与深层选择性更新<br/>投影空间求解并按缩放系数减去遗忘向量"]
    B -.-> E["逐层几何与前置可分性诊断<br/>输出重叠度曲线、任务向量幅值与得分 S"]
    E -.-> D
    D --> F["输出：遗忘后模型权重"]
```

### 关键设计

**1. 低秩遗忘任务向量与双模式子空间基：精准锚定遗忘信号并抑制共享方差**

根据输入子空间性质，神经网络每一层的任务向量行空间近似由该层训练时的输入激活张成，且深层遗忘激活的特征谱衰减极快。直接优化完整权重尺寸的遗忘任务向量不仅参数量庞大（$md_l$），还容易向遗忘子空间之外的保留方向扩散。因此，Unmerge 将第 $l$ 层的遗忘任务向量参数化为低秩形式 $\boldsymbol{\tau}_{\mathcal{F}}^l = \boldsymbol{B}^l (\boldsymbol{Q}_{\mathcal{F}}^l)^{\top}$，其中 $\boldsymbol{Q}_{\mathcal{F}}^l \in \mathbb{R}^{d_l \times k}$ 为正交遗忘基，仅学习小尺寸系数矩阵 $\boldsymbol{B}^l \in \mathbb{R}^{m \times k}$。理论引理表明，该低秩近似的残差受限于遗忘激活二阶矩的尾部特征值之和，从而在保留主要遗忘信号的同时天然限制了对保留方向的扰动边界。

在子空间基的构造上，保留基 $\boldsymbol{Q}_{\mathcal{R}}^l$ 统一由中心化保留激活协方差的前 $k$ 个特征向量（PCA）构成；而遗忘基 $\boldsymbol{Q}_{\mathcal{F}}^l$ 提供无监督与判别式两种构造方式。PCA 模式直接取遗忘激活的前 $k$ 个主方向，速度快且无需标签，但容易吸收与保留集共享的通用方差；为此，论文引入基于概念激活向量（CAV）的判别式遗忘基，在中心化坐标下将遗忘激活按 $k$-means 聚类（CAV-KMeans）或按类别标签划分（CAV-Class），逐簇对保留集激活池拟合岭回归线性探针并正交化。这种判别式基能主动剥离通用视觉方差，在从头训练（$\boldsymbol{W}_0$）等深层任务向量幅值较大的困难场景中显著降低遗忘与保留子空间的重叠度。

**2. 反合并逐层凸二次目标：在激活空间显式权衡遗忘泄漏与保留损伤**

已有任务算术遗忘方法（如 NegTV、NegMerge）直接减去在遗忘集上微调得到的任务向量，却忽略了遗忘方向与保留方向的重叠，导致保留集性能迅速塌陷。Unmerge 将无数据模型合并的交叉干扰思想反向应用于分解：要求剩余任务向量 $\boldsymbol{\tau}_{\mathcal{R}}^l = \boldsymbol{\tau}_{\mathrm{m}}^l - \boldsymbol{\tau}_{\mathcal{F}}^l$ 在遗忘子空间内的投影尽可能小，同时要求减去的遗忘向量 $\boldsymbol{\tau}_{\mathcal{F}}^l$ 在保留子空间内的投影尽可能小，并加入幅度正则项防止尾部方向过度扩张。借助正交基的保范性质与基重叠矩阵 $\boldsymbol{C}^l = (\boldsymbol{Q}_{\mathcal{F}}^l)^{\top}\boldsymbol{Q}_{\mathcal{R}}^l \in \mathbb{R}^{k \times k}$，第 $l$ 层的优化目标简化为关于 $\boldsymbol{B}^l$ 的严格凸二次函数：

$$\min_{\boldsymbol{B}^l} \left\| \boldsymbol{\tau}_{\mathrm{m}}^l \boldsymbol{Q}_{\mathcal{F}}^l - \boldsymbol{B}^l \right\|_F^2 + \lambda \left\| \boldsymbol{B}^l \boldsymbol{C}^l \right\|_F^2 + \gamma \left\| \boldsymbol{B}^l \right\|_F^2$$

论文在激活空间中证明，该目标的三项分别对应遗忘泄漏的主导项（$\nu_1$ 加权）、保留损伤的主导项（$\mu_1$ 加权）以及保留损伤的尾部保护项（$\mu_{k+1}$ 加权）。其闭式解为 $\boldsymbol{B}^{l\star} = \boldsymbol{\tau}_{\mathrm{m}}^l \boldsymbol{Q}_{\mathcal{F}}^l ((1+\gamma)\boldsymbol{I} + \lambda \boldsymbol{C}^l (\boldsymbol{C}^l)^{\top})^{-1}$，从主角度余弦 $\sigma_i$ 的视角看，该解相当于一个软滤波器：对遗忘私有方向（$\sigma_i \approx 0$）保持 $1/(1+\gamma)$ 的增益，而对与保留集共享的方向（$\sigma_i \approx 1$）按 $1/(1+\gamma+\lambda \sigma_i^2)$ 予以衰减。与硬正交投影（如 Kodge et al.）一刀切丢弃共享分量不同，这种软权衡能在高度纠缠的子空间中精细平衡遗忘与保留。

**3. 固定预算早停求解与深层选择性更新：利用隐式稀疏正则与层级局部性**

尽管上述目标存在闭式解，论文在视觉主实验中发现，对于重叠度高的 PCA 基，直接套用闭式解在较大 $\lambda$ 下会过度收缩遗忘向量。因此，算法在 Phase 2 从纯投影 $\boldsymbol{B}_0^l = \boldsymbol{\tau}_{\mathrm{m}}^l \boldsymbol{Q}_{\mathcal{F}}^l$ 出发，执行固定预算的 $T=100$ 步 Adam（学习率 $10^{-3}$，耗时不足 1 秒）。由于 Adam 的归一化步长使每个元素移动幅度不超过 $\delta = \text{lr} \times T = 0.1$，早停迭代近似等价于 $\boldsymbol{B}_\delta^l = \boldsymbol{B}^{l\star} + S_\delta(\boldsymbol{B}_0^l - \boldsymbol{B}^{l\star})$（$S_\delta$ 为逐元素软阈值）：对低重叠的 CAV 基它几乎与闭式解重合，而对 PCA 基它保留了少量高幅值输出单元上的稀疏投影残差，成为跨所有初始化和基模式均有效的统一估计器。

在 Phase 3 应用权重更新 $\boldsymbol{W}_{\mathrm{UL}}^l = \boldsymbol{W}_{\mathrm{FT}}^l - \alpha \boldsymbol{\tau}_{\mathcal{F}}^l$ 时，Unmerge 引入 `skip-layers` 机制，仅编辑网络深层卷积或线性层（例如在 ResNet-50 中跳过前 35–45 层卷积，在 ViT-S/16 中跳过前 32–40 层线性层）。这是因为浅层主要编码边缘和纹理等通用特征，其保留损伤常数 $\mu_1$ 与子空间重叠度极高（0.8–1.0），在浅层强行遗忘只会大量损伤保留集；而在深层语义区域重叠度大幅下降，局部编辑既能彻底消除遗忘类预测，又比全层编辑提升 2–5 个百分点的保留与测试准确率。

**4. 逐层几何与前置可分性诊断：在修改权重前预判超参配置与方法边界**

与黑盒梯度微调不同，Unmerge 在第一阶段产生的基与任务向量本身就是方法无关的逐层诊断工具：逐层重叠度 $\mathrm{mean}_i \|\boldsymbol{P}_{\mathcal{R}}^l \boldsymbol{q}_i\|$ 的拐点（如 ResNet-50 的 `layer3` 到 `layer4` 过渡处）直接指示 `skip-layers` 的截断深度，深层合并任务向量范数 $\|\boldsymbol{\tau}_{\mathrm{m}}^l\|_F$ 决定缩放系数 $\alpha$ 的量级（两者大致成反比，且实际部署时 $\alpha$ 可在不依赖重训模型和测试集的情况下，仅凭遗忘集准确率达到 $\le 1\%$ 的最小网格点做线搜索确定）。

此外，算法在编辑权重前即可计算前置可分性得分：

$$S = \mathrm{fvar} \cdot (1 - \mathrm{overlap})$$

其中 $\mathrm{fvar}$ 为遗忘基捕获的遗忘激活方差占比，$\mathrm{overlap}$ 为遗忘基与保留基的平均逐方向重叠度。为消除跨数据集与不同基的尺度差异，可用相对比值 $S_{\text{task}}/S_{\text{rand}}$（与同规模随机子集对照）进行校准。当遗忘请求属于概念级（如整类或语义组）时，该比值显著大于 1（CIFAR-100 上达 2.4–2.5）；而当请求是随机样本子集时，比值回落至 1，提前预警该请求缺乏可分离激活子空间、超出子空间编辑的适用边界。

### 损失函数 / 训练策略
Unmerge 在遗忘阶段不进行任何样本级反向传播，所有超参在首个任务（CIFAR-100 的 Trees、TinyImageNet 的 Dogs & Cats）上按初始化模式调定后迁移至其余任务。主要配置如下：Phase 2 固定使用 $T=100$ 步 Adam（学习率 $10^{-3}$），预训练初始化 $\boldsymbol{W}_{\mathrm{PT}}$ 下一般取 $\lambda \in \{5, 20\}$、$\gamma=0.5$、$\alpha \in [1.3, 2.5]$；从头训练初始化 $\boldsymbol{W}_0$ 下由于深层 $\|\boldsymbol{\tau}_{\mathrm{m}}\|$ 增大约 1.5–2 倍，取更强的保留惩罚 $\lambda=50$、$\gamma=0.5$ 和更小的 $\alpha \in [0.5, 1.3]$。秩 $k$ 在 CAV 模式下取 16（CAV-Class 自动等于遗忘类别数），PCA 模式下取 64 或 128。仅编辑卷积层和线性层权重，BatchNorm/LayerNorm 统计量保持微调模型原值不变；当缺少预训练起点 $\boldsymbol{W}_{\mathrm{PT}}$ 时，令 $\boldsymbol{W}_{\mathrm{init}}=\boldsymbol{0}$ 可作为安全回退，但绝不能替换为不匹配的预训练权重。

## 实验关键数据

### 主实验
实验在 CIFAR-100（3 个 5 类超类均值）、TinyImageNet（Dogs & Cats 及 Arthropods 两个 10 类语义组）上的 ResNet-50，以及 CIFAR-100（Trees）上的 ViT-S/16 进行评估，并在 Llama-3.2-3B-Instruct（TOFU forget10）上开展初步验证。核心综合指标为与重训模型 $\boldsymbol{W}_{\mathrm{RT}}$ 对齐的拔河得分 $\mathrm{ToW} = (1-|\mathrm{Acc}_{\mathcal{F}}-\mathrm{Acc}_{\mathcal{F}}^{\text{RT}}|)(1-|\mathrm{Acc}_{\mathcal{R}}-\mathrm{Acc}_{\mathcal{R}}^{\text{RT}}|)(1-|\mathrm{Acc}_{\text{test}}-\mathrm{Acc}_{\text{test}}^{\text{RT}}|)$（最高为 1），同时评估倒数第二层特征分布相对差距（Entanglement Gap，越低越接近重训）和 9 项成员推理攻击（MIA）与重训的平均绝对差距。

| 数据集 / 模型（初始化） | 方法 | Forget Acc ↓ | Retain Acc ↑ | Test Acc ↑ | ToW ↑ | 耗时 ↓ |
|---|---|---|---|---|---|---|
| CIFAR-100 / ResNet-50 ($\boldsymbol{W}_{\mathrm{PT}}$) | $\boldsymbol{W}_{\mathrm{RT}}$ (重训) | 0.00 | 99.98 | 80.52 | 1.0000 | - |
| | NegGrad+ | 0.31 | 96.64 | 73.82 | 0.8992 | 23s |
| | Random Label | 9.24 | 99.94 | 80.31 | 0.9053 | 110s |
| | SalUn | 6.12 | 99.94 | 80.52 | 0.9365 | 112s |
| | NegMerge | 3.43 | 95.83 | 73.52 | 0.8604 | 11s |
| | Kodge et al. | 0.32 | 99.39 | 77.62 | 0.9622 | 8s |
| | **Unmerge-PCA** | **0.11** | **99.80** | **79.31** | **0.9851** | **8s** |
| | Unmerge-CAV-KMeans | 0.08 | 99.63 | 78.33 | 0.9739 | 26s |
| CIFAR-100 / ResNet-50 ($\boldsymbol{W}_0$) | $\boldsymbol{W}_{\mathrm{RT}}$ (重训) | 0.00 | 99.97 | 72.47 | 1.0000 | - |
| | NegGrad+ | 4.53 | 96.89 | 67.54 | 0.8798 | 23s |
| | SalUn | 3.92 | 99.95 | 74.18 | 0.9443 | 113s |
| | Kodge et al. | 0.87 | 98.35 | 69.19 | 0.9435 | 8s |
| | Unmerge-CAV-KMeans | 0.41 | 99.70 | 71.79 | 0.9865 | 21s |
| | **Unmerge-CAV-Class** | **0.43** | **99.85** | **72.66** | **0.9909** | **18s** |
| TinyImageNet Dogs & Cats / ResNet-50 ($\boldsymbol{W}_{\mathrm{PT}}$) | $\boldsymbol{W}_{\mathrm{RT}}$ (重训) | 0.00 | 99.98 | 74.46 | 1.0000 | - |
| | NegGrad+ | 1.44 | 96.36 | 67.98 | 0.8883 | 93s |
| | SalUn | 15.46 | 99.98 | 74.62 | 0.8440 | 671s |
| | Kodge et al. | 1.90 | 93.30 | 63.91 | 0.8189 | 22s |
| | **Unmerge-CAV-Class** | **0.04** | **99.94** | **73.58** | **0.9904** | **99s** |
| TinyImageNet Dogs & Cats / ResNet-50 ($\boldsymbol{W}_0$) | $\boldsymbol{W}_{\mathrm{RT}}$ (重训) | 0.00 | 99.98 | 61.78 | 1.0000 | - |
| | NegGrad+ | 0.26 | 85.64 | 48.08 | 0.7373 | 101s |
| | SalUn | 8.92 | 99.97 | 61.12 | 0.9047 | 679s |
| | Kodge et al. | 17.74 | 96.39 | 54.46 | 0.7350 | 23s |
| | **Unmerge-CAV-Class** | **0.52** | **97.88** | **55.75** | **0.9152** | **84s** |
| CIFAR-100 Trees / ViT-S/16 ($\boldsymbol{W}_{\mathrm{PT}}$) | $\boldsymbol{W}_{\mathrm{RT}}$ (重训) | 0.00 | 99.97 | 86.11 | 1.0000 | - |
| | SalUn | 0.24 | 99.98 | 85.85 | 0.9949 | 474s |
| | **Unmerge-CAV-KMeans** | **0.16** | **99.94** | **86.05** | **0.9975** | **34s** |

在特征级纠缠与隐私维度上，Unmerge 的优势更加突出：CIFAR-100 Trees 上，Unmerge-CAV 与重训模型的倒数第二层特征分布平均相对差距仅 0.097–0.108（$\boldsymbol{W}_0$）和 0.254–0.315（$\boldsymbol{W}_{\mathrm{PT}}$），而 Random Label 与 SalUn 偏离高达 1.014–2.495（在 TinyImageNet 上甚至达 3.97–4.19 倍，Unmerge-CAV-Class 仅 0.062–0.082）。在 ViT-S/16 上，Unmerge-CAV-KMeans 将 MIA 差距缩小至 0.061（SalUn 为 0.109），特征纠缠差距缩小至 0.101（SalUn 为 0.743），且提速约 14 倍。在 Llama-3.2-3B-Instruct 的 TOFU forget10 初步实验中，采用去保留主方向（retain-deflated）的 PCA 遗忘基与闭式解，Unmerge 无需训练（43s）即可达到 0.131 的 Forget Quality 与 0.630 的 Model Utility（重训模型为 0.650），优于默认设置的 RMU（0.094 / 0.633，训练 70–290s）。

### 消融实验
下表展示 CIFAR-100 (Trees) 上对目标函数三项（逐项移除并重新搜索最优 $\alpha$）以及 $\boldsymbol{W}_{\mathrm{init}}$ 选择的消融结果（指标为 ToW ↑）：

| 配置（CIFAR-100 Trees, ResNet-50） | $\boldsymbol{W}_0$, PCA | $\boldsymbol{W}_0$, CAV-Class | $\boldsymbol{W}_{\mathrm{PT}}$, PCA | $\boldsymbol{W}_{\mathrm{PT}}$, CAV-Class | 说明 |
|---|---|---|---|---|---|
| 仅保留 Term 1 ($\lambda=\gamma=0$) | 0.4622 | 0.9530 | 0.4802 | 0.8089 | 等价于纯投影 $\alpha \boldsymbol{\tau}_{\mathrm{m}} \boldsymbol{Q}_{\mathcal{F}}$，PCA 下保留集崩溃 |
| Term 1 + Term 3 ($\lambda=0, \gamma=0.5$) | 0.4978 | 0.9553 | 0.8174 | 0.8600 | 均匀幅度收缩无法替代定向的保留泄漏抑制 |
| Term 1 + Term 2 ($\gamma=0$) | 0.9608 | 0.9863 | 0.9843 | 0.9294 | 几乎贡献全部增益，说明保留泄漏项是核心 |
| **完整目标（三项全含）** | **0.9609** | **0.9895** | **0.9868** | **0.9459** | 在各模式下保持最佳或并列最佳稳定性 |
| $\boldsymbol{W}_{\mathrm{init}}=\boldsymbol{0}$（重调 $\alpha$） | - | - | 0.9422 | 0.9629 | 未知预训练起点时的安全回退，CAV 表现无损 |
| 错误预训练起点（IMAGENET1K_V2） | - | - | 0.0628 | 0.4742 | 混入两套预训练权重之差，导致灾难性退化 |

### 关键发现
- **保留泄漏项（Term 2）贡献绝大部分收益**：去掉 Term 2 后，Unmerge-PCA 的 ToW 从 0.96–0.99 骤降至 0.46–0.48，因为纯投影会同步削弱共享方向；加入 Term 2 后仅用两项即可恢复至完整目标的 0.02 以内，而 Term 3 仅提供小幅尾部保护。
- **预训练与从头训练呈现清晰的基模式分化**：在 $\boldsymbol{W}_{\mathrm{PT}}$ 下深层 $\|\boldsymbol{\tau}_{\mathrm{m}}\|$ 较小，容忍度高，无监督的 Unmerge-PCA 即可领先；而在 $\boldsymbol{W}_0$ 下深层 $\|\boldsymbol{\tau}_{\mathrm{m}}\|$ 增大 1.5–2 倍，PCA 吸收的共享方差会放大保留损伤，此时判别式 CAV-Class 在所有数据集上稳定领先，且在三随机种子下标准差比 Random Label/SalUn 小 1.7–4.5 倍。
- **重标类方法存在「标签与表征分离」隐患**：Random Label 与 SalUn 虽然压低了遗忘集分类准确率，却把遗忘样本强行推向错误类别，导致倒数第二层特征与保留集高度可分，且在随机样本遗忘协议下反而让成员推理攻击准确率升至 0.84–0.88（高于重训的 0.63–0.68），相当于给遗忘样本打上了可识别标记。
- **概念级遗忘与样本级「反训练」本质不同**：在半类遗忘（Coherent）与随机子集遗忘（Random）实验中，Unmerge 会同步拉低同类保留样本准确率或在随机子集上保持近乎无操作，前置可分性得分 $S$ 准确预测了这一边界。

## 亮点与洞察
- **「模型合并的逆问题」统一视角**：将机器遗忘建模为对已合并任务向量的子空间分解，使模型合并中刻画跨任务干扰的几何工具直接转化为刻画遗忘-保留泄漏的理论框架。这种对偶视角不仅产出了无梯度算法，还让遗忘难度变得可定量测量。
- **用倒数第二层分布距离揭露伪遗忘**：论文跳出单纯的准确率与 MIA 评测，引入 MMD²、Bures-Wasserstein 与 Sliced-Wasserstein 衡量遗忘与保留特征的混合度，精准揭露了重标类方法「表面忘掉标签、底层表征仍清晰隔离」的盲区。
- **可迁移的软滤波与早停稀疏化思路**：将高维权重编辑压入 $k$ 维投影空间后，利用闭式软滤波 $1/(1+\gamma+\lambda \sigma_i^2)$ 保护共享方向、并结合固定步数 Adam 产生对高幅值输出单元的隐式软阈值选择，这一思路可直接迁移至 LoRA 合并模型的模块化能力移除与多任务冲突消解。

## 局限与展望
- **适用边界严格限于概念级遗忘**：Unmerge 依赖遗忘样本共享可分离的激活子空间，无法处理独立同分布的随机样本删除（样本级去记忆化）；虽然 $S_{\text{task}}/S_{\text{rand}}$ 能前置预警，但校准需额外对同规模随机子集做一次前向传播。
- **仍需保留集前向统计与正确的初始权重**：方法仅在优化阶段无数据，Phase 1 仍需遍历遗忘集与保留集；在 $\boldsymbol{W}_{\mathrm{PT}}$ 场景下若误用不匹配的预训练权重会彻底崩溃，且未重校准 BatchNorm/LayerNorm 与逐层编辑后的下游激活漂移。
- **LLM 规模验证与特征不可解码性仍有缺口**：作者坦承在近似遗忘模型（含 Unmerge）的冻结特征上训练线性探针仍能恢复遗忘类信息，因此其保证的是输出与特征分布逼近重训而非完全不可解码；此外，3B 语言模型实验仅覆盖单一划分且采用与视觉不同的去保留 PCA 构造与大缩放系数（$\alpha=64$），面向大模型与连续遗忘请求的自适应秩/层选择及显式求解器仍是重要后续方向。

## 相关工作与启发
- **vs 任务向量减法类（NegTV / NegMerge）**：它们先在遗忘集上梯度微调得到遗忘向量再直接（或经符号一致掩码后）相减，缺乏保留子空间约束，极易造成保留集塌陷；Unmerge 无需在遗忘集上微调，直接从前向激活构造子空间并显式惩罚保留泄漏，在各任务上 ToW 领先 0.12–0.24。
- **vs 无梯度激活子空间投影（Kodge et al., 2024）**：Kodge et al. 通过 SVD 估计子空间后对权重做硬正交投影 $\boldsymbol{P}_{\mathcal{F}}(\boldsymbol{I}-\boldsymbol{P}_{\mathcal{R}})$，直接剔除所有共享方向；Unmerge 作用在任务向量而非原始权重上，利用软滤波保留并权衡部分共享方向，并引入判别式 CAV 基，在 TinyImageNet 等高难度任务上 ToW 领先 0.17–0.35。
- **vs 显著性与重标类方法（SalUn / Random Label）**：梯度类方法耗时多出 5–14 倍且容易留下明显的特征隔离与成员推理标记，但在随机样本级遗忘中仍能通过修改保留集梯度实现样本级拟合，而 Unmerge 专注概念级遗忘并在效率、稳定性与分布保真度上全面占优。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将机器遗忘重构为无数据模型合并的逆问题，用统一的子空间几何同时解决了遗忘优化、软泄漏抑制与前置诊断。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 ResNet-50、ViT-S/16 与 3B LLM，包含准确率、特征分布、9 项 MIA、任务向量逼近度及边界反例分析，仅 LLM 规模验证尚属初步。
- 写作质量: ⭐⭐⭐⭐⭐ 理论动机清晰，实验披露极为诚实（包括早停与闭式解差异、线性探针可恢复性及随机子集失效边界）。
- 价值: ⭐⭐⭐⭐⭐ 为概念级机器遗忘提供了极快、无梯度且可解释的实用范式，其逐层重叠度与可分性诊断工具具有广泛的方法无关参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] On Fairness of Task Arithmetic: The Role of Task Vectors](../../ICLR2026/llm_safety/on_fairness_of_task_arithmetic_the_role_of_task_vectors.md)
- [\[ICLR 2027\] TRACE: Task-Aware Adaptive Self-Evolving Agentic Jailbreaking](trace_task-aware_adaptive_self-evolving_agentic_jailbreaking.md)
- [\[ICLR 2027\] Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models](is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models.md)
- [\[ICLR 2027\] Open-MMUnlearning: Unifying Methods and Evaluation for MLLM Unlearning](open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning.md)
- [\[ICLR 2027\] Defenses at Odds: Measuring and Explaining Defense Conflicts in Large Language Models](defenses_at_odds_measuring_and_explaining_defense_conflicts_in_large_language_mo.md)

</div>

<!-- RELATED:END -->
