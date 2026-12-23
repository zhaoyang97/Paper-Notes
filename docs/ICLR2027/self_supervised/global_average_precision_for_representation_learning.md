---
title: >-
  [论文解读] Global Average Precision for Representation Learning
description: >-
  [ICLR 2027][自监督学习][全局平均精度] 本文提出全局平均精度（gAP）的可微代理损失 gSAP，通过将整个批次的相似度矩阵展平做统一排序并结合负样本丢弃策略，在不改动编码器与训练配方的前提下直接替代 InfoNCE 与各类按查询排序损失，全面提升了跨模态对齐、自监督预训练、度量学习及含干扰查询检索中的跨查询相似度一致性与表征质量。
tags:
  - "ICLR 2027"
  - "自监督学习"
  - "全局平均精度"
  - "表示学习"
  - "排序代理损失"
  - "跨查询一致性"
  - "对比学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Global Average Precision for Representation Learning

**会议**: ICLR 2027  
**arXiv**: [2610.09863](https://arxiv.org/abs/2610.09863)  
**OpenReview**: [https://openreview.net/forum?id=AsDkLi7mAk](https://openreview.net/forum?id=AsDkLi7mAk)  
**领域**: 自监督/表示学习  
**关键词**: 全局平均精度, 表示学习, 排序代理损失, 跨查询一致性, 对比学习  
**网页版**: [https://papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/](https://papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/)  

## 一句话总结
本文提出全局平均精度（gAP）的可微代理损失 gSAP，通过将整个批次的相似度矩阵展平做统一排序并结合负样本丢弃策略，在不改动编码器与训练配方的前提下直接替代 InfoNCE 与各类按查询排序损失，全面提升了跨模态对齐、自监督预训练、度量学习及含干扰查询检索中的跨查询相似度一致性与表征质量。

## 研究背景与动机
主流信息检索指标（如 mAP、Recall@k）和表示学习损失函数（如 InfoNCE、Smooth-AP、RS@k）都在按查询（per-query）的视角下工作：它们各自评估单个查询与正样本、负样本之间的相对排序，最后对所有查询取平均。这种范式天然对「每个查询各自施加任意单调递增变换」保持不变，因此无法约束不同查询之间的相似度尺度是否可比。在真实部署中，无论是版权抄袭检测、开集动物重识别，还是依赖统一阈值判定「是否存在匹配」的检索系统，都需要单个全局阈值服务所有查询；当不同查询的正负样本相似度分布彼此错位时，即使单查询 mAP 很高，全局阈值下的精度与召回依然会大幅下滑。

全局平均精度（Global Average Precision, gAP）将所有查询-候选对合并到同一张全局列表中计算单一 AP，因而同时刻画了查询内排序质量与跨查询相似度一致性。但 gAP 长期仅停留在评测阶段，鲜少作为训练目标，背后存在两重障碍：一是排序操作本身离散不可微，传统按查询平滑代理在低温近似精确指标时会因 sigmoid 饱和而迅速失去梯度；二是 gAP 需要对整个批次内所有正负对两两比较，计算与显存开销随批次规模呈平方级增长，在 CLIP 或 MoCo 等大 batch 训练中难以直接承受。

本文发现，把整个相似度矩阵展平后做全局平滑排序，反而天然缓解了近似精度与梯度流之间的经典矛盾：每个正样本要与批次内全部相似度而非仅同行元素比较，比较总数高出数个量级，即便在极低温度下仍有充足的未饱和样本对持续贡献梯度。**核心 idea：提出 gAP 的平滑可微代理损失 gSAP，以与 InfoNCE 相同的相似度矩阵和二值正样本掩码为输入直接即插即用，并辅以丢弃最小负相似度的 negative dropping 策略消除大 batch 显存瓶颈，从而在单一统一目标下同时优化排序质量与跨查询相似度一致性。**

## 方法详解

### 整体框架
gSAP 是一个与编码器架构、输入模态和监督信号完全无关的即插即用表示学习损失。给定一个大小为 $B$ 的训练批次，单模态编码器或双塔跨模态编码器将样本映射为 $\ell_2$ 归一化的嵌入向量，通过内积构造 $B \times B$ 的成对相似度矩阵 $S^{\mathcal{B}}$，并依据任务构造对应的二值相关性矩阵 $Y^{\mathcal{B}}$（度量学习中为同类标记、跨模态对齐中为对角线图文/音文配对、自监督学习中为同一图像的两个增强视图；单模态场景去除对角线自匹配）。随后，方法将 $S^{\mathcal{B}}$ 与 $Y^{\mathcal{B}}$ 展平为一维向量，按比例丢弃最容易区分的最小负样本对，并在保留后的全局列表上计算平滑平均精度代理损失，直接反向传播更新编码器参数。由于整个方法本质上是单一损失函数的数学构造与负样本剪枝，没有复杂的多模块流水线，下面直接展开其核心设计。

### 关键设计

**1. 全局平滑平均精度代理（gSAP）：消除跨查询尺度漂移并打破低温梯度饱和**

传统的按查询平滑 AP 损失（如 Smooth-AP / mSAP）对相似度矩阵的每一行独立计算平滑 AP 再取均值，在低温极限下对每行施加任意严格单调递增变换均保持不变，因此无法感知不同查询之间正负样本分数的交错。gSAP 的改动极为简洁却直击要害：先通过行优先展平算子 $\operatorname{vec}(\cdot)$ 将相似度矩阵 $S$ 和标签矩阵 $Y$ 变为长度为 $MN$ 的一维向量，再直接在其上套用基于 sigmoid 的平滑阶跃函数 $\tilde{h}(\Delta s) = \sigma(\Delta s / \tau)$ 计算全局平滑 AP 损失：

$$\mathcal{L}_{\text{gSAP}} = 1 - \widetilde{\mathrm{AP}}\!\left(\operatorname{vec}(S), \operatorname{vec}(Y)\right), \quad \widetilde{\mathrm{P}}_i(\mathbf{s}, \mathbf{y}) = \frac{\sum_{j \in \mathcal{P}(\mathbf{y})} \sigma\!\left((s_j - s_i)/\tau\right)}{\sum_{j \in \Omega} \sigma\!\left((s_j - s_i)/\tau\right)}$$

这一改动不仅迫使所有查询的正样本相似度在全局尺度上高于所有查询的负样本相似度，还带来了意料之外的优化红利。在按查询代理中，调低温度 $\tau$ 以贴近真实阶跃函数会导致绝大多数比较对落入 sigmoid 饱和区（$|\Delta s|/\tau \ge 4$），正样本很快失去有效梯度；而在 gSAP 中，虽然未饱和比较对的「比例」与 mSAP 相近，但每个正样本参与比较的对象数量从同行 $B-2 \approx 10^3$ 暴增至全批次 $B(B-1) \approx 10^6$。在单批次过拟合实验中，当 $\tau = 10^{-4}$ 时，mSAP 平均每个正样本仅剩不到 1 个未饱和比较对从而训练停滞，而 gSAP 仍保有超过 150 个未饱和比较对，使其得以稳定工作在近乎精确近似 AP 的低温区间。

**2. 负样本丢弃策略（Negative Dropping）：在固定显存下扩展大批量训练**

展平后的全局排序使比较开销随批次内成对总数线性增长、随批次大小 $B$ 呈平方级增长，而相似度矩阵中绝大多数元素都是早已与正样本充分分离的简单负样本。gSAP 在前向计算损失前，直接按比例 $\alpha \in [0\%, 100\%)$ 剔除数值最小的那部分负样本相似度及其对应标签，同时保留全部正样本与相似度最高的困难负样本。

从 Precision-Recall 曲线的几何意义来看，丢弃高达 90% 的最小负样本仅影响曲线末端的高召回低精度尾部，几乎不改变决定排序质量的高精度区域，同时让优化注意力集中在仍在破坏全局排序边界的困难负样本上。在 SOP 上基于 DINOv3 的分析表明，即使丢弃高达 99% 甚至 99.9% 的负样本（负样本量缩小三个数量级），gAP 仍几乎不掉点；而在固定单卡显存预算下，该策略可将 batch size 从 1,000 扩大到 7,000（或在 CLIP 微调中从 2,304 扩大到 4,096），反而带来更高的最终性能。

**3. 轨道分解与理论上限分析（Ceiling & Efficiency）：定量剥离排序能力与跨查询一致性**

为了在理论上证明 gSAP 的增益来源而非停留在经验观察，作者引入了作用于相似度矩阵各行的严格单调递增变换群 $G$，定义了保持所有单查询排序不变的矩阵「轨道」（orbit）。由此将任意模型的 gAP 精确分解为理论上限与一致性效率的乘积 $\mathrm{gAP} = \mathrm{eff} \cdot C$，其中上限 $C(S, Y)$ 表示在不改变任何查询内部排序的前提下，通过最优跨行交错（借助块密度合并与概率排序原则求解）所能达到的最大 gAP，而 $\mathrm{eff} = \mathrm{gAP}/C$ 度量跨查询一致性的实现程度。

两个模型之间的 gAP 差值因此可无损拆解为「排序项」与「一致性项」之和：

$$\Delta \mathrm{gAP} = \underbrace{\overline{\mathrm{eff}}\,\Delta C}_{\text{ranking}} + \underbrace{\overline{C}\,\Delta \mathrm{eff}}_{\text{consistency}}$$

在 SOP 与 iNaturalist 上的定量分解显示，gSAP 与 mSAP、RS@k 的理论上限 $C$ 几乎持平（相差不超过 0.6），说明 gSAP 相对 mSAP 的全部 gAP 优势几乎完全来自更高的一致性效率 $\mathrm{eff}$，即在不牺牲单查询排序质量的前提下显著提升了跨查询分数可比性。

### 损失函数 / 训练策略
gSAP 直接替换既有成熟训练配方中的原损失函数，其余架构、数据增强与优化器均保持不变：
- **跨模态对齐（CLIP / CLAP）**：在 OpenCLIP 框架下对预训练 OpenAI CLIP ViT-B/32（以及 ViT-B/16、LAION-400M ViT-B/32）于 CC12M 上微调 5 个 epoch，采用 AdamW、学习率 $10^{-5}$、全局 batch size 2,304（开启 $\alpha=95\%$ 负样本丢弃时可扩至 4,096）、可学习 logit scale（初始 100）及 $\tau=10^{-3}$；音频-文本对齐在 AudioCaps 上微调 LAION-CLAP（HTS-AT + RoBERTa）10 个 epoch。
- **自监督预训练（MoCo v3 / CLMR）**：沿用 MoCo v3 官方 300-epoch ImageNet-1k 配方（ViT-S/16 与 ViT-B/16，batch size 4,096，学习率 $4\times 10^{-3}$），仅将 InfoNCE 替换为 $\tau=0.2$ 的 gSAP；音频自监督沿用 CLMR（SampleCNN，MagnaTagATune，$\tau=0.05$）。
- **度量学习与干扰查询任务**：度量学习主要微调 DINOv3 ViT-S/16（100 epochs，batch size 1,000，维度 512）并与 ResNet50 / ViT-B/16（200 epochs，batch size 4,000，$\alpha=95\%$）对比 SOTA；干扰查询任务（DISC21、Met、ILIAS、WildlifeReID-10k）默认 batch size 4,096、$\tau=0.001$、$\alpha=90\%$。

## 实验关键数据

### 主实验

以下汇总跨模态零样本图像检索（Table 1，OpenAI CLIP ViT-B/32 在 CC12M 上微调 5 epochs）与度量学习对比（Table 5，微调 DINOv3 ViT-S/16，不启用负样本丢弃）的核心结果：

| 任务 / 数据集 | 指标 | Pretrained | InfoNCE / mSAP | SigLIP / RS@k | gSAP (本文) |
|---|---|---|---|---|---|
| Flickr8k (CLIP) | gAP / mAP (t→i) / R@5 (t→i) | 31.0 / 65.0 / 79.2 | 41.3 / 71.9 / 85.5 | 43.2 / 72.5 / 86.0 | **45.1** / **73.2** / **86.7** |
| Flickr30k (CLIP) | gAP / mAP (t→i) / R@5 (t→i) | 45.3 / 68.7 / 82.9 | 56.1 / 75.1 / 87.6 | 58.5 / 76.3 / 88.5 | **59.7** / **76.6** / **88.9** |
| MS COCO (CLIP) | gAP / mAP (t→i) / R@5 (t→i) | 13.1 / 42.1 / 55.0 | 18.7 / 49.6 / 63.6 | 19.4 / 50.6 / 64.7 | **21.4** / **51.3** / **65.3** |
| SOP (DINOv3) | R@1 / mAP / gAP | — | 86.9 / 72.9 / 57.0 (mSAP) | 86.7 / 72.5 / 56.7 (RS@k) | 86.8 / **72.9** / **58.9** |
| iNaturalist (DINOv3) | R@1 / mAP / gAP | — | 81.3 / 45.4 / 27.8 (mSAP) | 81.0 / 44.5 / 26.6 (RS@k) | **81.5** / **45.5** / **31.6** |

在自监督预训练（MoCo v3，Table 4）中，仅将 InfoNCE 替换为 gSAP，ViT-S 在冻结特征的 kNN 评测上于 ID（ImageNet-1k）、OOD、10 个迁移数据集和 ImageNet-C 鲁棒性上分别提升 +2.5（68.4→70.9）、+3.9（31.5→35.4）、+4.5（61.0→65.5）和 +5.3（39.4→44.7），ViT-B 的 10 数据集线性探测迁移精度从 74.8 提升至 77.8（+3.0），且增益主要集中在细粒度数据集（如 Stanford Cars 线性探测从 49.9 跃升至 64.3）。在 4 项含大量干扰查询的任务（Table 8）中，gSAP 在 DISC21（55.9 vs 54.5）、Met（62.8 vs 58.3）、ILIAS（8.7 vs 7.4）和 WildlifeReID-10k（80.9 vs 80.2）上全部取得最高 gAP，且引入干扰查询后的相对掉点最小（如 Met 上掉点由 mSAP 的 20.1% 降至 14.0%）。

### 消融实验

下表整合了单一全局阈值评测（Table 6，在拟合类上选定单一阈值并应用到评估类）与负样本丢弃比例分析（Table M，SOP 上微调 DINOv3）的关键结果：

| 实验维度 | 配置 | 关键指标 1 | 关键指标 2 | 说明 |
|---|---|---|---|---|
| 单一阈值 (SOP) | RS@k / mSAP | F1g: 57.5 / 57.6 | R@P90: 18.3 / 18.7 | 各查询单独选阈值时 F1q 相近（75.8 / 76.2） |
| 单一阈值 (SOP) | gSAP | F1g: **59.3** | R@P90: **21.0** | 90% 精度下召回比 mSAP 高 12% |
| 单一阈值 (iNaturalist) | RS@k / mSAP | F1g: 35.8 / 36.6 | R@P90: 0.6 / 0.7 | F1q 分别为 47.7 / 48.5 |
| 单一阈值 (iNaturalist) | gSAP | F1g: **38.3** | R@P90: **3.0** | 90% 精度下召回达 mSAP 的 **4 倍以上** |
| 负样本丢弃 (SOP) | $\alpha=0\%$, B=1,000 | gAP: 58.9 | mAP / R@1: 72.9 / 86.8 | 保留全部 1M 负相似度对 |
| 负样本丢弃 (SOP) | $\alpha=99\%$, B=1,000 | gAP: 59.0 | mAP / R@1: 72.8 / 86.6 | 仅留 10k 负对，性能无损 |
| 负样本丢弃 (SOP) | $\alpha=99.9\%$, B=1,000 | gAP: 58.0 | mAP / R@1: 71.9 / 86.1 | 仅留 1k 负对，掉点仍温和 |
| 负样本丢弃 (SOP) | $\alpha=99.99\%$, B=1,000 | gAP: 48.0 | mAP / R@1: 62.5 / 81.0 | 负对过少（100 个）时明显退化 |
| 负样本丢弃 (SOP) | $\alpha=99\%$, B=7,000 | gAP: **60.0** | mAP / R@1: 72.8 / **87.1** | 同卡显存扩 7 倍 batch，gAP 再升 +1.1 |

### 关键发现
- **跨查询一致性直接决定全局阈值实用性**：在 Table 6 中，当允许每个查询各自取最优阈值（F1q）时，RS@k、mSAP 与 gSAP 表现几乎一致；一旦切到真实部署的单一全局阈值（F1g 与 R@P90），gSAP 的优势立刻拉开，原因在于其各查询最优阈值高度聚集在共享阈值附近。
- **收益来自「全局排序」而非特定 AP 近似形式**：将 Smooth-AP 替换为 SoftBin、BlackBox 或 ROADMAP（Table L），无论采用哪一种近似方法，将其改为全局 gAP 代理后，在 SOP 与 iNaturalist 上的 gAP 均显著超越对应的 mAP 代理，验证了「展平全矩阵联合排序」是核心驱动力。
- **不依赖额外正则化与超大 batch**：在 gSAP 基础上叠加专门约束相似度尺度的 TCM 或 KoLeo 正则项（Table K）均无额外收益甚至掉点，说明 gSAP 已内生完成跨查询校准；同时在 CLIP 微调的 batch size 敏感性实验（Figure A）中，gSAP 在 batch size=512 时就超过了 batch size 扩大 4 倍的 InfoNCE。
- **后处理分数归一化无法完全替代端到端 gAP 训练**：在 DISC21 上引入背景集分数归一化（SN）后，gSAP 仍领先 mSAP（68.5 vs 68.0）；而在 ILIAS 上，SN 面对干扰查询反而令所有模型的 gAP 全面下降（Table Q），说明后处理并非万灵药。

## 亮点与洞察
- **「全局展平」一石二鸟解决两个经典痛点**：把按行平滑 AP 改为展平后的全局平滑 AP，表面上只多了一步 `vec(S)`，实际上同时引入了跨查询比较约束并把每个正样本的比较基数放大约 $B$ 倍。后者让模型在 $\tau = 10^{-4}$ 这类极低温区依然保有充足未饱和梯度，意外破解了平滑排序损失中「近似精度 vs 梯度消失」的长期权衡。
- **首个在 CLIP 跨模态对齐与 MoCo 自监督预训练中全面替代 InfoNCE 的排序损失**：以往排序代理损失几乎局限于有监督图像检索与度量学习，本文通过统一「相似度矩阵 + 二值相关性掩码」接口与 90%~99% 负样本丢弃，首次证明纯排序损失可以在视觉-语言、音频-语言和无标签自监督表征学习中直接替换 InfoNCE 并提升迁移与零样本分类能力。
- **极其扎实的理论诊断工具（轨道上限与效率分解）**：将 gAP 分解为 $\mathrm{eff} \cdot C$ 并给出可精确夹逼的上限求法，为所有检索与表示学习工作提供了一套通用诊断框架——研究人员可以直接量化某个新损失到底是在改进「单查询排序上限」，还是在改进「跨查询分数一致性」，思路可直接迁移到 RAG 检索器校准、多模态重排与开集识别。

## 局限与展望
- **平方级复杂度与分布式通信成本**：即便有负样本丢弃，计算全矩阵相似度与排序在超大 batch（如数万级对比预训练）下依然带来 $O(B^2)$ 的相似度构造与跨卡 `all-gather` 开销；如何在分布式多机场景下实现类似 SigLIP 式的分块通信优化值得进一步探索。
- **理论一致性上限仍有较大未兑现空间**：根据 Appendix E（Table T），即便使用 gSAP，SOP 上的效率 $\mathrm{eff}$ 也仅达到 71.8%（iNaturalist 为 58.7%），距离理论上限 $C$ 仍有明显差距，结合可学习的后处理分数归一化或更精准的跨查询校准机制仍是开放方向。
- **跨模态实验局限于中短期微调**：论文的 CLIP / CLAP 实验是在预训练权重基础上微调 5~10 个 epoch，尚未验证从零开始（from scratch）在亿级图文对上全程用 gSAP 预训练的收敛稳定性与缩放规律；此外在 MoCo v3 ViT-B 的 ImageNet-1k 域内线性探测上，gSAP 略低于 InfoNCE（75.6 vs 76.7），原因与缓解手段仍有待深挖。

## 相关工作与启发
- **vs Smooth-AP (mSAP) / RS@k / ROADMAP**：这些排序代理损失均以单查询为单位计算 AP 或 Recall@k，对跨查询单调变换不敏感且在极低温下易梯度饱和；gSAP 通过展平全批次矩阵联合排序，同时赢得跨查询一致性与低温可训练性，且在单一全局阈值下优势悬殊。
- **vs InfoNCE (CLIP / MoCo v3)**：InfoNCE 对每行和每列独立做 softmax 归一化，对行/列级偏移量不变，因此不强制不同查询的相似度对齐到同一绝对尺度；gSAP 无需修改网络或数据配方即可直接替换 InfoNCE，并在跨模态检索、零样本分类与细粒度自监督迁移上全面占优。
- **vs SigLIP**：SigLIP 通过所有样本对共享的单一可学习偏置项施加全局阈值，但本质上是在单一工作点上对每个样本对独立打分；gSAP 优化的是整条全局 Precision-Recall 曲线下的面积，在全阈值区间内保持跨查询排序一致性，因而在跨模态检索与干扰查询场景下持续优于 SigLIP。
- **vs TCM / Score Normalization (SN)**：TCM 通过额外正则项和超参约束分数尺度，SN 通过背景集做推理期后处理校准；gSAP 通过单一主损失内生获得跨查询一致性，无需额外正则超参，且在 SN 失效的干扰查询任务（如 ILIAS）中依然稳健。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 核心思想极为简洁（展平矩阵做全局平滑 AP + 负样本丢弃），但对低温梯度流的机理解释与轨道分解理论赋予了它很强的原创深度。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨度量学习、视觉-语言（图像/视频/组合检索/40 个分类集）、音频-语言、视觉与音频自监督以及 4 项干扰查询基准，几乎覆盖表示学习全谱系。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰克制，从单批次玩具实验到理论上限证明层层递进，图表信息密度高且结论诚实（明确指出未达到的上限与域内 LP 的轻微落后）。
- 价值: ⭐⭐⭐⭐⭐ 作为真正可即插即用替代 InfoNCE 的通用排序损失，对检索系统、开集识别、多模态对齐与自监督表征学习均具备直接的工程与研究价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Discovering Global False Negatives On the Fly for Self-supervised Contrastive Learning](../../ICML2025/self_supervised/discovering_global_false_negatives_on_the_fly_for_self-supervised_contrastive_le.md)
- [\[ICLR 2027\] Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data](rethinking_representation_geometry_in_supervised_contrastive_learning_under_long.md)
- [\[CVPR 2026\] Semantic-Guided Global-Local Collaborative Prompt Learning for Few-Shot Class Incremental Learning](../../CVPR2026/self_supervised/semantic-guided_global-local_collaborative_prompt_learning_for_few-shot_class_in.md)
- [\[CVPR 2026\] Dual-Estimator: Decoupling Global and Local Semantic Shift for Drift Compensation in Class-Incremental Learning](../../CVPR2026/self_supervised/dual-estimator_decoupling_global_and_local_semantic_shift_for_drift_compensation.md)
- [\[ICML 2026\] Statistical Consistency and Generalization of Contrastive Representation Learning](../../ICML2026/self_supervised/statistical_consistency_and_generalization_of_contrastive_representation_learnin.md)

</div>

<!-- RELATED:END -->
