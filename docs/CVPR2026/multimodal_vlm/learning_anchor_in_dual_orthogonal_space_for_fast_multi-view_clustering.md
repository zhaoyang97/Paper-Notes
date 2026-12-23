---
title: >-
  [论文解读] Learning Anchor in Dual Orthogonal Space for Fast Multi-view Clustering
description: >-
  [CVPR 2026][多模态VLM][多视图聚类] 提出 DOSFMVC，把大规模多视图聚类的锚点学习从"单一空间"扩展到"双正交空间"——既在锚点张成的空间里学锚，又引入以"锚定聚类中心"为基的额外正交空间协同学锚，并用锚点/原数据的聚类指示矩阵替代传统的一致锚图，在 7 个数据集（最大约 30 万样本）的 ACC/NMI/Purity/F1 上全面领先且保持线性复杂度。
tags:
  - "CVPR 2026"
  - "多模态VLM"
  - "多视图聚类"
  - "锚点学习"
  - "正交空间"
  - "锚定聚类中心"
  - "大规模聚类"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2026/multimodal_vlm/learning_anchor_in_dual_orthogonal_space_for_fast_multi-view_clustering/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2026/multimodal_vlm/learning_anchor_in_dual_orthogonal_space_for_fast_multi-view_clustering/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning Anchor in Dual Orthogonal Space for Fast Multi-view Clustering

**会议**: CVPR 2026  
**论文**: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Qin_Learning_Anchor_in_Dual_Orthogonal_Space_for_Fast_Multi-view_Clustering_CVPR_2026_paper.html)  
**代码**: 待确认  
**领域**: 多视图聚类 / 无监督学习  
**关键词**: 多视图聚类, 锚点学习, 正交空间, 锚定聚类中心, 大规模聚类  
**网页版**: [https://papernotes.org/CVPR2026/multimodal_vlm/learning_anchor_in_dual_orthogonal_space_for_fast_multi-view_clustering/](https://papernotes.org/CVPR2026/multimodal_vlm/learning_anchor_in_dual_orthogonal_space_for_fast_multi-view_clustering/)  

## 一句话总结
提出 DOSFMVC，把大规模多视图聚类的锚点学习从"单一空间"扩展到"双正交空间"——既在锚点张成的空间里学锚，又引入以"锚定聚类中心"为基的额外正交空间协同学锚，并用锚点/原数据的聚类指示矩阵替代传统的一致锚图，在 7 个数据集（最大约 30 万样本）的 ACC/NMI/Purity/F1 上全面领先且保持线性复杂度。

## 研究背景与动机
**领域现状**：多视图聚类要在无监督下融合多个视图（如同一新闻的图、文、视频）的互补与一致信息再分组。传统方法（co-training、子空间、图）多需对 $n\times n$ 亲和矩阵做特征分解，复杂度 $O(n^2)$ 甚至 $O(n^3)$，撑不住大规模数据。为此出现两类快速方法：矩阵分解类与**锚点类**——后者只学少量代表性锚点、用"原数据—锚点"相关性构建小锚图再聚类，把复杂度压到线性。

**现有痛点**：现有锚点方法**只在单一空间里学锚**，靠正交或其它约束从多视图数据里求锚。作者指出两点缺陷：（1）锚点其实可以同时归属多个空间，跨空间的**互补信息**没被利用，单空间学出的锚质量不高；（2）一个特别有价值的空间——**以"锚定聚类中心"为基的空间**——几乎被所有现有工作忽略，没拿来辅助学锚。

**核心矛盾**：锚点质量决定聚类质量，而单空间约束信息源单一，学出的锚"欠佳"；同时大家用"一致锚图"做中介，结构不够清晰判别。

**本文目标**：（1）在两个正交空间里联合学锚以利用互补信息；（2）用"锚定聚类中心 + 锚点聚类指示"替代一致锚图，引入第二个学锚空间；（3）把锚点学习与划分整合进统一模型、保持线性复杂度。

**核心 idea**：让锚点同时被"锚点自身张成的空间"和"锚定聚类中心张成的空间"两个正交空间约束，两空间互补，从而学出更高质量、更判别的锚点与聚类划分。

## 方法详解

### 整体框架
DOSFMVC 是一个纯优化型（非神经网络）的多视图聚类模型：输入是 $v$ 个视图的大规模数据 $\{X_p\}_{p=1}^v$ 与簇数 $k$，输出是聚类指示矩阵 $R$（即最终簇分配）。它把"在两个正交空间里学锚"和"用锚做聚类划分"写进**一个**联合目标函数，再用交替优化逐变量求解，最后直接读 $R$ 得到聚类结果。整个方法是一个矩阵分解 + 正交约束的优化问题，没有多阶段串行 pipeline，故不配框架图，用公式讲清更直接。

先厘清符号：$A_p \in \mathbb{R}^{d_p \times m}$ 是第 $p$ 个视图的**锚基**（$m$ 个锚点），加正交约束 $A_p^T A_p = I$ 求更判别的锚；$W \in \mathbb{R}^{c\times m}$ 是**锚点的聚类指示**（非负）；$R \in \mathbb{R}^{c\times n}$ 是**原数据的聚类指示**（$R\in\mathrm{Ind}$，每列仅一个 1，表示该样本归属哪簇）；$U_p$ 是**锚定聚类中心矩阵**，作为额外空间的正交基（$U_p^T U_p = I$）；$\alpha$ 平衡两项。

### 关键设计

**1. 双正交空间联合学锚：用两个互补空间一起约束锚点，而非单空间**

针对"单空间学锚信息源单一"的痛点。第一个空间用锚基 $A_p$ 重建数据——少量锚点经线性组合即可表示大规模数据的每个视图：

$$\min_{A_p, W, R} \sum_{p=1}^{v} \|X_p - A_p W^T R\|_F^2, \quad \text{s.t. } A_p^T A_p = I,\ W \ge 0,\ R \in \mathrm{Ind}$$

这里没有像传统做法那样用"一致子空间表示/一致锚图"做中介，而是直接引入锚点聚类指示 $W$ 与原数据聚类指示 $R$，二者在统一框架里**同时学习、相互促进**。第二个空间则以锚定聚类中心 $U_p$ 为基去逼近锚点 $A_p$：$\min \alpha\|A_p - U_p W\|_F^2$。把两项合并即总目标 Eq.(3)：

$$\min_{A_p, U_p, W, R} \sum_{p=1}^{v}\|X_p - A_p W^T R\|_F^2 + \alpha\sum_{p=1}^{v}\|A_p - U_p W\|_F^2$$

前一项让锚在"锚自身张成的空间"被学，后一项让锚在"锚定聚类中心张成的空间"被学，两空间的互补信息被同时利用，从而压制单空间下的"欠佳锚点"。$\alpha$ 控制两空间的权重，实验显示取 $10^{-1}$ 或 $1$ 时最好，过小则性能骤降——说明第二个空间确实在贡献信息而非可有可无。

**2. 以"锚定聚类中心"为基的额外空间：替代一致锚图，求更清晰判别的结构**

针对"以锚定聚类中心为基的空间被忽略"的痛点。本文不再用一致锚图当中介，而是引入锚定聚类中心矩阵 $U_p$ 作为一个**正交基矩阵**，让锚点能在这个新空间里被表达和约束。正交约束 $U_p^T U_p = I$ 的作用是保证子问题有有限解、并让该空间被"充分张开"。直觉上，锚定聚类中心比一致锚图更贴近"簇"的语义——它把锚点往聚类中心结构上拉，使学出的锚更具判别性、聚类结构更清晰。这也是消融里去掉该空间（DOSFMVC-m ⚠️ 论文里写作 DOSFMNVC-m，命名疑似 OCR/排版不一致）会全面掉点的原因。

**3. 统一模型 + 交替优化 + 线性复杂度：四个闭式子问题轮流求解、保证收敛**

针对"锚点学习与聚类划分割裂"的问题，本文把学锚与划分写进同一个目标，再用交替优化把非凸总问题拆成四个有闭式解的子问题轮流更新：

- **更新 $A_p$**：各视图独立，对 $A_p$ 求导置零得 $A_p = (\alpha U_p W + X_p R^T W)(W^T R R^T W + \alpha I)^{-1}$；
- **更新 $R$**：因每列只有一个非零项，逐样本求解，给第 $j$ 列选最优行 $i^* = \arg\min_i \|(X_p)_{:,j} - A_p W^T_{:,i}\|^2$（本质是把样本指派给最近的簇质心）；
- **更新 $U_p$**：化为 $\max_{U_p}\mathrm{Tr}(U_p A_p W^T)$，对 $A_p W^T$ 做 SVD 得 $U_p = UV^T$；
- **更新 $W$**：求导置零得 $W = (A_p U_p^T + X^T A_p R)(R^T A_p^T A_p R + \alpha U_p U_p^T)^{-1}$。

总复杂度 $O(m^3 + d_p m n + n c^2 d^2 + c^3 d^3 + 2nmd + mnk)$，由于大规模场景 $n \gg k, d, m$，整体对样本数 $n$ 是**线性** $O(n)$。作者还给出收敛性：目标值随每个子问题更新单调不增、且有下界 0，故保证收敛（图示目标值随迭代下降）。

### 损失函数 / 训练策略
模型无独立训练损失，目标即 Eq.(3) 本身。按 Algorithm 1：初始化 $U_p, W, R$，循环执行"更新 $A_p \to R \to U_p \to W$"直至收敛。唯一超参 $\alpha$ 在 $\{10^{-4},...,1\}$ 内网格搜索，锚点数在 $\{c, 2c, ..., 5c\}$ 搜索（多数数据集 $4c$ 最佳，且对锚点数不敏感）。

## 实验关键数据

### 主实验
7 个多视图数据集（BBCSport、Notting-Hill、VGGFace2-50、YTF-10/20/100/200，最大约 28.6 万样本）对比 9 个 SOTA。ACC(%) 主表（节选关键基线）：

| 方法 | BBCSport | Notting-Hill | VGGFace2-50 | YTF-10 | YTF-20 | YTF-100 | YTF-200 |
|------|----------|--------------|-------------|--------|--------|---------|---------|
| LMVSC | 75.35 | 91.30 | 11.10 | 75.60 | 71.00 | 60.00 | 50.30 |
| CFMC | 75.20 | 91.50 | 12.00 | 86.00 | 74.80 | 65.50 | 61.80 |
| ALPC | 79.00 | 92.30 | 15.25 | 88.27 | 77.50 | 67.28 | 62.20 |
| **DOSFMVC** | **82.50** | **94.78** | **17.50** | **90.87** | **81.00** | **70.40** | **64.00** |

NMI / Purity / F1 同样全面领先（如 YTF-200 上 NMI 86.27 vs ALPC 84.00、F1 57.00 vs 53.40）。SwMC/GMC/PMSC 等传统方法在大数据集上直接 OOM（表中 N/A），凸显锚点类方法处理大规模的必要性。

指标说明：**ACC**=聚类准确率（与真标签最佳匹配后的正确率）；**NMI**=归一化互信息（聚类与真标签的信息一致性）；**Purity**=纯度（每簇取主导类后的正确占比）；**F1**=成对划分的 F1。四者越高越好。

### 消融实验
DOSFMVC-m 表示去掉"锚定聚类中心"那个额外空间（即仅单空间学锚）：

| 数据集 | 配置 | ACC | NMI | Purity | F1 |
|--------|------|-----|-----|--------|-----|
| BBCSport | DOSFMVC-m | 80.00 | 69.27 | 76.50 | 69.75 |
| BBCSport | **DOSFMVC** | 82.50 | 72.00 | 79.28 | 71.40 |
| YTF-200 | DOSFMVC-m | 61.70 | 84.00 | 69.29 | 54.37 |
| YTF-200 | **DOSFMVC** | 64.00 | 86.27 | 72.00 | 57.00 |

去掉第二空间后所有指标全数据集一致下降，直接验证"双正交空间"的核心贡献。

运行时间（秒，节选）：DOSFMVC 在保持最优精度的同时耗时与最快的锚点方法同档——YTF-200 上 1520s vs ALPC 1760s、CFMC 1159s（GLSEF/SMVSC 在该数据集 OOM）；多数数据集上比 SMVSC/FPMVS 快一两个数量级。

### 关键发现
- 第二空间（锚定聚类中心）是性能主来源：消融 DOSFMVC-m 全面掉点，证明互补空间确实提供了单空间拿不到的判别信息。
- 参数 $\alpha$ 存在明显甜区（$10^{-1}$ 或 $1$）：过小则两空间失衡、性能骤降，说明第二项不是装饰。
- 对锚点数鲁棒：$\{c,...,5c\}$ 范围内波动小、$4c$ 多数最优，部署时不必精调锚点数。
- 大规模可扩展：传统方法 OOM 之处 DOSFMVC 仍线性运行并保持 SOTA，效率-精度兼得。

## 亮点与洞察
- "双空间"思路简洁有效：不是堆模块，而是认识到锚点本可同时归属多个空间，引入第二个正交空间挖互补信息——这种"换个空间再约束一次"的思路可迁移到其它锚点/字典学习问题。
- 用"锚定聚类中心为基"替代一致锚图是点睛之笔：把中介从"图"换成"更贴近簇语义的中心"，让结构更判别，且 $U_p$ 经 SVD 有闭式解、不增加优化负担。
- 四个子问题全部闭式可解 + 单调收敛证明，工程上稳健、无需调学习率，是经典优化型方法的优势。
- 线性复杂度让其在 28 万级样本上仍可跑，且耗时与最快基线同档——精度提升不以效率为代价。

## 局限与展望
- 纯线性 + 正交约束模型，表达力受限：依赖"少量锚点线性表示数据"的假设，面对高度非线性多视图结构可能不及深度多视图聚类。
- 仍需预设簇数 $k$ 与锚点数，缺乏自动确定机制；$\alpha$ 需网格搜索。
- 论文符号与命名存在多处不一致（DOSFMVC / DOSFMNVC / DOSMFVC、数据集表里 YTF-10 行重复），疑为排版/OCR 问题（⚠️ 以原文为准），不影响方法本质但增加阅读成本。
- 仅在人脸/视频/文本类多视图基准上验证，未涉及更异构或含缺失视图的场景。

## 相关工作与启发
- **vs ALPC / CFMC（锚点类 SOTA）**：它们仍在单空间学锚、用一致锚图做中介；本文加入第二个"锚定聚类中心"正交空间并以聚类指示替代锚图，ACC/NMI/Purity/F1 全面反超。
- **vs LMVSC / SMVSC / FPMVS（早期快速锚点法）**：本文在保持线性复杂度的同时显著提精度，且这些方法在最大数据集上部分 OOM/超时。
- **vs 矩阵分解类（OPMC 等）**：分解类直接分解原数据，本文走锚点路线、用"原数据—锚点"相关性建小图，双空间约束进一步提升锚质量。
- **vs 传统多视图聚类（SwMC/GMC/PMSC）**：传统方法需 $O(n^2)\sim O(n^3)$、大数据直接 OOM，凸显锚点 + 线性复杂度设计的必要性。

## 评分
- 新颖性: ⭐⭐⭐⭐ "双正交空间 + 锚定聚类中心替代一致锚图"是对单空间锚点学习的清晰扩展，思路新但仍在经典优化框架内。
- 实验充分度: ⭐⭐⭐⭐ 7 数据集 × 4 指标 + 运行时 + 参数/锚点数/消融/收敛分析齐全；但只做了"去掉第二空间"一种消融，未拆解各约束。
- 写作质量: ⭐⭐⭐ 推导完整、复杂度与收敛分析到位，但命名/表格存在多处不一致，影响可读性。
- 价值: ⭐⭐⭐⭐ 在大规模多视图聚类上精度-效率兼得，方法简洁易复现，对实际部署有参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Cluster-aware Anchor Learning for Multi-View Clustering](cluster-aware_anchor_learning_for_multi-view_clustering.md)
- [\[CVPR 2026\] Anti-Degradation Lifelong Multi-View Clustering](anti-degradation_lifelong_multi-view_clustering.md)
- [\[CVPR 2026\] Multi-Hierarchical Contrastive Spectral Fusion for Multi-View Clustering](multi-hierarchical_contrastive_spectral_fusion_for_multi-view_clustering.md)
- [\[CVPR 2026\] Reliable Clustering Number Estimation for Contrastive Multi-View Clustering](reliable_clustering_number_estimation_for_contrastive_multi-view_clustering.md)
- [\[CVPR 2026\] Global-Graph Guided and Local-Graph Weighted Contrastive Learning for Unified Clustering on Incomplete and Noise Multi-View Data](global-graph_guided_and_local-graph_weighted_contrastive_learning_for_unified_cl.md)

</div>

<!-- RELATED:END -->
