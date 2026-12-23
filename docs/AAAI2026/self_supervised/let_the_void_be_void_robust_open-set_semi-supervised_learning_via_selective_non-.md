---
title: >-
  [论文解读] Let the Void Be Void: Robust Open-Set Semi-Supervised Learning via Selective Non-Alignment
description: >-
  [AAAI 2026][自监督学习][开放集半监督学习] 提出 SkipAlign 框架，在对比学习的传统 pull/push 操作之外引入第三种 "skip" 操作，对低置信度样本选择性跳过对齐（只做温和排斥），使 ID 类形成紧凑"星系"、OOD 样本自然散布于"星际虚空"，在未见过的 OOD 检测中平均 AUC 提升 +3.1，最高 +7.1。
tags:
  - "AAAI 2026"
  - "自监督学习"
  - "开放集半监督学习"
  - "对比学习"
  - "OOD检测"
  - "选择性非对齐"
  - "原型学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/self_supervised/let_the_void_be_void_robust_open-set_semi-supervised_learning_via_selective_non-/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/self_supervised/let_the_void_be_void_robust_open-set_semi-supervised_learning_via_selective_non-/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Let the Void Be Void: Robust Open-Set Semi-Supervised Learning via Selective Non-Alignment

**会议**: AAAI 2026  
**arXiv**: [2504.12569](https://arxiv.org/abs/2504.12569)  
**代码**: 无  
**领域**: 自监督 / 半监督学习 / OOD 检测  
**关键词**: 开放集半监督学习, 对比学习, OOD检测, 选择性非对齐, 原型学习  
**网页版**: [https://papernotes.org/AAAI2026/self_supervised/let_the_void_be_void_robust_open-set_semi-supervised_learning_via_selective_non-/](https://papernotes.org/AAAI2026/self_supervised/let_the_void_be_void_robust_open-set_semi-supervised_learning_via_selective_non-/)  

## 一句话总结
提出 SkipAlign 框架，在对比学习的传统 pull/push 操作之外引入第三种 "skip" 操作，对低置信度样本选择性跳过对齐（只做温和排斥），使 ID 类形成紧凑"星系"、OOD 样本自然散布于"星际虚空"，在未见过的 OOD 检测中平均 AUC 提升 +3.1，最高 +7.1。

## 研究背景与动机

**领域现状**：半监督学习（SSL）假设未标注数据都属于已知类别，但实际场景中未标注数据是开放集——包含未知分布外（OOD）样本。开放集半监督学习（OSSL）需要同时提升 ID 分类精度并检测 OOD 样本。

**现有痛点**：现有方法走两个极端——（a）**激进方案**（SCOMatch, ProSub）：将所有 OOD 样本压缩到单一合成类或 ID 子空间，导致几何坍缩和对已见 OOD 的过拟合，泛化到未见 OOD 时失败；（b）**保守方案**（SSB）：直接丢弃低置信度样本，浪费了宝贵的几何线索。

**核心矛盾**：OOD 空间本质上是巨大且异质的，但训练中只能看到有限的 OOD 样本。强制将 OOD 对齐到某处（激进）会引入偏见，完全丢弃不确定样本（保守）又浪费信息。

**本文目标** 在不强制对齐 OOD 样本、也不丢弃不确定样本的前提下，产生对未见 OOD 的泛化检测能力。

**切入角度**：将嵌入空间类比为宇宙——ID 类是紧凑的"星系"，OOD 是"星际虚空"。不对不确定样本做对齐，只施加温和排斥，让虚空保持虚空。

**核心 idea**：在 pull/push 之外加入 "skip"——对不确定样本不拉向任何原型，仅做非选择性角度排斥，保留 OOD 的自然多样性和分散性。

## 方法详解

### 整体框架
SkipAlign 由共享骨干网络 + 三个任务头组成：
- **闭集分类器 CC**：K 类 softmax 分类，输出 $\mathbf{p} \in \mathbb{R}^K$
- **OOD 检测器 OD**：K 个 OVA 二分类器，每个输出 $(\varphi_k^{ID}, \varphi_k^{OOD})$
- **SNA 模块**：在投影空间中对特征做选择性对比学习（核心创新）

### 关键设计

1. **选择性非对齐（SNA）**:

    - 功能：对未标注样本选择性地决定是 pull 向原型还是 skip(只做温和排斥)
    - 核心思路：对每个未标注嵌入 $z_i$，通过**双门控 ID 选择**——同时要求闭集分类器高置信 ($p_{i,\hat{k}} > \tau_{ID}$) 和 OOD 检测器高置信 ($\varphi_{i,\hat{k}}^{ID} > \eta_{ID}$)——计算置信掩码 $\Phi_i$。SNA 损失为 $\mathcal{L}_{USNA}(z_i) = -\Phi_i \cdot \text{sim}(z_i, \mu_{\hat{k}})/T + \log\sum_j\exp(\text{sim}(z_i, \mu_j)/T)$。当 $\Phi_i=1$ 时有完整的 pull+push；当 $\Phi_i=0$ 时 pull 项消失，只剩 softmax 加权的非选择性角度排斥
    - 设计动机：梯度分析表明，$\Phi_i=0$ 时的更新方向是 $\sum_j \alpha_j \hat{\mu}_j$（ID 原型的软加权平均方向），且被投影算子 $(I-\hat{z}\hat{z}^T)$ 约束为纯角度更新。离 ID "星系"越近的 OOD 样本受到越强的排斥力，但不会被拉向任何特定"星系"

2. **双门控 ID 选择**:

    - 功能：严格筛选哪些未标注样本可以被 pull 向原型
    - 核心思路：同时要求闭集分类器和 OOD 检测器都对同一类别给出高置信度判定，大幅降低将 OOD 样本误拉入 ID 簇的风险
    - 设计动机：单一分类器的伪标签容易出错，双门控相当于"两把锁"，错误同时发生的概率远低于单门控

3. **自适应原型精炼**:

    - 功能：动态更新类原型，不仅用有标签样本，还纳入高置信伪标签的未标注样本
    - 核心思路：最终原型 $\mu = w_l \mu_l + w_u \mu_u$，是标注样本原型和精选未标注样本原型的加权平均，权重自适应调节
    - 设计动机：仅靠少量标注样本（如每类 25-50 个）的原型代表性不足，纳入可靠伪标签样本可提升原型质量

### 损失函数 / 训练策略
- **总损失**：$\mathcal{L} = \mathcal{L}_{CC} + \mathcal{L}_{OD} + \mathcal{L}_{SNA}$
- 闭集分类器用 FixMatch 框架（监督 CE + 一致性正则化）
- OOD 检测器用 OVA 损失 + 熵最小化 + SOCR 一致性 + 伪负样本损失
- SNA 损失 = $\lambda_{USNA}\mathcal{L}_{USNA} + \lambda_{IA}\mathcal{L}_{IA} + \lambda_{PA}\mathcal{L}_{PA}$（未标注 SNA + 有标注实例对齐 + 有标注原型对齐）
- 有标注样本的实例对齐使用监督对比学习（SupCon），原型对齐始终 pull 向真实类原型

## 实验关键数据

### 主实验
在 CIFAR-10 (6ID/4OOD)、CIFAR-100 (55/45, 80/20)、ImageNet-30、TinyImageNet 上的整体 OOD AUC：

| 数据集 | 标签量 | SkipAlign AUC | 前 SOTA AUC | 提升 |
|--------|--------|--------------|-------------|------|
| CIFAR-10 (6/4) | 25/class | **94.9** | 87.8 (ProSub) | +7.1 |
| CIFAR-10 (6/4) | 50/class | **96.6** | 93.5 (SSB) | +3.1 |
| CIFAR-100 (55/45) | 25/class | **82.8** | 80.8 (SSB) | +2.0 |
| CIFAR-100 (80/20) | 25/class | **80.1** | 76.5 (ProSub) | +3.6 |
| ImageNet-30 | 5% | **90.7** | 88.5 (ProSub) | +2.2 |
| TinyImageNet | 5% | **77.1** | 75.8 (ProSub) | +1.3 |

闭集准确率与最佳基线持平或略优。

### 消融实验

| 配置 | Acc. | Overall AUC | Unseen AUC |
|------|------|-------------|------------|
| FixMatch baseline | ~91 | ~82 | ~79 |
| + OVA OOD 检测器 | ~92 | ~89 | ~86 |
| + SNA (单门控) | ~92 | ~93 | ~91 |
| + SNA (双门控) | ~93 | **~95** | **~94** |

### 关键发现
- **t-SNE 可视化**清晰显示：ID 类形成 6 个紧凑簇，已见和未见 OOD 都散布在簇间"虚空"中，没有黏附到任何 ID 簇
- **特征范数差异**：ID 样本范数显著高于 OOD（>2 倍），因为只有被 pull 的 ID 样本积累了范数
- **余弦相似度**：ID 样本与对应原型高相似度（~0.8），已见和未见 OOD 与所有原型都低相似度（<0.3）
- SCOMatch 在 CIFAR-100 上 AUC 仅 62.2%（vs SkipAlign 82.8%），证实将 OOD 强制压到单一类会严重过拟合已见 OOD
- 双门控比单门控 AUC 提升约 2 个点，证明两个检测器的交叉验证有效

## 亮点与洞察
- **"skip" 作为第三种对比操作**的概念优雅简洁：不 pull 不代表不处理，温和排斥让信息不被浪费，也避免了错误对齐。这个设计哲学——"让虚空保持虚空"——值得在其他开放集/长尾/噪声标签场景中借鉴
- **梯度分析清晰**：论文从 $\nabla_{z_i}\mathcal{L}_{USNA}$ 的角度精确解释了 skip 操作的几何效应——纯角度排斥 + 距离自适应强度
- **星系-虚空类比**直观有效，将复杂的几何结构用天文学概念解释得很清楚

## 局限与展望
- 阈值 $\tau_{ID}$ 和 $\eta_{ID}$ 是超参数，对不同数据集需要调节，没有自适应选择机制
- 实验主要在中小规模数据集上验证（CIFAR-10/100, ImageNet-30, TinyImageNet），大规模场景未测试
- SNA 的非选择性排斥是对所有原型的 softmax 加权平均，当 ID 类数很多时可能排斥力分散

## 相关工作与启发
- **vs SCOMatch**：将所有 OOD 压到一个类，导致几何坍缩。在 CIFAR-100 上 AUC 62.2% vs SkipAlign 82.8%，差距 20 个点
- **vs ProSub**：定义 ID 子空间并排斥 OOD，但子空间内的未见 OOD 会被误判为 ID。SkipAlign 不使用子空间概念，只用各类原型
- **vs SSB**：丢弃低置信度样本，SkipAlign 将这些样本转化为纯排斥信号保留其几何价值。AUC 一致优于 SSB

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ "skip" 操作作为对比学习的第三种基本操作概念新颖，星系-虚空框架直觉优美
- 实验充分度: ⭐⭐⭐⭐ 多数据集、多设置、完整消融，t-SNE/范数/相似度可视化丰富
- 写作质量: ⭐⭐⭐⭐⭐ 类比生动、梯度推导清晰、图示说明力强
- 价值: ⭐⭐⭐⭐ 为开放集学习提供了新范式，skip 操作可广泛迁移

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] PAF: Perturbation-Aware Filtering for Open-Set Semi-Supervised Learning](../../CVPR2026/self_supervised/paf_perturbation-aware_filtering_for_open-set_semi-supervised_learning.md)
- [\[AAAI 2026\] Explanation-Preserving Augmentation for Semi-Supervised Graph Representation Learning](explanation-preserving_augmentation_for_semi-supervised_graph_representation_lea.md)
- [\[CVPR 2026\] SECOS: Semantic Capture for Rigorous Classification in Open-World Semi-Supervised Learning](../../CVPR2026/self_supervised/secos_semantic_capture_for_rigorous_classification_in_open-world_semi-supervised.md)
- [\[AAAI 2026\] Robust Tabular Foundation Models](robust_tabular_foundation_models.md)
- [\[AAAI 2026\] HiLoMix: Robust High- and Low-Frequency Graph Learning Framework for Mixing Address Association](hilomix_robust_high-_and_low-frequency_graph_learning_framework_for_mixing_addre.md)

</div>

<!-- RELATED:END -->
