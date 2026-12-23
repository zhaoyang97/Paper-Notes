---
title: >-
  [论文解读] Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data
description: >-
  [ICLR 2027][自监督学习][监督对比学习] 本文建立了长尾分布下监督对比学习表征几何的理论分析框架，证明 SCL 和 BCL 在全局最优处均无法形成正单纯形，并提出结构平衡与完全平衡对比学习（FBCL），在理论上保证正单纯形为全局最优解，并在 ImageNet-LT、iNaturalist 及 11 个下游迁移任务上取得一致提升。
tags:
  - "ICLR 2027"
  - "自监督学习"
  - "监督对比学习"
  - "长尾识别"
  - "表征几何"
  - "正单纯形"
  - "结构平衡"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data

**会议**: ICLR 2027  
**arXiv**: [2610.32039](https://arxiv.org/abs/2610.32039)  
**OpenReview**: [https://openreview.net/forum?id=1gOKz5MrW4](https://openreview.net/forum?id=1gOKz5MrW4)  
**领域**: 自监督/表示学习  
**关键词**: 监督对比学习, 长尾识别, 表征几何, 正单纯形, 结构平衡  
**网页版**: [https://papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/](https://papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/)  

## 一句话总结
本文建立了长尾分布下监督对比学习表征几何的理论分析框架，证明 SCL 和 BCL 在全局最优处均无法形成正单纯形，并提出结构平衡与完全平衡对比学习（FBCL），在理论上保证正单纯形为全局最优解，并在 ImageNet-LT、iNaturalist 及 11 个下游迁移任务上取得一致提升。

## 研究背景与动机
现实世界中的图像数据普遍服从长尾分布，少数头部类别拥有大量样本，而大量尾部类别仅含极少样本。监督对比学习（SCL）及其面向长尾场景的改进方法（如 PaCo、KCL、TSC 和 BCL）已成为学习长尾表征的主流范式。在均衡数据分布下，已有研究证明对比损失的全局最优解对应“类内坍缩且类中心构成单位超球面上的正单纯形（regular simplex）”，这种几何结构能最大化类间分离度与 Fisher 判别比。在长尾场景下，平衡对比学习（BCL）此前也被认为在全局最优点同样可以诱导正单纯形几何。

然而，本文通过实证与严格推导发现这一广泛认可的结论并不成立：在三类样本比例为 1000:10:1 的 ImageNet 子集上，SCL 和 BCL 学到的类中心夹角都明显偏离正单纯形。核心矛盾在于现有方法只做了“锚点内部”的平衡——SCL 仅对正样本集归一化，BCL 进一步对分母中的各类负样本做了平均，但当所有锚点的损失汇总为全局目标时，仍然按样本总数直接求平均。这导致每个类别在总体损失中的隐式权重依然正比于该类样本数 $B_y$，从而把长尾不平衡重新注入表征几何与类内方差收缩过程中。

针对这一遗漏，本文从损失聚合结构切入，先构建了一套基于类级下界的通用几何判据来检验任意监督对比目标是否以正单纯形为全局最优点，再把平衡操作从单锚点内部延伸到跨锚点的类级聚合阶段。**核心 idea：提出结构平衡（Structural Balancing），在汇总各锚点损失时先按类内样本数平均、再在所有类别间等权平均，由此得到完全平衡对比学习（FBCL），彻底消除目标函数下界对类别样本数的依赖，使正单纯形重新成为全局唯一最优解。**

## 方法详解

### 整体框架
本文方法由理论诊断与损失重构两部分串联构成。首先，针对长尾小批量上的特征级对比目标，构造仅依赖类中心的类级下界，并通过正单纯形一阶最优性条件检验现有损失（SCL 与 BCL）是否存在几何偏斜；随后，利用结构平衡改造锚点损失的聚合方式，得到完全平衡对比损失（FBCL），使其类级下界完全脱离类别样本数 $B_y$ 并以正单纯形为全局最优点；进一步，通过对齐-均匀性分解分析结构平衡对类内方差惩罚的均衡作用；最后，在实用训练中将 FBCL 嵌入带 Logit Adjustment 分类分支和类中心补全（class-complement）的双分支框架，端到端优化表征编码器与分类头。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长尾分布小批量输入<br/>(类别样本数 B1 >> BK)"] --> B["类级下界与正单纯形判据<br/>检验目标是否依赖类别频次 By"]
    B --> C["结构平衡与完全平衡对比损失<br/>按类内 1/By 与类间 1/K 双层平均"]
    C --> D["对齐项分解与类内方差均衡<br/>类内方差惩罚系数由 By/B 降至约 1/K"]
    D --> E["双分支联合训练与类补全<br/>L_LC + L_FBCL 输出均衡表征"]
```

### 关键设计

**1. 类级下界与正单纯形判据：判断对比目标能否在长尾下诱导理想几何**

直接分析高维样本特征配置 $Z$ 的全局最优解非常困难。本文将特征空间分析约化到类中心空间：对任意监督对比损失 $\mathcal{L}(Z;Y,\mathcal{B})$，利用凸性与 Jensen 不等式推导出只关于类中心 $\bar{Z}=(\bar{z}_1,\dots,\bar{z}_K)$ 的类级下界 $\mathcal{LB}(\bar{Z};K)$，其取等号的充要条件是类内坍缩（即每个样本特征都等于其所属类中心）。Lemma 1 证明，若某个类中心构型不是类级下界的最小值点，则对应的坍缩特征构型也绝不可能是原特征级损失的全局最小值点。

在此基础上，Lemma 2 将一般监督对比损失的类级下界统一写为带系数 $(\beta, a_y, b_y, c_y)$ 的对数求和形式，并给出正单纯形 $\bar{Z}^*$ 成为下界极小值点必须满足的一阶对称条件（设 $d=-1/(K-1)$）：

$$\frac{a_y c_k}{b_y + e^{d-1}\sum_{m\neq y} c_m} + \frac{a_k c_y}{b_k + e^{d-1}\sum_{m\neq k} c_m} = \text{Constant}, \quad \forall k \neq y$$

将 SCL 与 BCL 的下界代入该判据后（Theorem 1 与 Theorem 2），可见 SCL 的下界同时包含 $a_y=B_y$、$b_y=B_y-1$ 和 $c_m=B_m$，而 BCL 虽然通过负样本平衡消去了 $b_y=1$ 与 $c_m=1$，却仍然保留了外层聚合系数 $a_y=B_y$。只要类别样本数不完全相等，上式左侧随类别 $k$ 变化而无法保持常数，因此正单纯形既不是 SCL 也不是 BCL 的全局最优解。

**2. 结构平衡与完全平衡对比损失：消除跨锚点聚合阶段的类别频次依赖**

拆解 BCL 的总损失可以直观看到问题所在：把按样本求平均改写为按类分组后，$\mathcal{L}_{\mathrm{BCL}} = \sum_{y\in[K]} \frac{B_y}{B}\left(\frac{1}{B_y}\sum_{i\in\mathcal{B}_y}\ell_{\mathrm{BCL}}^{(i)}\right)$。尽管每个锚点内部的损失 $\ell_{\mathrm{BCL}}^{(i)}$ 已经同时具备正样本平衡（PB）和负样本平衡（NB），但外层仍给每个类别赋予了正比于样本量的权重 $B_y/B$。

为此，本文提出结构平衡（Structural Balancing, SB），将聚合权重从按样本均匀改为按类均匀——先在每个类别内部对锚点损失取平均，再对所有类别等权求平均。把 SB 应用于 BCL 即得到完全平衡对比学习（FBCL）目标：

$$\mathcal{L}_{\mathrm{FBCL}}(Z;Y,\mathcal{B}) = \frac{1}{K}\sum_{y\in[K]}\frac{1}{B_y}\sum_{i\in\mathcal{B}_y}\ell_{\mathrm{BCL}}^{(i)}$$

Proposition 3 表明，FBCL 的类级下界为 $\frac{1}{K}\sum_{y\in[K]}\log(1+e^{-1}\sum_{k\neq y}\exp(\bar{z}_y\cdot\bar{z}_k))$，所有与 $B_y$ 相关的系数完全消失。Theorem 3 进一步证明，FBCL 的全局最小值 $\log\big(1+(K-1)\exp(-\frac{K}{K-1})\big)$ 当且仅当特征满足类内坍缩且类中心构成正单纯形时取得。更重要的是，结构平衡不绑定特定对比分支，可以直接即插即用地叠加到 DBM+BCL、ProCo 等现有长尾对比方法上。

**3. 对齐项分解与类内方差均衡：抑制头部类过度收缩与尾部类松散**

除了类中心几何外，本文还借鉴 Wang & Isola 的分解思路将对比损失拆为对齐项与均匀性项，考察优化过程对各类类内方差 $V_y = \frac{1}{B_y}\sum_{i\in\mathcal{B}_y}\|z_i-\bar{z}_y\|^2$ 的惩罚力度。由于 SCL 与 BCL 的分子和外层聚合一致，两者的对齐项完全相同：每个类 $y$ 的类内方差权重为 $\frac{B_y^2}{B(B_y-1)}\approx \frac{B_y}{B}$，说明样本越多的头部类受到越强的类内收缩惩罚，尾部类则收缩不足。

引入结构平衡后，FBCL 对齐项中类内方差 $V_y$ 的系数变为 $\frac{B_y}{K(B_y-1)}\approx \frac{1}{K}$，几乎不再受类别频次影响。这从优化动力学角度解释了为什么 FBCL 能在合成数据与真实长尾数据上同步缩小头部与尾部类之间的类内方差差距，并带来更低的类中心余弦相似度（更大的类间分离度）。

### 损失函数 / 训练策略
在真实大规模训练中，单个小批量无法覆盖全部 $K$ 个类别（例如 iNaturalist 含 8,142 类），因此本文沿用 BCL 的双分支架构与类补全（class-complement）机制：主干编码器采用 ResNet-50，分出分类预测头与对比投影头（ImageNet-LT / iNaturalist 为 1024 维，CIFAR-100-LT 为 128 维）。分类头采用 Logit Adjustment 交叉熵损失 $\mathcal{L}_{LC}$（偏置项 $\delta_y = \log \pi_y$），对比头采用带类中心原型 $c_k$ 补全的实用版 FBCL 损失（外层按当前 batch 实际出现的类别集合 $|\mathcal{Y}_{\mathcal{B}}|$ 归一），联合目标为 $\mathcal{L} = \lambda \mathcal{L}_{LC} + \mu \mathcal{L}_{CL}$。

训练使用 SGD（动量 0.9）与 RandAug 增强：ImageNet-LT 训练 90 epoch（lr=0.1，wd=$5\times10^{-4}$，batch size=256，$\tau=0.07$，$\lambda=1.0$，$\mu=0.35$）；iNaturalist 训练 100 epoch（lr=0.2，wd=$1\times10^{-4}$，其余同上）；CIFAR-100-LT 训练 200 epoch（lr 预热至 0.15，$\tau=0.1$，$\lambda=2.0$，$\mu=0.6$）。

## 实验关键数据

### 主实验
在 ImageNet-LT（1,000 类，90 epoch）和 iNaturalist（8,142 类，100 epoch）上的长尾识别 Top-1 准确率对比（Table 1 & Table 2）如下。结构平衡（SB）既使 BCL 升级为 FBCL（即 BCL+SB），也能在 DBM+BCL 与 ProCo 等强基线上稳定涨点：

| 方法 | ImageNet-LT Many | ImageNet-LT Med | ImageNet-LT Few | ImageNet-LT All | iNaturalist Many | iNaturalist Med | iNaturalist Few | iNaturalist All |
|------|------|------|------|------|------|------|------|------|
| SimCLR | 65.0 | 52.6 | 36.2 | 55.2 | 68.1 | 70.7 | 69.9 | 70.1 |
| SCL | 65.8 | 53.3 | 36.1 | 55.8 | 68.4 | 71.1 | 70.2 | 70.4 |
| BCL | 65.8 | 53.7 | 36.2 | 56.0 | 70.0 | 72.0 | 71.1 | 71.3 |
| **FBCL (BCL+SB)** | 66.4 | 54.1 | 37.5 | 56.6 | 70.4 | 72.8 | 71.9 | 72.2 |
| DBM+BCL | 64.4 | 54.3 | 41.4 | 56.5 | 66.3 | 71.8 | 73.3 | 71.8 |
| **DBM+BCL+SB** | 64.9 | 54.5 | **42.3** | 56.9 | 66.5 | 72.4 | **73.8** | 72.3 |
| ProCo | 66.5 | 54.8 | 38.1 | 57.1 | 70.4 | 73.1 | 71.9 | 72.3 |
| **ProCo+SB** | **66.8** | **55.2** | 38.8 | **57.4** | **70.7** | **73.4** | 72.3 | **72.7** |

在 11 个自然图像数据集上的迁移学习（ImageNet-LT 预训练 90 epoch，Table 3）中，FBCL 在线性评测平均准确率上达到 **69.1%**（高于 BCL 的 68.7%、SCL 的 68.6%、GPaCo 的 66.3%），在全量微调平均准确率上达到 **84.5%**（高于 BCL 的 83.8%、GPaCo 的 84.3%、SCL 的 83.5%）。

### 消融实验
在 ImageNet-LT 上对正样本平衡（PB）、负样本平衡（NB）与结构平衡（SB）三个组件的消融结果（Table 4b）如下，同时报告归一化类内方差与 Top-1 准确率：

| 配置 | PB | NB | SB | Many 方差 | Med 方差 | Few 方差 | Top-1 准确率 |
|------|----|----|----|-----------|----------|----------|--------------|
| PB (SCL) | ✓ | ✗ | ✗ | 0.189 | 0.298 | 0.357 | 55.78 ± 0.41 |
| PB+NB (BCL) | ✓ | ✓ | ✗ | 0.167 | 0.293 | 0.362 | 56.03 ± 0.07 |
| PB+SB | ✓ | ✗ | ✓ | 0.368 | 0.502 | 0.509 | 55.92 ± 0.19 |
| NB+SB | ✗ | ✓ | ✓ | 0.597 | 0.623 | 0.602 | 55.35 ± 0.17 |
| **PB+NB+SB (FBCL)** | ✓ | ✓ | ✓ | 0.196 | 0.281 | 0.339 | **56.64 ± 0.12** |

### 关键发现
- **三个平衡组件缺一不可**：仅加入 SB 可以把头尾类的类内方差差距从 SCL 的 0.168、BCL 的 0.195 缩小到 0.143（FBCL），但如果去掉 PB（即 NB+SB），尽管各类方差极度接近，但整体方差膨胀至 ~0.60 导致准确率大跌至 55.35%；去掉 NB（PB+SB）同样掉点至 55.92%，证明 PB、NB、SB 三者互补。
- **尾部类收益最显著且不伤头部类**：在 ImageNet-LT 上，FBCL 相比 BCL 在 Few-shot 上提升 +1.3%（36.2 → 37.5），同时 Many-shot 也提升 +0.6%（65.8 → 66.4）；在 iNaturalist 上整体提升 +0.9%（71.3 → 72.2），打破了传统重加权“提尾伤头”的权衡。
- **结构平衡优于常规重采样与重加权**：附录 Table 16 在 CIFAR-100-LT (IR=100) 上对比显示，BCL + CB-Sampling（46.84%）、BCL + 常规重加权（51.45%）、BCL + CB-weighting（50.59%）均低于原始 BCL（51.65%），且在 IR=200 时常规重加权掉点更明显，而 BCL + SB（FBCL）达到 52.14%，说明基于 batch 实际类频次推导出的结构平衡与基于全局先验的经典重加权有本质差异。
- **类中心分离度明显提升**：附录 Table 14–15 表明，FBCL 在 CIFAR-100-LT 和 ImageNet-LT 上均获得更低的类中心平均余弦相似度（ImageNet-LT 上 0.103 vs. BCL 的 0.124，Few 类 0.079 vs. 0.104），印证了表征空间更接近均衡分散的几何构型。

## 亮点与洞察
- **对 BCL 经典结论的精准证伪**：先前工作认为平衡负样本即可在长尾下恢复正单纯形最优解，本文用简洁的 Lemma 1 + Lemma 2 框架一针见血地指出被忽略的外层锚点求和权重 $B_y/B$，揭示了“锚点内平衡 ≠ 目标级平衡”这一盲区。
- **极简、零额外参数且通用的即插即用改造**：结构平衡只需改动损失外层的两行归一化（按类内平均再按类间平均），不引入额外可学习参数或超参数，就能直接赋能 BCL、DBM+BCL、ProCo 等多种长尾框架。
- **迁移学习视角补齐了长尾表征评估**：长尾识别论文通常只看源域长尾分类精度，本文在 11 个下游数据集上系统验证了线性评测与微调迁移性，证明更均衡的几何结构不仅提升源域尾类识别，还带来更通用的视觉表征。

## 局限与展望
- **理论假设与大类数小批量的鸿沟**：理论证明沿用先前工作的全类覆盖假设（每个 batch 包含全部 $K$ 类）且要求维度满足 $K \le h+1$；在 iNaturalist（$K=8142, h=1024$）或受显存限制的小 batch 场景中，这两条条件均不满足，实用版损失退化为仅对当前 batch 出现的类 $\mathcal{Y}_{\mathcal{B}}$ 做平衡。
- **温度系数 $\tau$ 的几何影响未纳入理论**：理论推导固定 $\tau=1$，而实际训练使用 $\tau=0.07$ 或 $0.1$；温度如何与长尾结构平衡共同塑造大 batch 下的可达几何仍待探索。
- **尾部类锚点覆盖不足的改进方向**：正如作者在附录 C.2 中提出的，未来可将类补全中已有的尾部类原型（prototypes）直接扩充为锚点，在不盲目增大 batch size 的前提下提高尾类在锚点聚合中的覆盖率。

## 相关工作与启发
- **vs BCL (Zhu et al., 2022)**：BCL 在每个锚点损失的分母中引入负样本类别平均，解决了负样本排斥力偏斜问题；本文证明 BCL 因外层按样本平均仍残留 $B_y$ 依赖而无法以正单纯形为全局最优解，仅增加结构平衡即可补齐最后一块拼图。
- **vs PaCo / GPaCo / ProCo (Cui et al., 2021/2023; Du et al., 2024)**：参数化对比方法通过可学习类中心或概率分布建模缓解长尾退化，但未从全局聚合层面消除锚点频次偏置；本文证明结构平衡与 ProCo 等方法正交，叠加后可在 ImageNet-LT 与 iNaturalist 上进一步刷新表现。
- **vs 经典重采样 / 重加权 (Cui et al., 2019; Kang et al., 2020)**：经典方法使用全局类别先验或有效样本数对样本/损失加权，在分类任务中常损害表征质量；本文的结构平衡直接作用于当前 batch 的对比聚合结构，在保持原始数据分布采样的同时从理论上恢复最优表征几何。

## 评分
- 新颖性: ⭐⭐⭐⭐ 证伪 BCL 正单纯形最优性并提出结构平衡，洞察切中要害且改动极简。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 ImageNet-LT、iNaturalist、CIFAR-100-LT、合成数据与 11 个迁移数据集，消融和统计检验扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 理论框架层次清晰，从问题诊断、下界判据到方法构造和方差分析一气呵成。
- 价值: ⭐⭐⭐⭐ 兼具扎实的理论澄清价值与极高的工程复用性，适合作为长尾对比学习的标准基线组件。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Reframing Long-Tailed Learning via Loss Landscape Geometry](../../CVPR2026/self_supervised/reframing_long-tailed_learning_via_loss_landscape_geometry.md)
- [\[ICML 2025\] Generalization Analysis for Supervised Contrastive Representation Learning under Non-IID Settings](../../ICML2025/self_supervised/generalization_analysis_for_supervised_contrastive_representation_learning_under.md)
- [\[CVPR 2026\] Decision Boundary-aware Generation for Long-tailed Learning](../../CVPR2026/self_supervised/decision_boundary-aware_generation_for_long-tailed_learning.md)
- [\[CVPR 2026\] Trust-calibrated Collaborative Learning for Long-Tailed Visual Recognition](../../CVPR2026/self_supervised/trust-calibrated_collaborative_learning_for_long-tailed_visual_recognition.md)
- [\[ICLR 2026\] Learning Dynamics of Logits Debiasing for Long-Tailed Semi-Supervised Learning](../../ICLR2026/self_supervised/learning_dynamics_of_logits_debiasing_for_long-tailed_semi-supervised_learning.md)

</div>

<!-- RELATED:END -->
