---
title: >-
  [论文解读] On the Hardness of Approximating Distributions with Tractable Probabilistic Models
description: >-
  [NeurIPS 2025][模型压缩][概率电路] 本文证明了用可处理概率模型（如分解概率电路）在有界f-散度下近似任意分布是NP-hard的，并证明了在近似建模条件下分解PC和（确定性+分解）PC之间存在指数级大小差距，揭示了近似放宽并不能缓解精确建模中的复杂度瓶颈。 概率模型面临表达能力和推理效率之间的根本权衡…
tags:
  - "NeurIPS 2025"
  - "模型压缩"
  - "概率电路"
  - "可处理概率模型"
  - "近似建模"
  - "NP-hardness"
  - "表达效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/model_compression/on_the_hardness_of_approximating_distributions_with_tractable_probabilistic_mode/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/model_compression/on_the_hardness_of_approximating_distributions_with_tractable_probabilistic_mode/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On the Hardness of Approximating Distributions with Tractable Probabilistic Models

**会议**: NeurIPS 2025  
**arXiv**: [2506.01281](https://arxiv.org/abs/2506.01281)  
**代码**: 无  
**领域**: 模型压缩 / 概率模型  
**关键词**: 概率电路, 可处理概率模型, 近似建模, NP-hardness, 表达效率  
**网页版**: [https://papernotes.org/NeurIPS2025/model_compression/on_the_hardness_of_approximating_distributions_with_tractable_probabilistic_mode/](https://papernotes.org/NeurIPS2025/model_compression/on_the_hardness_of_approximating_distributions_with_tractable_probabilistic_mode/)  

## 一句话总结
本文证明了用可处理概率模型（如分解概率电路）在有界f-散度下近似任意分布是NP-hard的，并证明了在近似建模条件下分解PC和（确定性+分解）PC之间存在指数级大小差距，揭示了近似放宽并不能缓解精确建模中的复杂度瓶颈。

## 研究背景与动机
概率模型面临表达能力和推理效率之间的根本权衡。可处理概率模型（TPMs），尤其是概率电路（PCs），通过施加结构约束来保证特定查询（如边际概率、MAP推理）的高效计算。然而，这些结构约束可能导致模型的紧凑表示能力受限——已有大量关于不同电路族"精确"表达效率的研究。

**现有痛点**：
- 几乎所有关于PC表达效率的研究都关注精确表示，但实际学习中目标是近似而非精确表示数据分布
- 精确表示常需要指数级大小膨胀（例如从分解PC到确定性+分解PC）。一个自然的问题是：允许小的近似误差能否避免这种指数级膨胀？

**核心矛盾**：近似建模在实践中具有两方面意义：(1) 学习算法的假设空间限制——如果某PC族无法以有界误差近似目标分布，则任何学习算法都会失败；(2) 近似编译推理——将贝叶斯网络近似编译为PC后做精确推理。但近似建模是否比精确建模更"容易"？

**切入角度**：从计算复杂性理论出发，通过SAT归约证明NP-hardness，通过Sauerhoff函数构造证明指数级分离。

## 方法详解

### 整体框架
本文不提出算法，而是建立一系列理论结果：(1) 证明用支持可处理边际的模型对任意分布做有界f-散度近似是NP-hard；(2) 证明分解PC和确定性+分解PC之间在近似建模下的指数级大小差距；(3) 分析近似建模与近似推理之间的关系。

### 关键设计

1. **NP-hardness证明（定理3.4/3.5）**:

    - **归约思路**：从SAT问题归约。给定布尔公式$\hat{P}$，构造新的布尔公式$\hat{P}' = (Y \wedge \hat{P}) \vee (\neg Y \wedge X_1 \wedge \cdots \wedge X_n)$
    - 关键洞察：如果$\hat{P}$可满足，则规范化分布P中Y=1的概率≥1/2；否则为0。任何TV距离<1/4的近似Q都必须保留这一区分
    - 因此判定$Q(Y=1) \geq 1/4$等价于判定$\hat{P}$的可满足性
    - 推论：对任何k-凸f-散度$D_f$，以有界$k\epsilon^2$-$D_f$近似建模是NP-hard
    - 意义：这不仅适用于分解PC，而适用于所有支持可处理边际的模型类（包括和方电路、概率生成电路、行列式点过程等）

2. **指数级大小差距（定理4.1）**:

    - **构造**：使用Sauerhoff函数$S_n$——定义在$n \times n$矩阵上的布尔函数，当行和或列和的模3的异或满足特定条件时为1
    - $S_n$可被O(n²)大小的DNNF（分解否定范式）精确表示，其对应的分解PC $P_n$也是O(n²)大小
    - **证明链**：(a) 有界TV距离的确定性+分解PC近似器→弱近似对应布尔函数的d-DNNF（通过概率阈值剪枝）；(b) Sauerhoff已证明$S_n$的弱近似d-DNNF需要$2^{\Omega(n)}$大小
    - **结论**：对$P_n$的ε-TV近似（ε ≤ 1/16 - Ω(1/Poly(n²))），任何确定性+分解PC需要$2^{\Omega(n)}$大小

3. **近似建模与近似推理的关系（第5节）**:

    - **正面结果**：有界TV距离→边际的绝对近似（定理5.1/5.2）；有界TV距离→MAP的绝对近似（定理5.3/5.4）
    - **负面结果**：有界TV距离≠条件概率或条件MAP的绝对近似（定理5.5）——通过构造反例，TV距离<ε但条件查询误差可任意大
    - 也不蕴含边际的相对近似（命题3.2）
    - **实际含义**：即使成功完成了近似编译（本身已是NP-hard），也只能保证边际和MAP的绝对近似，不能保证条件查询的近似

### 损失函数 / 训练策略
本文为纯理论工作，无训练过程。核心度量是f-散度族（包括KL散度、TV距离、χ²散度等），通过k-凸性统一框架连接不同散度度量。

## 实验关键数据

### 主要理论结果

| 结论 | 条件 | 适用范围 |
|------|------|---------|
| 近似建模NP-hard | ε < 1/4, 任意k-凸f-散度 | 所有支持可处理边际的模型 |
| 指数级分离 | ε ≤ 1/16 - Ω(1/Poly(n²)) | 分解PC vs 确定性+分解PC |
| 有界TV→边际绝对近似 | D_TV(P‖Q) < ε | 任意分布 |
| 有界TV→MAP绝对近似 | D_TV(P‖Q) < ε | 任意分布 |
| 有界TV⇏条件概率近似 | 任意ε > 0 | 存在反例分布 |

### 关键推论

| 散度 | NP-hard阈值 | 说明 |
|------|------------|------|
| TV距离 | ε < 1/4 | 直接从定理3.5 |
| KL散度 | D_KL < 1/8 | 由Pinsker不等式推得 |
| χ²散度 | 相应阈值 | 由k-凸性推得 |

### 关键发现
- 近似建模并不比精确建模"更容易"——NP-hardness在近似设置下持续存在
- 分解PC和确定性+分解PC之间的指数级差距在精确和近似建模下均存在
- 近似编译方案（先近似编译为PC再做精确推理）的可行性受到根本限制

## 亮点与洞察
- **首次证明概率分布近似建模的NP-hardness**：之前只有精确建模和逻辑电路近似的困难性结果，本文首次将结果推广到概率分布
- **统一框架**：通过k-凸f-散度族统一了多种常用散度度量的困难性结果
- **精确→近似的无缝推广**：Sauerhoff函数从逻辑电路的精确分离优雅地推广到概率电路的近似分离
- **推理保证的精确刻画**：清晰地界定了近似建模能和不能保证哪些推理查询的近似

## 局限与展望
- 仅考虑布尔变量，连续变量或混合变量的情况未覆盖
- 指数级分离的TV距离阈值（1/16）较小，更大阈值下的结果未知
- 没有提供构造性的近似算法或实际可行的解决方案
- 对深度学习中实际使用的模型（如扩散模型、Transformer）的直接启示有限
- 负面结果（条件查询无法保证）缺少正面建议：何种额外条件可以保证？

## 相关工作与启发
- **vs Martens & Medabalimi**: 他们证明了逼近某些函数需要PC序列收敛但大小指数增长；本文允许非零误差且适用于更广模型类
- **vs De Colnet & Mengel**: 他们研究了逻辑电路的近似编译困难性；本文推广到概率电路和分布近似
- **vs Chubarian & Turán**: 他们研究了贝叶斯分类器的可解释性和OBDD近似；本文关注更一般的概率建模
- **启发**：对PC/TPM学习和知识编译的实践者——即使允许近似，也不能无限增加模型族的推理能力而保持模型紧凑

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次将近似困难性推广到概率分布和可处理模型，但核心技术（SAT归约、Sauerhoff函数）来自已有工作
- 实验充分度: ⭐⭐⭐ 纯理论论文，无实验验证，但理论结果自洽完整
- 写作质量: ⭐⭐⭐⭐⭐ 定义清晰、证明严谨、结论表述精确，论文组织逻辑性强
- 价值: ⭐⭐⭐⭐ 为概率电路和可处理概率模型社区提供了重要的理论基础，但与主流深度学习实践的关联较弱

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Exploiting Weight-Space Symmetries for Approximating Curvature](../../ICML2026/model_compression/exploiting_weight-space_symmetries_for_approximating_curvature.md)
- [\[NeurIPS 2025\] REOrdering Patches Improves Vision Models](reordering_patches_improves_vision_models.md)
- [\[NeurIPS 2025\] Geometry of Decision Making in Language Models](geometry_of_decision_making_in_language_models.md)
- [\[NeurIPS 2025\] Knowledge Distillation Detection for Open-weights Models](knowledge_distillation_detection_for_open-weights_models.md)
- [\[NeurIPS 2025\] Elastic ViTs from Pretrained Models without Retraining](elastic_vits_from_pretrained_models_without_retraining.md)

</div>

<!-- RELATED:END -->
