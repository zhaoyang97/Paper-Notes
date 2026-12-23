---
title: >-
  [论文解读] A Quality-Guided Mixture of Score-Fusion Experts Framework for Human Recognition
description: >-
  [ICCV 2025][多模态VLM][全身生物特征识别] 提出 Quality-guided Mixture of score-fusion Experts (QME) 框架，通过质量引导的 MoE 策略对来自不同生物特征模态（人脸、步态、身体）的相似度分数进行可学习融合，配合伪质量损失和分数三元组损失，在多个全身生物特征识别基准上达到 SOTA。
tags:
  - "ICCV 2025"
  - "多模态VLM"
  - "全身生物特征识别"
  - "分数融合"
  - "混合专家"
  - "质量评估"
  - "多模态融合"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/multimodal_vlm/a_qualityguided_mixture_of_scorefusion_experts_framework_for/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/multimodal_vlm/a_qualityguided_mixture_of_scorefusion_experts_framework_for/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Quality-Guided Mixture of Score-Fusion Experts Framework for Human Recognition

**会议**: ICCV 2025  
**arXiv**: [2508.00053](https://arxiv.org/abs/2508.00053)  
**代码**: [GitHub](https://github.com/jiezhu23/QME_ICCV25)  
**领域**: 多模态VLM  
**关键词**: 全身生物特征识别, 分数融合, 混合专家, 质量评估, 多模态融合  
**网页版**: [https://papernotes.org/ICCV2025/multimodal_vlm/a_qualityguided_mixture_of_scorefusion_experts_framework_for/](https://papernotes.org/ICCV2025/multimodal_vlm/a_qualityguided_mixture_of_scorefusion_experts_framework_for/)  

## 一句话总结

提出 Quality-guided Mixture of score-fusion Experts (QME) 框架，通过质量引导的 MoE 策略对来自不同生物特征模态（人脸、步态、身体）的相似度分数进行可学习融合，配合伪质量损失和分数三元组损失，在多个全身生物特征识别基准上达到 SOTA。

## 背景与动机

全身生物特征识别需要融合人脸识别 (FR)、步态识别 (GR)、行人重识别 (ReID) 等多个模态，以克服单一模态在低光照、遮挡、缺失特征等非理想条件下的局限性。传统方法主要有三种融合策略：

- **决策级融合**：各模态先独立做身份判断，再组合决策
- **特征级融合**：拼接不同模态的特征向量，但受限于模态间不一致性且需要成对多模态数据集
- **分数级融合**：整合各模型输出的相似度分数，计算效率高且模块化灵活

**现有方法的痛点**：
1. 传统分数融合（加权平均、Z-score、Min-Max 归一化等）忽略了不同模态分数分布的差异（如人脸模型输出余弦相似度 vs 步态模型输出欧式距离）
2. 为每个模型寻找最优融合权重非常困难，即使网格搜索也难以获得最优解
3. 缺乏对输入质量的感知能力，无法根据各模态的可靠程度动态调整权重

## 核心问题

如何在不重训练生物特征骨干网络的前提下，自适应地根据各模态输入质量，动态融合来自异构模型的相似度分数，以提升全身生物特征识别在开放集与闭合集场景下的性能？

## 方法详解

### 整体框架

QME 框架包含两个核心模块和两阶段训练流程：

**输入处理**：给定 N 个预训练模型，各自计算查询与画廊模板的相似度分数矩阵，拼接得到联合分数矩阵。

**归一化对齐**：通过 BatchNorm 层统一不同模态/模型的分数分布范围。对于使用欧式距离的模型，先通过 1/(1+Euc(q,g)) 映射到与余弦相似度一致的范围（越大越相似）。

**两阶段训练**：
1. 第一阶段：训练 Quality Estimator (QE)
2. 第二阶段：冻结 QE，训练 MoE 分数融合模型

### 关键设计

#### 1. Quality Estimator (QE) 与伪质量损失

**核心思想**：如果某模态的输入质量差（如侧脸、模糊步态），系统应减少对该模态的依赖，转向其他模态。

**QE 架构**：
- 从预训练模型中提取中间特征（多个 block 的中间层输出）
- 对中间特征计算均值和标准差，压缩维度
- 送入编码器，经 Sigmoid 输出查询级质量权重 w_n

**伪质量损失**（解决无人工质量标注的问题）：

L_rank = Σ MSELoss(w_i, ReLU((δ - r_i)/(δ - 1)))

其中 r_i 是查询特征在训练画廊中的排名结果，δ 是排名阈值超参数。直觉是：排名越靠前（r_i 越小），说明输入质量越高，伪质量标签越接近 1。

#### 2. Mixture of Score-fusion Experts (MoE 层)

- 包含 Z 个分数融合专家，每个专家是 3 层 MLP
- 每个专家接收归一化后的拼接分数矩阵，输出融合分数
- 路由网络以 QE 输出的质量权重为输入，生成各专家的贡献权重

**与传统 MoE 的关键区别**：传统 MoE 的路由器从输入 token 预测分配概率，但相似度分数是高层语义特征，缺乏关于查询质量的细粒度线索。因此 QME 使用 QE 的质量权重来指导路由。

**专家分工**（实验验证）：
- 默认 Z=2，令 p1 = w_n, p2 = 1 - p1
- ε1 在质量权重高时被优先选择，学会侧重人脸模态
- ε2 在质量权重低时贡献更大，学会侧重 ReID/步态模态
- 最终融合：S' = Σ p_z · S_z

#### 3. Score Triplet Loss

不同于原始三元组损失只关注相对距离，score triplet loss 直接约束分数的绝对值：

L_score = ReLU(S'_nm) + ReLU(m - S'_mat)

- 第一项 ReLU(S'_nm)：直接抑制非匹配分数至零以下
- 第二项 ReLU(m - S'_mat)：保证匹配分数超过非匹配分数至少 m（默认为 3）

这种设计直接优化 TAR@FAR、FNIR@FPIR 等基于阈值的评价指标。

### 损失函数 / 训练策略

**第一阶段**（训练 QE）：仅使用伪质量损失 L_rank

**第二阶段**（训练 MoE）：使用 L_score，冻结 QE

**训练细节**：
- 优化器：Adam，学习率 5e-5，权重衰减 1e-2
- 学习率策略：Cosine Annealing with Warm-up
- 每条轨迹采样 L=8 帧，聚合为查询级特征
- 预计算画廊特征（follow CAFace 策略）
- 开放集评估：构建 10 个随机子集（约 20% 测试集主体），报告中位数和标准差

## 实验关键数据

| 数据集 | 指标 | 本文 QME | 之前最好融合方法 | 说明 |
|--------|------|---------|---------------|------|
| CCVID | Rank-1/mAP/TAR@1%FAR | SOTA | 超越 Farsight, BSSF 等 | FR 模型本身已很强（正面照为主），融合提升有限 |
| MEVID | Rank-1/mAP/TAR@1%FAR | SOTA | 显著超越所有基线 | 多视角+远距离，FR 表现差，融合增益大 |
| LTCC | Rank-1/mAP/TAR@1%FAR/FNIR | SOTA | 两模态和三模态均最优 | 换装场景 |
| BRIAR (Face-Incl.) | TAR@0.1%FAR/R20/FNIR | SOTA | 超越 Farsight (82.4 TAR) | 大规模远距离，包含人脸 |
| BRIAR (Face-Restr.) | TAR@0.1%FAR/R20/FNIR | R20=90.6, SOTA | 显著超越所有方法 | 人脸质量差（侧面/远距），QME 优势最大 |

**关键发现**：
- QME 在所有数据集和所有指标上均达到最优或次优
- 在挑战性场景（MEVID、BRIAR Face-Restricted）中提升最为显著
- 与 SapiensID（CVPR 2025 全身识别 SOTA 模型）比较，QME 分数融合仍然更优
- 使用不同 QE 来源（AdaFace-QE vs CAL-QE）性能相当，展现了框架灵活性

### 消融实验要点

1. **Score Triplet Loss vs 标准 Triplet Loss**：L_score 在所有指标上显著优于 L_tri，额外的非匹配分数约束至关重要
2. **专家数量 Z**：Z 增大时性能逐步提升（Z=1→2），多专家能捕捉更多样化的融合策略
3. **QE 的作用**：有 QE 引导 vs 简单平均专家输出，QE 的质量感知加权进一步提升性能
4. **专家分工可视化**：在 BRIAR 上，ε1 在 Face-Included 场景更优（TAR@0.1%FAR），ε2 在 Face-Restricted 场景更优，验证了专家的自动分工
5. **QE 跨模态泛化**：使用 CAL（ReID 模型）训练的 QE 也能有效指导融合，性能与 AdaFace QE 相当

## 亮点

1. **无需人工质量标注**：通过排名结果生成伪质量标签，QE 可在任何数据集上训练
2. **即插即用**：不需要重训练任何骨干网络，只在分数层面操作，可适配任意异构模型组合
3. **质量感知路由的 MoE 设计**：用 QE 替代传统 MoE 的路由器，语义上更合理（分数本身缺乏质量信息）
4. **Score Triplet Loss**：直接对齐训练目标与评价指标（TAR@FAR），比标准三元组损失更有效
5. **强泛化性**：不同模态组合（2模态/3模态）、不同模型组合、不同数据集均有效

## 局限与展望

1. **专家数量有限**：仅实验了 Z=1,2，未深入探讨计算代价和收益平衡
2. **三模态融合不一定优于两模态**：在 LTCC 上三模态融合因弱人脸模态反而退化，框架对极弱模态的鲁棒性仍有提升空间
3. **QE 依赖预训练模型特征**：如果预训练模型本身偏差严重，QE 的质量判断可能受影响
4. **伪质量标签的粗糙性**：基于排名结果的伪标签是一种近似，可能不完全反映真实的生物特征质量
5. **仅在生物特征识别任务验证**：虽声称通用分数融合框架，但未在其他多模态任务中验证

## 与相关工作的对比

| 方法 | 类型 | 质量感知 | 可学习 | 多专家 | 适用场景 |
|------|------|---------|--------|--------|---------|
| Z-score/Min-Max | 统计归一化 | ✗ | ✗ | ✗ | 通用但次优 |
| Min/Max Fusion | 固定规则 | ✗ | ✗ | ✗ | 简单场景 |
| RHE | 直方图均衡 | ✗ | ✗ | ✗ | 分布对齐 |
| BSSF (SVM) | 可训练分类 | ✗ | ✓ | ✗ | 需要大量训练数据 |
| Farsight | 可训练融合 | ✗ | ✓ | ✗ | 需手动设权重 |
| GEFF | 画廊增强 | ✗ | 部分 | ✗ | 仅限两模态 |
| SapiensID | 端到端模型 | 隐式 | ✓ | ✗ | 需要大规模训练 |
| **QME (本文)** | **MoE 分数融合** | **✓** | **✓** | **✓** | **通用，任意模型组合** |

## 启发与关联

1. **质量感知融合是多模态系统的关键**：在现实部署中，不同模态的可靠性会随场景变化，质量感知机制对于安防监控等应用至关重要
2. **伪标签策略的可推广性**：排名结果作为伪质量标签的思路可推广到其他缺乏标注的质量评估任务
3. **分数级操作的优势**：相比特征级融合，分数级融合不需要成对数据集也不需要重训骨干网络，是实际部署中的实用选择
4. **MoE 在非 NLP 领域的应用启示**：将 MoE 应用于分数融合是一个有趣的跨领域迁移，关键创新在于用外部质量信号替代传统的输入驱动路由

## 评分

- **新颖性**: ⭐⭐⭐⭐ — MoE 用于分数融合 + 质量引导路由 + 伪质量损失，组合新颖
- **技术深度**: ⭐⭐⭐⭐ — 方法设计合理，各组件有明确的动机和理论支撑
- **实验充分度**: ⭐⭐⭐⭐ — 4 个数据集、多种基线、全面的消融和可视化分析
- **写作质量**: ⭐⭐⭐⭐ — 结构清晰，图表质量高
- **实用价值**: ⭐⭐⭐⭐⭐ — 即插即用，不需重训骨干，部署友好
- **总体**: ⭐⭐⭐⭐ (4/5) — 实用性强的多模态分数融合框架，对安防和识别领域有直接价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] MCMoE: Completing Missing Modalities with Mixture of Experts for Incomplete Multimodal Action Quality Assessment](../../AAAI2026/multimodal_vlm/mcmoe_completing_missing_modalities_with_mixture_of_experts_for_incomplete_multi.md)
- [\[ICML 2025\] Dynamic Mixture of Curriculum LoRA Experts for Continual Multimodal Instruction Tuning](../../ICML2025/multimodal_vlm/dynamic_mixture_of_curriculum_lora_experts_for_continual_multimodal_instruction_.md)
- [\[CVPR 2025\] Teaching Large Language Models to Regress Accurate Image Quality Scores Using Score Distribution](../../CVPR2025/multimodal_vlm/teaching_large_language_models_to_regress_accurate_image_quality_scores_using_sc.md)
- [\[ICCV 2025\] Chimera: Improving Generalist Model with Domain-Specific Experts](chimera_improving_generalist_model_with_domain-specific_experts.md)
- [\[ICML 2026\] Toward Structural Multimodal Representations: Specialization, Selection, and Sparsification via Mixture-of-Experts](../../ICML2026/multimodal_vlm/toward_structural_multimodal_representations_specialization_selection_and_sparsi.md)

</div>

<!-- RELATED:END -->
