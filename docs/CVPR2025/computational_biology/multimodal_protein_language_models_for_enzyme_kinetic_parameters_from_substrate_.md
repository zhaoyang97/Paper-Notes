---
title: >-
  [论文解读] Multimodal Protein Language Models for Enzyme Kinetic Parameters: From Substrate Recognition to Conformational Adaptation
description: >-
  [CVPR2025][计算生物][酶动力学预测] 提出 ERBA 适配器，将酶动力学预测建模为"底物识别→构象适应"的分阶段条件化过程，通过 MRCA 注入底物语义、G-MoE 融合活性位点3D几何、ESDA 保持 PLM 先验，在 kcat/Km/Ki 三个动力学端点上一致超越现有方法。 - 酶动力学参数（kcat、Km、…
tags:
  - "CVPR2025"
  - "计算生物"
  - "酶动力学预测"
  - "蛋白质语言模型"
  - "多模态融合"
  - "混合专家"
  - "分布对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/computational_biology/multimodal_protein_language_models_for_enzyme_kinetic_parameters_from_substrate_/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/computational_biology/multimodal_protein_language_models_for_enzyme_kinetic_parameters_from_substrate_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Multimodal Protein Language Models for Enzyme Kinetic Parameters: From Substrate Recognition to Conformational Adaptation

**会议**: CVPR2025  
**arXiv**: [2603.12845](https://arxiv.org/abs/2603.12845)  
**代码**: 待确认  
**领域**: 计算生物  
**关键词**: 酶动力学预测, 蛋白质语言模型, 多模态融合, 混合专家, 分布对齐  
**网页版**: [https://papernotes.org/CVPR2025/computational_biology/multimodal_protein_language_models_for_enzyme_kinetic_parameters_from_substrate_/](https://papernotes.org/CVPR2025/computational_biology/multimodal_protein_language_models_for_enzyme_kinetic_parameters_from_substrate_/)  

## 一句话总结

提出 ERBA 适配器，将酶动力学预测建模为"底物识别→构象适应"的分阶段条件化过程，通过 MRCA 注入底物语义、G-MoE 融合活性位点3D几何、ESDA 保持 PLM 先验，在 kcat/Km/Ki 三个动力学端点上一致超越现有方法。

## 研究背景与动机

- 酶动力学参数（kcat、Km、Ki）的准确预测对高通量蛋白质设计和合成生物学至关重要，可在湿实验前筛选大量候选酶
- 现有方法（DLKcat、UniKP、CataPro、CatPred）将酶和底物的表示通过浅层操作（拼接、单层交叉注意力）融合后直接回归，隐式地将催化视为静态兼容性问题
- 实际催化过程包含两个阶段：(1) 底物识别与定位，(2) 活性位点构象适应以稳定过渡态——两个阶段共同决定动力学参数
- PLM 虽提供了丰富的进化约束和生化先验，但现有工作仅被动使用 PLM 特征，未显式地以底物和几何信息条件化 PLM；且天真注入3D信息可能破坏预训练的生化语义

## 方法详解

### 整体框架：Enzyme-Reaction Bridging Adapter (ERBA)

将动力学预测重新建模为分阶段条件化：ŷ = G^(2)(M^(1)(S_e, S_m), S_g)，先底物识别后构象适应，与酶学机制对齐。

### Stage 1: Molecular Recognition Cross-Attention (MRCA)

- 酶序列经 PLM 浅层编码为残基嵌入 H_e ∈ R^{Le×D}，底物 SMILES 经 MPNN 编码为 H_m ∈ R^{Lm×D}
- 通过单层交叉注意力，以酶嵌入为 Query、底物嵌入为 Key/Value，计算注意力矩阵将底物语义注入酶表示
- 残差连接 + LayerNorm 产生底物感知表示 H^(1)，突出与底物相关的残基

### Stage 2: Geometry-aware Mixture-of-Experts (G-MoE)

- 活性位点残基由 E-GNN 编码为几何描述符 H_g
- G-Gating & Router：将 MRCA 输出的口袋区域 token 与几何描述符池化拼接，经 softmax 门控 + Top-k 稀疏激活（n=4 专家，k=2）
- 每个专家执行口袋局部的几何调制低秩适配：通过低秩矩阵 U_n, V_n 和几何偏置 B_n 对口袋区域做条件激励，非口袋残基保持不变
- 稀疏聚合后经 MLP 得到最终几何条件化表示 H^(2)
- 平衡正则项 L_{G-MoE} 防止专家坍塌

### Enzyme-Substrate Distribution Alignment (ESDA)

- 核心思想：在 RKHS（再生核希尔伯特空间）中通过 RBF 核 MMD 对齐三阶段表示的分布
- 对齐 H^(1) 与 H^(0)（序列嵌入）、H^(2) 与 H^(0) 的分布距离
- 确保底物和几何信息的注入在 PLM 语义流形内演化，而非漂移到新流形
- 带宽 σ 通过中位数启发式设定，使用无对角线归一化 mini-batch MMD 估计器

### 预测头与训练目标

- 在 log10 空间回归，使用异方差高斯 NLL 损失建模动力学常数的正性和乘性噪声
- 总损失：L = L_task + λ1·L_{G-MoE} + λ2·L_{ESDA}（λ1=0.01, λ2=0.1）
- 使用 LoRA（rank=8, scaling=16）对 PLM 顶层做参数高效微调

## 实验关键数据

### 数据集

- kcat: 23,197 条记录；Km: 41,174 条；Ki: 11,929 条（来自 BRENDA 和 SABIO-RK）

### 与 SOTA 对比（Table 1, Exp I）

| 方法 | kcat R² | kcat RMSE | Km R² | Km RMSE | Ki R² | Ki PCC |
|------|---------|-----------|-------|---------|-------|--------|
| CatPred | 0.40 | 1.30 | 0.49 | 0.93 | 0.45 | 0.60 |
| CataPro | 0.41 | 1.33 | 0.41 | 1.01 | - | - |
| **ERBA (Ours)** | **0.54** | **1.13** | **0.61** | **0.70** | **0.61** | **0.78** |

### OOD 泛化（Table 3, EITLEM 测试集）

| 方法 | kcat R² | kcat PCC | Km R² | Km PCC |
|------|---------|----------|-------|--------|
| EITLEM | 0.27 | 0.50 | 0.23 | 0.43 |
| CatPred | 0.25 | 0.46 | 0.30 | 0.45 |
| **Ours** | **0.50** | **0.70** | **0.55** | **0.69** |

### 消融实验（Table 4, Ki 端点）

- PLM Baseline → +MRCA: R² 0.49→0.51
- +G-MoE: R²→0.54
- +ESDA (完整): R²→0.61, PCC→0.78

### 骨干缩放

- ERBA 在 ESM2 (8M→3B)、ProtT5-3B、Ankh3 (1.8B/5.7B) 上均一致提升，与模型规模和预训练方案正交

## 亮点

1. **机制对齐的问题建模**：将催化过程分解为底物识别和构象适应两个阶段，用 MRCA 和 G-MoE 分别对应，比浅层融合更有生物学依据
2. **分布级对齐 (ESDA)**：用 RKHS 中的 MMD 做分布对齐而非特征对齐，优雅地解决了多模态微调中 PLM 语义漂移问题
3. **几何感知稀疏路由**：G-MoE 根据口袋拓扑和序列-底物特征联合路由，仅激活2/4专家，既保持稀疏性又捕获口袋异质性
4. **强 OOD 泛化**：在 EITLEM 测试集上 kcat R² 从次优的 0.27 跳到 0.50，说明机制对齐有效提升了分布外泛化
5. **跨骨干通用性**：从 8M 到 5.7B 参数的 PLM 均获得一致增益

## 局限性

1. 3D 结构依赖预测工具（OpenFold/ESMFold），结构预测误差会传播到动力学预测
2. 仅处理单底物场景，未考虑辅因子、突变组合和时间分辨结构变化
3. Ki 数据集较小（11,929 条），部分酶类别（如 EC-6 Ligases）样本极少（21条），预测性能受限
4. 异方差高斯假设可能对极端值（如极快/极慢酶）拟合不足
5. G-MoE 专家数固定为4，未探讨不同专家数的影响

## 评分

- 新颖性: ⭐⭐⭐⭐ — 机制对齐的分阶段条件化建模和 RKHS 分布对齐是显著创新
- 实验充分度: ⭐⭐⭐⭐ — 三端点、多骨干、OOD、消融、融合顺序均有详细实验
- 写作质量: ⭐⭐⭐⭐ — 动机清晰，公式严谨，但部分符号较密
- 价值: ⭐⭐⭐⭐ — 为酶动力学预测提供了通用的多模态 PLM 适配方案

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Steering Protein Language Models](../../ICML2025/computational_biology/steering_protein_language_models.md)
- [\[ACL 2025\] Concept Bottleneck Language Models For Protein Design](../../ACL2025/computational_biology/concept_bottleneck_language_models_for_protein_design.md)
- [\[NeurIPS 2025\] g-DPO: Scalable Preference Optimization for Protein Language Models](../../NeurIPS2025/computational_biology/g-dpo_scalable_preference_optimization_for_protein_language_models.md)
- [\[CVPR 2025\] SHREC: A Spectral Embedding-Based Approach for Ab-Initio Reconstruction of Helical Molecules](shrec_a_spectral_embedding-based_approach_for_ab-initio_reconstruction_of_helica.md)
- [\[ICML 2025\] Elucidating the Design Space of Multimodal Protein Language Models](../../ICML2025/computational_biology/elucidating_the_design_space_of_multimodal_protein_language_models.md)

</div>

<!-- RELATED:END -->
