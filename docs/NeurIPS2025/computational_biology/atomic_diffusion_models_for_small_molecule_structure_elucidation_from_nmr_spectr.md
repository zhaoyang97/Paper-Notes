---
title: >-
  [论文解读] Atomic Diffusion Models for Small Molecule Structure Elucidation from NMR Spectra
description: >-
  [NEURIPS2025][计算生物][NMR光谱] 提出 ChefNMR，首个基于 3D 原子扩散模型的端到端框架，仅从 1D NMR 光谱和化学式直接预测未知小分子（尤其是复杂天然产物）的分子结构，在合成和实验数据集上均达到 SOTA。 天然产物的重要性：天然产物（次级代谢物）贡献了超过一半的 FDA 批准小分子药物…
tags:
  - "NEURIPS2025"
  - "计算生物"
  - "NMR光谱"
  - "分子结构解析"
  - "扩散模型"
  - "天然产物"
  - "3D分子生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/computational_biology/atomic_diffusion_models_for_small_molecule_structure_elucidation_from_nmr_spectr/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/computational_biology/atomic_diffusion_models_for_small_molecule_structure_elucidation_from_nmr_spectr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Atomic Diffusion Models for Small Molecule Structure Elucidation from NMR Spectra

**会议**: NEURIPS2025  
**arXiv**: [2512.03127](https://arxiv.org/abs/2512.03127)  
**代码**: [GitHub](https://github.com/zhonge/ChefNMR)  
**领域**: 计算生物  
**关键词**: NMR光谱, 分子结构解析, 扩散模型, 天然产物, 3D分子生成  
**网页版**: [https://papernotes.org/NeurIPS2025/computational_biology/atomic_diffusion_models_for_small_molecule_structure_elucidation_from_nmr_spectr/](https://papernotes.org/NeurIPS2025/computational_biology/atomic_diffusion_models_for_small_molecule_structure_elucidation_from_nmr_spectr/)  

## 一句话总结

提出 ChefNMR，首个基于 3D 原子扩散模型的端到端框架，仅从 1D NMR 光谱和化学式直接预测未知小分子（尤其是复杂天然产物）的分子结构，在合成和实验数据集上均达到 SOTA。

## 研究背景与动机

**天然产物的重要性**：天然产物（次级代谢物）贡献了超过一半的 FDA 批准小分子药物，包括青霉素、紫杉醇等重磅药物，其功能与分子结构密切相关。

**NMR 是核心技术**：核磁共振（NMR）光谱是小分子结构解析的基石技术，通过化学位移、峰强度和 J 耦合模式编码原子的局部化学环境和连接性信息。

**逆问题极其困难**：从 NMR 光谱反推分子结构是一个高度挑战性的逆问题，传统方法依赖大量人工经验和时间，即使有计算辅助仍然效率低下。

**现有 ML 方法的局限**：已有方法要么只预测子结构而非完整分子，要么依赖更丰富的 2D NMR 等额外输入，或仅能处理原子数 ≤101 的简单分子，无法扩展到复杂天然产物。

**扩散模型的崛起**：扩散生成模型在 3D 分子生成、蛋白质结构预测等任务中展现出强大能力，且非等变 Transformer 在可扩展性上优于等变 GNN。

**核心动机**：将 NMR 结构解析建模为条件 3D 原子扩散生成问题，同时构建大规模天然产物 NMR 数据集以覆盖复杂化学多样性。

## 方法详解

### 整体框架

ChefNMR 将分子-光谱对表示为 $(\mathbf{A}, \mathbf{X}, \mathcal{S})$，其中 $\mathbf{A}$ 为原子类型独热编码，$\mathbf{X} \in \mathbb{R}^{N\times3}$ 为 3D 坐标，$\mathcal{S}=(\mathbf{s}_H, \mathbf{s}_C)$ 为 ¹H 和 ¹³C NMR 光谱。目标是学习条件分布 $p(\mathbf{X}|\mathbf{A}, \mathcal{S})$。

### 三个核心设计

**1. NMR-ConvFormer（光谱编码器）**

- **卷积分词器**：两层 1D 卷积 + ReLU + max-pooling，独立处理 ¹H 和 ¹³C 光谱，捕获峰强度和裂分模式等局部特征，同时降低序列长度。
- **Transformer 编码器**：对 token 序列加入位置嵌入和类型嵌入后，通过多头自注意力和前馈网络建模谱内和谱间的全局依赖关系（如同一化学基团在两种光谱中的对应信号）。
- **多头注意力池化（MAP）**：使用可学习的 [CLS] token 通过最终自注意力层聚合信息，经过 LayerNorm 和线性投影得到固定大小的条件向量 $\mathbf{z}_\mathcal{S}$。

**2. 条件 3D 原子扩散模型（DiT）**

- 基于 EDM 框架，模型 $D_\theta$ 从加噪坐标 $\mathbf{X}_\sigma = \mathbf{X}_0 + \mathbf{n}$ 预测干净坐标 $\hat{\mathbf{X}}_0$。
- 输入 token 由加噪坐标 $\mathbf{X}_\sigma$ 与原子类型 $\mathbf{A}$ 拼接后经 MLP 投影得到。
- 噪声级别 $\sigma$ 通过频率编码和 MLP 嵌入后与光谱嵌入 $\mathbf{z}_\mathcal{S}$ 相加，形成条件向量。
- 通过 adaLN-Zero（自适应层归一化）将条件信息注入 DiT block。
- 两个变体：ChefNMR-S（134M 参数）和 ChefNMR-L（462M 参数）。

**3. 随机坐标增强 + Classifier-Free Guidance**

- 训练时对每个分子的多个构象随机采样一个，并施加随机刚体变换（平移+旋转），促进学习 SE(3) 不变表示。
- 分类器自由引导（CFG）：训练时以 $p_H=0.1$、$p_C=0.1$、$p_{both}=0.1$ 的概率分别丢弃 ¹H、¹³C 或两者光谱，推理时通过引导权重 $\omega$ 组合条件/无条件预测。

### 损失函数

$$\mathcal{L} = \lambda(\sigma)\mathcal{L}_{\text{MSE}}(\hat{\mathbf{X}}_0, \mathbf{X}_0) + \mathcal{L}_{\text{smooth\_lddt}}(\hat{\mathbf{X}}_0, \mathbf{X}_0)$$

- **MSE 损失**：全局结构对齐，$\|\hat{\mathbf{X}}_0 - \mathbf{X}_0\|_2^2$。
- **Smooth LDDT 损失**：借鉴 AlphaFold3，基于原子对距离偏差的局部几何精度指标，使用 sigmoid 平滑化，阈值 $t_k \in \{0.5, 1.0, 2.0, 4.0 \text{Å}\}$。该损失确保局部化学有效性（如键长），弥补 MSE 对局部几何捕获不足的缺陷。

## 实验

### 数据集

| 数据集 | 类型 | 分子数 | 原子范围 | 特点 |
|---------|------|--------|----------|------|
| SpectraBase | 合成 | 141K | [3, 59] | 简单分子 |
| USPTO | 合成 | 745K | [8, 101] | 化学反应中的分子 |
| SpectraNP | 合成 | 111K | [4, 274] | 复杂天然产物（本文构建） |
| SpecTeach | 实验 | 238 | - | 简单分子，2种溶剂 |
| NMRShiftDB2 | 实验 | 23K | - | ¹³C，>7种溶剂 |

### 合成数据性能（Table 2 关键数据）

| 数据集 | 方法 | Top-1 Acc% | Top-10 Acc% | Top-1 Sim |
|--------|------|-----------|------------|-----------|
| SpectraBase | Hu et al. | 45.24 | 67.38 | 0.686 |
| SpectraBase | **ChefNMR-L** | **72.04** | **88.20** | **0.833** |
| USPTO | Alberts et al. | 73.38 | 89.98 | N/A |
| USPTO | **ChefNMR-L** | **81.57** | **93.01** | **0.912** |
| SpectraNP | Hu et al. | 19.26 | 39.87 | 0.585 |
| SpectraNP | **ChefNMR-L** | **40.15** | **65.74** | **0.631** |

### 实验数据零样本泛化

- SpecTeach：ChefNMR 达到 56% top-1 准确率，大幅超越 Hu et al. 和 NMR-DiGress。
- NMRShiftDB2：ChefNMR 达到 21% top-1 准确率，在含噪声、溶剂峰的实验光谱上仍能正确生成结构。

### 消融实验关键发现（Table 3）

| 消融项 | Top-1 Acc% | 影响 |
|--------|-----------|------|
| 完整 ChefNMR-S | 69.15 | 基准 |
| 去掉坐标增强 | 49.75 | **下降 19.4%，最关键组件** |
| 去掉 Smooth LDDT | 68.31 | 小幅下降 |
| 去掉卷积分词器 | 61.78 | 下降 7.4% |
| 去掉 MAP 池化 | 62.97 | 下降 6.2% |
| 去掉 Dropout | 65.48 | 下降 3.7% |

**核心发现**：(1) 坐标增强贡献最大（+20%），学习 SE(3) 不变性至关重要；(2) 3D 扩散表示全面优于化学语言模型和图扩散模型；(3) 性能随模型和数据规模提升，扩大 SpectraNP 有望进一步提升天然产物解析能力；(4) 错误预测仍保持化学有效性和结构相似性。

## 亮点

1. **首创性**：首个将 3D 原子扩散模型应用于 NMR 结构解析的工作，突破了化学语言模型和图模型的表示瓶颈。
2. **可扩展到复杂天然产物**：能处理最多 274 个原子的分子，远超先前方法的 101 原子上限。
3. **SpectraNP 数据集**：构建了 111K 天然产物的大规模合成 NMR 数据集，填补了领域数据空白。
4. **实验光谱泛化**：仅在合成数据上训练，零样本迁移到含噪声、溶剂峰的真实实验光谱仍表现出色。
5. **设计决策有充分消融支持**：坐标增强、LDDT 损失、ConvFormer 各组件贡献清晰明了。

## 局限性

1. **无立体化学预测**：当前方法移除了立体信息，无法区分对映体/非对映体，而这对药物化学至关重要。
2. **依赖合成光谱训练**：使用 MestReNova 模拟光谱训练，合成-实验域差距仍然存在。
3. **缺乏置信度估计**：模型无法告知化学家对预测结构的置信程度，限制实际应用。
4. **仅使用 1D NMR**：未利用 2D NMR（如 COSY、HSQC）等更丰富的结构信息。
5. **SpectraNP 上准确率仍较低**：复杂天然产物 top-1 仅 40%，距离实用仍有较大差距。

## 相关工作

- **NMR 光谱预测（正问题）**：量子化学模拟和 ML 方法可预测分子的 NMR 光谱，用于生成训练数据。
- **化学语言模型**：Hu et al. 使用多任务 Transformer 预测 SMILES；Alberts et al. 从 NMR 峰列表生成 SMILES，但均基于序列表示。
- **图扩散模型**：DiGress 等离散图扩散方法通过 Markov 链生成分子图，但难以扩展到大分子。
- **3D 分子扩散模型**：等变 GNN（EDM、GeoDiff）vs. 非等变 Transformer（EQGAT-diff、AlphaFold3），后者在可扩展性上更优。ChefNMR 将 DiT 首次引入 NMR 条件生成。

## 评分

- 新颖性: ⭐⭐⭐⭐ — 首次将 3D 原子扩散+DiT 用于 NMR 结构解析，问题建模视角新颖
- 实验充分度: ⭐⭐⭐⭐ — 多数据集（合成+实验）、多基线、详细消融，但缺乏实际化学家评估
- 写作质量: ⭐⭐⭐⭐ — 背景动机清晰，方法描述完整，图表质量高
- 价值: ⭐⭐⭐⭐ — 对药物发现和天然产物研究有重要加速潜力，但复杂分子准确率仍需提升

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] One Small Step with Fingerprints, One Giant Leap for De Novo Molecule Generation from Mass Spectra](one_small_step_with_fingerprints_one_giant_leap_for_de_novo_molecule_generation_.md)
- [\[NeurIPS 2025\] KLASS: KL-Guided Fast Inference in Masked Diffusion Models](klass_kl-guided_fast_inference_in_masked_diffusion_models.md)
- [\[NeurIPS 2025\] Consistent Sampling and Simulation: Molecular Dynamics with Energy-Based Diffusion Models](consistent_sampling_and_simulation_molecular_dynamics_with_energy-based_diffusio.md)
- [\[AAAI 2026\] Apo2Mol: 3D Molecule Generation via Dynamic Pocket-Aware Diffusion Models](../../AAAI2026/computational_biology/apo2mol_3d_molecule_generation_via_dynamic_pocket-aware_diff.md)
- [\[NeurIPS 2025\] Fractional Diffusion Bridge Models](fractional_diffusion_bridge_models.md)

</div>

<!-- RELATED:END -->
