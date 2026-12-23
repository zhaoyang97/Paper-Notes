---
title: >-
  [论文解读] Atomic Trajectory Modeling with State Space Models for Biomolecular Dynamics
description: >-
  [NeurIPS 2026][计算生物][生物分子动力学] 提出了首个基于状态空间模型（SSM）的全原子生物分子动力学生成框架 ATMOS，结合双向 Pairformer 隐状态转移与条件扩散解码，在单体蛋白与蛋白-配体复合物轨迹模拟中实现了线性时序复杂度与显著优于现有方法的精度。 阐明生物大分子的生物学功能与进行精确药物研…
tags:
  - "NeurIPS 2026"
  - "计算生物"
  - "生物分子动力学"
  - "分子动力学模拟"
  - "状态空间模型"
  - "构象轨迹生成"
  - "扩散模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Atomic Trajectory Modeling with State Space Models for Biomolecular Dynamics

**会议**: NeurIPS 2026  
**arXiv**: [2603.17633](https://arxiv.org/abs/2603.17633)  
**OpenReview**: [https://openreview.net/forum?id=L0wTe8olZP](https://openreview.net/forum?id=L0wTe8olZP)  
**领域**: 计算生物  
**关键词**: 生物分子动力学, 分子动力学模拟, 状态空间模型, 构象轨迹生成, 扩散模型  
**网页版**: [https://papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/](https://papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/)  

## 一句话总结
提出了首个基于状态空间模型（SSM）的全原子生物分子动力学生成框架 ATMOS，结合双向 Pairformer 隐状态转移与条件扩散解码，在单体蛋白与蛋白-配体复合物轨迹模拟中实现了线性时序复杂度与显著优于现有方法的精度。

## 研究背景与动机
阐明生物大分子的生物学功能与进行精确药物研发，高度依赖于对生物分子动态行为和构象转变过程的深入理解，而非仅仅依赖静态晶体结构。经典分子动力学（MD）模拟虽然以严格的物理定律与力场积分为基石，是研究热力学与动力学性质的金标准，但受制于纳秒至微秒尺度的微小积分步长，其计算开销极其昂贵，在探索生物学相关的长程时间尺度以及稀有构象跃迁事件时面临严重的算力瓶颈。

为了缓解模拟的算力重负，近年来深度生成模型逐渐兴起并分化为两大路线。第一类侧重于热力学平衡系综生成（如 AlphaFlow、BioEmu 等），通过模拟玻尔兹曼分布独立同分布（i.i.d.）地采样离散构象，但此类方法完全丢弃了时间相关性，无法揭示构象演化的动力学路径与中间过渡态。第二类尝试直接建模时序轨迹（如 MDGen、ConfRover、TEMPO 等），尽管引入了时间序列维度，但现有方案普遍存在两大约束：要么受限于 Transformer 自注意力机制的二次方复杂度与自回归累积漂移，要么依赖骨架粗粒化简化而无法处理包含小分子配体的复杂生物分子相互作用系统。

这一领域的核心矛盾在于：如何在保持全原子空间精细几何约束的同时，以低计算开销长程保持动力学轨迹的时间连续性与物理自洽性。现存框架在长程序列可扩展性与复杂多分子拓扑建模之间难以兼得。**核心 idea：将生物分子动力学模拟形式化为状态空间模型（SSM）序列建模任务，利用隐式相空间循环状态实现时间维度线性扩展，并结合改进的双向 Pairformer 状态转移核与全原子扩散解码器，构建起统一的单体蛋白与蛋白-配体复合物动力学生成基座。**

## 方法详解

### 整体框架
ATMOS 将生物分子轨迹生成抽象为条件自回归序列生成过程。给定系统的静态化学上下文 $\mathbf{a}$（包括原子类型、残基类型以及蛋白或配体归属标识）与初始全原子三维笛卡尔坐标 $\mathbf{x}_1 \in \mathbb{R}^{N \times 3}$，模型旨在自回归联合建模轨迹概率分布 $p_\theta(\mathbf{X} \mid \mathbf{x}_1, \mathbf{a}) = \prod_{t=1}^{T-1} p_\theta(\mathbf{x}_{t+1} \mid \mathbf{x}_{1:t}, \mathbf{a})$。

整个系统由三大模块紧密协同构成：几何编码器负责将当前帧全原子结构映射为紧凑耦合的潜空间强迫项；基于 Pairformer 参数化的状态转移核在隐式相空间中自回归向前推演时序动力学；扩散解码器则在当前隐状态引导下反向去噪还原出下一帧全原子三维坐标。在推理端，模型进一步引入双层时序生成协议以解耦快慢动力学。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：初始结构与化学上下文<br/>x_1 ∈ R^{N×3}, a ∈ R^{N×da}"] --> B["紧凑耦合隐状态与几何编码<br/>全原子局部注意力 + 距离直方图"]
    B --> C["双向 Pairformer 状态转移核<br/>隐式相空间推演与双向信息流"]
    C --> D["全原子结构扩散解码<br/>EDM 逆向去噪生成下一帧 x_{t+1}"]
    D --> E["双层时序采样协议<br/>粗粒度锚点外推 + 细粒度并行内插"]
    E --> F["输出：全原子时序动力学轨迹<br/>X ∈ R^{T×N×3}"]
```

### 关键设计

**1. 紧凑耦合隐状态与几何编码：在残基与原子分辨率间兼顾拓扑表征**

全原子尺度直接进行全局多体交互计算在长序列与大分子尺度下开销不可承受，而过度粗粒化（例如仅保留 $C_\alpha$ 骨架）又会彻底丧失配体对接及侧链微环境的关键几何信息。针对这一两难，ATMOS 设计了长度为 $L$（其中 $L \le N$）的耦合隐状态 $\mathbf{h}_t = (\mathbf{s}_t, \mathbf{z}_t)$。对于蛋白质分子，其原子特征被汇聚为残基级单一表征 $\mathbf{s}_t \in \mathbb{R}^{L \times d_s}$，而配体部分则逐原子保留分辨率；同时引入成对表征 $\mathbf{z}_t \in \mathbb{R}^{L \times L \times d_z}$ 刻画两两拓扑几何关系。

在每一时步，几何编码器 $\mathcal{E}_\theta$ 提取当前坐标 $\mathbf{x}_t$ 的瞬时几何强迫项 $\mathbf{v}_t = (\mathbf{v}_t^s, \mathbf{v}_t^z)$。成对强迫项 $\mathbf{v}_t^z[i,j]$ 由两中心原子间的距离直方图及局部坐标系投影单位向量拼接投影生成；单一表征强迫项 $\mathbf{v}_t^s$ 则通过原子局部注意力编码器处理原子级电荷、元素与类型后平均池化生成，作为类似经典力学外力驱动项输入到状态转移流程中。

**2. 双向 Pairformer 状态转移核：用神经状态空间模型模拟相空间演化**

传统状态空间模型主要依赖线性连续常微分方程离散化演化，无法拟合生物分子复杂且高阶的非线性相互作用场；而基于 Transformer 的因果自回归注意力则需要重复回溯全部历史，计算复杂度随时间步呈二次方增长。ATMOS 创新性地将状态转移核 $\mathcal{T}_\theta$ 参数化为一个改进的 Pairformer 神经网络堆栈 $\Phi_\theta$，其单步推理计算复杂度维持在 $O(1)$ 常数级，整体轨迹推演具备关于时间长度的严格线性复杂度。

隐状态 $\mathbf{h}_t$ 在物理上扮演着包含隐式动量、原子间瞬时作用力及恒温器热记忆的马尔可夫相空间表征。转移核融合上一时刻记忆 $\mathbf{h}_t$、几何强迫项 $\mathbf{v}_t$ 与可学习的时间步嵌入 $\tau_\theta(\Delta t)$ 进行状态跃迁：
$$(\mathbf{s}_{t+1}, \mathbf{z}_{t+1}) = \Phi_\theta\bigl(\mathbf{s}_t + \mathbf{v}_t^s + \tau_\theta(\Delta t), \; \mathbf{z}_t + \mathbf{v}_t^z + \tau_\theta(\Delta t)\bigr)$$
在内部结构中，Pairformer 包含 4 个级联模块，特别引入了从单一表征到成对表征的外和双向信息流（$\mathbf{z}_{ij} \leftarrow \mathbf{z}_{ij} + \mathbf{s}_i + \mathbf{s}_j$），并结合三角乘法更新、三角注意力与成对偏置自注意力，完整模拟分子内多体作用力的传播。

**3. 双层时序采样协议：关键帧外推与条件内插解耦快慢动力学**

在高维构象空间中进行纯自回归单步外推，微小的几何预测偏差会在长程模拟中持续放大，导致构象漂移与结构坍塌。受到生物物理中慢速大尺度集体运动与快速局部热涨落解耦现象的启发，ATMOS 提出了由关键帧生成器 $\mathcal{G}$ 与条件内插器 $\mathcal{I}$ 协同构成的粗细双层采样协议。

粗粒度模型以大时间步长 $\Delta t^{\text{kf}} = u \cdot \Delta t$（上采样倍率 $u > 1$）自回归推演关键帧构象骨干，确保全局构象转变轨迹的长程稳定性；随后，条件内插模型在固定端点构象 $(\mathbf{x}_t, \mathbf{x}_{t + \Delta t^{\text{kf}}})$ 和剩余时间视界 $t_{\text{rem}}$ 的强约束下，并行填补区间内全部细粒度时步（如 $1\text{ ns}$ 间隔）的高频热涨落。这种两阶段设计不仅有效阻断了自回归误差级联累积，还将局部插值过程转化为批量并行推理，使采样速度获得数倍的飞跃。

### 损失函数 / 训练策略
ATMOS 采用带有子序列采样的 Teacher-Forcing 机制在截断窗口上训练，优化目标包含潜在保真度损失与结构重构损失：
$$\mathcal{L} = \lambda_{\text{recon}} \mathcal{L}_{\text{recon}} + \lambda_{\text{disto}} \mathcal{L}_{\text{disto}}$$
其中潜在保真度损失 $\mathcal{L}_{\text{disto}}$ 在成对表征 $\mathbf{z}_t$ 上引入轻量级预测头，输出 64 个区间的距离概率分布并与目标几何计算交叉熵（权重 $\lambda_{\text{disto}} = 0.03$）；结构重构损失 $\mathcal{L}_{\text{recon}}$ 采用 EDM 扩散去噪形式，经 Kabsch 算法刚体对齐后最小化去噪坐标与目标帧的加权均方误差（权重 $\lambda_{\text{recon}} = 4.0$），其中对配体原子赋予更高的实体权重（配体 $w_{\text{entity}} = 11.0$，蛋白为 $1.0$）。模型初始权重继承自开源 AlphaFold3 复现版本 Protenix，几何编码器与转移核从头训练。

## 实验关键数据

### 主实验
在单体蛋白动力学基准 mdCATH（涵盖 5398 个结构域，测试集与训练集平均序列相似度仅 18.93%）上，ATMOS 与平衡态构象模型（AlphaFlow-MD、ESMFlow-MD）及前沿轨迹生成模型（MDGen、TEMPO、ConfRover）进行了 400 帧（步长 1ns）的全面评估。在蛋白-配体动力学基准 MISATO 上评估了配体局部动态与全复合物耦合动力学。

| 数据集 | 指标 | ATMOS (本文) | 最佳轨迹基线 | 提升 / 优势 |
|--------|------|-------------|-------------|-------------|
| mdCATH | 成对 RMSD Pearson $r$ ↑ | **0.92** | 0.73 (TEMPO) | +0.19 相关性大幅跃升 |
| mdCATH | 全局 RMSF Pearson $r$ ↑ | **0.90** | 0.67 (MDGen) | +0.23 局部涨落预测更准 |
| mdCATH | 根均 2-Wasserstein 距离 ($\mathcal{W}_2$) ↓ | **2.70 Å** | 3.86 Å (MDGen) | 误差降低 30.1% |
| mdCATH | 轨迹时序误差 t-RMSD Error ↓ | **1.79 Å** | 2.42 Å (TEMPO) | -0.63 Å 时序演化更保真 |
| mdCATH | 弱接触 Jaccard 相似度 $J$ ↑ | **0.65** | 0.57 (MDGen) | +0.08 捕捉生物功能接触 |
| MISATO (配体) | 配体 RMSF Pearson $r$ ↑ | **0.746** | 0.678 (DynamicBind) | +0.068 超越专属对接/动力学基线 |
| MISATO (配体) | 立体位阻冲突数 (Clashes) ↓ | **0.030** | 1.825 (DenoisingLD) | 物理自洽性显著增强 |
| MISATO (全复合物) | 全局 2-Wasserstein 距离 ($\mathcal{W}_2$) ↓ | **1.567 Å** | 1.992 Å (Boltz-2*) | 优于全数据训练的强基线 |

*注：Boltz-2 训练使用了全量 MISATO 数据存在潜在数据泄漏风险，且无法输出时间序列轨迹（无 t-RMSD 指标）。*

### 消融实验
在 mdCATH 测试集上针对双层采样机制和扩散采样随机性开展了系统消融。同时在 1gnla01 蛋白（139 残基，400ns 轨迹）上进行了推理效率与显存占用测试。

| 配置 | 成对 RMSD $r$ ↑ | 根均 $\mathcal{W}_2$ ↓ | t-RMSD Error ↓ | 说明 |
|------|---------------|----------------------|----------------|------|
| ATMOS 完整模型 | **0.92** | **2.70** | **1.79** | 结合双层时序采样与 SDE 随机扩散 |
| 去除双层采样 (w/o bi-level) | 0.88 | 3.06 | 2.03 | 纯自回归单步外推，误差沿时序累积漂移 |
| 确定性流 ODE 采样 | 0.73 | 3.89 | 3.22 | 丧失随机扩散热动力学探索，各指标剧烈恶化 |

在硬件效率对比中，生成 400ns 全原子轨迹时，传统 GPU 加速 MD 模拟（Amber24）耗时远大于 10 小时；基于因果 Transformer 的 ConfRover 耗时 0.467 小时（显存峰值 22.53 GB）；ATMOS 串行仅耗时 0.174 小时（显存峰值 3.445 GB），速度提升 2.7 倍且显存降低 85%；启用内插并行的 ATMOS-Parallel 耗时进一步压缩至 **0.044 小时（约 2.6 分钟）**，相比传统 MD 带来两个数量级以上的超强加速。

### 关键发现
- **随机扩散对于系综热多样性不可或缺**：将扩散 SDE 转换为确定性 ODE 导致各项指标断崖式下跌（弱接触相似度从 0.65 骤降至 0.26），证明分子热运动本质上需要随机项刻画朗之万热涨落。
- **双层采样显著抑制长程漂移**：缺少端点锚定内插机制时，自回归 t-RMSD 误差显著增大（1.79 Å 升至 2.03 Å），表明粗粒度主链锚定是长程时间保真度的核心保障。
- **SSM 架构带来极致推理加速**：相比回溯全部历史的因果自注意力架构，状态空间模型的常数单步开销消除了长序列内存与计算暴涨，配合批量插值在单卡 RTX 4090 上展现出实用级吞吐能力。

## 亮点与洞察
- **将生物相空间映射至神经状态空间**：将隐状态赋予类似广义动量与作用力记忆的物理隐喻，完美贴合马尔可夫动力学假设，用线性复杂度 SSM 突破了因果注意力在长序列分子动力学上的计算壁垒。
- **全原子精度与残基级粗粒度的精巧折中**：通过残基级单一隐状态与全原子几何编码/扩散解码解耦，既保留了配体原子与侧链相互作用的化学精度，又压低了转移核的多体计算维度。
- **宏观慢变与微观快涨落的层级化解耦**：双层采样协议不仅是算法层面的并行加速技巧，更符合生物大分子在物理上“慢速构象转变主导功能、快速局部热涨落探索局部极小”的多时间尺度动力学规律。

## 局限与展望
- **作者承认的局限**：当前模型分别针对 mdCATH 与 MISATO 以及各自的粗细时间步长独立训练了专有权重，尚未形成一套单模型覆盖任意时间步长与跨体系尺度的通用动力学大模型。
- **外部观察的局限**：固定 stride 训练可能使模型对不同物理温度与极端非平衡弛豫过程的泛化存在先验偏置；此外配体脱结合（unbinding）与大尺度变构折叠等极低概率动力学事件仍需更长尺度的轨迹数据支撑验证。
- **后续改进方向**：探索引入连续时间步长随机采样的统一自适应步长转移机制，并进一步融合物理先验能量约束，朝向通用生物动力学基础模型（Dynamics Foundation Model）演进。

## 相关工作与启发
- **vs AlphaFlow / BioEmu**: AlphaFlow 采用流匹配生成静态热力学平衡态构象系综，缺乏时间维度；ATMOS 引入 SSM 序列建模，能够高保真重构真实的动力学转变轨迹与动力学路径。
- **vs MDGen / TEMPO**: MDGen 与 TEMPO 尝试进行轨迹生成，但主要局限于单体蛋白质的骨架或粗粒化表示；ATMOS 保持全原子精度，并率先拓展至极具药学价值的复杂蛋白-配体相互作用体系。
- **vs ConfRover**: ConfRover 采用基于因果 Transformer 的自回归架构，推演长序列时显存和算力呈二次方爆炸；ATMOS 采用状态空间模型，实现了单步 $O(1)$、整体 $O(T)$ 的线性复杂度，速度快 2.7 至 10 倍以上。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将状态空间模型与双向 Pairformer 引入全原子多分子动力学轨迹建模。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖单体与复合物双基准，兼顾热力学分布、动力学时序误差与硬件吞吐详尽评测。
- 写作质量: ⭐⭐⭐⭐⭐ 物理隐喻清晰，模型推导自洽，实验分析层次分明。
- 价值: ⭐⭐⭐⭐⭐ 为计算生物学与药物研发领域从“静态结构预测”迈向“动态轨迹基座大模型”奠定了坚实范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] MarS-FM: Generative Modeling of Molecular Dynamics via Markov State Models](../../ICLR2026/computational_biology/mars-fm_generative_modeling_of_molecular_dynamics_via_markov_state_models.md)
- [\[NeurIPS 2025\] BarcodeMamba+: Advancing State-Space Models for Fungal Biodiversity Research](../../NeurIPS2025/computational_biology/barcodemamba_advancing_state-space_models_for_fungal_biodiversity_research.md)
- [\[ICLR 2026\] Unified Biomolecular Trajectory Generation via Pretrained Variational Bridge](../../ICLR2026/computational_biology/unified_biomolecular_trajectory_generation_via_pretrained_variational_bridge.md)
- [\[NeurIPS 2026\] Learning Implicit Bias in Generative Spaces for Accelerating Protein Dynamics Emulation](https://papernotes.org/NeurIPS2026/computational_biology/learning_implicit_bias_in_generative_spaces_for_accelerating_protein_dynamics_em/)
- [\[NeurIPS 2026\] Lifting Biomolecular Data Acquisition](https://papernotes.org/NeurIPS2026/computational_biology/lifting_biomolecular_data_acquisition/)

</div>

<!-- RELATED:END -->
