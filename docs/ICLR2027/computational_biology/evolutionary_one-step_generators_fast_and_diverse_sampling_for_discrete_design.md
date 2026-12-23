---
title: >-
  [论文解读] Evolutionary One-Step Generators: Fast and Diverse Sampling for Discrete Design
description: >-
  [ICLR 2027][计算生物][一步离散生成] 本文提出 EGO（Evolutionary Generators with One-step inference），利用共享 Gumbel 噪声的对偶低秩进化策略直接基于硬解码离散图的分布匹配、结构约束和历史稀缺度奖励来训练紧凑一步生成器，在分子生成、骨架补全和神经架构搜索上以单次前向推理产出远多于基线的去重有效候选。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "一步离散生成"
  - "进化策略"
  - "分子图生成"
  - "骨架补全"
  - "候选库多样性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Evolutionary One-Step Generators: Fast and Diverse Sampling for Discrete Design

**会议**: ICLR 2027  
**arXiv**: [2610.08367](https://arxiv.org/abs/2610.08367)  
**OpenReview**: [https://openreview.net/forum?id=ncIgYIZi4s](https://openreview.net/forum?id=ncIgYIZi4s)  
**领域**: 计算生物  
**关键词**: 一步离散生成, 进化策略, 分子图生成, 骨架补全, 候选库多样性  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/](https://papernotes.org/ICLR2027/computational_biology/evolutionary_one-step_generators_fast_and_diverse_sampling_for_discrete_design/)  

## 一句话总结
本文提出 EGO（Evolutionary Generators with One-step inference），利用共享 Gumbel 噪声的对偶低秩进化策略直接基于硬解码离散图的分布匹配、结构约束和历史稀缺度奖励来训练紧凑一步生成器，在分子生成、骨架补全和神经架构搜索上以单次前向推理产出远多于基线的去重有效候选。

## 研究背景与动机
在药物发现的化合物库构建、分子骨架补全以及神经架构搜索（NAS）等离散设计任务中，下游真正需要的并不是源源不断但彼此雷同的“合理样本”，而是在有限提议数和计算预算内尽可能多、互不重复且满足筛选条件的候选集合。当前主流的离散图生成模型大多依赖多步迭代去噪（如 DiGress、DeFoG、Cometh）或自回归逐步生成（如 GraphARM、G2PT、MoLeR），单次采样开销高，限制了单位时间内可供筛选的候选总量；而一步生成器虽然推理只需一次前向传播，却很难同时兼顾化学有效性与样本去重产出（例如 MolGAN 虽然合法率高达 98.1%，唯一性却只有 10.4%）。

这种困难的核心矛盾在于：决定一个离散结构是否真正可用的许多关键准则——连通性、价态合法性、局部化学模式、精确身份去重乃至依赖采样历史的稀缺度奖励——都只能对硬解码后的完整离散图直接评估，无法通过普通反向传播穿过离散采样。现有梯度替代方案各有短板：连续松弛（Soft / Gumbel-Softmax）优化的是可微代理目标，往往与硬输出的真实目标脱节，容易出现高合法率但严重重复的坍塌；直通估计器（STE）用软导数替代硬前向导数，方向并非真实期望硬目标的梯度；策略梯度（REINFORCE / RLOO）虽能接入硬奖励，但在大规模组合决策空间下方差与优化动态仍有明显局限。

本文的切入角度是把“一步生成器的推理成本”与“硬目标的优化方式”解耦：既然部署阶段只需要单个紧凑网络做一次前向推理，就可以在训练期用免梯度的群体评估去直接塑造提议分布，而完全不必为每个约束或集合奖励手工设计可微代理。**核心 idea：将离散设计建模为有限预算下的去重有效产出最大化问题，提出 EGO 框架，用共享采样噪声的对偶秩一进化策略直接优化基于完整硬离散图的 Energy/Drift 分布匹配、硬结构罚项与历史稀缺度奖励。**

## 方法详解

### 整体框架
EGO 的核心工作流把训练期的群体进化与部署期的单步推理清晰分开：给定隐变量和任务条件（如重原子数或分子骨架），紧凑的一步生成器在一次前向传播中并行预测所有节点与边（或新增原子与连接）的 logits，并通过带任务掩码的 Gumbel-max 硬采样直接解码出完整离散图。训练时，算法在参数空间围绕中心网络生成成对的对偶秩一扰动，并在**共享同一组隐变量、条件、参考批次和 Gumbel 采样噪声**的条件下评估两者的硬图目标（由多特征分布匹配、结构约束罚项和可选的历史稀缺度奖励构成），再依据塑形后的适应度差值合成搜索方向并用 Adam 更新中心参数；训练结束后只需保留中心网络，每生成一个候选仅消耗一次前向计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：高斯隐变量 z + 条件 c<br/>(原子数 n / 分子骨架)"] --> B["一步并行离散解码<br/>一次前向输出 logits + 掩码硬采样"]
    B --> C["完整硬离散图批次"]
    C --> D["硬图混合目标<br/>Energy/Drift 分布匹配 + 结构罚项"]
    C --> E["历史稀缺度奖励<br/>基于固定历史访问计数的探索项"]
    D --> F["共享噪声对偶秩一进化策略<br/>对比 θ+ε 与 θ-ε 适应度并 Adam 更新"]
    E --> F
    F -->|更新中心参数 θ| B
    F -->|训练结束仅保留中心网络| G["单步推理输出去重候选库"]
```

### 关键设计

**1. 一步并行离散解码：用单次网络前向与结构掩码直接产出完整图**

为了避免扩散模型和自回归模型在采样阶段的串行开销，EGO 让紧凑的多层感知机（MLP，例如 3 层 768 或 1024 宽度的 ReLU MLP）一次性输出整张图的离散分布参数，再通过确定性掩码与硬采样解码为完整结构。在无条件分子生成中，网络拼接 96 维高斯噪声与重原子数的独热编码，用两个输出头分别预测原子状态 logits 和无序原子对的键类型 logits，叠加独立标准 Gumbel 噪声取 argmax 后镜像对称并掩掉未激活原子，从而天然保证指定图大小、无自环和无向性；在骨架补全中，专用的一步解码器保留输入核心原子与键，为每个新增原子预测原子类型、父节点（从骨架或更早新增原子中选择以保证连通附着）及额外成环边；在 NAS-Bench-101 中，MLP 并行预测 7 节点有向无环图上三角的 21 条边与 5 个内部节点的操作类别，严格上三角掩码直接保证无环性。

这种设计把所有生成时的神经网络开销压到单次前向，但刻意不把复杂的化学价态或全局过滤塞进解码器内部，而是留给训练目标直接塑造提议分布，从而在部署时同时保持极低延迟与高吞吐。

**2. 硬图混合目标：无需可微代理的分布匹配与硬结构罚项**

针对连续松弛在离散采样后与真实可用性脱节的问题，EGO 直接在硬解码出的完整图（包含无效图，使其也能提供负反馈而非被静默丢弃）上提取领域特征并计算损失。对于分子生成，特征包含 7 个家族：原子状态、价态直方图、键类型比例、1 轮与 2 轮键感知 Weisfeiler–Lehman（WL1/WL2）局部邻域直方图、归一化拉普拉斯特征值谱以及全局键/连通分量/独立环统计。每个特征家族按当前无扰动批次的平均距离尺度归一化后，用经验 Energy 距离度量生成批次与参考批次的差异：

$$\widehat{\mathcal{E}}_r = \frac{2}{BB_+}\sum_{i,j} d\bigl(f_i^{(r)}, h_j^{(r)}\bigr) - \frac{1}{B(B-1)}\sum_{i\neq i'} d\bigl(f_i^{(r)}, f_{i'}^{(r)}\bigr) - \frac{1}{B_+(B_+-1)}\sum_{j\neq j'} d\bigl(h_j^{(r)}, h_{j'}^{(r)}\bigr)$$

其中第一项把生成分布拉向参考分布，第二项直接奖励生成批次内部的特征分散度，本身就带有抗坍塌的多样性信号；在骨架补全中，作者进一步将全局 Energy 替换为局部吸引-排斥目标 Drift，体现该硬接口对分布匹配项的模块化兼容。在此基础上，分子任务直接叠加三项硬结构罚项：平均原子价态误差、连通性罚项（多连通分量指示加非最大分量占比）以及局部化学模式罚项（相对训练集观测到的单/双/三键组合的最近 $\ell_1$ 距离及非法端点键组合数），无需任何可微松弛即可把概率质量压入化学合法区域。

**3. 历史稀缺度奖励：对抗有限预算下的高频重复坍塌**

作者在命题 1 中证明，固定采样预算 $N$ 下的期望去重成功数满足 $\mathbb{E}[U_N \mid c] \ge \max\{0, N\alpha_\theta(c) - \binom{N}{2}\Gamma_\theta(c)\}$，其中 $\alpha_\theta(c)$ 是成功概率，$\Gamma_\theta(c)$ 是两次独立采样撞到同一成功身份的碰撞概率。这意味着仅仅提高合法率远远不够，若概率质量过度集中在少数“安全分子”上，有限预算内的有效候选库仍会迅速枯竭。

为此，EGO 引入面向完整硬图的批次稀缺度奖励，只对同时满足连通、零价态误差和局部化学合规的候选生效，并按其历史近似访问次数衰减：

$$\mathcal{R}_t = \frac{1}{B}\sum_{i=1}^{B}\frac{\mathbf{1}_{\mathrm{feasible}}(\widehat{G}_i)}{\sqrt{1 + \widehat{v}_t(h(\widehat{G}_i))}}$$

实现上采用双哈希桶取较小值来近似图签名访问计数，在当前代群体评估期间冻结历史表，更新完成后才把无扰动中心批次的合规样本写入存档，且每 1,000 步将计数减半下取整以防止早期记录永久锁死。该项并不直接检测训练集新颖性，却能持续驱使生成器把概率质量摊开到更广阔的合法结构空间。

**4. 共享噪声对偶秩一进化策略：低显存、低采样抖动的免梯度更新**

用进化策略直接优化硬图目标时，如果对正负扰动网络分别独立采样 Gumbel 噪声，即使两个网络参数完全相同，离散采样本身的随机性也会造成大量输出分歧并淹没参数扰动信号。EGO 让每一对对偶扰动 $\theta_{m,\ell}^{\pm} = \theta_\ell \pm \sigma_\ell u_{m\ell} v_{m\ell}^{\top}$ 共享完全相同的隐变量、条件、参考批次和 Gumbel 噪声；引理 1 证明在此耦合下，单个离散位点发生分歧的概率上界为 $\min\{1, e^{2\delta(\Delta)}-1\}$，随 logit 扰动幅度 $\delta(\Delta)$ 趋零而消失，仅在 argmax 边界附近触发有意义的离散翻转。

同时，矩阵参数采用秩一外积扰动 $u_{m\ell} v_{m\ell}^\top$ 大幅降低群体评估的显存占用；分子任务中对基础适应度与稀缺度奖励分别做中心化秩塑形（NAS 任务使用中心化负损失），再按对偶适应度差值加权合成搜索方向并交由 Adam 更新中心网络。这样既保留了任意硬指标的即插即用能力，又把额外计算全部留在训练阶段。

### 损失函数 / 训练策略
分子生成的基础批次适应度为 $F_{\mathrm{mol}} = -\sum_{r=1}^7 \widehat{\mathcal{E}}_r - 2\overline{C}_{\mathrm{val}} - 0.5\overline{C}_{\mathrm{conn}} - \overline{C}_{\mathrm{local}}$，开启稀缺度时在秩塑形后按权重 $0.2$ 叠加（QM9、ZINC250K、GuacaMol 主实验均训练 120,000 次更新，群体大小 $M=192$ 个扰动网络、适应度批次 $B=96$、参考批次 $B_+=192$，隐变量维度 96）。骨架补全使用基于 Drift 的局部吸引-排斥目标配合骨架专用解码器；NAS-Bench-101 不使用稀缺度奖励与秩塑形，仅优化硬图 Energy 距离与固定结构违规罚项，所有方法统一训练 15,000 步并用验证集策略选点。

## 实验关键数据

### 主实验

下表汇总三个核心场景的代表性结果：无条件分子生成（QM9 / ZINC250K 对比代表性一步流图基线 CFM-ECLD 与多步扩散 DeFoG）、等时预算骨架补全（100 个测试骨架，每查询共享约 6.08 秒生成+筛选截止时间）以及 NAS-Bench-101（10,000 次提议，统计训练与选点均未见过的 top-10% 精英架构去重产出）。

| 任务 / 数据集 | 方法 | 推理步数 | 核心产出指标 | 效率 / 分布保真度 |
|--------|------|------|----------|------|
| QM9 | EGO (本文) | 1 | VU 78.21%（Valid 93.46%, Unique 83.69%） | $E_{\mathrm{VU}}$ 268,980（约 **52.8×** CFM-ECLD），FCD 3.53 |
| QM9 | CFM-ECLD | 1 | VU ≈85.45%（Valid 95.8%, Unique 89.2%） | $E_{\mathrm{VU}}$ 5,096，FCD 2.16 |
| QM9 | DeFoG | 500 | VU ≈95.72%（Valid 99.3%, Unique 96.3%） | $E_{\mathrm{VU}}$ 11.1，FCD 0.12 |
| ZINC250K | EGO (本文) | 1 | VU 90.66%（Valid 94.02%, Unique 96.42%） | $E_{\mathrm{VU}}$ 71,781（约 **208×** CFM-ECLD），实测 2,525 VU/s，FCD 30.36 |
| ZINC250K | CFM-ECLD | 1 | VU ≈93.03%（Valid 93.5%, Unique 99.5%） | $E_{\mathrm{VU}}$ 345，FCD 20.0 |
| ZINC250K | DeFoG | 500 | VU ≈99.21%（Valid 99.22%, Unique 99.99%） | $E_{\mathrm{VU}}$ 0.730，FCD 1.425 |
| ZINC 骨架补全 (等时 6.08s) | EGO (本文) | 1 | 过筛提议 **547.3** / 查询（通过率 28.95%，胜 73/100） | 筛查 1,892.7 个/查询；10 万提议生成至 SMILES 快 **44.3×** |
| ZINC 骨架补全 (等时 6.08s) | MoLeR | 自回归 | 过筛提议 54.5 / 查询（通过率 21.27%，胜 14/100） | 筛查 256.0 个/查询；骨架覆盖率 85/100 高于 EGO 的 79/100 |
| NAS-Bench-101 (10k 提议) | EGO (本文) | 1 | 留出精英产出 **2.22%**（221.7 个），VU **55.51%** | 均测精度 91.85%，特征 MMD 27.70 ($\times 10^{-3}$) |
| NAS-Bench-101 (10k 提议) | STE / Soft | 1 | 留出精英 1.38% / 1.44%，VU 33.25% / 25.12% | 均测精度 92.38% / **92.70%**，特征 MMD 10.90 / **3.10** |

### 消融实验

下表给出两个受控消融：其一是在完整 ZINC250K 上严格对齐 **30 分钟活跃训练时间**（同 GPU、同 $3\times 768$ 网络），对比完整 EGO、去掉稀缺度奖励的 EGO0 以及梯度基线 STE/Soft；其二是在 QM9 上严格对齐 **1,152 万次硬奖励图评估**（去掉稀缺度与秩塑形，同架构同硬奖励），隔离比较 EGO 与 RLOO 的更新机制。

| 实验与配置 | 完整合法率 (%) | 严格合法率 (%) | 严格 VUN 产出 (%) | 说明 |
|------|---------|---------|---------|------|
| ZINC250K 30min · EGO (完整) | 86.94 ± 5.26 | 79.69 ± 8.47 | **77.91 ± 7.92** | 25.84k 次更新，约为 Soft 产出的 **13.47×** |
| ZINC250K 30min · EGO0 (去稀缺度) | 71.53 ± 4.95 | 61.71 ± 3.58 | 53.73 ± 3.70 | 25.95k 次更新，去稀缺度掉 24.19 个百分点，仍为 Soft 的 9.29× |
| ZINC250K 30min · STE | 79.12 ± 4.15 | 57.26 ± 11.27 | 29.50 ± 1.76 | 145.73k 次更新（5.64× 更新步数），硬前向+软导数仍明显落后 |
| ZINC250K 30min · Soft | **92.82 ± 4.70** | 66.81 ± 25.46 | 5.78 ± 9.86 | 156.58k 次更新（6.06×），高合法率但严重重复/不连通导致坍塌 |
| QM9 等评估 · EGO (无稀缺度/无秩塑形) | 76.71 ± 3.67 | 70.70 ± 2.59 | **38.39 ± 2.89** | 625 次更新，5 种子均显著高于 RLOO（配对差 +26.34 pp） |
| QM9 等评估 · RLOO | **98.64 ± 0.86** | **97.77 ± 1.04** | 12.05 ± 0.53 | 120,000 次更新，合法率极高且 FCD 略低（4.16 vs 5.25），但高度重复 |

### 关键发现
- **稀缺度奖励与免梯度更新各自贡献显著**：在 30 分钟 ZINC250K 对照中，即使完全去掉稀缺度奖励，EGO0 的严格 VUN（53.73%）仍大幅领先完成约 6 倍更新次数的 STE（29.50%）和 Soft（5.78%）；加入稀缺度奖励后又额外拉升 24.19 个百分点至 77.91%，说明“直接优化硬图目标”和“抑制历史重复”是两个可叠加的增益来源。
- **高合法率不等于高去重候选产出**：ZINC250K 上的 Soft（合法率 92.82%，严格 VUN 仅 5.78%）和 QM9 等评估下的 RLOO（严格合法率 97.77%，严格 VUN 仅 12.05%）都直观印证了命题 1——优化器很容易把概率集中在少数高频合法结构上，而 EGO 的优势在于把概率分布摊开。
- **明确的效率-保真度权衡与任务边界**：在分子基准上，EGO 的训练时间处于最低梯队（QM9 0.30h、ZINC250K 2.10h、GuacaMol 14.85h），单位估计稠密计算量的去重有效产出比 CFM-ECLD 高出 50×–200×，但 FCD 明显差于多步扩散和流图模型（如 ZINC250K 上 30.36 vs CFM-ECLD 20.0 / DeFoG 1.425）。在不需要硬合法性约束的二值化 MNIST 对照实验中，Soft 在 LeNet Fréchet 距离（420.6 vs 599.8）和预测数字类别覆盖（8.33/10 vs 6.33/10）上全面优于 EGO，说明 EGO 并非通吃所有离散任务，而最适合硬结构约束强、代理梯度失真的候选生成场景。

## 亮点与洞察
- **有限预算去重产出视角（命题 1）非常切中实际筛选场景**：将期望去重成功数拆解为成功概率 $\alpha_\theta$ 与碰撞概率 $\Gamma_\theta$ 的权衡，用简洁的数学边界点破了传统“只看合法率 + 条件唯一性”评测体系的盲区。
- **共享 Gumbel 噪声的对偶扰动有清晰的理论背书**：把方差控制落到单站点翻转概率上界 $e^{2\delta(\Delta)}-1$，让离散采样下的进化方向不再被无关重采样噪声淹没，这种噪声耦合技巧可直接迁移到其他离散黑盒策略优化或离散提示搜索任务中。
- **训练算力换部署单步吞吐的实用工程范式**：在骨架补全这种下游需要实时筛选成百上千候选的场景里，即使单样本质量略逊于重型自回归模型，44.3× 的生成加速配合 10.05× 的等时过筛候选量依然带来了极具说服力的端到端收益。
- **诚实的反例边界分析**：作者主动在二值化 MNIST 上做对照并报告 EGO 输给 Soft，清楚界定了“强硬约束离散设计”与“无约束离散图像分布拟合”的适用边界，提升了结论可信度。

## 局限与展望
- **分布保真度与条件覆盖仍有差距**：在分子生成上 FCD 明显落后于多步扩散/流匹配模型，在骨架补全上覆盖的成功查询数（79/100）低于 MoLeR（85/100），在 NAS-Bench-101 上平均精度与特征 MMD 也不如 Soft。
- **依赖手工特征与规则罚项**：Energy/Drift 匹配的效果高度依赖所选特征家族（如分子的 7 类图统计特征）以及价态/局部化学罚项设计，特征空间无法完整刻画真实化学分布，迁移到新领域时仍需构造对应特征与约束。
- **模型规模扩展性尚未验证**：当前实验均为紧凑 MLP（百万级参数量），群体评估随参数规模和图尺寸（边数 $O(n^2)$）增长的训练开销如何扩展到更大图或 Transformer 生成器仍是开放问题。
- **下游验证停留在启发式过滤器**：分子筛选采用 QED、SA 和 PAINS 规则，尚未对接更昂贵的真实物理对接或湿实验评估；未来可将轻量 EGO 作为高通量提议器与精细重排器/多步精修器串联，兼具高吞吐与高保真度。

## 相关工作与启发
- **vs CFM-ECLD / CFM-CSD（一步流图模型）**：CFM 通过自蒸馏将多步流模型压缩到一步，保留了更优的 FCD 分布保真度，但训练耗时极长且单次推理稠密计算量远大于紧凑 MLP；EGO 直接用进化策略面向硬图目标训练紧凑一步网络，以一定 FCD 代价换取 50×–200× 的单位算力有效去重产出和更低训练时长。
- **vs DeFoG / Cometh / DiGress（多步离散扩散与流匹配）**：多步迭代模型在分子分布拟合（FCD）和绝对合法率上保持明显优势，但需要 50–1,000 步采样，推理吞吐低；EGO 适合对实时候选池规模和筛选吞吐敏感的上游粗筛阶段。
- **vs MoLeR（基于结构基元的自回归骨架补全）**：MoLeR 在骨架覆盖面与最高单分子 QED 上更稳健，但逐步解码慢；EGO 以单步并行解码换取 44.3× 生成加速和等时 10.05× 的过筛候选数，展示了“更快提出更多可筛候选”的互补价值。
- **vs Soft / STE / RLOO（梯度替代离散训练）**：当离散目标存在强硬约束且易坍塌到高频模式时，EGO 的共享噪声对偶进化策略比松弛梯度和留一法 REINFORCE 产出显著更高的去重候选率；但在无硬合法性壁垒的密集分布拟合任务（如二值化 MNIST）中，连续松弛依然占优。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将有限预算去重产出建模与共享噪声低秩进化策略结合，为一步离散生成器提供了简洁且实用的免代理训练接口。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三大分子基准、等时骨架补全、NAS-Bench-101 与二值化 MNIST 反例对照，并补充了等时间与等硬奖励评估次数的严格消融。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰，理论命题与实验权衡交代透明，对协议差异与自身局限毫不回避。
- 价值: ⭐⭐⭐⭐ 为需要高通量候选库筛选的分子设计与组合优化任务提供了一条极具性价比的一步生成路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Scalable Equilibrium Sampling with Sequential Boltzmann Generators](../../ICML2025/computational_biology/scalable_equilibrium_sampling_with_sequential_boltzmann_generators.md)
- [\[NeurIPS 2025\] One Small Step with Fingerprints, One Giant Leap for De Novo Molecule Generation from Mass Spectra](../../NeurIPS2025/computational_biology/one_small_step_with_fingerprints_one_giant_leap_for_de_novo_molecule_generation_.md)
- [\[NeurIPS 2025\] Split Gibbs Discrete Diffusion Posterior Sampling](../../NeurIPS2025/computational_biology/split_gibbs_discrete_diffusion_posterior_sampling.md)
- [\[ICLR 2026\] Ultra-Fast Language Generation via Discrete Diffusion Divergence Instruct](../../ICLR2026/computational_biology/ultra-fast_language_generation_via_discrete_diffusion_divergence_instruct.md)
- [\[ICLR 2026\] CryoNet.Refine: A One-step Diffusion Model for Rapid Refinement of Structural Models with Cryo-EM Density Map Restraints](../../ICLR2026/computational_biology/cryonetrefine_a_one-step_diffusion_model_for_rapid_refinement_of_structural_mode.md)

</div>

<!-- RELATED:END -->
