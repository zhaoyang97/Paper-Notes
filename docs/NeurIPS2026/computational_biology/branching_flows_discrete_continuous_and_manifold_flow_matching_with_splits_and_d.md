---
title: >-
  [论文解读] Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions
description: >-
  [NeurIPS 2026][计算生物][流匹配] 提出 Branching Flows 框架，通过引入森林先验与分裂/删除随机速率，将流匹配扩展至离散、连续及流形混合的变长序列生成任务，有效解决抗体 CDR3 及蛋白质结构中的未知长度中缀生成难题。 扩散模型与流匹配（Flow Matching）在图像网格等固定维度空间上取…
tags:
  - "NeurIPS 2026"
  - "计算生物"
  - "流匹配"
  - "变长生成"
  - "分支过程"
  - "蛋白质骨架设计"
  - "小分子生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions

**会议**: NeurIPS 2026  
**arXiv**: [2511.09465](https://arxiv.org/abs/2511.09465)  
**代码**: [https://github.com/MurrellGroup/Onion.jl](https://github.com/MurrellGroup/Onion.jl)  
**领域**: 计算生物学  
**关键词**: 流匹配, 变长生成, 分支过程, 蛋白质骨架设计, 小分子生成  
**网页版**: [https://papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/](https://papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/)  

## 一句话总结
提出 Branching Flows 框架，通过引入森林先验与分裂/删除随机速率，将流匹配扩展至离散、连续及流形混合的变长序列生成任务，有效解决抗体 CDR3 及蛋白质结构中的未知长度中缀生成难题。

## 研究背景与动机
扩散模型与流匹配（Flow Matching）在图像网格等固定维度空间上取得了巨大成功，但在分子构象（变动原子数）、抗体互补决定区（可变长度 CDR 循环）以及多结构域蛋白质链等真实生物物理系统中，生成实体的元素基数预先往往未知。传统自回归模型虽可通过采样停止符天然调节离散序列长度，但在连续三维空间与流形几何（如 $SO(3)$ 旋转）中难以构建高效的由左至右因果依赖；而既有的连续变长扩散尝试（如跨维度跳跃扩散）严重依赖复杂启发式的新元素生成分布近似，且难以扩展至混合多模态几何空间。

这一瓶颈在生物分子设计领域尤为尖锐，具体体现为「未知长度中缀采样（unknown-length infix sampling）」问题。例如在抗体结合界面设计中，抗体框架区（Framework）及抗原靶点构象已经固定，研究人员需要设计介于已知侧翼序列之间的 CDR3 环；现有生成范式被迫预先枚举并固定采样长度，不仅面临组合爆炸的计算代价，还割裂了骨架几何生长与序列基数自适应的协同关系。即便在离散领域存在引入对齐占位符的 Edit Flows，也因无法向连续多模态空间泛化而无法处理骨架坐标与侧链潜变量。

本文的切入视角是跳出外部启发式维度调整的窠臼，将生物演化系统中的系统发生分枝机制与生成元匹配（Generator Matching）理论形式深度融合。通过让序列元素沿着二叉树森林（Forest of Binary Trees）的枝干演化，在演化过程中动态经历由模型预测速率驱动的分裂（Splits）与死亡/删除（Deletions），实现了任意流形空间上的变长概率路径传输。**核心 idea：将变长序列生成形式化为二叉树森林上的分支扩散流，通过辅助分支跟踪变量边缘化与泊松计数/删除流匹配，让模型端到端自适应预测元素复制分裂与删除强度，实现跨离散、欧氏及黎曼流形空间的变长分布生成。**

## 方法详解

### 整体框架
Branching Flows 建立在生成元匹配（Generator Matching, GM）理论基础之上。系统在时间 $t \in [0, 1]$ 维护一个变长有序状态列表 $X_t = (X_t^{(1)}, \dots, X_t^{(L_t)})$，其中每个元素位于复合状态空间 $\mathcal{E}$（可包含欧氏坐标 $\mathbb{R}^3$、旋转流形 $SO(3)$ 或离散类别标签）。生成的目标是将简单先验分布 $p(x_0)$ 传输至真实数据分布 $q(x_1)$，但初始序列长度 $L_0$ 与目标长度 $L_1$ 并不相等。

为了建立端到端的条件传输路径，模型在训练时构建潜变量 $Z = (X_1^{+ø}, X_0, \mathcal{T}, \mathcal{A})$：首先向目标状态 $X_1$ 中注入适量的「待删除（to-be-deleted）」占位元素得到扩增序列 $X_1^{+ø}$；随后采样由 $L_0$ 棵有根二叉平面树构成的森林 $\mathcal{T}$，其树根对应 $X_0$ 元素，叶节点有序对应 $X_1^{+ø}$ 中的存活与待删除元素；并在树的内部节点赋予几何引导锚点 $\mathcal{A}$。在连续时间演化中，序列元素沿各自分支在基础生成元驱动下独立向目标锚点漂移；一旦遭遇分枝点则分裂为两个相邻副本，遭遇删除标记则被剔除。在推理阶段，通过边缘化树结构与分支指示器，神经网络仅以当前状态 $X_t$ 为输入，直接预测基础演化生成元、各元素在剩余时间内的预期分裂数与删除概率。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始先验状态<br/>X0 包含 L0 个根元素"] --> B["二叉树森林拓扑与锚点采样<br/>反向聚合构建树 T 与内部锚点 A"]
    B --> C["基础流演化驱动<br/>OU 漂移 / 测地流 / DFM 混合传输"]
    C --> D["时变风险率驱动的分裂与删除<br/>hsplit 与 hdel 触发拓扑增删"]
    D --> E["生成元端点预测与辅助变量边缘化<br/>输出基础向量场、预期分裂数与删除概率"]
    E -->|离散时间数值演化| F["目标数据状态<br/>变长序列 X1 (分子/抗体/蛋白质)"]
```

### 关键设计

**1. 树状拓扑耦合与内部几何锚点设计：平滑多对一变长映射的动力学跳变**

在标准流匹配中，条件路径要求明确的端点约束；但对于长度不一致的 $X_0$ 与 $X_1$，若简单引入跳跃，会导致生成轨迹在维度突变时产生严重的导数不连续与动力学震荡。为此，Branching Flows 通过平面二叉树森林 $\mathcal{T}$ 规范分裂历史，强制分裂只能在序列中相邻位置进行，以保证生成序列的相对几何拓扑序。更关键的是内部锚点 $\mathcal{A}^{\mathcal{I}}$ 的递归构建：为了避免分支点两端子代轨迹在演化中剧烈拉扯，内部节点的几何坐标并不直接继承某个特定子代，而是采用子代叶节点数量加权的质心（在欧氏空间为质心加权均值，在流形空间为加权测地线插值）。这种层级平滑的锚点设置使得父代分支在早期只感知粗粒度的子域几何中心，随着时间推移和分支发生，子代分支才逐渐解耦并细化至各自的局部原子或残基坐标。

**2. 计数流与删除流的形式化：将维度突变转化为可微分的端点回归目标**

直接对非齐次泊松点过程的瞬时跳跃速率建模通常面临方差过大和无界似然的数值困境。本文创新性地将分支分裂与删除解构为「计数流（Counting Flows）」与「删除流（Deletion Flows）」。定义预设的全局风险分布（Hazard Distributions）$H_{\mathrm{split}}$ 与 $H_{\mathrm{del}}$，其对应的累积瞬时风险函数在 $t \to 1$ 时发散至无穷大，从而数学上保证所有预定的分裂与删除在 $t=1$ 之前必然以概率 1 发生。借由时间相关线性参数化（Time-dependent Linear Parameterization）技巧，模型无需直接逼近复杂的瞬时跃迁强度，而是转换为对剩余事件总量的端点预测（$X_1$-prediction）：神经网络输出的标量头分别对应于各元素截至 $t=1$ 时的未来期望分裂次数 $R_{t,i}^\theta(X_t) \in (0, \infty)$ 以及删除概率 $\rho_{t,i}^\theta(X_t) \in (0, 1)$。

**3. 辅助生成元匹配与分支指示器边缘化：免除推理时对隐式拓扑的依赖**

在真实的条件采样路径中，每个元素必须显式携带所属树和分支路径标签 $G_t$ 才能满足马尔可夫性；但在无条件生成或下游测试阶段，模型不可能提前知道未生成的全树拓扑结构。为此，作者从理论上证明了辅助生成元匹配定理（Auxiliary Generator Matching Theorem）：由于 Bregman 散度的左侧插槽在线性期望下可与梯度算子交换，当利用联合条件路径 $(X_t, G_t) \sim p_{t|Z}$ 训练仅以 $X_t$ 为输入的网络 $\mathcal{L}_t^\theta(X_t)$ 时，其收敛目标严格等价于对潜在分支分配变量 $G_t$ 及先验拓扑 $Z$ 进行后验边缘化后的边际真实生成元。这使得网络完全摆脱了对分支标签输入的依赖，在推理时仅需在每一步根据预测的局部强度独立执行泊松增删与在位复制。

### 一个完整示例
考虑双结构域抗体结合片段中 CDR3 环的未知长度中缀生成（Infix Generation）：
1. **初始状态配置**：给定已固定的纳米抗体框架区，待设计的 CDR3 区域初始仅初始化为 $L_0=1$ 个离散 Mask 占位符及标准高斯噪声坐标。
2. **早期粗粒度扩展（$t \in [0, 0.3]$）**：基础 OU 过程引导该单残基向结合口袋的全局质心漂移；此时分裂网络输出高分裂倾向 $R_{t,i}^\theta > 4$，在第一个时间步该元素发生二叉分裂，生成 2 个相邻残基副本。
3. **中期链长扩张与结构域桥接（$t \in [0.3, 0.7]$）**：两个子分支分别向结合界面两侧伸展，分裂头持续在局部链长不足处触发多轮级联分裂，残基总数从 2 逐步分裂增殖至 18 个。在此过程中，删除头对局部几何过度挤压的 2 个冗余残基输出高删除概率 $\rho_{t,i}^\theta \approx 0.92$，触发即时剪枝，有效消除原子碰撞。
4. **后期精细化对齐（$t \in [0.7, 1.0]$）**：此时风险率因子下降，残基数稳定在 16 个；基础过程逐渐消除随机扰动，连续骨架坐标收敛至低能结合姿态，离散分类头将残基类型从均匀噪声解耦并坍缩为特定的氨基酸侧链标签，完成无缝连通的 CDR3 环合成。

### 损失函数 / 训练策略
条件分支流损失函数 $L_{\mathrm{CBF}}(\theta)$ 严格定义为三个 Bregman 散度的无偏加权和：
$$
L_{\mathrm{CBF}}(\theta) = \mathbb{E}_{t \sim \mathcal{D}[0,1], Z \sim p_Z, (X_t, G_t) \sim p_{t|Z}} \left[ \mathcal{L}_{\mathrm{split}} + \mathcal{L}_{\mathrm{del}} + \mathcal{L}_{\mathrm{base}} \right]
$$
具体展开至各个元素 $i \in \{1, \dots, L_t\}$：
1. **分裂计数损失（泊松负对数似然）**：
$$
\mathcal{L}_{\mathrm{split}} = \sum_{i=1}^{L_t} \left( R_{t,i}^\theta(X_t) - R_{t,i}^{Z, G_t}(X_t) \log R_{t,i}^\theta(X_t) \right)
$$
2. **删除分类损失（二元交叉熵）**：
$$
\mathcal{L}_{\mathrm{del}} = \sum_{i=1}^{L_t} \left( - \left[ \rho_{t,i}^{Z, G_t} \log \rho_{t,i}^\theta(X_t) + (1 - \rho_{t,i}^{Z, G_t}) \log (1 - \rho_{t,i}^\theta(X_t)) \right] \right)
$$
3. **基础向量场损失**：在连续坐标与欧氏空间采用均方误差，在离散残基空间采用广义交叉熵散度：
$$
\mathcal{L}_{\mathrm{base}} = \sum_{i=1}^{L_t} D_{t, X_t, i}^{\mathrm{base}} \left( F_{t,i}^{Z, G_t, \mathrm{base}}(X_t), F_{t,i}^{\theta, \mathrm{base}}(X_t) \right)
$$
在训练优化方面，网络采用具有二阶梯度预条件特性的 Muon 优化器优化 Transformer 堆叠矩阵参数（结合 AdamW 优化偏置与非矩阵参数），学习率采用余弦退火配合线性预热，并使用余弦非线性时间网格 $t = 1 - (\cos(\pi s) + 1)/2$ 进行精细采样。

## 实验关键数据

### 主实验
针对可变长度抗体序列生成任务（OAS 重链数据集），将 Branching Flows 与已知真实长度的理想上界模型（Oracle-length DFM）以及基于离散编辑的现有基线 Edit Flows 进行严格对比。评价指标采用基于经验分布函数的 Kolmogorov-Smirnov 一致性统计量 $1 - \mathrm{KS}_D$（取值范围 $[0, 1]$，越高越优），涵盖无条件全序列生成以及抗体框架/结合区修补的条件生成任务。

| 任务场景 | 评估模型 | 长度分布 (Length) | 序列多样性 (Diversity) | 序列新颖性 (Novelty) | CDR3 长度 (CDR3 Len) | 人源度评分 (AbNatiV) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **无条件生成** | Oracle-length DFM | 0.995 | 0.899 | 0.903 | 0.984 | 0.943 |
| (Unconditional) | **Branching Flows (Ours)** | **0.986** | **0.894** | **0.888** | **0.989** | **0.931** |
| | Edit Flows | 0.989 | 0.713 | 0.770 | 0.983 | 0.769 |
| **条件补全** | Oracle-length DFM | 0.986 | 0.972 | 0.956 | 0.987 | 0.988 |
| (Conditional) | **Branching Flows (Ours)** | **0.976** | **0.942** | **0.917** | **0.978** | **0.981** |
| | Edit Flows | 0.931 | 0.885 | 0.869 | 0.968 | 0.886 |

### 蛋白质结构设计消融与微调实验
为了验证 Branching Flows 能否无缝集成并升级复杂的现有蛋白质全原子/半潜变量生成模型，作者在基于潜变量的 La Proteina (LD3, 160M 参数) 架构上引入分支分裂与删除头进行了微调评估（$N=500$ 样本，置信区间为对称双标准差 Wald 区间）。

| 模型与采样配置 | MPNN1 可设计性 (Designability) | 联合可设计性 (Co-designability) | 结构多样性 (Div. str) | 结构+序列多样性 (Div. str+seq) |
| :--- | :--- | :--- | :--- | :--- |
| **Branching Flows LD3 (Ours)** | **0.990 ± 0.009** | **0.966 ± 0.016** | **128** | **215** |
| 固定长度 La Proteina LD3 (0.15, 0.05) | 0.972 ± 0.015 | 0.952 ± 0.019 | 110 | 173 |
| 固定长度 La Proteina LD3 (0.10, 0.10) | 0.964 ± 0.017 | 0.950 ± 0.019 | 96 | 147 |

### 关键发现
- **显著超越离散编辑基线**：在抗体生成任务中，Edit Flows 在序列多样性（0.713）与人源化分数（0.769）上出现显著退化，而 Branching Flows（0.894 与 0.931）极其贴近拥有长度先验的 Oracle 模型。其核心原因在于 Edit Flows 引入的全局空标记替换会在大词表中稀释长程几何相关性，而 Branching Flows 的在位分裂完好保留了局域序列连续性。
- **现成大模型的高效微调复用性**：在单卡 RTX 6000 Ada 上仅需微调 3 天（ChainStorm）或 1 天（La Proteina LD3），即可为原本仅支持固定长度采样的结构生成器赋予高质量的动态链长控制能力，且生成结构的可设计性从 0.972 提升至 0.990，多样性聚类簇数从 110 大幅增加至 128。
- **未知长度中缀生成的几何鲁棒性**：在针对新冠病毒 RBD 靶点的纳米抗体 CDR3 盲设计实验中，Branching Flows 在不给定任何预设循环长度的情况下，自动采样出 7 到 29 个残基的宽泛长度分布，且在 20 个生成样本中有 15 个与靶点侧链完全无原子重叠立体碰撞。

## 亮点与洞察
- **将系统发育树机制数学化为生成流匹配**：将生物学经典的二叉树演化概念直接转化为连续流匹配的拓扑先验，从数学上优雅解决了状态空间基数动态变化的测度论传输问题。
- **利用辅助生成元理论化解拓扑标签负担**：利用 Bregman 散度的期望交换律证明了无需向神经网络显式输入分支树拓扑，使得模型保持了简洁标准的 Transformer 序列输入接口。
- **首次实现蛋白质几何多模态未知长度中缀补全**：攻克了抗体和酶设计中长期存在的「先猜长度再生成构象」的非自然范式，使生成模型具备在固定侧翼之间自适应“生长出”恰当长度链段的物理直觉。

## 局限与展望
- **无序点云生成的训练收敛较慢**：当在分子任务中强行施加完全置换等变性（Permutation Equivariance）而放弃序列顺序时，模型初期拟合速度显著慢于施加正则拓扑排序的变体。
- **对极短序列或单链孤立片段存在边界效应**：在未引入强先验几何约束时，生成过程极早期偶发过早删除，可能导致生成过短的不合理寡肽片段（部分样本残基数 $<25$）。
- **未来方向**：探索无需二叉在位分裂的广义连续时空“萌生（Spawning）”机制，以及将该流匹配体系拓展至通用多模态文本-图像变长跨交织生成。

## 相关工作与启发
- **vs Edit Flows**：Edit Flows 仅适用于离散序列且要求庞大的词表替换转移矩阵；Branching Flows 构建于通用生成元匹配之上，天然兼容连续欧氏空间、切空间流形与离散空间，且分裂头仅需单个标量强度，参数开销远低于大词表插入头。
- **vs Transdimensional Jump Diffusion**：跨维度跳跃扩散在生成新维度时依赖高斯近似逆向跃迁核，极易造成边际分布失真；Branching Flows 采用自适应分裂与条件二叉树路径，避免了外生添加点的高维近似误差，并在 QM9 实验中取得了大幅领先的分布匹配精度。
- **vs DrugFlow**：DrugFlow 采用预设最大尺寸虚拟原子占位并仅执行删除，推理阶段计算量始终被最大维度锁定；Branching Flows 采用分裂与删除协同机制，计算复杂度随实际生长状态动态增加，在大规模蛋白质结构生成中计算效率显著更优。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从二叉树分支与辅助生成元匹配视角统一了连续/流形/离散变长流匹配理论。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖小分子 QM9、离散抗体 OAS、全原子蛋白质 Backbone 及潜变量 La Proteina 等多样化场景。
- 写作质量: ⭐⭐⭐⭐⭐ 数学证明严密自洽，从定理引理到生物物理实验映射脉络极其清晰。
- 价值: ⭐⭐⭐⭐⭐ 彻底攻克了结构生物学与生物计算中困扰已久的未知长度 CDR 及中缀设计瓶颈，实用微调价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] FragFM: Hierarchical Framework for Efficient Molecule Generation via Fragment-Level Discrete Flow Matching](../../ICLR2026/computational_biology/fragfm_hierarchical_framework_for_efficient_molecule_generation_via_fragment-lev.md)
- [\[NeurIPS 2025\] Energy Matching: Unifying Flow Matching and Energy-Based Models for Generative Modeling](../../NeurIPS2025/computational_biology/energy_matching_unifying_flow_matching_and_energy-based_models_for_generative_mo.md)
- [\[ICLR 2026\] La-Proteina: Atomistic Protein Generation via Partially Latent Flow Matching](../../ICLR2026/computational_biology/la-proteina_atomistic_protein_generation_via_partially_latent_flow_matching.md)
- [\[ICML 2025\] Improving Flow Matching by Aligning Flow Divergence](../../ICML2025/computational_biology/improving_flow_matching_by_aligning_flow_divergence.md)
- [\[ICML 2026\] LineageFlow: Flow Matching for High-Fidelity Family-Aware Protein Sequence Generation](../../ICML2026/computational_biology/lineageflow_flow_matching_for_high-fidelity_family-aware_protein_sequence_genera.md)

</div>

<!-- RELATED:END -->
