---
title: >-
  [论文解读] OxiGen: Oxidation-State-Aware Crystal Generation
description: >-
  [ICLR 2027][物理/科学计算][晶体生成] OxiGen 提出一种显式建模原子氧化态的晶体扩散模型，通过将电荷中性约束编码为分层有限状态自动机并执行精确动态规划采样，在保证全局电荷中性的同时大幅提升氧化态分布保真度与稳定新颖晶体（S.U.N.）生成率。 面向固态电池、光伏与电催化等领域的无机材料逆向设计…
tags:
  - "ICLR 2027"
  - "物理/科学计算"
  - "晶体生成"
  - "氧化态"
  - "离散扩散模型"
  - "有限状态自动机"
  - "电荷中性约束"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OxiGen: Oxidation-State-Aware Crystal Generation

**会议**: ICLR 2027  
**arXiv**: [2610.08296](https://arxiv.org/abs/2610.08296)  
**OpenReview**: [https://openreview.net/forum?id=EYa8WSk9aA](https://openreview.net/forum?id=EYa8WSk9aA)  
**领域**: 物理/科学计算  
**关键词**: 晶体生成, 氧化态, 离散扩散模型, 有限状态自动机, 电荷中性约束  
**网页版**: [https://papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/](https://papernotes.org/ICLR2027/physics/oxigen_oxidation-state-aware_crystal_generation/)  

## 一句话总结
OxiGen 提出一种显式建模原子氧化态的晶体扩散模型，通过将电荷中性约束编码为分层有限状态自动机并执行精确动态规划采样，在保证全局电荷中性的同时大幅提升氧化态分布保真度与稳定新颖晶体（S.U.N.）生成率。

## 研究背景与动机
面向固态电池、光伏与电催化等领域的无机材料逆向设计，近年来涌现出 DiffCSP、MatterGen、FlowMM、OMatG 和 Crystalite 等一批晶体生成模型。这些方法通常只把晶胞表示为元素种类、分数坐标与晶格矩阵，并用预测的凸包上方能量 $E_{\mathrm{hull}}$ 来衡量稳定性。然而，低 $E_{\mathrm{hull}}$ 并不等于实验可合成性：即便像 GNoME 这样预测落在凸包上的结构，也有不少呈现出极不合理的氧化态组合。传统成分有效性（如 SMACT 检查）只要求“至少存在一种电荷中性的氧化态分配”，却忽视了各种氧化态在真实合成材料中的出现频率——大量生成晶体虽然名义上满足电荷平衡，实际上只能靠极端罕见的氧化态勉强配平。

问题的症结在于：如果模型在生成过程中只预测元素而把氧化态留给事后推断，就无法直接从训练数据中学习真实合成材料的氧化态频率分布；但反过来，如果把离散生成状态换成“元素-氧化态”对（species），扩散模型的每个原子位点通常仍输出相互独立的因子化分布，并行去噪采样时极易违背所有位点氧化态之和为零的全局电荷中性约束。已有方法要么只生成成分与晶格而不生成原子坐标（如 Crystal-GFN），要么把化学过滤器作为外部强化学习奖励或拆分成分与结构两阶段生成（如 CrysVCD），未能在一个端到端晶体扩散模型里同时兼顾结构生成、氧化态分布学习与硬约束满足。

本文的切入角度是利用电荷中性约束天然的“可加性”结构：给前 $i$ 个原子位点分配物种后，剩余位点能否配平完全只取决于当前的累积电荷，这恰好对应一个状态空间可控的分层有限状态自动机。**核心 idea：在晶体扩散模型中用「元素-氧化态」物种表示替代纯元素表示，并在离散吸收态扩散的反向采样阶段引入基于有限状态自动机动态规划的结构化输出层，实现严格电荷中性的精确联合采样与 MAP 解码。**

## 方法详解

### 整体框架
OxiGen 基于 MatterGen 的 SE(3) 等变晶体扩散框架（主干为 GemNet-dT），保留其分数坐标的包裹正态扩散与对称晶格矩阵的方差保持扩散，仅将原子身份的离散通道替换为「元素-氧化态」物种（species）的连续时间吸收态掩码扩散（MDLM）。由于训练数据 MP-20 缺少全量氧化态标注，作者先构建了基于结构化 Viterbi 解码的晶体氧化态预测器 CrystaliteOS 来标注数据集得到 MP-20-OS；在生成阶段，每一步反向扩散由去噪网络预测各位点的因子化物种概率，再经由有限状态自动机结构化输出层一次性精确采样出全局电荷中性的干净物种分配，进而驱动吸收态后验完成多步协同去噪。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["数据准备：CrystaliteOS<br/>结构化 Viterbi 标注 MP-20-OS"] --> B["物种表示与联合扩散<br/>元素-氧化态对 + 坐标/晶格扩散"]
    B --> C["GemNet-dT 去噪网络<br/>预测位点因子化物种概率与连续分数"]
    C --> D["有限状态自动机结构化输出层<br/>后向 DP 精确采样电荷中性物种分配"]
    D --> E["吸收态后验步进<br/>联合更新物种、分数坐标与晶格"]
    E -->|继续反向去噪| C
    E -->|t = 0| F["电荷中性晶体结构"]
```

### 关键设计

**1. CrystaliteOS 数据标注与混价受限 Viterbi 解码：解决训练数据缺乏氧化态真值的瓶颈**

公开的 Materials Project / MP-20 数据库并不为所有晶体提供位点级氧化态标注，因此训练显式氧化态生成模型的第一步是获得高精度的结构级氧化态标签。作者基于 Crystalite 几何增强 Transformer 移除了扩散时间条件并替换为各位点氧化态分类头，直接以完整三维晶体结构为输入预测氧化态分布（相比仅看化学式的 BERTOS 能利用局部配位几何信息）。词表依据 SMACT v4.0.0 ICSD-24 过滤规则（`consensus=6`）覆盖 90 种元素与 $\{-5,\dots,-1,+1,\dots,+8\}$ 整数氧化态。

如果直接按位点独立 argmax 解码，不仅约 5.6% 的预测会违反电荷中性，还可能为不支持混价的元素分配多种价态。为此，CrystaliteOS 将本文的有限状态自动机 Viterbi 解码扩展为带元素级混价约束的精确 MAP 解码：对不在已知混价元素集合内的元素 $a$，把占据该元素的全部位点合并为单次状态转移，其转移权重为各位点概率之积、电荷增量为位点数乘以价态 $n_a z$；对允许混价的元素则保留逐位点转移。由此在不破坏动态规划精确性的前提下，同时保证元素价态合法、全局电荷中性与化学合理的混价行为，并将 MP-20 标注清洗为包含 42,576 个结构的 MP-20-OS 数据集（纯金属合金按惯例全标为 0 价）。

**2. 物种表示与连续时间掩码扩散：让生成模型直接学习真实氧化态频率**

传统晶体扩散模型仅在元素集合上做离散扩散，氧化态隐含在事后化学检查中，导致模型倾向于拼凑出依赖罕见价态才能配平的成分。OxiGen 将每个原子位点的离散状态定义为物种 $s=(a,z)$（元素与整数氧化态的二元组），在 90 种元素上叠加合法氧化态及金属 0 价共构成 428 种物种加 1 个掩码 token（词表大小 429）。在 GemNet-dT 输入端，原子节点初始嵌入由元素嵌入与可学习氧化态嵌入加权相加：$e = e_{\mathrm{element}} + \omega_{\mathrm{os}} e_{\mathrm{os}}$，其中 $\omega_{\mathrm{os}}$ 为初值为 1 的可学习全局标量；输出端仍使用单个线性分类头覆盖全部物种。

在离散扩散过程上，OxiGen 用连续时间吸收态掩码扩散（MDLM）替代了 MatterGen 原有的离散时间 D3PM。前向过程按线性稳定化的保留率调度 $\alpha_t = 1 - (1-\epsilon)t$ 独立将各位点替换为掩码 token，去噪器遵循零掩码概率与已揭露位点直接拷贝规则，因此仅对当前仍被掩码的位点计算负对数似然。坐标与晶格的连续扩散完全沿用 MatterGen（分数坐标按 $N^{-1/3}$ 缩放方差的包裹正态扩散、经极分解去除全局旋转的对称晶格矩阵 VP 扩散），使得改动极小且天然适配其他晶体扩散主干。

**3. 有限状态自动机结构化输出层：以精确动态规划强制全局电荷中性**

即便模型输出了物种概率分布，去噪网络预测的仍是跨位点因子化的条件分布 $p_\theta(\boldsymbol{S}_0 \mid \boldsymbol{M}_t, t) = \prod_{i=1}^N p_{\theta,i}(s_{0,i} \mid \boldsymbol{M}_t, t)$；在有限步反向扩散中，单步可能同时揭露多个被掩码的原子位点，若独立采样则超过 60% 的生成结果会破坏电荷中性。OxiGen 将因子化分布限制到全局电荷中性子空间上，定义结构化联合分布：

$$\widetilde{p}_{\theta}(\boldsymbol{S}_0 \mid \boldsymbol{M}_t, t) = \frac{1}{Z_\theta(\boldsymbol{M}_t, t)} \mathbbm{1}\!\left[\sum_{i=1}^{N} z(s_{0,i}) = 0\right] \prod_{i=1}^{N} p_{\theta,i}(s_{0,i} \mid \boldsymbol{M}_t, t)$$

直接计算归一化常数 $Z_\theta$ 需要遍历指数级组合，但电荷中性只依赖各原子价态之和，具有严格的可加性与置换不变性。因此作者构造一个 $N$ 层有限状态自动机：状态为前 $i$ 个位点的累积电荷 $c_i = \sum_{j=1}^i z(s_{0,j})$，初态 $c_0=0$，终态（接受态）$c_N=0$，转移规则为 $c_i = c_{i-1} + z(s_{0,i})$。在此自动机上运行类似 HMM 的后向动态规划：定义后向权重 $B_i(c)$ 为剩余位点将累积电荷 $c$ 补回 0 的总概率质量，按 $B_{i-1}(c) = \sum_{s \in \mathcal{S}} p_{\theta,i}(s \mid \boldsymbol{M}_t, t) B_i(c + z(s))$ 递推，单次遍历复杂度仅为 $O(N^2 |\mathcal{S}| (z_{\max}-z_{\min}))$。

在推理采样时，无需显式计算难以展开的边际转移，而是利用后向权重按序从 $i=1$ 到 $N$ 执行条件采样：

$$\widetilde{p}_{\theta}\!\left(s_{0,i}=s \mid c_{i-1}, \boldsymbol{M}_t, t\right) = \frac{p_{\theta,i}(s \mid \boldsymbol{M}_t, t)\, B_i(c_{i-1} + z(s))}{B_{i-1}(c_{i-1})}$$

相邻项的 $B_i(c_i)$ 严格相消（telescoping），从而数学上保证采出的完整干净分配 $\hat{\boldsymbol{S}}_0$ 是 $\widetilde{p}_\theta$ 的精确样本且 100% 电荷中性；随后将其代入吸收态前向后验 $q(\boldsymbol{S}_r \mid \boldsymbol{S}_t, \hat{\boldsymbol{S}}_0)$ 完成本步揭露。该机制既保留了同一步内多个被揭露位点之间的电荷耦合，又仅带来约 +6.52% 的采样时间开销。若将求和替换为取最大值，同一自动机即退化为精确电荷中性 Viterbi MAP 解码（用于 CrystaliteOS）。

### 损失函数 / 训练策略
默认 OxiGen 在训练阶段不启用结构化输出层，而是直接采用标准的因子化连续时间 MDLM 负证据下界（NELBO）目标，仅对被掩码位点以时间权重 $\lambda(t) = -\alpha_t'/(1-\alpha_t)$ 加权交叉熵，并与晶格、坐标损失按权重 $1.0 / 0.1 / 0.01$ 联合优化（Adam，$lr=10^{-4}$，batch size 512，900 epochs，4 张 GH200 耗时约 3.5 小时）。作者还在附录推导了基于前向-后向精确单位点边缘分布 $\widetilde{p}_{\theta,i}$ 的结构化训练目标 $\mathcal{L}_{\mathrm{neutral}}$，但在消融中发现结构化训练增加约 25.5% 训练耗时却未带来一致增益，因此最终仅在采样阶段启用结构化输出层。在带隙条件生成任务中，沿用 MatterGen 方式加入正弦属性编码与零初始化 MLP 适配器做全量微调（200 epochs，条件丢弃率 0.2），采样时对连续分数与离散物种预测同步施加 $\gamma=2$ 的无分类器引导（CFG）。

## 实验关键数据

### 主实验
在 MP-20-OS 5 个随机种子（每轮采样 10,240 个结构）的无条件晶体生成评测中，OxiGen 在全部三项氧化态保真度指标（SMACT 成分有效性 Comp. Val.、氧化态频率分 $f_{\mathrm{OS}}$、元素级氧化态分布 Jensen-Shannon 距离 $d_{\mathrm{OS}}$）上显著优于所有基线，高度贴合测试集真实分布，同时取得最高的稳定-唯一-新颖率（S.U.N.，$E_{\mathrm{hull}} \le 0.1$ eV/atom）与最低弛豫 RMSD：

| 方法 | Comp. Val. (%) ↑ | $f_{\mathrm{OS}}$ (%) | $d_{\mathrm{OS}}$ ↓ | S.U.N. (%) ↑ | $E_{\mathrm{hull}}$ (eV/atom) ↓ | RMSD (Å) ↓ |
|------|------------------|-----------------------|---------------------|--------------|---------------------------------|------------|
| MP-20-OS (测试集) | 91.73 | 53.78 | – | – | – | – |
| DiffCSP | 78.47 ± 2.55 | 35.67 ± 1.05 | 0.1566 ± 0.0037 | 18.24 ± 1.38 | 0.2007 ± 0.0101 | 0.3555 ± 0.0427 |
| MatterGen | 81.18 ± 0.94 | 37.89 ± 1.02 | 0.1537 ± 0.0039 | 24.54 ± 0.91 | 0.1799 ± 0.0085 | 0.1747 ± 0.0203 |
| FlowMM | 79.87 ± 0.20 | 37.34 ± 0.65 | 0.1626 ± 0.0037 | 13.85 ± 0.39 | 0.2481 ± 0.0104 | 0.6704 ± 0.0347 |
| OMatG | 82.32 ± 0.48 | 43.08 ± 0.35 | 0.1284 ± 0.0060 | 19.03 ± 0.78 | 0.1831 ± 0.0030 | 0.5244 ± 0.0278 |
| Crystalite | 82.66 ± 0.51 | 42.45 ± 1.04 | 0.1350 ± 0.0017 | 22.83 ± 0.76 | **0.1437 ± 0.0083** | 0.2496 ± 0.0198 |
| **OxiGen** | **90.65 ± 0.94** | **53.01 ± 0.96** | **0.0911 ± 0.0028** | **26.38 ± 1.01** | 0.1575 ± 0.0080 | **0.1679 ± 0.0117** |

在 ICSD 成分不重叠测试集（2,782 个结构）上的氧化态预测实验中，CrystaliteOS + 结构化 Viterbi 解码达到 100.00% 电荷中性、98.74% 位点准确率与 96.00% 整晶准确率，明显超越 BVAnalyzer（86.02% 整晶准确率且 9.1% 失败）和 BERTOS（90.93% 整晶准确率、92.83% 电荷中性）。此外在 LeMat-GenBench 标准化评测中，OxiGen 取得预弛豫组最高的有效性（99.6%）、唯一性（98.5%）与 M.S.U.N.（26.7%）。

### 消融实验
在相同 MDLM 掩码扩散框架下分别消融物种表示、结构化采样与结构化训练（5 种子均值）：

| 配置（表示 / 训练约束 / 采样约束） | 电荷中性 (%) ↑ | Comp. Val. (%) ↑ | $f_{\mathrm{OS}}$ (%) | $d_{\mathrm{OS}}$ ↓ | S.U.N. (%) ↑ | Crystal Agreement (%) ↑ |
|------------------------------------|----------------|------------------|-----------------------|---------------------|--------------|-------------------------|
| Element / ✗ / ✗ | – | 81.12 ± 0.46 | 37.78 ± 1.16 | 0.1589 ± 0.0050 | 25.21 ± 0.60 | – |
| Species / ✗ / ✗ | 39.08 ± 2.60 | 82.31 ± 0.77 | 40.54 ± 1.29 | 0.1368 ± 0.0047 | 26.08 ± 0.92 | 33.57 ± 2.29 |
| **Species / ✗ / ✓ (OxiGen)** | **100.00 ± 0.00** | 90.65 ± 0.94 | **53.01 ± 0.96** | 0.0911 ± 0.0028 | **26.38 ± 1.01** | **72.47 ± 1.40** |
| Species / ✓ / ✓ | **100.00 ± 0.00** | **90.70 ± 0.67** | 52.65 ± 0.76 | **0.0874 ± 0.0029** | 25.62 ± 0.69 | 71.49 ± 1.32 |

### 关键发现
- **仅显式表示氧化态远远不够，结构化采样才是决定性因素**：从 Element 切换到无约束 Species 仅带来小幅提升（$f_{\mathrm{OS}}$ 从 37.78% 升至 40.54%），且高达 60.9% 的生成分配本身并不满足电荷中性；一旦启用结构化采样，电荷中性升至 100%，Comp. Val. 跃升 +8.34 个百分点至 90.65%，$f_{\mathrm{OS}}$ 从 40.54% 跃升至 53.01%（紧贴测试集 53.78%），生成氧化态与 CrystaliteOS 事后推断的整晶一致率也从 33.57% 翻倍至 72.47%。
- **训练期加约束性价比低**：结构化训练需要前向+后向两次 DP 传递（训练时间 +25.52%），但相比仅采样期约束（采样时间仅 +6.52%），S.U.N. 反而略降（25.62% vs 26.38%），说明标准掩码扩散已足以学好局部物种分布，把硬约束留给采样阶段更高效。
- **稀有属性条件生成优势突出**：在 1/3/5/7 eV 带隙条件生成中，随着目标带隙推向数据稀疏的高带隙区，MatterGen 的成分有效性急剧下滑，而 OxiGen 全程保持高有效性，且在全部 4 个目标上 S.U.N. 均高于 MatterGen（如 3 eV 时 43.55% vs 31.05%、5 eV 时 42.97% vs 31.54%），在 3/5/7 eV 上的带隙预测 RMSE 也更低。

## 亮点与洞察
- **把化学硬约束转化为可精确推理的自动机概率层**：作者没有用软惩罚或拒绝采样，而是洞察到电荷中性的累加结构恰好对应分层有限状态自动机，从而在多项式时间内同时拿下精确边际、精确 MAP（Viterbi）和精确无偏联合采样，且推理结果对原子排序严格置换不变。
- **一石二鸟的统一算法设计**：同一个自动机动态规划引擎既用于上游 CrystaliteOS 标注高质量数据集（加混价分组扩展做 Viterbi 解码），又用于下游 OxiGen 扩散反向采样（后向权重序贯条件采样），使数据构建与生成模型共享一套严谨的神经符号基础设施。
- **极低侵入性、高可迁移性**：对 MatterGen 主干的修改仅限于物种嵌入相加与替换离散采样头，采样开销仅增加 6.52%。这套“离散掩码扩散 + 有限状态自动机精确采样”范式可直接迁移到任何具有离散可加守恒律或正则语言约束的科学生成任务（如电子计数、化学计量比或带离散电荷的分子/配合物生成）。

## 局限与展望
- **形式整数氧化态的化学边界**：对于强共价、电子高度离域或复杂金属间化合物，形式整数氧化态本身可能模糊或无定义；MP-20-OS 构建时过滤了 5.9% 的结构（含 3.7% 无可行电荷中性分配者），且默认所有纯金属合金全为 0 价，限制了模型覆盖部分非常规材料体系。
- **上游标注器的误差传递**：OxiGen 依赖 CrystaliteOS 对 MP-20 的伪标签，尽管其在 ICSD 上整晶准确率达 96.00%，预测误差或训练分布偏差仍可能渗入生成模型。
- **约束维度仍较单一**：目前仅硬约束了全局电荷中性，尚未把电负性平衡（这也是 OxiGen 的 SMACT Comp. Val. 为 90.65% 而非 100% 的原因之一）以及氧化态与局部配位几何/键长的一致性纳入约束；此外在 LeMat-GenBench 中（$E_{\mathrm{hull}} \le 0$ 严格稳定阈值下）S.U.N. 仅为 0.6%，显示严格热力学基态生成仍有提升空间。

## 相关工作与启发
- **vs MatterGen / DiffCSP / FlowMM / Crystalite**：这些主流晶体扩散或流匹配模型仅以元素种类为离散状态，虽然能达到约 78–83% 的成分有效性，但生成的晶体普遍依赖罕见氧化态配平；OxiGen 在复用 MatterGen 连续扩散主干的前提下，通过显式物种表示与自动机结构化采样，把 $f_{\mathrm{OS}}$ 提升约 10–17 个百分点并刷新 S.U.N.。
- **vs Crystal-GFN / CrysVCD / Mastej et al. (2026)**：Crystal-GFN 虽硬约束电荷中性但不能生成原子坐标，CrysVCD 需将化学式 Transformer 与结构扩散拆成两阶段，Mastej et al. 仅用外部 RL 奖励过滤；OxiGen 首次在单阶段端到端晶体扩散模型内联合生成带氧化态的成分与三维结构，并按构造保证电荷中性。
- **vs DINGO / 神经符号离散扩散**：DINGO 等面向扩散语言模型的工作主要利用自动机做受限 MAP 解码，本文进一步推导并验证了离散吸收态扩散中面向电荷中性自动机的精确无偏采样与连续时间结构化 NELBO，为神经符号约束生成提供了高效的科学计算落地范例。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将显式氧化态物种表示与有限状态自动机精确采样无缝融入晶体扩散，切入点精准且数学优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖上游标注器评测、5 种子主对比、LeMat-GenBench、系统消融、结构-氧化态一致性与带隙条件生成，证据链完整扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、推导严谨、正附录衔接顺畅，连失败边界与计算开销都交代得明明白白。
- 价值: ⭐⭐⭐⭐☆ 改动小、开销低、收益显著，既提升了无机材料逆向设计的化学合理性，也为约束离散扩散提供了可复用的模板。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] Q-REM: Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation](../../AAAI2027/physics/q-rem_hybrid_quantum-conditioned_physics-aware_latent_diffusion_for_continuous_r.md)
- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2026\] OXtal: An All-Atom Diffusion Model for Organic Crystal Structure Prediction](../../ICLR2026/physics/oxtal_an_all-atom_diffusion_model_for_organic_crystal_structure_prediction.md)
- [\[ICML 2026\] MōLe-Λ: Learning the Coupled-Cluster Response State for Energies, Gradients, and Properties](../../ICML2026/physics/mōle-λ_learning_the_coupled-cluster_response_state_for_energies_gradients_and_pr.md)
- [\[CVPR 2025\] Learning Phase Distortion with Selective State Space Models for Video Turbulence Mitigation](../../CVPR2025/physics/learning_phase_distortion_with_selective_state_space_models_for_video_turbulence.md)

</div>

<!-- RELATED:END -->
