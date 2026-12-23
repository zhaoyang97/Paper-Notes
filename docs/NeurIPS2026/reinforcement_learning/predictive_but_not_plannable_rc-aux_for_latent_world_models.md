---
title: >-
  [论文解读] Predictive but Not Plannable: RC-aux for Latent World Models
description: >-
  [NeurIPS 2026][强化学习][隐空间世界模型] 针对无重建隐空间世界模型在短时预测精确但长程规划易走“几何近但动作预算不可达”虚假捷径的问题，提出轻量辅助目标 RC-aux，通过多步开环预测校准时间误差复合，并结合时间困难负样本学习预算条件可达性判定器，在保持骨干参数量仅增加 3.74% 的前提下显著提升基于像素的目标条件规划成功率。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "隐空间世界模型"
  - "目标条件规划"
  - "可达性修正"
  - "多步开环预测"
  - "时间困难负样本"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Predictive but Not Plannable: RC-aux for Latent World Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.07278](https://arxiv.org/abs/2605.07278)  
**OpenReview**: [https://openreview.net/forum?id=dbTgKHgLeI](https://openreview.net/forum?id=dbTgKHgLeI)  
**代码**: [https://github.com/Guang000/RC-aux](https://github.com/Guang000/RC-aux)  
**领域**: 其他  
**关键词**: 隐空间世界模型, 目标条件规划, 可达性修正, 多步开环预测, 时间困难负样本  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/](https://papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/)  

## 一句话总结
针对无重建隐空间世界模型在短时预测精确但长程规划易走“几何近但动作预算不可达”虚假捷径的问题，提出轻量辅助目标 RC-aux，通过多步开环预测校准时间误差复合，并结合时间困难负样本学习预算条件可达性判定器，在保持骨干参数量仅增加 3.74% 的前提下显著提升基于像素的目标条件规划成功率。

## 研究背景与动机
基于像素的强化学习与目标条件视觉控制中，隐空间世界模型（如 Dreamer、TD-MPC 以及近期免像素重建的 JEPA 类模型 DINO-WM、PLDM、LeWorldModel）成为了核心工具。这类模型直接在紧凑特征空间中模拟状态转移，避免了高维图像解码的巨大计算开销，使得智能体能够通过 CEM 等无梯度采样算法在隐空间展开候选动作序列，并依据终止状态与目标状态之间的欧几里得距离来评估并选取最优轨迹。

然而，现有模型训练机制与测试阶段规划目标之间存在严重的“时空失配”。在时间维度上，传统世界模型多以单步或极短步长的一致性损失进行自监督训练，但在规划阶段，算法却必须基于预测状态循环迭代展开数十步的多步开环（open-loop）轨迹，局部单步预测误差不可避免地随时间累积放大；在空间维度上，隐表征空间的欧氏距离并不等价于在有限动作预算下的环境可达性。在遇到障碍物约束、不可逆动力学或接触瓶颈时，某个候选轨迹在隐空间终点可能与目标在欧氏距离上极近，但在真实环境中却需要绕行巨量步数甚至完全不可达。基于终点欧几里得距离的规划器极易被这种隐空间“虚假捷径（latent shortcut）”所误导，选择在特征空间看似最优、在物理环境中却导致失败的动作序列。

解决该矛盾的核心在于让隐表征与动力学模型在训练阶段就暴露并拟合测试规划时的真实操作提问。**核心 idea：提出可达性修正辅助目标 RC-aux，不改变世界模型骨干架构，在时间维度引入多步开环预测损失以约束规划轨迹的累积失真，在空间维度通过轨迹内时间困难负样本构建显式依赖动作预算的有向可达性判定器，并在测试期软门控终端目标成本，消除有限动作预算下的虚假捷径。**

## 方法详解

### 整体框架
RC-aux 的核心理念是在保持底层无重建 JEPA 隐空间世界模型（如 LeWorldModel，包含编码器 $e_\theta$ 与隐空间动力学转移函数 $F_\theta$）完全不变的前提下，通过两个联合训练信号将模型的表征几何与开环动态对齐到下游规划器的实际查询分布中。其总体流程包含：离线轨迹采样、时序上下文输入、多步开环未来状态自回归递推、预算条件可达性判别，以及测试期兼顾目标距离与动态可行性的软门控搜索。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入离线轨迹<br/>观测序列与动作序列"] --> B["时间轴：多步开环预测<br/>K步自回归递推并计算多步损失"]
    A --> C["空间轴：预算条件可达性判定器<br/>正样本/批次负样本/时间困难负样本"]
    B --> D["预测展开状态校准<br/>stop-gradient 构建测试期匹配分布"]
    C --> E["联合辅助目标 RC-aux<br/>预测损失 + 正则化项 + 可达性BCE"]
    D --> E
    E --> F["下游规划：可达性感知规划器<br/>终端欧氏成本 × 轨迹级可达性折扣门控"]
```

在训练阶段，模型接收长度为 $L$ 的历史上下文观测并编码为 $z_{t-L+1:t}$，随后给定连续 $K$ 步未来动作，完全以自身前序预测隐状态为输入递推生成未来 $K$ 步预测；同时，从相同轨迹与不同轨迹中采样状态对与时间预算 $h$，训练一个预算条件可达性判定器 $R_\phi(z, z', h)$；此外，将开环预测产生的虚构状态同样送入判别器以缓解测试期分布偏移。在测试阶段，规划器在评估动作序列成本时，综合考察轨迹末端的目标距离以及整条轨迹中是否存在通往目标的充足预算可达性保障。

### 关键设计

**1. 多步开环预测：控制长程展开下的累积误差与规划成本畸变**

传统单步预测仅最小化 $\|f_\theta(z_t, a_t) - z_{t+1}\|_2^2$，当状态被反复自回归送回动力学转移时，局部误差将以 Lipschitz 常数 $L_f$ 呈指数级累积放大。为了直接约束规划器在展开时所真实评估的隐状态质量，RC-aux 采用多步开环预测监督：
$$
\ell_{\mathrm{mh}} = \sum_{k=1}^K w_k \|\hat{z}_{t+k} - z_{t+k}\|_2^2
$$
其中 $\hat{z}_{t+1:t+K}$ 是完全由动力学网络自回归推演而得的开环预测序列，而 $z_{t+k}$ 则是真实环境后续观测经编码器直接映射的目标值（仅作回归监督标签，不参与开环自回归展开）。理论分析表明，只要基线规划目标对展开向量满足 Lipschitz 连续，多步开环损失的平方根就直接构成了规划成本畸变的上界。

**2. 预算条件可达性与时间困难负样本：打破虚假捷径与预算无关退化**

单纯减小多步预测误差无法避免不可逆物理环境与障碍物导致的几何失配。RC-aux 引入轻量级预算条件可达性判定器 $R_\phi(z, z', h) = \sigma(r_\phi(z, z', h)) \in [0, 1]$，其中输入参数的顺序严格对应有向转移（因有限步可达性天然非对称），$h \in \{0, 1, \dots, H_{\max}\}$ 表示当前允许的最大动作预算。

对于同轨迹中偏移为 $\Delta = j - i > 0$ 的状态对 $(z_i, z_j)$：
- 若采样预算 $h \ge \Delta$，赋予可达正样本标签 $y_{ijh} = 1$；
- 若采样预算 $h < \Delta$，该状态虽然在更长轨迹中最终可达，但在当前动作预算 $h$ 内无法到达，赋予**轨迹诱导的时间困难负样本（temporal hard negatives）**标签 $y_{ijh} = 0$；
- 对于批次内跨轨迹采样的负样本，赋予批次负标签 $y_{ijh}^- = 0$。

引入时间困难负样本具有严格的理论可识别性保证：若缺乏该负样本，分类器仅需识别“是否来自同一条轨迹”这一与预算 $h$ 完全解耦的特征即可达到零损失，从而彻底忽略预算约束；强制对同一状态对在不同 $h$ 下给出相反标签，迫使 $R_\phi$ 学习依赖于物理转移步数的真实有向几何结构。

**3. 预测展开状态校准与可达性感知规划器：测试期分布对齐与软可行性门控**

由于测试期规划器查询的对象是动力学网络幻觉生成的预测状态而非真实观测编码，RC-aux 将开环预测序列中的中间状态以截断梯度（stop-gradient）方式构建预测样本对 $\tilde{z}_{t+k} = \operatorname{sg}(\hat{z}_{t+k})$，并向编码目标计算相对位移 $\Delta_{k, \ell} = \ell - k$ 的可达性损失，校准判定器在规划器诱导分布下的泛化稳定性。

在测试期搜索中，设候选动作序列 $\tau = a_{t:t+H-1}$ 产生的终点基础成本为 $C_{\mathrm{base}}(\tau) = \|\hat{z}_{t+H} - z_g\|_2^2$，计算轨迹级最大剩余预算可达性得分：
$$
R(\tau, z_g) = \max_{1 \le k < H} R_\phi(\hat{z}_{t+k}, z_g, H - k)
$$
最终规划成本定义为：
$$
C_{\mathrm{RC}}(\tau) = C_{\mathrm{base}}(\tau) \cdot \max(m, 1 - \lambda_{\mathrm{plan}} R(\tau, z_g))
$$
其中 $m > 0$ 为数值截断底数，$\lambda_{\mathrm{plan}} \in [0, 1]$ 为门控权重。当 $\lambda_{\mathrm{plan}} = 0$ 时完全退化为标准终点欧氏规划；当 $\lambda_{\mathrm{plan}} > 0$ 时，高可达性轨迹获得软折扣，从而允许规划器在轻微牺牲终点欧氏距离的前提下，果断放弃无法穿越的虚假捷径而采纳物理可行的长路径。

### 损失函数 / 训练策略
模型在离线数据轨迹段上以端到端方式最小化联合损失函数：
$$
\ell_{\mathrm{RC\text{-}aux}} = \ell_{\mathrm{mh}} + \alpha \ell_{\mathrm{reg}} + \beta \ell_{\mathrm{reach}}
$$
其中 $\ell_{\mathrm{reg}}$ 为底层骨干模型自带的隐空间正则项（以 LeWorldModel 为例即为控制隐表征分布满足各向同性高斯先验的 SIGReg 损失）；$\ell_{\mathrm{reach}}$ 由编码表征集合 $\mathcal{B}_{\mathrm{enc}}$ 与预测表征集合 $\mathcal{B}_{\mathrm{pred}}$ 上的加权二值交叉熵（BCE）构成：
$$
\ell_{\mathrm{reach}} = \frac{1}{|\mathcal{B}_{\mathrm{enc}}|} \sum_{\mathcal{B}_{\mathrm{enc}}} \omega_y \ell_{\mathrm{bce}}(z, z', h, y) + \rho_{\mathrm{pred}} \frac{1}{|\mathcal{B}_{\mathrm{pred}}|} \sum_{\mathcal{B}_{\mathrm{pred}}} \omega_y \ell_{\mathrm{bce}}(\tilde{z}, z', h, y)
$$
训练完全在单张 NVIDIA RTX A6000 Ada GPU 上完成，整个优化过程仅替换了原版 LeWM 的单步预测损失，增加的参数量仅限于轻量级可达性 MLP 头部（约 0.68M 参数，总参数从 18.034M 增至 18.710M），单次规划成本调用增加不到 0.8 ms。

## 实验关键数据

### 主实验
在 5 个经典的基于像素的目标条件控制基准（TwoRoom 导航、Reacher 机械臂到达、Push-T 推动物体、Wall 避障规划、Cube 三维目标操作）上进行严格评估。每个任务采用 5 个固定测试组（每组 50 个 episode）报告平均成功率与标准差，对比无重建 JEPA 模型（LeWM、LeWM-cont、PLDM）、预训练表征模型（DINO-WM）及代表性离线强化学习与模仿学习算法。

| 数据集 | 指标 | RC-aux（本文） | LeWM-cont / LeWM (基线) | 之前 SOTA (DINO-WM) | 相对基线提升 |
|---|---|---|---|---|---|
| TwoRoom | 成功率 (%) | **98.0 ± 1.4** | 88.8 ± 3.0 | 100.0 | +9.2 |
| Reacher | 成功率 (%) | **87.2 ± 6.4** | 82.8 ± 7.2 | 79.0 | +4.4 |
| Push-T | 成功率 (%) | **90.8 ± 3.3** | 91.2 ± 3.9 | 74.0 (DINO+prop: 92.0) | -0.4 |
| Wall | 成功率 (%) | **83.6 ± 3.6** | 50.4 ± 6.5 | 96.0 | **+33.2** |
| Cube | 成功率 (%) | **76.0 ± 7.5** | 72.8 ± 5.2 | 86.0 | +3.2 |

在更具挑战性的具身操作基准 LIBERO-Goal（结合 OFT 风格动作预测头）上，RC-aux 同样展现了强劲的表征迁移优势：在严格不可复现协议下将平均成功率从 LeWM 的 0.712 大幅拉升至 **0.812**，并在重试微调下进一步达到 **0.864**。

### 消融实验
消融实验聚焦于解耦“训练期表征修正（$\lambda_{\mathrm{plan}}=0$）”与“测试期可达性感知搜索（$\lambda_{\mathrm{plan}}>0$）”分别带来的增益：

| 任务 | LeWM 家族基线对照 | RC-aux ($\lambda_{\mathrm{plan}}=0$, 纯表征) | RC-aux Full ($\lambda_{\mathrm{plan}}>0$, 完整模型) | 说明 |
|---|---|---|---|---|
| Wall | 50.4 ± 6.5 | 72.4 ± 3.6 | **83.6 ± 3.6** | 纯训练期修正即提升 +22.0%，搜索期软门控再提升 +11.2% |
| TwoRoom | 88.8 ± 3.0 | 93.2 ± 1.1 | **98.0 ± 1.4** | 训练修正与搜索门控协同递增，方差显著收敛 |
| Reacher | 82.8 ± 7.2 | 81.2 ± 5.4 | **87.2 ± 6.4** | 主要得益于规划阶段对可达性得分的显式门控筛选 |

### 关键发现
- **障碍物场景下表征时空对齐至关重要**：在 Wall 避障任务中提升幅度最大（+33.2%），这是因为带有物理隔断的场景中欧氏距离与动作步数严重背离，普通模型频繁陷入隔墙虚假捷径，而可达性监督有效重塑了流形拓扑。
- **训练期修正奠定核心基础**：消融表明，即使测试期完全弃用可达性评分（$\lambda_{\mathrm{plan}}=0$），RC-aux 训练出的表征模型在 Wall 上的成功率已经达到 72.4%，证明多步开环与时间困难负样本从根本上改善了特征空间的几何平滑性与物理保真度。
- **开销极低且完全自主**：相比于依赖外部数十亿预训练参数视觉大模型（如 DINOv2-S/14，单次打分耗时超 4500 ms 且显存极易爆炸）的方案，RC-aux 仅有 18.71M 参数，单步调用耗时约 35 ms，增加计算量可忽略不计。

## 亮点与洞察
- **提出时间困难负样本构建原则**：通过对同轨迹不同预算采样区分“终将可达”与“限时可达”，在理论层面严格杜绝了可达性分类器退化为轨迹辨识器的捷径。
- **多步预测与软门控规划正交配合**：在训练期以多步开环控制动态误差复合，在推理期以可达性折扣剔除不合理候选轨迹，实现了训练与推断闭环对齐。
- **骨干中立且具备广泛迁移性**：方法完全解耦于具体的神经架构，不仅在基于采样的 CEM 规划中表现优异，还能直接作为强化动作预测头的预训练表征，显著赋能 LIBERO-Goal 复杂操作。

## 局限与展望
- **可达性标签依赖离线轨迹代理**：监督信号源于离线轨迹中观测到的经验转移，若离线数据集行为覆盖不充分或高度次优，时间偏移仅构成真实 MDP 最短路径的可达性上界代理。
- **启发式软门控机制相对简练**：目前测试期规划仅使用简单的乘法软折扣，尚未建立起完备的基于决策论或不确定度感知（Uncertainty-aware）的严格可行性推理机制。
- **未来方向**：探索引入非对称拟度量（Quasimetric）空间结构、融入轨迹预测不确定性估计，并向更大规模的双臂协作与真实机器人高自由度精细操作任务推广。

## 相关工作与启发
- **vs LeWorldModel (LeWM)**: LeWM 采用单步潜特征预测并结合 SIGReg 正则稳定训练，但在障碍环境易受空间虚假捷径误导；RC-aux 完全保留其骨干与正则，通过多步开环损失与预算可达性头部补足长程规划能力。
- **vs DINO-WM / PLDM**: DINO-WM 依赖庞大且冻结的 DINOv2 预训练模型，不仅推理显存与时延高昂且无法端到端适应环境动力学；RC-aux 在轻量级网络上从零或端到端训练即取得可比拟甚至更鲁棒的控制表现。
- **vs 拟度量学习与时间拉直 (Quasimetric / Temporal Straightening)**: 现有几何重塑方法往往直接改变全局隐空间度量或施加平滑曲率先验，未显式建模与规划步长强绑定的动作预算；RC-aux 将预算 $h$ 作为显式条件参数，更加贴合有限步模型预测控制（MPC）的实际需求。

## 评分
- 新颖性: ⭐⭐⭐⭐ [针对隐世界模型时空失配痛点，巧妙设计时间困难负样本与预算可达性软门控机制]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 5 大像素控制基准、消融分析、计算开销基准及 LIBERO-Goal 动作迁移扩展]
- 写作质量: ⭐⭐⭐⭐⭐ [理论推导严密自洽，问题剖析清晰深刻，图表与实验对比详实完整]
- 价值: ⭐⭐⭐⭐⭐ [为免重建隐空间世界模型的长程可规划性提供了即插即用且开销微小的标准优化范式]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] EpicWorldModel: Exploration-driven Planning with Latent World Models](https://papernotes.org/NeurIPS2026/reinforcement_learning/epicworldmodel_exploration_driven_planning_with_latent_world_models/)
- [\[NeurIPS 2026\] Self-Improving World Modelling with Latent Actions](self-improving_world_modelling_with_latent_actions.md)
- [\[NeurIPS 2026\] Inverting the Bellman Equation: From Q-Values to World Models](https://papernotes.org/NeurIPS2026/reinforcement_learning/inverting_the_bellman_equation_from_q_values_to_world_models/)
- [\[NeurIPS 2026\] Inverting the Bellman Equation: From $Q$-Values to World Models](https://papernotes.org/NeurIPS2026/reinforcement_learning/inverting_the_bellman_equation_from_q-values_to_world_models/)
- [\[NeurIPS 2026\] Sparse Planning in Visual World Models via Cost Gradients](https://papernotes.org/NeurIPS2026/reinforcement_learning/sparse_planning_in_visual_world_models_via_cost_gradients/)

</div>

<!-- RELATED:END -->
