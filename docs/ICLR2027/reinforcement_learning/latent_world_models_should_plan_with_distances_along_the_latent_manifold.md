---
title: >-
  [论文解读] Latent World Models Should Plan with Distances Along the Latent Manifold
description: >-
  [ICLR 2027][强化学习][潜空间世界模型] 针对潜空间世界模型用欧氏距离规划易陷入虚假低代价盆地的问题，本文提出免重训的邻域图代价（NGC），用训练潜向量互近邻图上的最短路径估计流形测地距离，在 LeWM 四个基准上全面提升成功率，将长程 TwoRoom 和 Reacher 成功率从 27.3%/80.6% 提升至 94.6%/100.0%。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "潜空间世界模型"
  - "潜流形"
  - "邻域图代价"
  - "目标条件规划"
  - "CEM"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Latent World Models Should Plan with Distances Along the Latent Manifold

**会议**: ICLR 2027  
**arXiv**: [2610.25013](https://arxiv.org/abs/2610.25013)  
**OpenReview**: [https://openreview.net/forum?id=7Hj6NN2ymu](https://openreview.net/forum?id=7Hj6NN2ymu)  
**代码**: [https://github.com/youzunzhi/ngc-latent-manifold](https://github.com/youzunzhi/ngc-latent-manifold)  
**领域**: 强化学习  
**关键词**: 潜空间世界模型, 潜流形, 邻域图代价, 目标条件规划, CEM  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/](https://papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/)  

## 一句话总结
针对潜空间世界模型用欧氏距离规划易陷入虚假低代价盆地的问题，本文提出免重训的邻域图代价（NGC），用训练潜向量互近邻图上的最短路径估计流形测地距离，在 LeWM 四个基准上全面提升成功率，将长程 TwoRoom 和 Reacher 成功率从 27.3%/80.6% 提升至 94.6%/100.0%。

## 研究背景与动机
在基于潜空间世界模型的目标条件规划范式中（如 DINO-WM、PLDM、V-JEPA 2、LeWM），智能体在潜空间中前向推演候选动作序列，并通过交叉熵方法（CEM）选择终端预测潜向量与目标潜向量距离最小的动作序列。这类方法几乎都默认采用环境空间（ambient space）中的范数距离——例如平方欧氏距离 $C_{\mathrm{L2}}(q, g) = \|q - g\|_2^2$ 或 L1 距离——作为唯一引导信号，隐含假设「潜空间欧氏距离更近」等价于「环境物理状态离目标更近」。然而作者在看似最简单的 2D 导航任务 TwoRoom 上诊断 LeWM 时发现，当目标偏移 75 步时其成功率骤降至 27.3%，且每次失败都表现为智能体被困在远离目标的局部区域：L2 代价只在距目标约 12 像素的极小邻域内与真实路径长度高度正相关（Spearman 0.91），超出该范围后整体相关性跌至 -0.17，并在远端形成大量虚假低代价盆地。

这一现象背后的核心矛盾在于：既然潜空间规划频频失败，问题究竟出在编码器丢失了状态信息，还是规划器读错了几何结构？现有改进工作大多将问题归咎于表示本身，纷纷引入轨迹拉直、特权状态对齐、可达性/价值头、双曲嵌入或额外子目标网络来重训模型。但作者对 TwoRoom 网格潜向量做降维诊断后发现，基于局部邻域的 Isomap、t-SNE 和 UMAP 都能将潜向量无折叠地展开为忠实的二维房间布局（Spearman 0.81–0.92），而依赖全局欧氏距离的 PCA 和度量 MDS 则把空间严重折叠（Spearman 0.52 和 0.32）。这说明仅靠预测训练学到的潜表示其实保留了完整物理状态，只是分布在一个弯曲的低维潜流形附近；全局欧氏距离之所以失灵，是因为流形在 192 维环境空间中发生弯曲和回折，使流形上遥远的状态在欧氏空间中意外接近目标。

顺着这一几何洞察，本文不再重训编码器、预测器或任何额外代价网络，而是直接改变规划器度量潜向量距离的方式。**核心 idea：将训练观测的潜向量构建为互近邻图，用图上的最短路径长度近似弯曲潜流形上的测地距离，提出即插即用的邻域图代价（Neighborhood Graph Cost, NGC）替换 LeWM 的 L2 终端代价。**

## 方法详解

### 整体框架
NGC 完全冻结已训练好的 LeWM 编码器 $E$、预测器 $F$ 以及 CEM 规划器超参数，仅将终端代价从平方欧氏距离替换为沿潜流形的测地距离估计。整个流程分为离线构图与在线计分两个阶段：离线阶段对每个编码器仅执行一次，从训练集中抽样观测并编码为图节点，通过互近邻规则建图并预计算全对最短路径矩阵；在线规划时，每条候选动作序列经预测器推演得到终端潜向量 $q$，先判断是否落入与目标潜向量 $g$ 互为局部邻域的近似平坦区域——若是则直接采用欧氏距离，否则通过各自 4 个最近图节点锚定到图上，查表计算最短路径作为终端代价供 CEM 排序。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["训练观测子集 (N=5,000)<br/>冻结编码器 E 编码"] --> B["互近邻流形图构建与连通修复<br/>互 15-NN 连边 + 跨分量最短桥接 + Dijkstra 预计算 D"]
    C["CEM 候选序列预测终端潜向量 q<br/>与目标潜向量 g"] --> D["局部邻域直连判别<br/>比较 ||q-g||₂ 与 min(ρ_q, ρ_g)"]
    D -->|在双方局部邻域内| E["直接返回欧氏距离 ||q-g||₂"]
    D -->|超出局部邻域| F["四近邻图锚定最短路估值<br/>查表 D_ij 并在 16 对锚点中取最小"]
    B -.->|GPU 缓存节点潜向量与矩阵 D| F
    E --> G["CEM 精英筛选与动作执行"]
    F --> G
```

### 关键设计

**1. 互近邻流形图构建与连通修复：用严格局部连边逼近弯曲流形并预计算全局测地距离**

由于潜流形 $\mathcal{M}$ 没有显式参数化，作者借鉴 Isomap 的思想用样本邻域图上的短边拼接近似流形测地线。离线阶段从非评测轨迹中随机抽取 $N=5{,}000$ 条轨迹，每条轨迹任取 1 帧并用冻结编码器编码为节点 $v_1, \dots, v_N \in \mathbb{R}^{192}$。只有当两个节点**互为**对方的 15 最近邻（mutual 15-NN）时才连一条无向边，边权为欧氏距离 $\|v_i - v_j\|_2$。之所以采用互近邻而非并集近邻（union kNN），是因为互近邻能施加更严格的局部性约束——在 TwoRoom 上并集规则的最长边物理跨度达 47 像素，而互近邻仅 29 像素，从而大幅降低跨墙「捷径边」破坏流形拓扑的风险。

严格互近邻偶尔会产生多个孤立连通分量，导致跨分量距离无定义。为此算法迭代寻找分属不同连通分量的欧氏距离最近节点对并连边桥接，直至全图单连通，同时保持其他所有边不变。随后用 Dijkstra 一次性预计算全对最短路径矩阵 $D_{ij}$，与节点潜向量一同以 float32 常驻规划 GPU（$5{,}000 \times 5{,}000$ 矩阵占 100 MB，节点潜向量占 3.8 MB，总计仅 103.8 MB）。

**2. 局部邻域直连判别：在近似平坦的局部区域保留精确欧氏度量**

流形在足够小的局部邻域内近似平坦，此时欧氏距离本身就是测地距离的高精度估计（TwoRoom 上 12 像素内 Spearman 高达 0.91），而强行绕道离散图节点反而会引入离散化误差并抹平到达目标前的精细梯度。因此对任意预测终端潜向量 $q$ 和目标潜向量 $g$，分别记录它们到各自第 15 个最近图节点的欧氏距离作为局部邻域半径 $\rho_q$ 和 $\rho_g$。当满足 $\|q - g\|_2 \le \min\{\rho_q, \rho_g\}$ 时，说明二者互在对方的局部流形邻域内，NGC 直接返回 $\|q - g\|_2$。

这一分支既保证了目标附近的精细收敛精度，又与图构建时 $k=15$ 的局部尺度保持一致。每回合只需为目标 $g$ 计算一次最近邻与 $\rho_g$，在线阶段几乎无额外负担。

**3. 四近邻图锚定最短路估值：将任意在线预测潜向量平滑映射到预计算流形图**

当 $q$ 与 $g$ 超出局部邻域时，必须沿流形图测量二者距离。NGC 将 $q$ 和 $g$ 分别锚定到各自 4 个最近图节点 $\mathcal{N}_4(q)$ 与 $\mathcal{N}_4(g)$，并在这 $4 \times 4 = 16$ 对锚点组合中取总路径长度最小值。完整的分段终端代价定义为：

$$
C(q, g) = \begin{cases}
\|q - g\|_2, & \|q - g\|_2 \le \min\{\rho_q, \rho_g\}, \\[4pt]
\displaystyle\min_{i \in \mathcal{N}_4(q),\; j \in \mathcal{N}_4(g)} \bigl[\|q - v_i\|_2 + D_{ij} + \|v_j - g\|_2\bigr], & \text{otherwise.}
\end{cases}
$$

相比只挂接单个最近邻，取 4 近邻组合最小值可缓解节点抽样稀疏造成的边界跳变；同时借助 GPU 预计算表 $D_{ij}$，在线评估 300 条候选轨迹仅需一次批量近邻查询和 16 对锚点取最小，单批耗时仅 0.67 ms，几乎不拖慢 CEM 优化。

### 损失函数 / 训练策略
NGC 本身无任何可学习参数，不改变世界模型的训练目标或规划器配置。底层世界模型沿用官方 LeWM 配方：编码器为从零训练的 ViT-tiny（patch 14、输入 224×224、潜维 192），预测器为 6 层 Transformer（16 头、MLP 宽 2048，输入 3 帧历史、frameskip 5），以预测损失与 SIGReg 正则（权重 0.09）用 AdamW（学习率 $5\times 10^{-5}$、batch size 128、bf16）训练 10 个 epoch。在线 CEM 规划统一设置推演步长 $H=5$（每步 5 个原始动作，共 25 步）、30 轮迭代、每轮采样 300 个候选并取前 30 个精英更新分布，执行全部 5 块精英均值动作后再重新规划。

## 实验关键数据

### 主实验
在 LeWM 的全部 4 个任务（TwoRoom、Reacher、Cube、PushT）上，每个任务与目标偏移量评测 300 对起止状态（3 个 pair seed × 100 对，每对跑 3 个规划器 seed 取均值，附 95% 配对 bootstrap 置信区间）。

| 任务 | 目标偏移（步） | L2 成功率 (%) | NGC 成功率 (%) | 提升 Δ [95% CI] |
|------|----------------|---------------|----------------|-----------------|
| TwoRoom | 25 | 91.4 | **99.8** | +8.3 [+5.8, +11.0] |
| TwoRoom | 50 | 65.9 | **100.0** | +34.1 [+29.2, +39.2] |
| TwoRoom | 75 | 27.3 | **94.6** | +67.2 [+62.2, +72.1] |
| Reacher | 25 | **99.6** | 99.4 | -0.1 [-0.8, +0.6] |
| Reacher | 50 | 95.6 | **100.0** | +4.4 [+2.3, +6.9] |
| Reacher | 100 | 80.6 | **100.0** | +19.4 [+15.2, +23.8] |
| Cube | 25 | 47.6 | **57.9** | +10.3 [+6.3, +14.4] |
| Cube | 50 | 42.7 | **53.1** | +10.4 [+6.8, +14.2] |
| Cube | 100 | 34.8 | **50.6** | +15.8 [+11.6, +20.0] |
| PushT | 25 | 90.6 | **91.2** | +0.7 [-1.0, +2.4] |
| PushT | 50 | 43.3 | **63.1** | +19.8 [+15.1, +24.4] |
| PushT | 100 | 12.8 | **27.9** | +15.1 [+11.6, +18.8] |

### 消融实验
为排除「NGC 只是通过 $\|q-v_i\|_2$ 惩罚分布外（OOD）预测潜向量来避免 CEM 钻预测器空子」的替代解释，作者构造 $\text{NGC}_{\text{Euc}}$：保留完全相同的图节点与锚定惩罚，仅把最短路径 $D_{ij}$ 换回节点间直接欧氏距离 $\|v_i - v_j\|_2$（下表为各任务最远偏移结果）。此外在 100 对起止状态上用模拟器 Oracle 预测器替代学习预测器，分离代价误差与预测误差。

| 配置 / 对比维度 | TwoRoom (75) | Reacher (100) | Cube (100) | PushT (100) | 说明 |
|----------------|--------------|---------------|------------|-------------|------|
| L2 | 27.3% | 80.6% | 34.8% | 12.8% | 原始欧氏终端代价 |
| $\text{NGC}_{\text{Euc}}$ | 41.3% | 82.2% | 33.0% | 9.8% | 仅保留图锚定 OOD 惩罚，不用最短路径 |
| **NGC（完整）** | **94.6%** | **100.0%** | **50.6%** | **27.9%** | 相对 $\text{NGC}_{\text{Euc}}$ 提升 +17.6 至 +53.2 pp |
| L2 + Oracle 预测器 | 19% | — | 38% | 13% | 精确预测下 L2 仍严重受困 |
| **NGC + Oracle 预测器** | **100%** | — | **74%** | **36%** | NGC 仍领先 L2 达 +23 至 +81 pp |

### 关键发现
- **增益确实来自流形最短路径，而非 OOD 锚定惩罚**：$\text{NGC}_{\text{Euc}}$ 在 Cube 和 PushT 上甚至低于 L2（-1.8 至 -3.0 pp），而换上最短路径 $D_{ij}$ 后所有任务均出现大幅跃升，证明核心贡献是沿流形的测地距离估计。
- **增益不依赖补偿预测器误差，且预测精确后 TwoRoom 100% 解决**：换成模拟器 Oracle 预测器后，NGC 在 9 个设置中的 8 个上仍领先 L2 16–81 个百分点；有趣的是 L2 在 TwoRoom 上换成 Oracle 后成功率反而下降 5–8 个百分点，因为精确预测消除了原本偶尔把智能体「推过虚假局部极小值」的有益排序噪声。
- **长物理距离优势最大，扩大搜索预算无法挽救 L2**：按物理距离分五分位时，L2 在 TwoRoom 最远分位暴跌至 7.6%，NGC 仍保持 91%；把 L2 的 CEM 候选数扩大到 4 倍（计算量远超 NGC 额外开销），成功率最多只涨 3.2 个百分点。
- **计算开销极低，但图密度与邻域 $k$ 需防捷径边**：在 RTX 4090 上，NGC 单次 CEM 耗时仅比 L2 多 0%–7%，总评测墙钟时间为 L2 的 0.86×–1.13×（TwoRoom 因提前成功反而更快）。超参敏感性表明 Reacher/Cube/PushT 对 $N$ 和 $k$ 不敏感，但在 TwoRoom 上节点过少（$N \le 2500$）或 $k$ 过大（$k \ge 30$）会产生跨墙捷径边，导致偏移 75 成功率骤降 22–51 个百分点。

## 亮点与洞察
- **精准的「表示 vs 读出」归因诊断**：作者没有盲目改模型架构，而是用网格代价地形图 + 局部/全局 Spearman 相关性 + 5 种降维对比（Isomap/t-SNE/UMAP vs PCA/MDS），令人信服地证明预测式世界模型已经把物理状态编进了局部邻域，失败根源在于用全局欧氏范数读出弯曲流形。
- **极简、零训练、强可复用的几何替换方案**：仅 103.8 MB 显存与不到 7% 的规划时间开销，无需动作标签、轨迹顺序、奖励或重训即可即插即用地提升冻结世界模型的长程规划能力；这一思路可直接迁移到 DINO-WM、V-JEPA 2 等其他基于欧氏/L1 终端代价的潜空间规划框架。
- **反直觉的 Oracle 诊断实验**：不仅用 Oracle 预测器验证了代价本身的独立贡献，还揭示了「不完美预测器在不良代价地形上可能因噪声偶然逃离局部极小值」的现象，为世界模型评测提供了重要方法论启发。

## 局限与展望
- **接触丰富任务的流形局限与无向图假设**：在 Cube 和 PushT 上即便使用 Oracle 预测器，NGC 成功率也仅 74% 和 36%。原因是接触边界处物理上极近的状态对同一动作响应截然不同（夹爪距方块几毫米 vs 夹住方块），容易被编码进同一局部邻域；且接触动态往往不可逆，无向邻域图无法表达动作方向性。
- **分布内评测与图覆盖约束**：实验沿用 LeWM 设定，起止状态对来自训练分布内轨迹（虽从构图中排除了被测轨迹），面对未见环境或超出图覆盖范围的新目标时，依赖训练潜向量锚定的图距离如何泛化仍有待验证。
- **规模扩展与改进方向**：当训练数据或状态空间维度大幅增长时，$O(N^2)$ 的全对最短路径矩阵会面临显存与预计算瓶颈，未来可结合层次化地标图、有向/动作条件边以刻画接触非对称性，并在随机或自主探索数据上检验无专家演示时的建图效果。

## 相关工作与启发
- **vs 重训编码器型 LeWM 改进（如 Temporal Straightening、SCALE、ProWorld）**：它们通过拉直轨迹、对齐物理距离或引入双曲几何来重塑潜空间，使全局距离可直接规划；本文不改编码器与训练目标，在冻结表示上通过测地距离读出即可大幅提效，二者其实互补。
- **vs 冻结模型上学代价或子目标（如 TRM、FF-JEPA、SAGE、INTACT）**：它们在冻结 LeWM 上额外训练时间距离回归器、价值函数、子目标生成器或策略网络，依赖轨迹顺序或动作数据；NGC 完全非参数且只需无序观测帧，零训练成本，但无法利用时间方向性建模不可逆接触。
- **vs 基于经验图的航点规划（如 SPTM、SoRB、Plan2Vec）**：这些工作用轨迹转移或学习到的可达性建图，并直接搜索图航点生成规划；NGC 的边仅编码潜空间欧氏邻近关系，且图只用来给连续 CEM 规划器提供终端代价，不直接输出动作。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将经典流形测地距离思想精准引入现代潜空间世界模型规划，问题定位一针见血，解法极简有效
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖多偏移、物理距离分位、OOD 锚定消融、Oracle 预测器分离、多训练种子、官方权重复现与计算开销分析，统计严谨
- 写作质量: ⭐⭐⭐⭐⭐ 从 TwoRoom 诊断现象层层递进到流形假设、方法与对照验证，逻辑严密且诚实披露接触任务局限
- 价值: ⭐⭐⭐⭐☆ 对整个 JEPA / 潜空间世界模型社区具有很强的启发与即插即用实用价值，迫使领域重新审视默认的欧氏规划代价

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] Zero-Shot Control from Latent World Models via Compiled Transition Memory](../../AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory.md)
- [\[NeurIPS 2026\] Predictive but Not Plannable: RC-aux for Latent World Models](../../NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models.md)
- [\[ICLR 2027\] Factorization Regret mediates compositional generalization in latent space](factorization_regret_mediates_compositional_generalization_in_latent_space.md)
- [\[NeurIPS 2026\] Self-Improving World Modelling with Latent Actions](../../NeurIPS2026/reinforcement_learning/self-improving_world_modelling_with_latent_actions.md)
- [\[NeurIPS 2025\] Dynamics-Aligned Latent Imagination in Contextual World Models for Zero-Shot Generalization](../../NeurIPS2025/reinforcement_learning/dynamics-aligned_latent_imagination_in_contextual_world_models_for_zero-shot_gen.md)

</div>

<!-- RELATED:END -->
