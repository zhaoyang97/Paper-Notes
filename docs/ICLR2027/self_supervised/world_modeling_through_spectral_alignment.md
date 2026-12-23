---
title: >-
  [论文解读] World Modeling Through Spectral Alignment
description: >-
  [ICLR 2027][自监督学习][世界模型] 本文提出基于谱对齐的 JEPA 世界模型框架 SpecWM，通过目标相似度核显式指定观测嵌入的几何关系，仅凭轨迹内时间顺序构建的自监督时序核即可在 OGBench Cube、OGBench Scene 和 CALVIN 上将 CEM 视觉规划成功率分别较 LeWorldModel 提升至 68%、77% 和 51%（平均提升 21 个百分点）。
tags:
  - "ICLR 2027"
  - "自监督学习"
  - "世界模型"
  - "谱表示学习"
  - "JEPA"
  - "核对齐"
  - "视觉规划"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# World Modeling Through Spectral Alignment

**会议**: ICLR 2027  
**arXiv**: [2610.15429](https://arxiv.org/abs/2610.15429)  
**OpenReview**: [https://openreview.net/forum?id=OYNwdjRvQZ](https://openreview.net/forum?id=OYNwdjRvQZ)  
**代码**: [https://anonymous.4open.science/r/SpecWM/](https://anonymous.4open.science/r/SpecWM/)  
**领域**: 自监督/表示学习  
**关键词**: 世界模型, 谱表示学习, JEPA, 核对齐, 视觉规划  
**网页版**: [https://papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/](https://papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/)  

## 一句话总结
本文提出基于谱对齐的 JEPA 世界模型框架 SpecWM，通过目标相似度核显式指定观测嵌入的几何关系，仅凭轨迹内时间顺序构建的自监督时序核即可在 OGBench Cube、OGBench Scene 和 CALVIN 上将 CEM 视觉规划成功率分别较 LeWorldModel 提升至 68%、77% 和 51%（平均提升 21 个百分点）。

## 研究背景与动机
潜空间世界模型的核心任务是在抛弃像素级重建的同时，为下游控制保留足够的状态信息。联合嵌入预测架构（JEPA）通过在潜空间中预测未来表示来规避高维像素生成，但缺乏原始观测空间的显式监督也让训练变得棘手。近年工作（如 LeJEPA、LeWorldModel）通过将嵌入分布正则化为各向同性高斯分布，已经显著改善了防坍缩与训练稳定性。然而，避免表示坍缩并不意味着编码器留住了控制真正需要的物理信息——哪些特征被保留、哪些被丢弃，仍然隐式地受制于自预测动力学。在实际视觉操作任务中，编码器完全可能精确区分机械臂自身位姿，却忽略场景里需要被推拉或抓取的物体状态。

这种失配的核心矛盾在于：现有防坍缩机制只约束了嵌入的边缘统计分布，没有直接告诉模型「哪两帧观测应当相近、哪两帧应当远离」。如果依赖监督标签做像素或状态重建，又会丧失 JEPA 抽象掉背景干扰与冗余细节的优势；而纯靠隐式自预测，既难以解释表示学到了什么，也无法在有额外元数据时灵活注入先验。

本文从谱表示学习的视角切入，将先前在对比学习与非对比学习中隐式存在的样本两两关系直接显式化。既然多种自监督目标本质上都在逼近某种图或核的谱嵌入，那么就可以反过来先定义一个表达期望关系的教师相似度核，再让世界模型的编码器在嵌入空间中复现这一几何结构。**核心 idea：用教师距离构建目标相似度核，通过双中心化 Gram 矩阵回归将编码器嵌入对齐到目标核的谱几何，并与动作条件潜空间预测器联合训练，从而在无需像素重建的前提下可控地塑造世界模型所保留的物理与时序信息。**

## 方法详解

### 整体框架
SpecWM 将世界模型训练拆分为「表示几何塑造」与「潜空间动力学预测」两条协同路径。给定轨迹观测序列与动作序列，框架先根据教师距离（监督元数据或轨迹内时序/拟度量距离）构造目标相似度核，经双中心化与谱温控后形成目标矩阵；视觉编码器将观测映射为归一化潜向量并计算双中心化 Gram 矩阵，通过谱对齐损失逼近目标核，同时动作条件动力学预测器在潜空间中预测下一时刻嵌入。推理阶段，训练好的编码器与预测器直接接入交叉熵方法（CEM），以预测终端嵌入与目标观测嵌入的余弦相似度打分来规划动作序列。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测轨迹 + 动作序列"] --> B["教师核构建与谱温控<br/>距离→Laplacian 核→双中心化/谱重塑"]
    A --> C["ViT 视觉编码器 + RMS 归一化"]
    B --> D["双中心化 Gram 矩阵谱对齐<br/>学生嵌入内积逼近目标核"]
    C --> D
    C --> E["动作条件预测锚点与联合优化<br/>Transformer 预测未来潜状态"]
    B -->|仅轨迹内可用时| F["多尺度与欠指定轨迹核设计<br/>去跨轨迹约束 + CALVIN 远距采样"]
    F --> D
    D --> G["联合反向传播更新编码器与预测器"]
    E --> G
    G --> H["CEM 视觉规划<br/>余弦相似度匹配目标嵌入"]
```

### 关键设计

**1. 教师核构建与谱温控：显式指定表示几何并防止少数主特征方向垄断梯度**

为了把任意观测间距离转化为可回归的相似度目标，本文采用 Laplacian 核 $K_{ij} = \exp(-d(x_i, x_j)/\sigma)$，并将带宽 $\sigma$ 设为核所覆盖样本对的中位数距离。相较于高斯核，Laplacian 核在零距离处有非零斜率 $-1/\sigma$，能保持近邻状态之间的可区分性，同时将相距数个 $\sigma$ 以上的样本对压近零。直接回归原始核矩阵会让优化被整体正偏置主导，因此先对 $K$ 做行列双中心化得到 $\tilde{K}$。

即便经过中心化，若 $\tilde{K}$ 的少数头部特征值占据绝大部分能量，编码器只需拟合前几个主方向就能拿到很低的平方误差，导致次要但关键的物体状态被忽略。为此，在全指定（fully specified）监督设定下，本文对 $\tilde{K} = U\Lambda U^\top$ 做谱温控（tempering）：保留前 $m=128$ 个正特征值并取 $\alpha=1/2$ 次幂（即核矩阵的平方根），再按迹归一化得到最终目标：

$$K^\alpha = n \frac{U \Lambda^\alpha U^\top}{\mathrm{tr}\,\Lambda^\alpha}$$

这种做法在保留主导结构与均衡次级特征方向之间做了平滑重加权。理论分析进一步表明（Theorem 1 与 Theorem 2），该目标的全局最优解就是 $K^\alpha$ 的行缩放正交旋转谱嵌入；当核由中心化单位范数标签构造时，标签本身可从最优嵌入中以零误差线性恢复。

**2. 双中心化 Gram 矩阵谱对齐：在编码器端复现目标内积结构并滤除无关噪声**

视觉编码器将每帧观测映射为潜向量后，并不直接用原始向量算内积，而是先按目标矩阵的对角元素将每个嵌入缩放到目标规定的模长 $\bar{h}_i = \sqrt{K^\alpha_{ii}} \frac{h_i}{\|h_i\|}$，再构建学生 Gram 矩阵 $S = \bar{H}\bar{H}^\top$ 并做同样的双中心化得到 $\tilde{S}$，最后最小化 Frobenius 范数误差：

$$\mathcal{L}_{\mathrm{spec}} = \|\tilde{S} - K^\alpha\|_F^2$$

将对角长度固定为 $K^\alpha_{ii}$ 是一个关键技巧：双中心化本身并非单射，但配合对角约束后，$\mathcal{L}_{\mathrm{spec}} = 0$ 当且仅当未中心化的 $S$ 严格等于 $K^\alpha$。更重要的是，在满足噪声覆盖假设（即两状态各自可能出现的背景干扰在同轨迹中也以正概率共同出现）时，Theorem 3 证明零期望谱损失会迫使编码器对教师核不变的无关干扰分量完全不变，从而把 JEPA 的「选择性不变性」落到可验证的数学条件上。

**3. 动作条件预测锚点与联合优化：让谱几何与多步动力学规划协同**

仅靠谱对齐可以训练编码器，但潜空间规划还需要能沿动作序列前向推演的动力学预测器。本文对编码器输出施加无参数的 RMS 归一化，将所有嵌入模长固定为 $\sqrt{d}$：这一步不改变谱损失的最优解，却为预测器和规划器统一了潜空间尺度。随后用 6 层动作条件 Transformer 根据过去 3 帧潜状态和动作块预测下一帧潜状态，并以行级余弦相似度作为预测锚点与谱损失联合优化：

$$\mathcal{L} = \mathcal{L}_{\mathrm{spec}} - \lambda \sum_i \big(\cos(G, H')\big)_i$$

与许多依赖 stop-gradient 的自监督方法不同，这里的预测损失同时穿过当前帧和下一帧目标嵌入回传至编码器。附录消融显示，若对下一帧目标加 stop-gradient，CEM 规划成功率普遍下降，说明动力学可预测性信号与谱几何约束之间存在正向协同。推理时，CEM 在潜空间滚动推演 $T$ 步并用预测终端与目标观测的余弦相似度评分，无需任何像素解码。

**4. 多尺度与欠指定轨迹核设计：仅凭轨迹时序即可逼近行为后继测度并适配长程操作**

在真实机器人数据中，完整物理状态通常不可得。本文对比了两类核：一类是跨全部样本对定义的全指定监督核（状态、本体感受、深度图欧氏距离）；另一类是仅在同一条轨迹内部定义的欠指定（underspecified）无监督核，包括直接取帧索引差的时序核 $d(x_i, x_j) = |i-j|$，以及通过拟度量强化学习（QRL + IQE 头）学得并对称化的拟度量核 $d(x_i, x_j) = d_q(x_i \to x_j) + d_q(x_j \to x_i)$。欠指定设定下不约束跨轨迹样本对、也不做谱温控与对角缩放，而是将每个片段的平方误差按该片段中心化目标的均方幅值归一化后取平均，给模型留出跨轨迹自主抽象的空间。

对于时序核，Theorem 4 揭示了它为何天然适合规划：在平稳马尔可夫策略采集的长轨迹极限下，按轨迹长度缩放的期望时序目标 $T R_T(x, x')$ 收敛到由行为后继测度（behavioral successor measure）$M^\beta$ 与平稳分布 $\mu$ 构成的对称化似然比（折扣因子 $\gamma = e^{-1/\sigma}$）：

$$T R_T(x, x') \longrightarrow \frac{M^\beta(x, x')}{\mu(x')} + \frac{M^\beta(x', x)}{\mu(x)} - \frac{\mathbf{1}[x=x']}{\mu(x)}$$

这意味着优化嵌入余弦相似度实际上在引导规划器偏好更容易到达目标的状态。针对 CALVIN 中积木在短片段内经常静止不动的问题，本文额外从同一回合中相距 300–3,000 原始帧的位置采样 8 帧远距观测（仅参与谱损失、无需动作），并叠加两个带宽（$\sigma_1=7, \sigma_2=45$）的 Laplacian 核组成多尺度目标，从而同时捕捉短程机械臂运动与长程物体位移。

### 损失函数 / 训练策略
SpecWM 与基线 LeWorldModel 共享视觉编码器与动力学主干：随机初始化的 ViT-T/14（输出 192 维）接 $192 \to 2048 \to 192$ 投影 MLP（SpecWM 用 LayerNorm，LeWM 沿用 BatchNorm），动作编码器为 $1\times 1$ Conv1D 加 768 维隐层 MLP，动力学预测器为 6 层 16 头 Transformer。优化器采用 MuonAdamW，训练 33,375 步，每步 552 帧基础片段（24 个 23 帧片段；CALVIN 额外编码每片段 8 帧远距观测，共 744 帧）；谱损失权重 $\lambda_{\mathrm{spec}}$ 在 Cube/Scene 上为 1、CALVIN 上为 2，余弦预测锚点权重为 2。为缓解仅用专家数据训练预测器时对随机动作泛化差的问题，每个环境均通过加噪动作回放补充了与官方数据规模相当的失败轨迹（Scene/Cube 各 100 万帧，CALVIN 约 179 万帧）。

## 实验关键数据

### 主实验
在 OGBench Cube、OGBench Scene 和 CALVIN 三个视觉操作环境上，每个环境固定 100 个目标到达任务，评估 20k、24k、28k 三个检查点与 3 个随机种子的平均 CEM 规划成功率（规划步长 5 块，每轮 300 候选序列、30 次迭代、30 个精英序列）：

| 环境 | 指标 | SpecWM (Temporal) | LeWorldModel | 提升 |
|------|------|-------------------|--------------|------|
| OGBench Cube | CEM 规划成功率 | 68% | 52% | +16% |
| OGBench Scene | CEM 规划成功率 | 77% | 49% | +28% |
| CALVIN | CEM 规划成功率 | 51% | 29% | +22% |
| 三环境平均 | CEM 规划成功率 | 65.3% | 43.3% | +22.0%（含 Quasimetric 总体约 +21%） |

### 消融实验
在 OGBench Scene 留出回合上，对各类监督/无监督及全指定/欠指定核训练出的编码器做岭回归线性探针（5 折按回合划分），评估场景内各物体与机关物理坐标的线性可恢复性（$R^2$，取自原文 Table 1）：

| 配置（核类型） | Scene 平均 | cube | arm | drawer | window | buttons | 说明 |
|----------------|-----------|------|-----|--------|--------|---------|------|
| Full-spec State | 0.93 | 0.96 | 0.73 | 0.99 | 0.99 | 0.99 | 完整物理状态监督，平均 $R^2$ 最高 |
| Underspec State | 0.85 | 0.57 | 0.69 | 0.98 | 0.99 | 1.00 | 仅轨迹内监督时，小物体 cube 显著下降 |
| Underspec Temporal | 0.84 | 0.79 | 0.67 | 0.91 | 0.87 | 0.96 | 零额外标签，整体接近 Underspec State 且 cube 更高 |
| Underspec Quasimetric | 0.78 | 0.51 | 0.66 | 0.90 | 0.88 | 0.94 | 略逊于时序核，cube 可恢复性偏低 |
| Full-spec Depth | 0.50 | 0.09 | 0.59 | 0.87 | 0.91 | 0.04 | 保留大尺度几何（抽屉/窗户），忽略小物体与按钮 |
| Full-spec Proprio | 0.16 | 0.08 | 0.67 | 0.01 | 0.00 | 0.02 | 只保留机械臂位姿，几乎完全丢弃场景物体 |
| Underspec Proprio | 0.16 | 0.10 | 0.69 | 0.01 | 0.00 | 0.02 | 与全指定本体感受核表现几乎一致，印证 Theorem 3 |
| Underspec Depth | 0.15 | 0.09 | 0.60 | 0.01 | 0.01 | 0.01 | 轨迹内深度核丢失大部分场景交互信息 |

### 关键发现
- **核选择精确控制表示内容**：本体感受核只保留 `arm`（$R^2=0.67$–$0.69$）而将抽屉、窗户、按钮压到接近 0，深度核保留大尺寸几何结构（窗户 0.91、抽屉 0.87）却丢弃按钮（0.04）和小方块（0.09），直接印证了谱对齐的选择性不变性。
- **线性探针精度与规划表现并不等价**：在物体位置探针测试中，SpecWM 并非在所有环境都高于 LeWorldModel，但规划成功率却大幅领先。原因在于 CEM 依赖的是潜空间相似度与可达性的一致性，而时序核将相似度对齐到了行为后继测度，而非单纯线性编码坐标。
- **简单时序核不输学习的拟度量核**：无需额外训练 QRL 教师网络，直接用帧索引差构建的时序核在探针（Scene 0.84 vs 0.78）与规划上整体与拟度量核持平甚至更优。
- **排除混杂因素的稳健性验证**：附录消融表明，失败轨迹数据同时提升两个模型但不是 SpecWM 领先的原因；CEM 度量改用 L2 或余弦相似度、投影头改用 BatchNorm 或 LayerNorm 均对规划差距影响甚微；而对预测目标加 stop-gradient 会普遍拉低规划成功率。
- **特征向量可恢复性符合理论**：在全指定设定下，按特征值加权的核特征向量线性探针 $R^2$ 分别达到 State 0.965、Proprio 0.987、Depth 0.992，且头部特征方向恢复最强。

## 亮点与洞察
- **把隐式谱表示学习变成可编程的世界模型接口**：以往 JEPA 通过启发式数据增强或边缘分布正则隐式决定保留什么信息，SpecWM 直接把「教师相似度核」暴露为显式设计接口，让监督元数据与纯无监督时序信号统一到同一个 Frobenius 回归框架下。
- **时序核与行为后继测度的理论桥接**：Theorem 4 解释了为什么一个极简的 $|i-j|$ Laplacian 核能在视觉操作规划中大幅击败各向同性高斯正则（LeWM）——它在潜空间里隐式学出了与数据策略可达性成正比的对称化后继测度，使余弦相似度天然成为有效的 goal-reaching 代价函数。
- **面向长程稀疏交互的工程巧思**：在 CALVIN 上通过同回合远距采样（仅算谱损失、不需要动作序列）配合双尺度 Laplacian 核，巧妙绕开了短轨迹窗口内物体静止导致监督信号退化的问题，这一思路可直接迁移到其他包含慢变状态的视频世界模型训练中。

## 局限与展望
- **理论假设与实际欠指定训练仍有落差**：Theorem 1/2/5 建立在全指定且含谱温控与对角缩放的设定上，Theorem 4 也省略了双中心化与谱温控并假设有限状态平稳马尔可夫链；而表现最好的时序核实际运行在无温控、无跨轨迹约束的欠指定设定下，欠指定几何如何形成跨轨迹泛化仍有待进一步刻画。
- **选择性不变性的覆盖条件较强**：Theorem 3 排除了「跨轨迹变化但在单条轨迹内恒定」的持久背景属性（如固定光照或场景外观 ID），这意味着轨迹内时序核在面对强跨轨迹视觉域偏移时，仍可能把背景外观编码进潜状态。
- **依赖额外失败轨迹数据与手工核超参**：训练时拼接了与官方数据等量的加噪失败回放以稳定预测器，且 CALVIN 需要针对性设计双尺度带宽与远距采样策略；未来值得探索基于预训练视觉语言模型的语义距离核，以及面向大规模被动视频数据的自适应多尺度核。

## 相关工作与启发
- **vs LeWorldModel / LeJEPA**：两者都追求无像素重建的端到端 JEPA 世界模型，但 LeJEPA/LeWM 通过将潜分布约束为各向同性高斯（SIGReg）来防坍缩，不指定具体语义或动力学关系；SpecWM 用目标相似度核直接塑造样本间几何，在复杂多物体场景（Scene、CALVIN）的规划上优势显著。
- **vs DINO-WM**：DINO-WM 冻结预训练视觉编码器仅学习动力学预测器，依赖外部通用视觉表征；SpecWM 从零端到端联合学习编码器与预测器，并证明了任务相关的时序/物理核能针对控制需求定向塑形表示。
- **vs Contrastive RL / Forward-Backward / TD-JEPA**：这些工作通过对比学习或时序差分显式学习后继测度或目标条件价值函数；SpecWM 展示了无需价值函数或负采样对比损失，仅靠轨迹内时序核的 Gram 矩阵回归即可在极限下逼近对称化行为后继测度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将谱表示学习显式引入 JEPA 世界模型并打通时序核与行为后继测度的理论联系，视角清晰且统一。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖三个主流视觉操作基准并系统排除了度量、归一化、失败数据与梯度截断等混杂因素，若能补充跨背景泛化与更多强基线（如 DINO-WM/TD-MPC2）对比会更完备。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导、直觉解释与实验设计环环相扣，附录复现细节与证明完整严谨。
- 价值: ⭐⭐⭐⭐⭐ 为可控、无重建潜空间世界模型提供了简洁且有理论背书的新范式，对具身智能与表示学习均有直接启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] CheXWorld: Image World Modeling for Radiograph Representation Learning](../../CVPR2025/self_supervised/chexworld_exploring_image_world_modeling_for_radiograph_representation_learning.md)
- [\[CVPR 2026\] Spectral Mixture-of-Experts for Continual Learning](../../CVPR2026/self_supervised/spectral_mixture-of-experts_for_continual_learning.md)
- [\[ICML 2025\] AdaWorld: Learning Adaptable World Models with Latent Actions](../../ICML2025/self_supervised/adaworld_learning_adaptable_world_models_with_latent_actions.md)
- [\[ICLR 2026\] CARL: Camera-Agnostic Representation Learning for Spectral Image Analysis](../../ICLR2026/self_supervised/carl_camera-agnostic_representation_learning_for_spectral_image_analysis.md)
- [\[ICLR 2026\] Disentanglement of Variations with Multimodal Generative Modeling](../../ICLR2026/self_supervised/disentanglement_of_variations_with_multimodal_generative_modeling.md)

</div>

<!-- RELATED:END -->
