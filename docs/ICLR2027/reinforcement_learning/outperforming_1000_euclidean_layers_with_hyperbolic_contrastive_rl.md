---
title: >-
  [论文解读] Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL
description: >-
  [ICLR 2027][强化学习][目标条件强化学习] 本文提出双曲对比强化学习（Hyperbolic CRL），仅用极小计算开销将对比强化学习评论家中的欧氏距离替换为双曲测地距离，在困难人形迷宫导航任务上以 64 层网络超越 1024 层欧氏网络，训练速度提升超 12 倍且参数量减少约 13 倍。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "目标条件强化学习"
  - "对比强化学习"
  - "双曲表示学习"
  - "导航与轨迹拼接"
  - "几何归纳偏置"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL

**会议**: ICLR 2027  
**arXiv**: [2610.20009](https://arxiv.org/abs/2610.20009)  
**OpenReview**: [https://openreview.net/forum?id=ldn229Iy07](https://openreview.net/forum?id=ldn229Iy07)  
**代码**: [https://github.com/Probabilistic-and-Interactive-ML/HypGCRL](https://github.com/Probabilistic-and-Interactive-ML/HypGCRL)  
**领域**: 强化学习  
**关键词**: 目标条件强化学习, 对比强化学习, 双曲表示学习, 导航与轨迹拼接, 几何归纳偏置  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/](https://papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/)  

## 一句话总结
本文提出双曲对比强化学习（Hyperbolic CRL），仅用极小计算开销将对比强化学习评论家中的欧氏距离替换为双曲测地距离，在困难人形迷宫导航任务上以 64 层网络超越 1024 层欧氏网络，训练速度提升超 12 倍且参数量减少约 13 倍。

## 研究背景与动机
自监督对比强化学习（CRL）把目标条件强化学习（GCRL）转化为基于 InfoNCE 的分类问题，通过衡量状态-动作嵌入与目标嵌入之间的负欧氏距离来估计策略到达目标的折扣访问密度。借助 GPU 加速仿真（JaxGCRL）以及带有残差正则化的极深网络，近期工作已将欧氏 CRL 扩展到 1024 层，在复杂长程目标到达任务上取得了领先表现。然而，这种靠堆叠深度换取能力的路线代价极高：训练耗时几乎随网络深度线性增长，显存与编译开销飙升，导致现有研究甚至受限于算力而只能将 1024 层模型评测在单一的 Humanoid U-Maze 任务上。

在带有墙体遮挡的迷宫等复杂导航环境中，问题的症结在于几何错配。欧氏嵌入天然容易表达直线距离，但墙体会使实际需要行走的「路径距离（route distance）」严重偏离直线距离。本文在 Ant U5-Maze 上的几何分析表明，随着任务视界拉长，按路径距离度量的迷宫空间呈现出越来越强的树状结构（相对 $\delta$-双曲度随视界增大而下降），而按直线距离度量则恰恰相反。欧氏网络在浅层时往往带有明显的直线偏置，试图直接翻越墙壁抄近路，只有依靠极深网络将迷宫结构强行「展开」才能学会沿走廊绕行；而现有的双曲强化学习方法并未赋予嵌入距离明确的度量含义，准度量（quasimetric）方法虽然引入了非对称性，却仍停留在平坦的欧氏坐标几何中，在迷宫任务上表现不佳。

双曲空间在小于曲率半径 $1/\sqrt{c}$ 的局部尺度上近似欧氏平坦，在全局大尺度上则天然呈树状结构，能够以极低失真嵌入树，这恰好与迷宫「局部平坦、全局树状」的路径几何高度契合。**核心 idea：保持对比强化学习的 InfoNCE 目标与欧氏主干不变，在评论家编码器末端通过指数映射与单层双曲全连接变换将状态-动作和目标表示投影到洛伦兹双曲面上，并用负双曲测地距离替代欧氏距离，以几何归纳偏置替代昂贵的网络深度。**

## 方法详解

### 整体框架
Hyperbolic CRL 是一种即插即用的几何改造方案，保留原有 CRL 的演员-评论家结构与自监督 InfoNCE 训练流程，仅对评论家的表示空间与相似度函数（离线场景下同步扩展至演员）进行双曲化。在前向过程中，欧氏残差编码器分别将状态-动作对和目标编码为欧氏特征向量，随后通过原点处的指数映射投影到常负曲率 $-c$ 的双曲面流形上，再经由一层双曲全连接变换（HTC）输出最终的双曲嵌入；评论家以两个双曲嵌入间的负测地距离（在线）或闵可夫斯基内积（离线）作为能量函数，既用于 InfoNCE 对比学习更新评论家，也用于指导策略最大化目标可达性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：状态-动作对 (s, a) 与目标 g"] --> B["欧氏残差编码器<br/>提取特征向量"]
    B --> C["双曲流形投影与单层 HTC 变换<br/>原点指数映射 + 双曲全连接层"]
    C --> D["双曲测地距离能量函数<br/>在线负测地距离 / 离线闵可夫斯基内积"]
    D -->|InfoNCE 对比损失| E["评论家更新"]
    D -->|最大化目标可达能量| F["策略（演员）优化"]
```

### 关键设计

**1. 双曲流形投影与单层 HTC 变换：以极低开销为欧氏主干注入树状几何**

如果在整套深层网络中全面替换为双曲层，不仅实现复杂，还容易引发黎曼优化不稳定和巨大的计算开销。为此，Hyperbolic CRL 沿用原有的深层欧氏残差网络作为特征提取器，只在输出端做轻量级双曲化：先把编码器输出的欧氏向量视为双曲面原点 $\bar{\bm{0}}=(1/\sqrt{c},\bm{0})$ 处切空间中的向量 $(0,\bm{u})$，再利用闭合形式的原点指数映射将其投射到常负曲率 $-c$ 的洛伦兹双曲面 $\mathbb{H}^{n}_{c}$ 上：

$$\operatorname{exp}_{\bar{\bm{0}}}(0,\bm{u})=\left(\frac{1}{\sqrt{c}}\cosh(\sqrt{c}\|\bm{u}\|),\ \frac{\sinh(\sqrt{c}\|\bm{u}\|)}{\sqrt{c}\|\bm{u}\|}\bm{u}\right)$$

完成流形映射后，作者在两个编码器末尾各接入一层双曲全连接变换（HTC）。HTC 直接对包含时间分量在内的完整双曲坐标做一次仿射变换作为输出的空间分量，再根据双曲面约束 $\langle\bm{y},\bm{y}\rangle_{L}=-1/c$ 解析求出时间分量，从而避免在切空间与流形之间反复来回映射，也无需专门的黎曼优化器。以 16 层主实验网络为例，这一双曲头仅增加 8,448 个参数（约占总参数量的 0.26%），几乎不改变主机峰值内存，却足以让表示空间获得局部平坦、全局树状的归纳偏置。

**2. 双曲测地距离能量函数：用曲率对齐迷宫路径几何并消除直线抄近路偏置**

标准在线 CRL 将评论家能量定义为状态-动作嵌入与目标嵌入之间的负欧氏距离，这在空旷平地上有效，但一旦存在墙体，欧氏距离就倾向于把隔墙相望、直线很近而路径很远的位置拉得很近，导致值函数跨墙外推、梯度指向墙壁。Hyperbolic CRL 在在线设定下将能量函数替换为双曲面上的负测地距离：

$$e(s,a,g)=-\frac{d_{\mathbb{H}^{n}_{c}}\big(\phi(s,a),\psi(g)\big)}{\tau},\quad d_{\mathbb{H}^{n}_{c}}(\bm{x},\bm{y})=\frac{1}{\sqrt{c}}\operatorname{arcosh}\big(-c\langle\bm{x},\bm{y}\rangle_{L}\big)$$

其中 $\langle\bm{x},\bm{y}\rangle_{L}=-x_{0}y_{0}+\sum_{i=1}^{n}x_{i}y_{i}$ 为闵可夫斯基内积。双曲测地距离同样满足三角不等式，但与准度量仅引入非对称性而保留平坦坐标不同，它保留了对称性并改变了空间曲率：当尺度小于曲率半径 $1/\sqrt{c}$ 时它近似欧氏距离，符合局部自由移动；当距离增大到跨走廊的长程导航尺度时，双曲空间的指数级体积扩张使其能够自然拉开隔墙两点在嵌入空间中的距离，让评论家梯度沿走廊而非穿墙指向目标。

**3. 离线双曲适配与 Hyper++ 演员正则化：稳定无交互数据上的离线目标到达**

在 OGBench 等离线 GCRL 场景中，单纯加深欧氏网络反而常在大型导航任务上导致性能骤降，且离线 CRL 经验上更适合内积型能量而非直接距离型能量。本文在离线场景中做出两项针对性适配：首先，将评论家能量从负测地距离改为闵可夫斯基内积 $\langle\phi,\psi\rangle_{L}/\tau$。由于在双曲面上测地距离严格随闵可夫斯基内积增大而单调递减，二者对所有目标的排序完全一致，评论家因此保留了完整的双曲几何同时获得了更稳定的离线优化特性。其次，离线数据不存在在线探索带来的输入分布非平稳性，因此作者在评论家之外进一步把演员也改为带单层 HTC（宽度 64、曲率 $c_{\pi}=0.5$）的混合双曲策略网络，并结合 Hyper++ 正则化防止混合双曲-欧氏网络训练崩溃，在绝大多数离线导航和拼接任务上获得了额外收益。

### 损失函数 / 训练策略
在线实验基于 JaxGCRL 框架实现，使用 512 个并行环境、batch size 为 512、折扣因子 $\gamma=0.99$、更新数据比 UTD 为 1:40，演员与评论家均使用学习率 $3\times 10^{-4}$ 的 Adam 优化器。评论家采用对称 InfoNCE 对比损失（搭配系数 0.1 的 logsumexp 正则项），正样本为同一条轨迹中按几何分布 $k\sim\mathrm{Geom}(1-\gamma)$ 采样的未来已到达目标，负样本为同一批内其他轨迹的目标；网络宽度 256、表示维度 64，主实验默认深度 16、双曲曲率固定为 $c=0.5$，在最困难的人形迷宫对比中扩展到深度 64。离线实验基于 OGBench，训练 100 万步、batch size 为 1,024，采用双评论家集成（演员更新取最小值）、二元 NCE 损失与 DDPG+BC（$\alpha=0.1$）策略损失，评论家曲率 $c=0.1$、表示维度 512。

## 实验关键数据

### 主实验
在最困难的在线人形迷宫任务上，论文对比了 64 层 Hyperbolic CRL 与此前 512 层及 1024 层欧氏 CRL（Wang et al., 2025）在单张 H100 GPU 上的性能与计算开销（Humanoid U-Maze 步数预算 400M）：

| 任务与方法 | 演员/评论家深度 | 参数量 (M) | 目标停留步数 (↑) | 中位吞吐 SPS (↑) | 估计编译时间 (min, ↓) | 主机峰值内存 RSS (GB, ↓) |
|--------|------|------|------|------|------|------|
| Humanoid U-Maze · Euclidean CRL | 64 / 64 | 12.9 | 塌陷（极少停留） | 3,788 | 1.54 | 7.6 |
| Humanoid U-Maze · Euclidean CRL | 512 / 512 | 102.0 | — | 512 | 32.52 | 83.2 |
| Humanoid U-Maze · Euclidean CRL | 512 / 1024 | 169.9 | ~100 | 303 | 92.79 | 299.4 |
| **Humanoid U-Maze · Hyperbolic CRL** | **64 / 64** | **12.9** | **~240** | **3,722** | **1.62** | **7.6** |
| Humanoid Big-Maze · Euclidean CRL | 512 / 512 | 102.0 | — | 510 | 32.44 | 83.1 |
| **Humanoid Big-Maze · Hyperbolic CRL** | **64 / 64** | **12.9** | **显著超越 512 层欧氏** | **3,635** | **1.64** | **7.6** |

注：在 10 个在线任务（深度 16、10 随机种子）的全套评测中，Hyperbolic CRL 在绝大多数迷宫与导航任务（包括 Humanoid U-Maze、Humanoid Big Maze、Ant U4/U5-Maze、Ant Hardest Maze 及 Ant Ball）上显著优于同深度欧氏基线；仅在无墙空旷平地的 Humanoid 任务上因默认曲率 $c=0.5$ 过弯而落后（调低曲率至 $c=0.01$ 即可追平）。

### 消融实验
在 OGBench 8 个离线导航与轨迹拼接任务上，作者对比了欧氏 CRL、仅双曲评论家（欧氏演员）以及完整离线双曲智能体（双曲评论家 + Hyper++ 正则化双曲演员）的成功率（%，8 种子均值 ± 标准差）：

| 任务 | Euclidean CRL | 仅双曲评论家（欧氏演员） | 完整双曲智能体（双曲评论家+双曲演员） | 相对欧氏提升 |
|------|---------|---------|---------|---------|
| AntMaze · Giant navigate | 16.9 ± 4.8 | 28.0 ± 2.3 | **38.7 ± 4.6** | +129.0% |
| AntMaze · Medium stitch | 43.7 ± 8.7 | **80.2 ± 6.8** | 77.2 ± 7.4 | +76.7% |
| AntMaze · Large stitch | 17.6 ± 3.2 | 21.2 ± 6.6 | **22.6 ± 7.5** | +28.4% |
| HumanoidMaze · Medium navigate | 60.2 ± 3.0 | 66.1 ± 4.2 | **68.2 ± 3.9** | +13.3% |
| HumanoidMaze · Large navigate | 23.5 ± 6.0 | 20.5 ± 5.4 | **24.9 ± 6.9** | +6.0% |
| HumanoidMaze · Giant navigate | 5.9 ± 2.1 | 10.7 ± 2.6 | **16.8 ± 2.9** | +184.7% |
| HumanoidMaze · Medium stitch | 56.0 ± 3.2 | 63.9 ± 3.6 | **68.0 ± 2.2** | +21.4% |
| HumanoidMaze · Large stitch | 8.9 ± 4.2 | 14.4 ± 1.4 | **17.7 ± 2.0** | +98.9% |

### 关键发现
- **几何匹配决定收益来源**：Ant U5-Maze 案例研究表明，双曲评论家的嵌入距离与真实路径距离的 Spearman 相关性显著更高；在直线距离相近但路径长度相差至少 10 个世界单位的困难对比对中，双曲评论家能更准确地把更长路径排得更远，且其值函数梯度 $\nabla_{x,y}Q$ 不会像欧氏评论家那样偏向墙壁。
- **定性行为差异显著**：在 Humanoid U-Maze 上，欧氏智能体受直线偏置驱使，常冲向墙壁并试图翻越墙壁抄近路，落地后摔倒结束回合（即使 1024 层平均也仅在目标停留约 100 步）；而 64 层双曲智能体学会了沿走廊转弯行走并稳稳停留在目标区域（平均约 240 步）。在无墙但需绕球推球的 Ant Ball 任务中，双曲智能体也会更频繁地绕到球后方调整推球角度，因此同样胜出。
- **轨迹拼接（stitching）优势突出**：在 Ant U-Maze 在线拼接实验中，训练仅包含距离不超过 3 单位的短程起终点对，测试要求跨走廊组合短轨迹；4 层双曲智能体就与同深度欧氏拉开最大差距，16 层双曲智能体的均值已超过 64 层欧氏智能体。
- **曲率敏感性与深度缩放规律**：最佳曲率取决于环境几何。迷宫任务偏好中等曲率（如 $c=0.5$，$c=0.01$ 会退化回欧氏水平，$c=1$ 在所有任务上都变差）；开放平地 Humanoid 随曲率减小单调变好，$c=0.01$ 与欧氏持平；Arm Push Easy 偏好较低曲率 $c=0.1$。此外，16 层深度下双曲头带来的吞吐开销仅 6.27%，而将欧氏网络从 64 层扩到 1024 层会让吞吐暴跌超 12 倍、编译时间暴涨近 60 倍。

## 亮点与洞察
- **用几何归纳偏置替代暴力堆深度**：在深度强化学习纷纷追求千层网络扩展的背景下，本文仅用 0.26% 的额外参数量更换表示空间几何，就实现了跨数量级的算力与参数节省，证明「选对几何」比盲目扩大规模更切中长程导航痛点。
- **从环境本身而非仅从隐表示验证双曲性**：此前双曲 RL 工作只测量学到表示的 $\delta$-双曲度，而本文直接在 Ant U5-Maze 的网格最短路径上计算随任务视界变化的相对 $\delta$-双曲度，并辅以值函数热图、跨墙梯度对齐与行为轨迹对比，把理论直觉与实验现象严密串成了闭环。
- **即插即用的工程极简性**：不改 InfoNCE 目标、不换优化器、只在欧氏主干末尾加原点指数映射与单层 HTC，这种轻量化双曲头可以直接迁移到其他基于嵌入距离的对比式策略学习、世界模型或离线目标检索框架中。

## 局限与展望
- **曲率需要按环境手动选择**：固定曲率 $c=0.5$ 在平坦开放环境（如 Humanoid）上反而有害；作者尝试在 RL 训练中动态学习曲率，但因深度强化学习训练噪声大、方差高而难以稳定收敛，未来需要结合环境几何先验或更稳健的双层优化来自动适配曲率。
- **测地距离的对称性限制**：双曲测地距离本质上是对称度量，无法原生表达存在单向通行、不可逆跌落或有向摩擦的非对称 MDP 转移；将双曲曲率与准度量结构（hyperbolic quasimetric）结合是论文指出的自然延伸方向。
- **在线实验的策略网络仍为欧氏**：在线场景中仅评论家使用了双曲头，作者未在在线非平稳探索中成功启用双曲演员；此外在最难的 OGBench Giant Maze 上，尽管相对提升超 100%，绝对成功率（38.7% / 16.8%）离可靠求解仍有距离。

## 相关工作与启发
- **vs 1000-Layer Euclidean CRL (Wang et al., 2025)**: 前者通过残差正则化将欧氏 CRL 扩展至 1024 层以在复杂迷宫中涌现出绕行能力，但训练与编译代价极高且在离线导航任务上加深网络会掉点；本文与之正交互补，保持相同对比目标仅替换评论家几何，以 64 层超越其 1024 层表现，并在离线导航与拼接任务上全线获益。
- **vs Quasimetric CRL (Myers et al., 2024; Wang et al., 2023)**: 准度量方法通过满足三角不等式的非对称距离来建模单向时间距离，但仍建立在平坦欧氏几何上，在迷宫类任务中表现不佳；本文走的是另一条几何偏离路线——保留对称性而改变曲率，在对称但高度分支化的迷宫中表现显著更强，两者在未来具有很强的融合潜力。
- **vs 既有双曲 RL (Cetin et al., 2023; Klein et al., 2026)**: 既有工作将双曲层引入标准无目标 RL（如 Atari、ProcGen），主要依赖标准 RL 目标间接学习层级结构，并未直接赋予嵌入距离明确的度量意义；本文首次将双曲几何引入目标条件对比 RL，直接用测地距离充当可达性度量，使几何先验与任务目标直接对齐。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将双曲测地距离引入对比强化学习，思路简洁却直击欧氏直线偏置的核心痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 10 个在线任务、8 个 OGBench 离线任务、轨迹拼接、曲率/深度消融、几何诊断与 H100 真实耗时对比，论证极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 从 Ant U5-Maze 几何分析自然引出方法设计，逻辑层层递进、图表信息密度高且坦诚交代了开放环境短板与 Brax 步长差异。
- 价值: ⭐⭐⭐⭐⭐ 极低改动成本即可替代十倍以上网络深度，对长程目标到达、机器人导航和表示几何研究具有很强的实用与启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)
- [\[ICLR 2027\] Hyperbolic Inverse Reinforcement Learning](hyperbolic_inverse_reinforcement_learning.md)
- [\[ICLR 2026\] Understanding and Improving Hyperbolic Deep Reinforcement Learning](../../ICLR2026/reinforcement_learning/understanding_and_improving_hyperbolic_deep_reinforcement_learning.md)
- [\[ICLR 2027\] PlatoLTL: Scaling LTL-Guided Multi-Task RL](platoltl_scaling_ltl-guided_multi-task_rl.md)
- [\[ICLR 2027\] Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)

</div>

<!-- RELATED:END -->
