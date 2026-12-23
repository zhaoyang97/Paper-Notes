---
title: >-
  [论文解读] On the depth of monotone ReLU neural networks and ICNNs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][机器学习理论][深度下界] 用次微分保序性证明单调 ReLU 网络无法任意逼近最大值函数，并用牛顿多面体建立 ICNN 的深度下界及其与深度 2 通用 ReLU 的分离。
tags:
  - "NeurIPS 2026"
  - "机器学习理论"
  - "深度下界"
  - "单调神经网络"
  - "输入凸神经网络 (ICNN)"
  - "牛顿多面体"
  - "等周不等式"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On the depth of monotone ReLU neural networks and ICNNs

**会议**: NeurIPS 2026  
**arXiv**: [2505.06169](https://arxiv.org/abs/2505.06169)  
**领域**: 机器学习理论  
**关键词**: 深度下界, 单调神经网络, 输入凸神经网络 (ICNN), 牛顿多面体, 等周不等式  
**网页版**: [https://papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/](https://papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/)  

## 一句话总结
本文用次微分保序性证明单调 ReLU 不能任意逼近最大值函数，并用牛顿多面体构造了深度 2 通用 ReLU 能精确表示、却超出任意给定深度预算的 ICNN 见证函数。

## 研究背景与动机
最大值函数 $\mathsf{MAX}_n(x)=\max\{x_1,\dots,x_n\}$ 看似简单，却是研究 ReLU 深度的试金石。Wang 与 Sun 的表示结果表明，任意 $n$ 元连续分段仿射（CPWL）函数都可写为若干作用于仿射输入的 $\mathsf{MAX}_{n+1}$ 的线性组合。通用 ReLU 可用两两取最大值的平衡树达到 $\lceil\log_2 n\rceil$ 深度，但对任意实权重，这个上界是否紧确仍是开放问题。

论文转向两个更容易分析的模型。单调 ReLU 网络要求每个仿射门的权重非负，但偏置可以任取；输入凸神经网络（ICNN）允许只作用于原始输入的仿射门使用负权重，其他仿射门仍要求非负权重。这保证输出关于输入是凸的，而不是严格凸。最大值函数本身既单调又凸，因此恰好能检验这两类门级约束究竟多限制了什么。

**核心 idea：若禁止负权重，就直接追踪输入变大时斜率能否变小；若只限制后续仿射门，就把深度问题转成多面体构造，考察哪些面不能靠并行求和拆开。**

## 方法详解

### 整体框架
论文把深度定义为有向路径上 ReLU 门数的最大值，纯仿射函数深度为 0；精确表示要求每个实输入上的输出都相等，网络可以任意宽但必须有限。作者用**次微分保序性**直接处理单调网络的逼近障碍；对正齐次凸 CPWL 函数，**牛顿多面体转换**把门级限制变成几何操作，再分别用**单纯形的支撑面归纳**和**三角形链的着色博弈**证明深度下界。下图是证明路线，不是训练或推理管线。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["门级权重约束"] --> A["次微分保序性"]
    S --> B["牛顿多面体转换"]
    A --> L["单位正方形上<br/>平均绝对误差下界"]
    B --> C["单纯形的支撑面归纳"]
    B --> D["三角形链的着色博弈"]
    C --> U["单调网络与 ICNN<br/>线性深度界"]
    D --> V["三维见证函数<br/>深度分离"]
```

### 关键设计

**1. 次微分保序性：输入增大时，边际斜率不能反向跳变**

在不可微点，论文比较的是次微分集合。$A\le B$ 表示 $A$ 中每个向量都能在 $B$ 中找到逐坐标不小于它的向量，同时 $B$ 中每个向量都能在 $A$ 中找到逐坐标不大于它的向量。单调仿射门的梯度恒定且非负；非负加权和保留这个集合序。经过 ReLU 时，随坐标增大，门可以从关闭变为开启却不能反过来；在恰好触零时，次微分是原次微分与零向量的凸包。这给出了逐门归纳（引理 3）：若 $x\le y$，则 $\partial F(x)\le\partial F(y)$。

$\mathsf{MAX}_2$ 则会把对 $x_1$ 的斜率从 1 切换为 0。在 $[1/4,1/2]\times[0,1/4]$ 中，目标等于 $x_1$；在逐坐标更大的 $[1/2,3/4]\times[3/4,1]$ 中，目标等于 $x_2$。定理 4 的证明不是假设小函数误差会保证处处斜率接近，而是在两个矩形各找一条积分误差小的水平切片，再用一维斜率界各找一个见证点。若全域平均绝对误差为 $E$，保序性迫使 $1-128E\le128E$，所以 $E\ge 1/256$。这里的误差是对单位正方形上均匀分布取期望，不是实测误差。

**2. 牛顿多面体转换：把计入深度的门变成并点凸包**

正齐次凸 CPWL 函数是有限个线性形式的最大值；其系数向量的凸包 $N(F)$ 是牛顿多面体，原函数是它的支撑函数。非负线性组合对应加权闵可夫斯基和，ReLU 则取当前多面体与原点的凸包。即使原网络含偏置，只要它精确表示正齐次目标，证明中也可以把偏置清零而不改变输出。单调网络起点只能取非负正交象限中的点；在这个范围内，正向边（每条边的两个端点逐坐标可比较）等价于支撑函数的次微分保序（命题 13）。

ICNN 的起点可以是任意实向量，这也允许先把多面体平移，使待加入的点落到原点，取凸包后再平移回来。两次平移是仿射操作，不增加 ReLU 深度。因此可以逐顶点构造任意多面体；但关键问题是，能否用并行求和绕开逐点构造的深度成本。

**3. 单纯形的支撑面归纳：剥掉一次并点就降低一维**

递推 $m_0=0$、$m_n(x)=\operatorname{ReLU}(x_n+m_{n-1}(x_1,\ldots,x_{n-1}))$ 直接给出深度 $n$ 的单调实现。展开后，它是零与所有非空后缀和的最大值，牛顿多面体是 Schläfli 正交单纯形（反转坐标后即是原文所列的前缀和顶点）。单纯形不能分解为更简单的非退化闵可夫斯基求和项：每个非点求和项只能是原形的位似副本。于是可越过求和门追踪到一次并入原点的操作。沿最后一个坐标的正方向取支撑面会避开原点；把该面平移到垂直坐标平面，剩下的正是 $m_{n-1}$ 的多面体。沿门逐一取支撑面不会增加深度，于是至少需要 $n$ 次 ReLU（定理 7）。

ICNN 的 $\mathsf{MAX}_n$ 对应标准基向量构成的单纯形。原文 §5 只说明定理 9 用类似论证，未展开，且其精确计数与 §1 的深度定义不一致：从深度 0 的 $x_1$ 开始，用 $M_j=x_j+\operatorname{ReLU}(M_{j-1}-x_j)$ 依次纳入 $x_j$，即可用 $n-1$ 个 ReLU 门串联实现。这里的 $-x_j$ 由仅依赖原始输入的仿射门产生，之前的输出系数仍为正。因此下文区分原文报出的 $n$ 与按定义可核验的上界，不将精确值 $n$ 当作已证结论。

**4. 三角形链的着色博弈：把三维下界化为平面网格割**

三维见证多面体 $P_r$ 的边图是三角点阵上图距离半径为 $r$ 的球 $B_r$；它是平面三连通图，因而可由 Steinitz 定理实现。证明沿网络从输出往回追踪共享边相连的三角面：在闵可夫斯基和的每个求和项里，相邻三角面因共边而必须采用同一个缩放系数，且至少一个求和项的系数为正，仍含整条链的正位似副本（引理 18）。回退一个并点凸包门时，只有含新增点的三角面可能消失。

为了追踪余下的三角面，引理 21 用一个着色博弈作为下界工具：删选中顶点及其一跳邻域（最多 7 个顶点），余下连通块分别递归，代价取最长分支而非分支之和。每步最多产生 6 个新连通块；沿最大块往下会遇到中等规模的块，其外顶点边界大小为 $\Omega(r)$（引理 22–23）。边界上的顶点都必须由该路径上的选点逐步覆盖，所以该路径需要 $\Omega(r)$ 步。对这族见证，顶点数 $m=\Theta(r^2)$，故 ICNN 深度至少为 $\Omega(\sqrt m)$；同一函数是三元 CPWL 函数，通用 ReLU 深度至多为 2。

### 损失函数 / 训练策略
这是静态表达能力研究；没有训练目标、数据集、基准测试或消融实验。

## 实验关键数据

### 已证明的界与比较口径

下表汇总的是数学证明与构造，深度单位为一条有向路径上的 ReLU 门数，而不是训练轮数、模型尺寸或运行时间。

| 目标 | 受限模型结论 | 通用 ReLU 对照 | 原文依据 |
| :--- | :--- | :--- | :--- |
| $\mathsf{MAX}_2$，输入均匀分布于 $[0,1]^2$ | 单调 ReLU 的平均绝对误差至少为 $1/256$；任意有限深度均不能精确表示 | 深度 $1$ 可精确表示 | 定理 4（常数由证明末式推出） |
| $\mathsf{MAX}_n$，$n\ge2$ | 固定其他坐标为 0，归约到单位正方形上的 $\mathsf{MAX}_2$，故全域精确表示和单位立方体上一致逼近均不可能 | 深度上界 $\lceil\log_2 n\rceil$ | §1.1、定理 4 |
| $m_n$ | 单调 ReLU 的精确深度为 $n$ | 对 $n+1$ 个线性形式取最大值，深度上界 $\lceil\log_2(n+1)\rceil$ | 定理 7、推论 8 |
| $\mathsf{MAX}_n$，$n\ge2$ | 定理 9 报出 ICNN 精确深度 $n$；按文中门数定义，上述构造给出至多 $n-1$，两者不一致 | 深度上界 $\lceil\log_2 n\rceil$ | §1、定理 9、§5 |
| 三维见证族 $P_r$ 的支撑函数 | 对每个深度预算 $k>0$，存在深度 $k$ 无法表示、但可用深度 $d\le Ck^2$ 的 ICNN 精确表示的函数 | 深度至多 $2$；摘要另报构造规模 $O(k^2)$ | 定理 10、17 |

### 同样的形状约束在二维和三维为何不同

| 输入维度 | 函数前提 | 单调 ReLU 可表示性 | 原文依据 |
| :--- | :--- | :--- | :--- |
| $n=2$ | 正齐次、单调、凸、CPWL，且次微分保序 | 总能在深度 $2$ 内表示；正向边多边形可拆成正向线段和三角形之和 | 命题 5、引理 15 |
| $n\ge3$ | 相同前提 | 不再充分；$5$ 个顶点的方底金字塔给出三维反例，更高维可忽略额外输入 | 命题 6 |

### 关键发现
- 二维结论包含正齐次、单调和凸等前提；不能把次微分保序单独当作单调网络的充分条件。
- 三维结果比较的是通用 ReLU 的固定深度 $2$ 与 ICNN 任意给定预算 $k$，见证函数随 $k$ 变化。$O(k^2)$ 是构造规模或 ICNN 可实现深度的上界，不是模型间的深度比；$\Omega(\sqrt m)$ 是见证族的下界，不适用于任意 $m$ 顶点多面体。
- 定理 4 证明的是二维均匀期望绝对误差的下界；一致逼近不可能是其推论，不须把结果读成高维均匀分布下的同一常数。

## 亮点与洞察
- **把宽度从证明中剥离**：无论一个求和门有多少输入，只要有一项继承整条三角形链，就能沿该项向回追踪；增加并行分支并不能让这条链提前消失。
- **区分门级单调和函数单调**：$\mathsf{MAX}_2$ 单调且凸却不保序，表明约束所有门的符号比约束输出形状更强。

## 局限与展望
- 三维分离针对全域精确表示，不能外推成有界域上的 ICNN 逼近下界。单位正方形上的逼近下界针对单调 ReLU，而不是 ICNN。
- 几何证明在正齐次情形最直接。作者没有给出任意维单调 ReLU 可精确表示函数的完整刻画；通用实权重 ReLU 的 $\mathsf{MAX}_n$ 精确深度也仍开放。

## 相关工作与启发
- **Wang & Sun (2005) 与 Arora et al. (2018)**：$\mathsf{MAX}_{n+1}$ 联系了 $n$ 元 CPWL 函数的一般表示深度；本文没有解决通用 ReLU 的深度猜想。
- **Amos et al. (2017) 与 Gagneux et al. (2025)**：前者提出 ICNN，后者给出二维深度 2 的分离；本文在三维得到对任意给定 ICNN 深度预算的见证。
- **Valerdi (2024)**：此前用四维循环多面体和允许二元最大值门的较强模型得出分离。本文在三维证明的是标准 ReLU-ICNN 的分离，不等于解决了较强模型的三维问题。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 建立了单调与凸网络到多面体不可分解性与等周博弈的独创性理论桥梁。
- 实验充分度: ⭐⭐⭐⭐⭐ 理论证明完整严密，主定理、反例构造与推论界限互相印证且达到紧确。
- 写作质量: ⭐⭐⭐⭐⭐ 几何直觉与抽象代数拓扑结构论述极其清晰，问题层层递进且插图表征精准。
- 价值: ⭐⭐⭐⭐⭐ 解决了学习理论中关于受限神经网络深度复杂度的重要悬案，对理解深度效益具有奠基性意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Characterizing the Discrete Geometry of ReLU Networks](../../ICLR2026/learning_theory/characterizing_the_discrete_geometry_of_relu_networks.md)
- [\[NeurIPS 2026\] Causal pieces: analysing and improving spiking neural networks piece by piece](https://papernotes.org/NeurIPS2026/learning_theory/causal_pieces_analysing_and_improving_spiking_neural_networks_piece_by_piece/)
- [\[ICLR 2026\] Proper Velocity Neural Networks](../../ICLR2026/learning_theory/proper_velocity_neural_networks.md)
- [\[ICLR 2026\] From Neural Networks to Logical Theories: The Correspondence between Fibring Modal Logics and Fibring Neural Networks](../../ICLR2026/learning_theory/from_neural_networks_to_logical_theories_the_correspondence_between_fibring_moda.md)
- [\[ICLR 2026\] The Logical Expressiveness of Topological Neural Networks](../../ICLR2026/learning_theory/the_logical_expressiveness_of_topological_neural_networks.md)

</div>

<!-- RELATED:END -->
