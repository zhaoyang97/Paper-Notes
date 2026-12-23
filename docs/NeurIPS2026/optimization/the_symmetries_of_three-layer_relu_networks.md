---
title: >-
  【论文笔记】三层ReLU网络的参数对称性 (The Symmetries of Three-Layer ReLU Networks)
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][其他][ReLU网络] 首次完整刻画三层瓶颈ReLU网络的泛型参数纤维与对称性，给出半代数显式描述、多项式时间函数等价性判定算法及梯度流局部守恒律。
tags:
  - NeurIPS 2026
  - 其他
  - ReLU网络
  - 参数对称性
  - 瓶颈架构
  - 多面体几何
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Symmetries of Three-Layer ReLU Networks

**会议**: NeurIPS 2026  
**arXiv**: [2605.18319](https://arxiv.org/abs/2605.18319)  
**OpenReview**: [https://openreview.net/forum?id=jEWygfjB4I](https://openreview.net/forum?id=jEWygfjB4I)  
**论文**: [https://arxiv.org/abs/2605.18319](https://arxiv.org/abs/2605.18319)  
**领域**: 其他  
**关键词**: ReLU网络、参数对称性、参数纤维、可识别性、热带多面体几何  
**网页版**: [https://papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/](https://papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/)  

## 一句话总结
本文用输出函数的断点几何刻画三层瓶颈 ReLU 网络的泛型参数纤维，找出置换和正缩放以外的跨层对称性，给出多项式时间的函数等价性判定，并区分哪些对称性会诱导梯度流的局部守恒量。

## 研究背景与动机
两组不同参数可以实现完全相同的函数。这些参数在固定架构中组成参数纤维 $\mathcal{S}(\theta)=\{\eta\mid f_\eta=f_\theta\}$。如果纤维只包含通过隐藏神经元置换和正缩放得到的参数，就称 $\theta$ 可识别。正缩放同时把神经元的入边和偏置放大、把出边按倒数缩小，因此不会改变函数。已有工作刻画了全空间输入下单隐藏层网络的泛型纤维，但多一层 ReLU 就能让前一层的折点从输出中消失。

论文问的是：当输出仍能观察到斜率跳变时，能从中恢复哪些参数？当跳变被后一层遮住时，又能改变哪些参数而不影响函数？**核心思路：用断点是否可见来区分可恢复的几何信息与可补偿的参数变化；第二层的符号模式决定可识别性，但并不决定纤维的全部数值参数。**

## 方法详解

### 整体框架
在架构 $\mathcal{A}=(d,n_1,n_2,m)$ 中，三层指两个 ReLU 隐藏层和一个仿射输出层。瓶颈条件 $n_1\le d$ 与第一层满行秩一起保证第一层的像是整个非负正交象限 $\mathbb{R}_{\ge 0}^{n_1}$。泛型性还要求折弯超平面按预期余维相交、带激活掩码的权重乘积达到最大可能秩（附录 B.2）；完整纤维分类针对同一架构中的泛型代表元，而非所有可能的退化代表元。

证明先建立正交象限纤维的表示，再用第一层超平面的可见性分流：第一层固定时复用正交象限结果；发生隐藏时，用跨层补偿刻画剩余自由度。两条分支汇合为瓶颈纤维分类，再导出可识别性和函数等价性判定。这是证明结构，不是网络前向或训练流程。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["正交象限纤维<br/>带权断点与基区仿射映射"] --> B{"第一层超平面可见性<br/>是否发生隐藏？"}
    B -->|非隐藏且无死神经元| D["瓶颈纤维分类<br/>可识别性与函数等价性判定"]
    B -->|隐藏| C["跨层补偿<br/>平移与单神经元翻转"]
    C --> D
```

### 关键设计

**1. 正交象限纤维：将断点匹配与仿射补偿分开**

在单隐藏层网络中，每个可见断点超平面上的法向斜率跳变是一个固定的输出向量 $c(i)$。带权超平面只能把函数确定到相差一个全局仿射项；再固定同一个全维参考区 $R$ 上的仿射映射 $A_Rx+b_R$，就能确定整个函数（定理 1、引理 4）。而且超平面本身不告诉读者哪侧激活：翻转 ReLU 的朝向不改变斜率跳变，却会改变仿射项。

在泛型、极小的设定下，没有死神经元，$k$ 张断点超平面对应 $k$ 个非线性神经元；其余神经元在正交象限上恒走线性支。选取指向 $R$ 外侧的单位法向 $a_i$ 和偏置 $t_i$，用 $S$ 表示在 $R$ 上激活的非线性神经元。翻转朝向后，线性神经元和输出偏置必须合成补偿 $A_S=A_R+\sum_{i\in S}c(i)a_i^\top$、$b_S=b_R+\sum_{i\in S}c(i)t_i$。其中 $A_S$ 由输出权重乘以非负、逐行单位范数的入权重得到；相应的非负入偏置与输出偏置负责匹配 $b_S$。这就是命题 5 的半代数约束；定理 6 给出部分宽度区间的维数，而非把每个朝向都视为可行。

**2. 第一层超平面可见性：把几何位置与激活朝向分开恢复**

第二层划分输入空间时，它的预激活在每个第一层激活区内都是仿射函数，零集跨区拼起来形成折弯超平面。如果第一层超平面上存在一点使某个第二层预激活严格为正，定理 2（$d,n_1>1$）保证这张超平面在等价的泛型参数中仍属于第一层。该定理固定的是超平面作为几何集合的位置，不单独确定哪一侧激活。

在非隐藏、无死神经元的泛型瓶颈情形，附录 E.1 再利用常值区或与第一层超平面平行的第二层断点面恢复朝向。于是第一层在置换和正缩放下固定，等价性只取决于后两层在整个正交象限上的行为（命题 10）。

**3. 跨层补偿：移动输出看不到的折点**

按定义 7，若所有第二层神经元对第 $j$ 个第一层激活的权重为正、其他入权重和偏置非正，第一层超平面 $j$ 就被隐藏。此时第二层只可能在第 $j$ 个 ReLU 的线性支上打开。把第一层偏置 $b_j^{(1)}$ 增加 $t$，再把每个第二层偏置 $b_i^{(2)}$ 减去 $tW_{ij}^{(2)}$，只要 $t\ge \max_i b_i^{(2)}/W_{ij}^{(2)}$，在两次都走线性支的区域两项恰好抵消；若某次不走线性支，符号约束保证第二层输出仍不变（引理 8）。

若 $n_2\ge 2$，在第一层只有 $j$ 激活的区域内，至少两个第二层断点面互相平行，锁定隐藏超平面的法向，只剩平移（命题 11）。若 $n_2=1$，将第二层权重和偏置正缩放归一到 $\pm1$ 后，可以分别翻转任意一组未隐藏的第一层神经元；每翻转一个，就把它原来的仿射预激活从第 $j$ 个神经元的预激活中减去。原因是 $[u]_+-[-u]_+=u$：翻转造成的仿射差可以交给隐藏神经元吸收。命题 9 给出群 $\mathcal G_j\cong(\mathbb Z_2)^{n_1-1}$，命题 12 证明泛型纤维是这些翻转代表元各自平移族的并集，再限制到泛型参数并对标准对称性取商。

**4. 瓶颈纤维分类：用符号判断可识别性，用几何判断等价性**

定理 13 在 $d\ge n_1\ge 2$ 的泛型瓶颈中给出三个恰好使参数不可识别的条件：第二层扩增矩阵 $[W^{(2)},b^{(2)}]$ 有全负行（死神经元）、有全正行（始终走线性支），或有一个权重列全正且所有其他项（包括偏置）全负（隐藏超平面）。没有这些模式，参数只剩置换和正缩放自由度。

命题 14 判定的是两组给定泛型参数是否在所有输入上实现同一函数。附录 E.3 先剔除不影响函数的死神经元；非隐藏分支对齐第一层后，比较后两层的断点超平面、跳变权重和同一基区的仿射映射。隐藏分支匹配可见超平面并核对平移补偿；单神经元情形由可见超平面的相对朝向直接读出翻转集合，不必枚举所有子集。最后只需检查一个未知量 $t$ 的线性等式和不等式，并非以输入采样近似等价。

## 实验关键数据

### 主结果：纤维结构与维数（理论）
本文没有数据集、训练基准或实测运行时间。下表对应定理 6、命题 11–12；$p$ 为正交象限的输入维数（用于三层网络的后两层时 $p=n_1$），$q$ 为其中的线性神经元数。维数是半代数集的维数，不是连通分量数；尖锥指不包含直线的锥。

| 设定 | 可行朝向或等价族 | 维数 |
|---|---|---|
| 正交象限，$q<\min\{p,m\}$ | 仅原朝向 $S_\theta$ | $q^2$ |
| 正交象限，$q=p\le m$ | 所有 $2^k$ 种朝向 | $q^2$ |
| 正交象限，$q=m<p$ | 仅当 $\operatorname{cone}(A_S)$ 为尖锥 | $q^2$ |
| 正交象限，$q=m+1\le p$ | 所有 $2^k$ 种朝向 | $m^2+m+p$ |
| 隐藏，$n_2\ge 2$ | 单个平移族，与泛型域相交 | $1$ |
| 隐藏，$n_2=1$ | $2^{n_1-1}$ 个翻转选择对应的平移族，与泛型域相交 | 每族 $1$ |

### 理论对照：体积、守恒与可判定性
这不是消融实验。体积比是参数空间中以原点为中心的半径 $r>0$ 球内的无量纲比例，由等体积的符号正交象限给出，不是对训练后参数分布的估计。

| 比较对象 | 结论 | 证据及限制 |
|---|---|---|
| 可识别参数的相对体积 $v$ | $1-n_2 2^{-n_1}-n_1 2^{-n_1n_2}\le v\le (1-2^{-(n_1+1)})^{n_2}$ | 推论 15，$d\ge n_1\ge 2$ |
| 泛型瓶颈的函数等价性 | 多项式时间 | 命题 14；未报告实测耗时 |
| 不限制泛型性的宽网络；允许非泛型参数的瓶颈网络 | 最坏情形 coNP-hard | 附录 G.4；仅限泛型的宽网络尚无正式归约 |
| 线性神经元的层内混合 vs. 隐藏超平面的平移 | 前者产生局部矩阵守恒量；后者不通过其切向量场产生守恒量 | 定理 17、命题 52；这不排除其他对称性产生的守恒量 |

### 关键发现
- 推论 15 的下界在 $n_1$ 增长且 $n_2 2^{-n_1}$ 趋零时趋近于 $1$。不能概括成“两层越宽越可识别”：固定 $n_1$ 增加 $n_2$ 时，上界反而趋零。附录 E.3 对固定隐藏列的单行概率写作 $2^{-(n_1+1)}$；直接相乘会给出 $2^{-(n_1+1)n_2}$，比推论采用的 $2^{-n_1n_2}$ 更小。表中保留原推论的较松界。
- 令 $U$、$V$ 和 $v_J$ 分别为线性神经元组的出权重、入权重与入偏置。只要梯度流留在该组始终走线性支的参数正交象限，$U^\top U-VV^\top-v_Jv_J^\top$ 保持不变。反过来，隐藏平移的偏置方向依赖权重，权重方向自身却为零，所以切向量场的混合偏导不对称，无法按命题 52 的构造写成守恒势的梯度。

## 亮点与洞察
- **断点可见性不等于可识别性**：即使输出能恢复第一层，线性神经元仍可在后两层重新分配同一仿射映射。
- **相邻两层可识别并不够**：命题 16 的四层构造中，两对相邻 ReLU 层的复合各自可识别，但前两层的有界像落在第三层的线性区内，第三层便可与仿射输出层相互补偿。

## 局限与展望
- **瓶颈与泛型假设**：宽第一层不再覆盖整个正交象限，其像是多面体的并；非泛型参数可出现超平面重合和秩退化。完整分类不能直接推广到这两种情形。
- **拓扑与深度**：半代数族的维数并不决定连通性。论文将连通分量数列为后续问题；更多隐藏层还需要追踪整段前缀的像，而不能只检查相邻层。

## 相关工作与启发
- **vs Petzka et al. (2020) & Ramakrishnan (2026)**：全空间输入上的浅层对称性是起点；限制到非负正交象限后，原本会出现折点的神经元可以只在一侧工作，为深层分析引入额外的仿射补偿自由度。
- **vs Rolnick & Kording (2020) & Grigsby et al. (2023)**：这些研究涉及参数恢复和特定参数集的可识别性；本文在三层泛型瓶颈设定下进一步刻画不可识别参数的等价族。
- **vs Kunin et al. (2021) & Marcotte et al. (2023)**：本文考察限定在某个参数正交象限的局部守恒，并区分线性神经元的层内混合与隐藏超平面的跨层平移。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次打破了深层ReLU网络参数纤维缺乏系统描述的长期空白，发现了全新的跨层平移与离散翻转对称性。
- 实验充分度: ⭐⭐⭐⭐⭐ 作为纯数学与计算理论论文，定理证明体系严谨完备，涵盖显式纤维方程、维数定理、算法复杂度与硬度分析。
- 写作质量: ⭐⭐⭐⭐⭐ 概念清晰，几何图解直观，从浅层到深层、从可见到隐藏的推导层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为深入理解深度学习损失曲面、隐式偏差、模型可识别性与逆向工程奠定了重要的理论基础。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Most ReLU Networks Admit Identifiable Parameters](most_relu_networks_admit_identifiable_parameters.md)
- [\[ICML 2026\] Sharp Description of Local Minima in the Loss Landscape of High-Dimensional Two-Layer ReLU Networks](../../ICML2026/optimization/sharp_description_of_local_minima_in_the_loss_landscape_of_high-dimensional_two-.md)
- [\[ICLR 2026\] Directional Convergence, Benign Overfitting of Gradient Descent in leaky ReLU two-layer Neural Networks](../../ICLR2026/optimization/directional_convergence_benign_overfitting_of_gradient_descent_in_leaky_relu_two.md)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning and Implicit Bias](https://papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learning_a/)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning Dynamics and Edge of Stability](https://papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learn/)

</div>

<!-- RELATED:END -->
