---
title: >-
  [论文解读] Optimality in Decentralized Optimization under Bandwidth Constraints
description: >-
  [ICLR 2027][优化/理论][去中心化优化] 针对带真实链路带宽约束的任意图去中心化非凸随机优化，本文借助 Gomory–Hu 树与 Steiner 树打包分别提出同质场景的 Grace SGD 与异质场景的 Leon SGD，并证明其时间复杂度在零保持算法族下达到对数因子意义上的极小极大最优。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "去中心化优化"
  - "带宽受限通信"
  - "时间复杂度最优性"
  - "Gomory-Hu 树"
  - "Steiner 树打包"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/optimality_in_decentralized_optimization_under_bandwidth_constraints/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/optimality_in_decentralized_optimization_under_bandwidth_constraints/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Optimality in Decentralized Optimization under Bandwidth Constraints

**会议**: ICLR 2027  
**arXiv**: [2603.20735](https://arxiv.org/abs/2603.20735)  
**OpenReview**: [https://openreview.net/forum?id=BiaD9zBnSY](https://openreview.net/forum?id=BiaD9zBnSY)  
**领域**: 优化/理论  
**关键词**: 去中心化优化, 带宽受限通信, 时间复杂度最优性, Gomory-Hu 树, Steiner 树打包  
**网页版**: [https://papernotes.org/ICLR2027/optimization/optimality_in_decentralized_optimization_under_bandwidth_constraints/](https://papernotes.org/ICLR2027/optimization/optimality_in_decentralized_optimization_under_bandwidth_constraints/)  

## 一句话总结
针对带真实链路带宽约束的任意图去中心化非凸随机优化，本文借助 Gomory–Hu 树与 Steiner 树打包分别提出同质场景的 Grace SGD 与异质场景的 Leon SGD，并证明其时间复杂度在零保持算法族下达到对数因子意义上的极小极大最优。

## 研究背景与动机
在大语言模型与大规模深度学习训练中，参数维度 $d$ 极其庞大，跨 GPU、服务器或集群节点同步梯度时的链路带宽往往成为比算力更致命的瓶颈。然而，去中心化优化的经典理论长期建立在 Gossip 协议之上：算法只能与直接邻居交换完整向量并按混合矩阵加权平均，复杂度则以通信轮数和混合矩阵谱隙刻画。这种抽象既默认所有链路同质、忽略了异构带宽与节点计算速度差异，又人为排除了工程实践中广泛使用的向量切分多路径路由、在线网内聚合以及交错多路复用等高效通信手段。

另一方面，近年来兴起的「时间复杂度」分析虽然用计算耗时 $h_i$ 与链路带宽 $b_{ij}$ 替代了单纯的 oracle 次数或通信轮数，却仍停留在两条受限路径上：要么只分析中心化的星形拓扑（缺乏多路径与链路拥塞问题），要么在任意图上依然强制节点每次只能向邻居发送完整向量。这就导致一个根本性矛盾始终悬而未决——在允许任意异步路由、向量拆分与网内聚合的图带宽通信模型下，究竟多少节点应当参与协作、又该如何组织跨图聚合，才能把「更多节点降低梯度方差」与「引入低带宽节点拖慢全局通信」之间的张力平衡到理论极限？

本文跳出谱隙和混合矩阵的框架，转而用图论中的最小割/最大流视角刻画去中心化通信的本质瓶颈：**核心 idea 是利用 Gomory–Hu 树逐级剥离低带宽割边以选出计算与通信最优平衡的活跃工作子集，再通过 Steiner 树打包构造边不相交的多棵通信树实现最优带宽 AllReduce，从而在同质与异质非凸随机优化中分别以 Grace SGD 和 Leon SGD 匹配新的时间复杂度下界。**

## 方法详解

### 整体框架
本文建立在「计算模型 + 图带宽通信模型」之上：节点 $i$ 计算一次随机梯度耗时 $h_i$，有向链路 $(i,j)$ 以每秒 $b_{ij}$ 个坐标的带宽传输数据，节点可异步并发收发、拆分向量并在中间节点在线聚合。在此框架下，同质（i.i.d.）场景的 **Grace SGD** 先通过预处理算法在图上挑选最优活跃工作子集 $S^*$，随后在每轮迭代中让 $S^*$ 内节点异步并行累积总量为 $\Theta(\sigma^2/\varepsilon)$ 的小批量梯度，再经由基于 Steiner 树打包的最优带宽 AllReduce 汇总并广播，最后各自执行标准 SGD 更新；异质（non-i.i.d.）场景的 **Leon SGD** 则因必须聚合全部节点的局部目标 $f_i$，省去子集裁剪，直接在全体节点上以调和平均批量停止准则配对同一套最优带宽 AllReduce。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["通信图 G=(V,E,b)<br/>计算时间 {h_i} 与噪声比 σ²/ε"] --> B["Gomory-Hu 树选最优子集<br/>按最小割权值递增拆树得 S*"]
    B --> C["Steiner 树打包预处理<br/>在多重图构造 p=Θ(α(S*)) 棵边不相交树"]
    C --> D["并行随机梯度累积<br/>同质按总批量 / 异质按调和批量"]
    D --> E["最优带宽 AllReduce<br/>向量分 p 块沿各树并行归约与广播"]
    E --> F["局部参数更新 x^{k+1}<br/>进入下一轮直至 ε-平稳点"]
```

### 关键设计

**1. Gomory–Hu 树选最优子集：在方差缩减与最小割瓶颈间寻找黄金平衡**

在同步 SGD 与单机 Hero SGD 两个极端之间，拉入更多节点可以加速收集 $\Theta(\sigma^2/\varepsilon)$ 个随机梯度，但哪怕只多拉入一个与主集群弱连接的节点，也会把整组通信拉低到最窄割边的速率。作者观察到，对无向化通信图 $\bar{G}$ 构造 Gomory–Hu 树 $T=(V,F,w)$ 后，树上任意边 $e$ 的权值 $w_e$ 恰好是它所分隔两侧点集间的最小 $s$-$t$ 割上界，也即最大流（每秒可传坐标数）的严格瓶颈。

基于这一性质，预处理算法（Algorithm 2）将 Gomory–Hu 树的 $n-1$ 条边权按升序排成 $\bar{w}_1 \le \dots \le \bar{w}_{n-1}$（并令 $\bar{w}_n=\infty$ 对应单机无通信），从整棵树开始逐轮删除当前最小权边，考察第 $k$ 步得到的各连通分量 $S_{k,p}$。删除所有小于 $\bar{w}_k$ 的割边后，每个分量内部的最小 $S_{k,p}$-割值至少达到 $\bar{w}_k$，因此单轮迭代耗时上界由通信项 $d/\bar{w}_k$ 与该分量内并行算梯度的时间之和给出：

$$t_k(S) := \frac{d}{\bar{w}_k} + \min_{m \in [|S|]} \left[ \left( \frac{1}{m} \sum_{i=1}^{m} \frac{1}{h_{\pi_i(S)}} \right)^{-1} \left( 1 + \frac{\sigma^2}{\varepsilon m} \right) \right]$$

算法遍历 $k=1,\dots,n$ 并选出使 $t_k(S)$ 最小的子集 $S^*$。值得注意的是，未被选入 $S^*$ 的节点并非完全闲置：它们不计算随机梯度，但在后续路由中仍充当纯转发交换机，以维持 $S^*$ 内部高达 $\bar{w}_{k^*}$ 的最大流。

**2. Steiner 树打包与最优带宽 AllReduce：把最小割容量转化为无拥塞并行管道**

即便选出了最小 $S^*$-割值至少为 $\alpha_{\bar{G}}(S^*) \ge \bar{w}_{k^*}$ 的子集，若直接把每个节点的完整 $d$ 维向量沿生成树发往汇聚点，仍会受限于单条最窄链路带宽 $b_{\min}$ 或产生路径拥塞。为此，Algorithm 3 将整数带宽的无向图 $\bar{G}$ 展开为无权多重图 $\hat{G}$（带宽为 $b_{ij}$ 的边复制为 $b_{ij}$ 条单位带宽平行边，工程上通过单条物理链路的坐标交错复用等效模拟），并调用 Lau (2004) 的多项式时间近似算法求解 Steiner 树打包问题，得到 $p = \Theta(\alpha_{\bar{G}}(S^*))$ 棵边不相交且均覆盖 $S^*$ 的 Steiner 树 $\hat{T}_1,\dots,\hat{T}_p$。

在实际同步阶段，每个活跃节点将本地梯度向量均分为 $p$ 个大小为 $\lceil d/p \rceil$ 的数据块，第 $j$ 块专门沿树 $\hat{T}_j$ 向固定枢轴节点归约。中间节点采用在线网内聚合：每收到全部子节点的当前坐标即刻求和并向上转发，无需等待整块收齐。归约完成后，枢轴节点再沿相同的 $p$ 棵边不相交树并行广播聚合结果。由于各树无共享边且每条单位边仅流过一块数据，归约与广播总耗时严格收敛至 $\mathcal{O}(d/\alpha_{\bar{G}}(S^*))$，完美匹配选子集阶段的通信预测项 $d/\bar{w}_{k^*}$。

**3. 异质场景的 Leon SGD 与调和批量同步：直面全局最小割下界**

当各节点持有不同数据分布、需最小化 $f(x) = \frac{1}{n}\sum_{i=1}^n f_i(x)$ 时，丢弃任何节点都会引入不可消除的偏差，因此无法像 Grace SGD 那样裁剪弱连接节点。Leon SGD（Algorithm 4）强制全部 $n$ 个节点参与计算，并在收集随机梯度时沿用类似 Malenia SGD 的调和批量停止条件：所有节点并行计算各自局部梯度并累加本地批量 $B_i$，直至满足 $\left(\frac{1}{n}\sum_{i=1}^n \frac{1}{B_i}\right)^{-1} \ge \max\{\lceil \sigma^2/\varepsilon \rceil, n\}/n$，随后对全体节点调用上述最优带宽 AllReduce。

此时，单轮通信必然受制于全图的全局最小割 $\bar{w}_1$，计算项也从同质场景的调和加速退化为受最慢节点 $\max_i h_i$ 与算术平均耗时 $\frac{1}{n}\sum_i h_i$ 主导。作者进一步在异质场景中给出了匹配的常数因子下界（Theorem 5.2），证明了这种退化并非算法缺陷，而是非独立同分布数据与图拓扑共同决定的信息论必然。

**4. 面向任意图的极小极大下界构造：随机坐标难例与叶支剥离递归**

在同质场景证明下界远比异质场景困难，因为不能把难函数的不同坐标块分配给相距遥远的节点。本文基于随机置换坐标的块依赖零链函数 $F_{T,K,a}$ 与 Bernoulli 噪声 oracle，在零保持算法协议（覆盖 SGD、异步 SGD、Local SGD、Adam、Gossip 以及 RandK/PermK 等无偏稀疏压缩）下展开分析：将 Gomory–Hu 树移除前 $\bar{k}$ 条最窄边后的连通分量缩成一棵元树 $\bar{T}$，元树上每条跨组边的最大流均不超过 $\bar{w}_{\bar{k}}$。由于坐标被随机置乱，跨组通信平均需发送 $\Omega(d)$ 个坐标才能碰巧命中下一个关键块，耗时 $\Omega(d/\bar{w}_{\bar{k}})$。为处理元树内部高阶节点可能同时从多条边窃取信息的问题，作者设计了「叶支剥离」（leaf-branch peeling）递归过程：每轮剥离所有叶子与相连的二度链节点，证明总轮数不超过 $\lfloor \log_2(n+2)\rfloor$，从而通过 Chernoff 界与数学归纳法建立起仅差 $\log^{14}(n+1)$ 多重对数因子的紧下界。

### 一个例子：2-Torus 拓扑上的最优带宽归约
对一般图直接实现 Lau (2004) 的 Steiner 树打包较为繁琐，但对常见规则拓扑可直接写出显式路由。以 $n=(2k+1)^2$ 个节点、单位带宽 $b=1$ 的 2-Torus（如 $k=2$ 的 $5\times 5$ 环面网格）为例，每个节点有 4 条出边且图的全局最小割值为 4。取中心节点 $(k,k)$ 作为枢轴，每个节点将本地梯度向量切成 4 块，分别沿 4 个不同方向发出，并在坐标轴 $i=k$ 或 $j=k$ 处按规则转向汇聚到 $(k,k)$；沿途节点对同编号块执行在线网内聚合。相比将完整向量直接发往枢轴的朴素同步，该路由让 4 个数据块经由无环、互不干扰的独立路径并行抵达，通信吞吐精确提升 $4\times$，广播阶段只需将边反向即可。

## 实验关键数据

### 主实验
本文以理论推导为主，核心成果首先体现为在各类典型网络拓扑上推导出的精确时间复杂度（设所有节点计算时间同为 $h$，常数及同质场景下界中的多重对数因子略去）：

| 拓扑结构 | 最小割 / 瓶颈特征 | 同质场景最优时间复杂度（Grace SGD） | 异质场景最优时间复杂度（Leon SGD） |
|---|---|---|---|
| 单节点 ($n=1$) | $\bar{w}_1 = \infty$ | $\mathcal{O}\!\left(\frac{h\sigma^2 L\Delta}{\varepsilon^2} + \frac{hL\Delta}{\varepsilon}\right)$ | $\mathcal{O}\!\left(\frac{h\sigma^2 L\Delta}{\varepsilon^2} + \frac{hL\Delta}{\varepsilon}\right)$ |
| 星形图（中心化） | $\bar{w}_1=\dots=\bar{w}_{n-1}=b$ | $\mathcal{O}\!\left(\min\left\{\left(\frac{d}{b}+\frac{h\sigma^2}{n\varepsilon}\right)\frac{L\Delta}{\varepsilon},\frac{h\sigma^2 L\Delta}{\varepsilon^2}\right\}+\frac{hL\Delta}{\varepsilon}\right)$ | $\mathcal{O}\!\left(\left(\frac{d}{b}+\frac{h\sigma^2}{n\varepsilon}\right)\frac{L\Delta}{\varepsilon}+\frac{hL\Delta}{\varepsilon}\right)$ |
| $p$-Torus 网格 | $\bar{w}_1=\dots=\bar{w}_{n-1}=2pb$ | $\mathcal{O}\!\left(\min\left\{\left(\frac{d}{pb}+\frac{h\sigma^2}{n\varepsilon}\right)\frac{L\Delta}{\varepsilon},\frac{h\sigma^2 L\Delta}{\varepsilon^2}\right\}+\frac{hL\Delta}{\varepsilon}\right)$ | $\mathcal{O}\!\left(\left(\frac{d}{pb}+\frac{h\sigma^2}{n\varepsilon}\right)\frac{L\Delta}{\varepsilon}+\frac{hL\Delta}{\varepsilon}\right)$ |
| 全连接图 (All-to-All) | $\bar{w}_1=(n-1)b$ | $\mathcal{O}\!\left(\min\left\{\left(\frac{d}{(n-1)b}+\frac{h\sigma^2}{n\varepsilon}\right)\frac{L\Delta}{\varepsilon},\frac{h\sigma^2 L\Delta}{\varepsilon^2}\right\}+\frac{hL\Delta}{\varepsilon}\right)$ | $\mathcal{O}\!\left(\left(\frac{d}{(n-1)b}+\frac{h\sigma^2}{n\varepsilon}\right)\frac{L\Delta}{\varepsilon}+\frac{hL\Delta}{\varepsilon}\right)$ |
| $K$ 个内部高速集群成环 | 跨集群带宽 $b_{\text{slow}}$ | $\mathcal{O}\!\left(\min\left\{\frac{h\sigma^2 L\Delta}{(n/K)\varepsilon^2},\frac{dL\Delta}{b_{\text{slow}}\varepsilon}+\frac{h\sigma^2 L\Delta}{n\varepsilon^2}\right\}+\frac{hL\Delta}{\varepsilon}\right)$ | $\mathcal{O}\!\left(\frac{dL\Delta}{b_{\text{slow}}\varepsilon}+\frac{h\sigma^2 L\Delta}{n\varepsilon^2}+\frac{hL\Delta}{\varepsilon}\right)$ |

### 消融实验
附录 J.1 在 Python 3 仿真环境（单颗 Intel Xeon Platinum 8168 CPU，MNIST 逻辑回归，单样本随机梯度，$h_i=1\text{s}$，$n=100$，步长在 $\{2^i \mid i\in[-20,20]\}$ 中调优）下验证了理论预测（原文以收敛曲线图 Fig. 10–13 呈现，未列出单点数值表）：

| 实验场景 | 网络拓扑与参数设置 | 对比配置 | 观察到的收敛现象 |
|---|---|---|---|
| 通信策略对比（Fig. 10） | 2-Torus，$n=100$，边带宽 $b=0.1$，$\sigma^2/\varepsilon=100$ | Grace SGD（最优带宽 AllReduce）vs. 朴素同步 SGD（向邻居发送完整向量） | 相同每轮总样本数下，Grace SGD 凭借 4 路分块归约显著快于朴素同步 |
| 集群子集选择（Fig. 11–13） | $K=10$ 个集群共 $n=100$ 节点，集群内带宽 $\infty$，跨集群带宽 $b_{\text{slow}} \in \{\infty, 1, 0.1\}$ | 全体协作 $S^*=[n]$ vs. 单集群训练 $S^*=[n/K]$ | 当 $b_{\text{slow}}=\infty$ 时全体协作明显更快；随 $b_{\text{slow}}$ 降至 $1$ 差距收窄，降至 $0.1$ 时单集群局域训练反超，与 Algorithm 2 的决策阈值吻合 |

### 关键发现
- **稀疏图上的「无免费午餐」现象（Corollary 6.1）**：当图节点最大度 $p=\Theta(1)$（如环图或常见稀疏去中心化拓扑）且 $\sigma^2/\varepsilon \ge \Omega(d/(bh))$ 时，即便在同质场景下，最优时间复杂度也退化为 $\tilde{\Theta}\!\left(\frac{dL\Delta}{b\varepsilon}+\frac{h\sigma^2 L\Delta}{n\varepsilon^2}+\frac{hL\Delta}{\varepsilon}\right)$。这意味着简单的带在线聚合的小批量同步 SGD 已经对数最优，通信项在稀疏图上无法随节点数 $n$ 缩减。
- **节点规模与连通性的根本权衡（Corollary 6.2）**：记 $k(m)$ 为图中第 $m$ 大的节点度数，则参与计算的节点数 $m$ 越多，随机方差项 $h\sigma^2 L\Delta/(m\varepsilon^2)$ 越小，但通信项 $dL\Delta/(k(m)b\varepsilon)$ 可能因拉入低度节点而恶化；存在依赖维度 $d$ 与噪声比 $\sigma^2/\varepsilon$ 的最优活跃规模。
- **非活跃节点的交换机角色**：即便 Algorithm 2 裁剪掉了部分低效或弱连接节点不让其算梯度，这些节点在物理网络中仍需作为中继参与流量转发，否则活跃子集的最小割会进一步塌缩。
- **延迟项的渐近可忽略性（Appendix K）**：在标准的 $\alpha$-$\beta$ 模型下引入链路延迟 $\ell_{ij}$ 后，上下界仅多出 $\mathcal{O}(\ell_{\max} L\Delta/\varepsilon)$ 附加项；在大模型高维 $d$ 场景下带宽项 $d/\bar{w}_k$ 占主导，核心结论保持不变。

## 亮点与洞察
- **用最小割/最大流替代谱隙刻画去中心化通信**：传统去中心化理论被混合矩阵谱隙束缚，无法反映异构带宽和多路径并发传输；本文引入 Gomory–Hu 树直接抓住了任意图的层次化通信瓶颈，使算法设计与下界证明共享同一套组合结构。
- **Steiner 树打包与在线网内聚合的结合**：通过把带权边展开为多重图单位边并用交错复用实现逻辑平行管道，论文把纯图论中的近似 Steiner 树打包定理优雅地转化为任意拓扑上的最优带宽 AllReduce 原语。
- **叶支剥离（leaf-branch peeling）下界技术**：在同质设定下证明任意图时间复杂度下界时，高阶元节点的多源信息汇入曾是主要障碍；逐层剥离叶子与二度链并把递归深度压在对数级 $\mathcal{O}(\log n)$，为今后分布式信息论下界提供了可复用的证明模板。
- **对多地域跨集群大模型训练的直接指导**：$K$ 集群算例与 Corollary 6.2 定量刻画了何时应该跨数据中心联合训练、何时应只用单集群或高带宽核心子群，并明确了「把边缘机器当交换机而非计算节点」的实用策略。

## 局限与展望
- **同质下界存在 $\log^{14}(n+1)$ 因子间隙**：作者坦承 14 次对数因子来自叶支剥离中的联合界与 Chernoff 累积（并猜想精细分析可降至 $\log^6(n+1)$），彻底消除对数间隙需要新的下界证明思路。
- **对压缩器和算法族的限制**：下界仅针对零保持算法，且对压缩通信的 Assumption G.1 只覆盖不依赖本地信息选索引的无偏压缩器（如 RandK、PermK）；对于 Top-K 等有偏/自适应压缩器及非零保持方法尚未建立匹配下界。
- **一般图上 Steiner 树打包的工程落地门槛**：Lau (2004) 的多项式时间算法常数因子较大（保证找到至少 $\lfloor \alpha_{\bar{G}}(S)/26 \rfloor$ 棵树）且实现复杂，目前在工程上仍主要依赖 2-Torus、环图等规则拓扑的手工路由特例。
- **实验规模偏小且仅限于仿真**：附录的数值实验只在 CPU 仿真环境下的 MNIST 逻辑回归上运行，缺少真实多机多卡 NCCL/RDMA 集群与现代深度神经网络（如 Transformer）的实测吞吐与墙钟时间验证；此外大延迟（高 $\ell_{\max}$）场景的紧下界也留待未来工作。

## 相关工作与启发
- **vs Gossip 去中心化方法（Boyd et al., 2006; Koloskova et al., 2019; Lu & De Sa, 2021）**：Gossip 类工作将通信限制为邻居全量向量加权平均并用谱隙衡量轮数复杂度，既忽略异构链路带宽又禁用向量分块与网内聚合；本文在更宽容的图带宽模型下给出墙钟时间最优解，且证明在稀疏图上 Gossip 无法突破简单的全局同步小批量界。
- **vs 中心化与全向量时间复杂度理论（Tyurin et al., 2024; Tyurin & Richtárik, 2024; Tyurin, 2026）**：前序工作要么仅限无拥塞的星形拓扑，要么在任意图上仍限定节点只能向邻居发送完整向量；本文首次将带宽受限的最优时间复杂度推广到允许任意多路径路由与分块聚合的一般图，同时将无通信耗时下最优的 Rennala SGD / Malenia SGD 思想自然延伸到有带宽约束的去中心化场景。
- **vs 经典分布式压缩通信（Alistarh et al., 2017; Zhao et al., 2022）**：大量工作尝试用随机稀疏化（如 RandK）降低每轮比特数，但本文的下界表明在同质/异质带宽受限模型下，单纯依赖不看梯度的随机稀疏化并不能超越最优带宽 AllReduce 配合全量分块传输的时间复杂度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在任意图带宽通信模型下建立去中心化非凸随机优化的极小极大最优时间复杂度，将 Gomory–Hu 树、Steiner 树打包与叶支剥离巧妙融为一体。
- 实验充分度: ⭐⭐⭐☆☆ 作为纯理论主导工作，定理与拓扑算例推演极为扎实，但数值实验仅停留在 CPU 仿真与 MNIST 逻辑回归，缺乏真实分布式硬件验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题建模清晰、动机层层递进，配有直观的图例拆解与详尽的证明草图，使复杂的组合图论与随机优化技术易于理解。
- 价值: ⭐⭐⭐⭐⭐ 为大规模分布式训练的拓扑设计、活跃节点筛选与多路径 AllReduce 提供了清晰的理论基准与根本性权衡公式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Bandit Submodular Maximization under Matroid Constraints: Learning Compressed Exchange Policy](bandit_submodular_maximization_under_matroid_constraints_learning_compressed_exc.md)
- [\[ICLR 2027\] PLADOS: A Parameter-free Landing Algorithm for Decentralized Optimization on the Stiefel Manifold](plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_.md)
- [\[ICLR 2026\] Decentralized Nonconvex Optimization under Heavy-Tailed Noise: Normalization and Optimal Convergence](../../ICLR2026/optimization/decentralized_nonconvex_optimization_under_heavy-tailed_noise_normalization_and_.md)
- [\[ICLR 2026\] A Block Coordinate Descent Method for Nonsmooth Composite Optimization under Orthogonality Constraints](../../ICLR2026/optimization/a_block_coordinate_descent_method_for_nonsmooth_composite_optimization_under_ort.md)
- [\[ICLR 2027\] Curvature-Conditioned Multiscale Momentum with Sphere Constraints for LLM Pretraining](curvature-conditioned_multiscale_momentum_with_sphere_constraints_for_llm_pretra.md)

</div>

<!-- RELATED:END -->
