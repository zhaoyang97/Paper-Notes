---
title: >-
  [论文解读] Constant-Factor Local Approximation for Bipartite Densest Subgraph
description: >-
  [ICLR 2027][图学习][二分图最密子图] 针对大规模二分图中的局部最密子图发现问题，本文结合非对称顶点剥离与基于弱-$\ell_p$ 范数的 Lovász–Simonovits 前缀扫描，提出了首个近似比完全独立于图最大度数 $\Delta$ 的常数因子局部近似算法，并在 $O_\epsilon(k^{4+\epsilon})$ 次邻接查询内输出 $O_\epsilon(k^{2+\epsilon})$ 规模的高密子图，同时证明输出规模的二次依赖 $k^2$ 在信息论与计算复杂度层面均基本不可避免。
tags:
  - "ICLR 2027"
  - "图学习"
  - "二分图最密子图"
  - "局部图算法"
  - "常数因子近似"
  - "弱-$\\ell_p$范数"
  - "顶点剥离"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Constant-Factor Local Approximation for Bipartite Densest Subgraph

**会议**: ICLR 2027  
**arXiv**: [2610.24114](https://arxiv.org/abs/2610.24114)  
**OpenReview**: [https://openreview.net/forum?id=hPahHuurCE](https://openreview.net/forum?id=hPahHuurCE)  
**领域**: 图学习  
**关键词**: 二分图最密子图, 局部图算法, 常数因子近似, 弱-$\ell_p$范数, 顶点剥离  
**网页版**: [https://papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/](https://papernotes.org/ICLR2027/graph_learning/constant-factor_local_approximation_for_bipartite_densest_subgraph/)  

## 一句话总结
针对大规模二分图中的局部最密子图发现问题，本文结合非对称顶点剥离与基于弱-$\ell_p$ 范数的 Lovász–Simonovits 前缀扫描，提出了首个近似比完全独立于图最大度数 $\Delta$ 的常数因子局部近似算法，并在 $O_\epsilon(k^{4+\epsilon})$ 次邻接查询内输出 $O_\epsilon(k^{2+\epsilon})$ 规模的高密子图，同时证明输出规模的二次依赖 $k^2$ 在信息论与计算复杂度层面均基本不可避免。

## 研究背景与动机
在欺诈检测、社区发现、推荐系统、网页链接垃圾农场识别与生物交互网络分析中，识别二分图里的局部高密子图是一项核心图挖掘原语。对于二分图 $G=(L \dot{\cup} R, E)$ 中两侧的非空顶点集 $S \subseteq L$ 与 $T \subseteq R$，经典的二分密度定义为 $d(S,T) = e(S,T)/\sqrt{|S||T|}$，即两侧向对侧平均度数的几何平均。尽管通过线性规划可以在多项式时间内求得全局最密二分图（Charikar, 2000），但面对亿级节点、十亿级边的现代网络，遍历全图的全局算法在时间和内存上均不可行，因此必须研究从指定种子节点 $v$ 出发、仅依赖目标规模上界 $k$ 而完全独立于全图规模 $|V|$ 的局部算法。

然而，二分密度与经典局部聚类追求的低电导率（conductance）目标存在根本差异：低电导率要求子图对外连边尽可能少，但欺诈账号或水军团伙往往会刻意制造大量正常交互作为“伪装边”（camouflage edges），使得真实高密目标的割电导率趋近于 $1$，从而让标准随机游走和 PageRank 扩散迅速逃离目标区域。另一方面，二分密度 $d(S,T)$ 本身对目标子图外部的连边完全不变，但此前唯一的代表性局部算法 Andersen (2010) 依赖欧几里得范数增长与二进水平集抽取，其近似比 $O(1 + \log_2(\Delta / d(S,T)))$ 随最大度数 $\Delta$ 对数级退化，且查询次数 $O(\Delta k^2)$ 也与 $\Delta$ 线性耦合——在目标节点附带大量伪装边时，其理论保证会不断恶化。

本文的目标是彻底消除局部二分最密子图近似比与查询复杂度对最大度数 $\Delta$ 的依赖。作者发现，Andersen 算法出现 $\log \Delta$ 损失的根源有两个：一是直接用全图邻接矩阵做幂迭代导致列和上界高达 $\Delta$，二是在 $L_2$ 范数下对二进尺度前缀求和会产生调和级数型的对数累积。**核心 idea：用非对称顶点剥离（vertex peeling）在每步迭代前动态筛选边集，将加权列和上界压至常数 $1$（消除 $\Delta$ 依赖），并将 Lovász–Simonovits 曲线推广到 $p = 2+\epsilon > 2$ 的弱-$\ell_p$ 范数前缀扫描，把二进尺度的对数累积转化为收敛的几何级数，从而实现与全图规模和最大度数完全无关的常数因子局部近似。**

## 方法详解

### 整体框架
给定二分图 $G=(L \dot{\cup} R, E)$ 的邻接表访问接口、种子节点 $v$、单侧规模上界 $k$ 以及常数参数 $p = 2+\epsilon$（$\epsilon > 0$），确定性算法 $\mathsf{LocalDense}_p(G, v, k)$ 旨在返回一个高密二分节点对 $(X, Y)$，使其密度达到包含 $v$ 的任意未知内聚（cohesive）目标 $(S, T)$（$|S|, |T| \le k$）密度的常数倍。算法先枚举目标两侧的最小度数猜测对 $(a, b)$，对每组猜测运行独立的交替幂迭代局部搜索 $\mathsf{Search}_p$：每一步先做有界邻接表扫描以拦截高密星图，再对支撑集的邻域子图执行非对称顶点剥离以控制列和，接着做阈值剪枝与弱-$\ell_p$ 范数检验；若范数超标则通过前缀扫描直接提取高密子图，否则推进到对侧继续迭代，最后从所有猜测返回的候选中选出密度最高者。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：种子节点 v，规模 k，参数 p=2+ε"] --> B["度数猜测枚举与有界邻接表扫描<br/>枚举 2 的幂 (a,b)，每点最多读 ⌈σ²⌉ 条边"]
    B -->|发现高密星图| F["加入候选集 C"]
    B -->|未触发星图，获完整邻域子图 H| C["非对称顶点剥离<br/>压低对侧列和至 b/2，保留目标边"]
    C -->|剥离卡住，剩余核密度 > √(ab/8)| F
    C -->|全部剥离，得加权向量 y| D["阈值剪枝与弱-ℓp 范数前缀扫描<br/>剪去 < δ 分量并检验 ‖z‖_{p,∞} ≤ K_{t+1}^{1/p}"]
    D -->|范数超标，前缀扫描命中高密对| F
    D -->|通过检验且 z ≠ 0，继续交替迭代| B
    F --> G["输出：所有猜测中密度最大的 (X, Y)"]
```

### 关键设计

**1. 度数猜测枚举与有界邻接表扫描：在未知目标度数与任意大图度数下保持局部性**

对于任意未知的内聚目标 $(S, T)$（即 $S$ 中每点在 $T$ 内至少有平均度数的一半，$T$ 中每点在 $S$ 内同理；任意高密子图必含至少同等密度的内聚核），其内部最小度数 $a, b$ 事先未知，且全图节点的最大度数 $\Delta$ 可能极大，直接读取完整邻接表会破坏与 $\Delta$ 无关的查询复杂度。算法外层枚举所有满足 $a, b \in \{2^0, 2^1, \dots, 2^{\lfloor\log_2 k\rfloor}\}$ 的 2 的幂组合，共 $(1+\lfloor\log_2 k\rfloor)^2$ 组；引理 2.3 保证必有一组 $(a, b)$ 同时满足目标内每点向对侧度数分别至少为 $a$ 和 $b$，且 $\sqrt{ab} > d(S,T)/4$。

在每组猜测的迭代步 $t$ 中，设目标密度阈值为 $\sigma = \frac{\sqrt{3ab}}{4 C_p^{p/2}}$（其中 $C_p = \frac{p-1}{p-2}$）。算法对当前支撑集 $\operatorname{supp}(x_t)$ 中的每个顶点 $u$ 最多只读取前 $\lceil \sigma^2 \rceil$ 个邻接表项：一旦某个顶点的邻接表达到 $\lceil \sigma^2 \rceil$ 个邻居，由该中心点与这些邻居构成的星图密度已不低于 $\sqrt{\lceil \sigma^2 \rceil} \ge \sigma$，算法直接返回该星图并结束本次搜索。若未触发星图，则说明支撑集中所有顶点的度数均严格小于 $\sigma^2$，此时算法已读完它们的完整邻接表，无需任何额外查询即可构建完整的局部邻域子图 $H = (\operatorname{supp}(x_t) \dot{\cup} W, F)$。这一早停机制既保证了总查询次数仅受 $k$ 控制（完全不依赖 $\Delta$），又为后续剥离提供了精确的局部边集。

**2. 非对称顶点剥离：将单步转移矩阵的列和上界压至常数 $1$，彻底消除 $\Delta$ 依赖**

即便有了完整邻域子图 $H$，对侧邻域 $W$ 中的某些顶点仍可能连接支撑集里的大量节点，若直接乘以邻接矩阵，列和上界仍会退化为 $\Delta$，从而在范数界中引入 $\Delta^{1-2/p}$ 因子。为此，算法设计了 $\mathsf{Peel}(H, x_t, a_t, b_t)$：在当前支撑集 $U_*$ 与对侧邻域 $W_*$ 上循环删除低度顶点——若 $W_*$ 中有顶点剩余度数 $\le b_t/2$，则将其剩余连边**选入**边集 $F'$ 并删去该点；若 $U_*$ 中有顶点剩余度数 $\le a_t/4$，则将其剩余连边**丢弃**并删去该点（奇数步互换 $a, b$）。

这一非对称剥离天然构成一个“双赢”分支。如果循环提前卡住（$U_* \dot{\cup} W_* \neq \varnothing$），说明剩余子图中 $U_*$ 侧每点度数超过 $a_t/4$、$W_*$ 侧每点度数超过 $b_t/2$，其密度必然大于 $\sqrt{ab/8} > \sigma$；为防止 $|W_*|$ 过大破坏输出规模上界，算法只保留 $W_*$ 中前 $\min\{|W_*|, \lceil a_t|U_*|/(2b_t)\rceil\}$ 个顶点构成 $Y$，在维持密度超过 $\sqrt{ab/8}$ 的同时将 $|Y|$ 严格控制在 $O_p(k^p)$ 内。反之，若所有顶点均被成功剥离，则 $W$ 中每个顶点被选入 $F'$ 的边数至多为 $b_t/2$，将每条选中边赋予权重 $2/b_t$ 后，转移矩阵的列和上界恒为 $B_\infty = 1$（完全消除 $\Delta$）；与此同时，$U$ 中每个目标顶点至多被丢弃 $a_t/4$ 条边，因此至少保留了 $3a_t/4$ 条连向对侧目标的边，使得加权后目标侧的总质量至少放大 $3a_t/(2b_t)$ 倍（每两步合计至少放大 $9/4$ 倍）。

**3. 阈值剪枝与弱-$\ell_p$ 范数前缀扫描：用收敛几何级数替代 $L_2$ 对数累积**

拿到剥离并加权后的向量 $y_{t+1}$ 后，算法先将所有小于 $\delta = \frac{\max\{1, a/b\}}{4k}$ 的分量置零得到 $z = \operatorname{prune}(\delta, y_{t+1})$。由于正确猜测满足 $|S| \le 1/(2\delta)$ 且 $(b/a)|T| \le 1/(2\delta)$，剪枝在目标侧损失的加权质量至多为 $1/2$，而剥离步骤已将目标质量至少放大到 $3/2$ 倍，因此归纳可得正确猜测下的加权目标质量始终不低于初始值 $1$。同时，剪枝保证了每个非零分量至少为 $\delta$，将后续支撑集规模死死锁在 $(4k)^p (3/4)^t$ 以内。

为了在不依赖外部先验的情况下从迭代中抽取出高密子图，作者将经典的 Lovász–Simonovits 曲线改写为基于顶点个数的前缀和 $I_x(m) = \max_{|P| \le m} \sum_{u \in P} x(u)$，并采用 $p = 2+\epsilon > 2$ 的弱-$\ell_p$ 范数来度量质量集中度：

$$
\|x\|_{p,\infty} \coloneq \sup_{s > 0} \frac{I_x(s)}{s^{1-1/p}}, \qquad I_y(m) \le C_p \,\sigma^{2/p} B_\infty^{1-2/p} \|x\|_{p,\infty} m^{1-1/p}, \quad C_p = \frac{p-1}{p-2}.
$$

当 $p=2$ 时，通过分部求和估计前缀和会在二进尺度区间 $[r_0, r_1]$ 上积出 $\int s^{-1} ds = \ln \Delta$ 的对数因子；而取 $p > 2$ 后，被积函数变为 $s^{\tau - 1}$（$\tau = 1/2 - 1/p > 0$），各二进区间的贡献呈几何级数收敛，只留下仅依赖 $p$ 的常数 $C_p$。结合剥离得到的 $B_\infty = 1$ 与 $\sigma$ 的取值，若任意前缀对 $(P_i(x_t), P_m(z))$ 的密度都不超过 $\sigma$，则 $z$ 必满足弱范数收缩界 $\|z\|_{p,\infty} \le K_{t+1}^{1/p}$（偶数步 $K_t = (3/4)^t$，奇数步 $K_t = (a/b)(3/4)^t$）。因此算法只需检查 $\|z\|_{p,\infty} \le K_{t+1}^{1/p}$：一旦超标，取首个越界的最短前缀 $P_m(z)$ 并扫描 $x_t$ 的前缀 $P_i(x_t)$，必然命中一对密度大于 $\sigma$ 的高密前缀；若始终未超标，则偶数步上目标质量与弱范数上界将满足 $1 \le \sum_{u \in S} x_t(u) \le (3/4)^{t/p} k^{1-1/p}$，经过 $O_p(\log_2(2k))$ 步右侧即小于 $1$ 产生矛盾，从而必然在有限步内强制返回常数近似的高密二分图。

### 一个完整示例
假设在含大量伪装边的二分图中存在一个 $k \times k$ 的完全二分图 $(S, T)$（每个顶点额外连有 $D \gg k^2$ 条外部叶节点作为伪装边，图最大度数 $\Delta = k + D$，目标密度 $d(S,T) = k$）。从任意 $v \in S$ 出发，设 $p = 2 + \epsilon$：
1. 在外层枚举到正确猜测 $a = b = 2^{\lfloor\log_2(k/2)\rfloor} \in (k/4, k/2]$ 时，密度阈值 $\sigma = \Theta_\epsilon(k)$，剪枝阈值 $\delta = 1/(4k)$。
2. 第 $t=0$ 步时 $x_0 = \mathbbm{1}_v$，算法只读取 $v$ 的前 $\lceil \sigma^2 \rceil = O_\epsilon(k^2)$ 个邻居。由于 $v$ 的实际度数为 $k + D \gg k^2$，邻接表扫描立刻读满 $\lceil \sigma^2 \rceil$ 个邻居并直接返回以 $v$ 为中心的星图 $(\{v\}, N_v)$，其密度为 $\sqrt{\lceil \sigma^2 \rceil} \ge \sigma = \Omega_\epsilon(k)$，无需触碰其余 $D$ 条伪装边。
3. 若伪装边数较少（例如 $D = k^{1.5} < \sigma^2$），星图本身密度不足 $\sigma$，此时算法读完 $v$ 的完整邻接表并进入 $\mathsf{Peel}$：外部叶节点度数为 $1 \le b/2$，其连边虽被选入但单个叶节点权重仅 $2/b$；随着迭代在 $S$ 与 $T$ 间交替，目标内部因每点至少保留 $3a/4$ 条内部边，加权质量每两步至少乘 $9/4$（剪枝最多丢 $1/2$），而弱-$\ell_p$ 范数每两步至少收缩 $(3/4)^{2/p}$，在至多 $O_\epsilon(\log_2(2k))$ 步内必然触发剥离卡住或前缀扫描越界，输出密度 $\Omega_\epsilon(k)$、规模 $O_\epsilon(k^{2+\epsilon})$ 的子图。

## 实验关键数据

### 主实验
本文为纯理论算法论文，未报告真实数据集上的数值实验；下表汇总了本文与现有局部二分最密子图算法在近似比、输出规模与邻接查询复杂度上的理论主结果对比（针对规模 $\le k$ 的内聚目标 $(S, T)$，最大度数为 $\Delta$）。

| 算法 / 方法 | 近似比 $\alpha$（越小越好） | 输出顶点数上界 | 邻接查询复杂度 | 是否依赖 $\Delta$ 或 $|V|$ |
|------------|---------------------------|--------------|--------------|-------------------------|
| Andersen (2010) | $O\bigl(1 + \log_2(\Delta / d(S,T))\bigr)$ | $O(\Delta k^2)$ | $O(\Delta k^2)$ | 近似比与查询均依赖 $\Delta$ |
| Liu (2026) — 方案 1 | $O\bigl(1 + \log_2(\Delta / d(S,T))\bigr)$ | $O(k^2)$ | — | 近似比依赖 $\Delta$ |
| Liu (2026) — 方案 2 | 依赖 $|V|$ | $O(k^{1+\epsilon})$ | — | 近似比依赖 $|V|$ |
| **本文 $\mathsf{LocalDense}_{2+\epsilon}$（Theorem 1.2）** | **$O(1 + 1/\epsilon)$（常数）** | **$O_\epsilon(k^{2+\epsilon})$** | **$O_\epsilon\bigl(k^{2+\epsilon}\min\{\Delta\log_2^2(2k),\, k^2\}\bigr)$** | **完全独立于 $\Delta$ 与 $|V|$** |
| **本文 $\epsilon = 1/\lceil\log_2(2k)\rceil$（Corollary B.4）** | **$O(\log_2(2k))$** | **$\le 128 k^2$** | **$O\bigl(k^2\min\{\Delta\log_2^2(2k),\, k^2\}\bigr)$** | **完全独立于 $\Delta$ 与 $|V|$** |

### 消融实验
下表从理论组件与下界证明的角度对比了不同范数选择、参数配置以及各类计算模型下的输出规模极限（对应正文的理论分析与 Appendix C、D）。

| 分析维度 / 配置 | 关键结论 / 界 | 说明 |
|----------------|--------------|------|
| 范数选择：$p = 2$（弱-$\ell_2$ / 欧氏范数） | 近似比损失 $\Theta(\log_2 \Delta)$ | Appendix C.3–C.4 构造分块矩阵 $\bar{A}$ 证明 $L_2$ 范数增长抽取的对数损失不可避免 |
| 范数选择：$p = 2+\epsilon > 2$（本文） | 近似比常数 $O(1 + 1/\epsilon)$ | 弱-$\ell_p$ 范数将二进尺度求和变为几何级数，常数因子 $C_p = \frac{p-1}{p-2}$ |
| 去掉顶点剥离（直接用全图邻接矩阵） | 额外损失 $(\Delta/\sqrt{ab})^{(p-2)/2}$ | 列和上界 $B_\infty = \Delta$ 无法消去，密度保证重新依赖最大度数 $\Delta$ |
| 无条件查询下界（Theorem 1.3(i) / D.2） | 输出 $o(k^2)$ 必然失败（概率 $\ge 2/3$） | 只要查询数为 $o(\Delta)$（含仅依赖 $k$ 的算法），在随机隐藏 $K_{k,k}$ 的星图族上无法常数近似 |
| 计算复杂度下界：SPCH（Theorem 1.3(ii) / D.8） | 输出 $o(k^2)$ 不可能 | 假设 Strongish Planted Clique Hypothesis，即使读取全图且耗时 $f(k)|V|^{O(1)}$ 也无法常数近似 |
| 计算复杂度下界：ETH（Theorem D.12） | 输出 $O(k \log_2^c(2+k+\Delta))$ 不可能 | 假设指数时间假说，确定性多项式时间算法无法输出近线性规模的常数近似解 |

### 关键发现
- **弱-$\ell_p$（$p>2$）与顶点剥离缺一不可**：仅改用前缀扫描但保留 $p=2$ 仍会因二进尺度的调和级数累积而残留 $\log \Delta$ 损失（Appendix C.4 甚至给出了紧的加权矩阵反例）；仅换成 $p>2$ 但不做顶点剥离则会因列和 $B_\infty = \Delta$ 引入多项式级的 $\Delta$ 依赖。两者配合才同时实现“无对数损失”与“无度数依赖”。
- **$k^2$ 输出规模阈值具有本质必然性**：由于问题要求的是“近似”而非“恢复”，一个含 $k^2$ 个叶节点的星图本身密度就等于 $k$（与 $k \times k$ 完全二分图持平），而 $o(k^2)$ 个叶节点的星图密度仅为 $o(k)$。本文通过随机星图嵌入与二分双覆盖（bipartite double cover）下的 Densest $k$-Subgraph 归约，证明无论在查询受限还是 SPCH 下的时间受限模型中，$o(k^2)$ 输出规模都无法维持常数近似，因此本文的 $O_\epsilon(k^{2+\epsilon})$ 输出规模在 $k^\epsilon$ 因子内已是最优。
- **极强的局部半径与通用性**：返回的所有顶点距离种子节点 $v$ 的图距离均不超过 $O_\epsilon(\log_2(2k))$（Lemma B.3）；即便目标 $(S, T)$ 不满足内聚条件，Corollary A.2 也保证存在包含至少一半边数的子集 $(S', T')$，从其中任意顶点出发仍可获得 $\frac{\sqrt{3}}{32\sqrt{\mathrm{e}}}\frac{\epsilon}{1+\epsilon} d(S,T)$ 的常数近似。

## 亮点与洞察
- **用弱-$\ell_p$ 范数重构 Lovász–Simonovits 曲线**：将经典的马尔可夫链混合分析工具从体积电导率推广到二分密度，并敏锐地利用 Lorentz 空间 $\ell_{p,\infty}$（$p>2$）把 $p=2$ 处发散的 $\int s^{-1}ds$ 变成收敛的 $\int s^{\tau-1}ds$，一举抹平了困扰局部最密子图十余年的对数因子。
- **非对称顶点剥离的双赢机制**：不同于全局剥离只为找核心，本文在每次局部迭代的邻域子图上做“对侧选边、本侧弃边”的非对称剥离——剥离卡住直接交出高密子图，剥离完成则免费送出一个列和为 $1$ 且保住 $3/4$ 目标内部边的转移矩阵，极其干净地切断了外部伪装边的影响。
- **上下界高度匹配的理论闭环**：作者不仅给出了 $O_\epsilon(k^{2+\epsilon})$ 的上界，还用两种完全不同的下界技术（信息论上的随机星图隐藏 $K_{k,k}$，以及计算复杂度上基于 SPCH 的 Densest $k$-Subgraph 归约）共同钉死了 $k^2$ 的输出规模门槛，解释了为什么不可能将输出压缩到 $O(k)$。
- **可迁移的设计思路**：这种“局部邻域非对称剥离压低列和 + 弱-$\ell_p$ 前缀扫描”的范式可直接启发其他对外部噪音/伪装边免疫的局部图挖掘任务（如局部高密超图、加权二分图或属性图中的抗伪装异常检测）。

## 局限与展望
- **输出规模的 $k^\epsilon$ 间隙尚未闭合**：当要求严格常数近似时，本文输出规模为 $O_\epsilon(k^{2+\epsilon})$；若想压到严格二次的 $O(k^2)$（Corollary B.4），近似比会退化到 $O(\log_2(2k))$。能否同时实现常数因子近似与严格 $O(k^2)$ 的输出规模仍是本文留下的核心开放问题。
- **查询复杂度与常数因子偏大**：算法需要枚举 $(1+\lfloor\log_2 k\rfloor)^2$ 对度数猜测，且最坏查询复杂度为 $O_\epsilon(k^{4+\epsilon})$，同时近似比常数 $\frac{\sqrt{3}}{16\sqrt{\mathrm{e}}}\frac{\epsilon}{1+\epsilon}$ 在 $\epsilon$ 较小时数值较小，距离工程级大规模实时图的直接部署还有一定优化空间。
- **仅保证密度近似，不保证与目标重叠**：在有大量高密星图存在的图中，算法可能直接返回包含种子节点的高密星图而非真正的目标 $(S, T)$；如何在合理结构假设下保证返回子图与真实目标有显著交集（如电导率场景下的局部聚类结果），仍待后续研究。
- **缺乏实证评估**：全文为纯理论分析，未来可在真实反欺诈或推荐交互图上检验非对称剥离加弱-$\ell_p$ 前缀扫描在常数优化后的实际运行速度与抗伪装效果。

## 相关工作与启发
- **vs Andersen (2010)**：Andersen 同样采用剪枝幂迭代来解决局部二分最密子图问题，但使用 $L_2$ 范数增长与二进水平集，导致近似比含 $O(\log_2(\Delta/d(S,T)))$ 且查询复杂度为 $O(\Delta k^2)$；本文通过非对称剥离和弱-$\ell_p$ 前缀扫描完全消除了对 $\Delta$ 的依赖，获得常数近似比与 $O_\epsilon(k^{4+\epsilon})$ 查询复杂度。
- **vs Liu (2026)**：Liu 基于谱分析、度数排序与优超（majorization）改进了输出规模至 $O(k^2)$（保留 Andersen 的 $\log \Delta$ 近似比）或 $O(k^{1+\epsilon})$（近似比依赖 $|V|$）；本文与之形成互补，在允许 $O_\epsilon(k^{2+\epsilon})$ 输出规模时实现了独立于 $\Delta$ 和 $|V|$ 的常数近似，并当取 $\epsilon = 1/\lceil\log_2(2k)\rceil$ 时以 $O(k^2)$ 输出给出仅依赖 $k$ 的 $O(\log_2(2k))$ 近似。
- **vs Spielman & Teng (2013) / Andersen et al. (2006)（局部图划分）**：经典 Nibble 和 Personalized PageRank 利用 Lovász–Simonovits 曲线寻找低电导率簇，但在面对高伪装边（电导率趋近 $1$）的密集二分团时会迅速扩散逃逸；本文改用顶点数前缀和与抗外部连边的密度目标，成功将该分析框架迁移到高电导率密集子图场景。
- **vs Qin et al. (2015) / Dai et al. (2022) / Hooi et al. (2017)**：这些工作从实用角度研究局部最密子图（LDS）、锚定最密子图（ADS）或抗伪装欺诈检测（Fraudar），但算法要么需要遍历全图，要么依赖特定惩罚参数才具局部性；本文提供了严格的、查询次数完全独立于 $|V|$ 和 $\Delta$ 的理论局部保证。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次攻克局部二分最密子图近似比对最大度数 $\Delta$ 的依赖难题，弱-$\ell_p$ Lovász–Simonovits 曲线与非对称剥离的结合极具创造力。
- 实验充分度: ⭐⭐⭐☆☆ 纯理论论文无实证实验，但理论证明完备，包含了紧的反例构造、无条件查询下界以及 SPCH/ETH 下的计算下界。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、直觉与形式化证明衔接流畅，主文与附录结构严谨、推导自洽。
- 价值: ⭐⭐⭐⭐⭐ 解决了自 Andersen (2010) 以来悬而未决的开放问题，建立了局部高密子图近似在输出规模与查询复杂度上的新理论基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture](constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture.md)
- [\[ICML 2026\] An Approximation Algorithm for Graph Label Selection](../../ICML2026/graph_learning/an_approximation_algorithm_for_graph_label_selection.md)
- [\[ICML 2025\] Balancing Efficiency and Expressiveness: Subgraph GNNs with Walk-Based Centrality](../../ICML2025/graph_learning/balancing_efficiency_and_expressiveness_subgraph_gnns_with_walk-based_centrality.md)
- [\[ICLR 2026\] LEAP: Local ECT-Based Learnable Positional Encodings for Graphs](../../ICLR2026/graph_learning/leap_local_ect-based_learnable_positional_encodings_for_graphs.md)
- [\[ICLR 2026\] Diverse and Sparse Mixture-of-Experts for Causal Subgraph–Based Out-of-Distribution Graph Learning](../../ICLR2026/graph_learning/diverse_and_sparse_mixture-of-experts_for_causal_subgraphbased_out-of-distributi.md)

</div>

<!-- RELATED:END -->
