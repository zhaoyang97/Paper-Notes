---
title: >-
  [论文解读] Dirichlet Follow-the-Leader Closes the Gap in Simultaneous Multiclass U-Calibration
description: >-
  [ICLR 2027][学习理论][U-校准] 本文提出仅需一行采样规则的无参在线预测算法 Dirichlet Follow-the-Leader（每轮按历史类别计数从活跃单纯形面上的 Dirichlet 分布独立抽样），在多分类伪 U-校准中同时达到对所有有界恰当损失的最优 $4\sqrt{S_T T}\le 4\sqrt{KT}$ 遗憾与对所有 $\beta$-光滑恰当损失的最优 $\frac{5}{2}\beta(1+\log T)$ 遗憾，彻底消除了此前方法遗留的类别维度 $K$ 间隙。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "U-校准"
  - "在线学习"
  - "恰当评分规则"
  - "Dirichlet 扰动"
  - "Follow-the-Leader"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Dirichlet Follow-the-Leader Closes the Gap in Simultaneous Multiclass U-Calibration

**会议**: ICLR 2027  
**arXiv**: [2608.06656](https://arxiv.org/abs/2608.06656)  
**OpenReview**: [https://openreview.net/forum?id=Nw2Ay81op4](https://openreview.net/forum?id=Nw2Ay81op4)  
**领域**: 学习理论  
**关键词**: U-校准, 在线学习, 恰当评分规则, Dirichlet 扰动, Follow-the-Leader  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/](https://papernotes.org/ICLR2027/learning_theory/dirichlet_follow-the-leader_closes_the_gap_in_simultaneous_multiclass_u-calibrat/)  

## 一句话总结
本文提出仅需一行采样规则的无参在线预测算法 Dirichlet Follow-the-Leader（每轮按历史类别计数从活跃单纯形面上的 Dirichlet 分布独立抽样），在多分类伪 U-校准中同时达到对所有有界恰当损失的最优 $4\sqrt{S_T T}\le 4\sqrt{KT}$ 遗憾与对所有 $\beta$-光滑恰当损失的最优 $\frac{5}{2}\beta(1+\log T)$ 遗憾，彻底消除了此前方法遗留的类别维度 $K$ 间隙。

## 研究背景与动机
在在线概率预测中，预测器输出的类别概率分布往往会被下游效用函数未知的决策者消费。恰当损失（proper loss）刻画了这类场景：只要真实分布与预测一致，期望损失便达到最小。U-校准（U-calibration）要求单一预测序列在**所有**有界恰当损失下同时保持低遗憾，这远比针对单一固定评分规则（如 Brier 分数）做优化困难得多。在 $K$ 分类设置下，Luo et al. (2024) 证明了最坏情况伪 U-校准（pseudo-U-calibration，即 $\sup_\ell \mathbb{E}\operatorname{Reg}_\ell$）的最优速率为 $\Theta(\sqrt{KT})$，但其最优扰动领跑者算法无法自适应到更易学习的损失上——即便在简单的平方损失上也可能承受 $\Omega(\sqrt{T})$ 遗憾，而朴素跟随领跑者（FTL）本可实现 $O(\log T)$ 对数遗憾。

这一矛盾并非信息论层面的必然权衡。Frongillo et al. (2026) 最近通过构造精心设计的自协调（self-concordant）预测空间扰动，首次证明了在光滑恰当损失上取得对数遗憾的同时，仍可在所有有界恰当损失上保持次线性遗憾。然而，他们的上界在类别数 $K$ 上留下了两处耦合的维度间隙：一般恰当损失的最坏速率仅为 $\widetilde{O}(K^{5/4}\sqrt{T})$ 而非最优的 $O(\sqrt{KT})$，且 $\beta$-光滑损失的对数遗憾额外附带了 $O(\beta\sqrt{K}\log K)$ 的维度惩罚项。因此，是否存在单一算法能够同时在两类损失上消除维度间隙、达到极小极大最优，成为该方向悬而未决的核心问题。

本文发现，此前观察到的权衡根源于扰动几何结构的选择，而非问题本身的复杂度。与其构造复杂的自协调正则与优化预言机，不如直接利用经典的贝叶斯自助法（Bayesian bootstrap）对历史经验计数施加 Dirichlet 随机扰动。**核心 idea：每轮在已观测类别张成的活跃单纯形面上独立采样 $P_t \sim \operatorname{Dir}(c_{t-1})$，借助对任意恰当损失均成立的“计数删除恒等式”令扰动领跑项精确伸缩为非正的 Jensen 间隙，再由单计数似然比控制非光滑损失稳定性、由零均值 $O(1/t)$ 协方差自动适配光滑损失，从而在无时间视野与超参依赖下同时闭合两处维度间隙。**

## 方法详解

### 整体框架
问题设定为 $T$ 轮 $K$ 分类在线预测：每轮 $t$ 预测器输出单纯形 $\Delta_K$ 上的（可随机化）预测 $P_t$，随后观测真实标签 $y_t \in \{e_1,\dots,e_K\}$ 并累记类别计数向量 $c_t = \sum_{s\le t} y_s$。对取值在 $[-1,1]$ 的有界恰当损失类 $\mathcal{L}$，记事后经验分布 $q_T = c_T/T$ 及其凹贝叶斯风险 $f(p)=\sum_i p_i \ell(p, e_i)$，期望遗憾定义为 $\operatorname{Reg}_\ell(T) = \mathbb{E}\sum_{t=1}^T \ell(P_t, y_t) - T f(q_T)$，伪 U-校准误差为 $\operatorname{PUCal}_T = \sup_{\ell\in\mathcal{L}} \operatorname{Reg}_\ell(T)$。

本文提出的 Algorithm 1（Dirichlet Follow-the-Leader）极为简洁：第 1 轮输出均匀分布 $P_1=(1/K,\dots,1/K)$；从 $t \ge 2$ 开始，仅在已出现类别的活跃支撑集 $A=\{i: c_{t-1,i}>0\}$ 上独立抽取 $G_i \sim \mathrm{Gamma}(c_{t-1,i}, 1)$ 并归一化得到 $P_t \sim \operatorname{Dir}(c_{t-1})$，未出现类别坐标置零。整个算法无需预设时间视野 $T$、光滑系数 $\beta$、学习率或任何优化求解器，且由于每轮使用新鲜独立随机数，该分析可通过条件期望直接推广至非预见性自适应对手（Appendix A）。整个理论证明围绕“活跃面抽样 → 计数删除恒等式伸缩 → 单计数总变差稳定性 → 中心化方差与单侧光滑 FTL 适配”四个核心构件展开。

### 关键设计

**1. 活跃面 Dirichlet 采样：无参且自适应支撑集的贝叶斯自助预测器**

若对未观测类别施加固定先验伪计数（如统一加 $\alpha_0>0$），在 $K$ 远大于实际出现类别数 $S_T$ 时不仅会引入多余维度开销，还会破坏后续计数删除恒等式在边界上的精确缩放。本文直接将 $\operatorname{Dir}(c_{t-1})$ 限制在已观测类别张成的活跃面 $\Delta_A$ 上，等价于对历史观测赋予独立指数/Gamma 权重后求加权经验分布（即 Rubin 的新鲜贝叶斯自助法）。

这一设计带来了两项直接收益：一方面，计算开销仅随已观测类别数 $S_T$ 增长，且最终最坏遗憾界自动细化为实例依赖的 $4\sqrt{S_T T} \le 4\sqrt{\min\{K,T\}T}$；另一方面，每轮独立重采样使算法满足扰动领跑者（FTPL）对抗自适应对手的标准归约条件——只要对手不能在选定 $y_t$ 前窥视当轮新鲜随机性 $P_t$，所有单步条件期望界仍沿实现路径逐轮成立。

**2. 计数删除恒等式：令任意恰当损失的“事后扰动领跑项”精确消去**

在经典 FTPL 分析中，引入“幽灵预测” $Q_{t+1} \sim \operatorname{Dir}(c_t)$ 可把遗憾拆为稳定性项 $\sum_{t=1}^T \mathbb{E}[\ell(P_t, y_t) - \ell(Q_{t+1}, y_t)]$ 与事后领跑项 $\sum_{t=1}^T \mathbb{E}\ell(Q_{t+1}, y_t) - T f(q_T)$。难点在于，有界恰当损失既可以不可微（如多面体或 V 型损失），也可以在决策边界处发生跳跃不连续，常规梯度势函数难以处理。本文证明了适用于**一切**有界恰当损失的精确恒等式（Lemma 2）：设 $F(\alpha) = \mathbb{E}_{P\sim\operatorname{Dir}(\alpha)} f(P)$ 且 $n = \sum_i \alpha_i$，对任意满足 $\alpha_j \ge 1$ 的类别 $j$，有

$$\mathbb{E}_{P\sim\operatorname{Dir}(\alpha)} \ell(P, e_j) = n F(\alpha) - (n-1) F(\alpha - e_j).$$

该恒等式的证明区分了两种情形：当 $\alpha_j > 1$ 时，利用凹函数 $f$ 几乎处处可微与恰当性给出的超梯度表示 $\ell(p,e_j)=f(p)+D_{e_j-p}f(p)$，在活跃面上沿向量场 $v(p)=e_j-p$ 做分部积分（对不可微 $f$ 则如 Appendix B 所示先用光滑磨光核卷积再取极限），由于边界通量在 $p_i=0$ 与 $p_j=0$ 处恰好抵消，便由 Dirichlet 归一化常数比值得到右式。当出现边界奇异情形 $\alpha_j = 1$（删除该计数后活跃面降维）时，作者对 $\alpha+\varepsilon e_j$ 应用已证结论并令 $\varepsilon \downarrow 0$：左侧分布按总变差（TV）收敛，足以承载可能不连续的有界损失 $\ell(\cdot, e_j)$；右侧删除一次计数后的分布弱收敛到低维面，而 $f$ 的 $\ell_1$-Lipschitz 连续性保证期望收敛。代入 $Q_{t+1}\sim\operatorname{Dir}(c_t)$ 后，事后领跑项直接裂项相消为 $T(F(c_T) - f(q_T))$，又因 $\mathbb{E}Q_{T+1}=q_T$ 且 $f$ 为凹函数，由 Jensen 不等式立得该项 $\le 0$，无需任何额外路径长度惩罚。

**3. 单计数总变差稳定性：按类独立缩放并闭合 $\sqrt{KT}$ 维度间隙**

在事后领跑项消去后，最坏遗憾完全取决于相邻两轮分布 $\operatorname{Dir}(c_{t-1})$ 与 $\operatorname{Dir}(c_t)$ 的总变差距离。自协调扰动之所以留下 $K^{5/4}$ 间隙，是因为其全局扰动尺度无法精细适配单个类别的历史频次。本文指出（Lemma 3），当类别 $j$ 已出现 $m>0$ 次、总计数为 $n$ 时，增加一次类别 $j$ 观测所对应的似然比竟只是该坐标的线性函数 $\frac{d\operatorname{Dir}(c+e_j)}{d\operatorname{Dir}(c)}(p) = \frac{n p_j}{m}$。

借助这一极简似然比与 Beta 边缘方差，直接应用 Cauchy–Schwarz 即可得到完全不依赖总维度 $K$ 的单类稳定性上界：

$$\operatorname{TV}(\operatorname{Dir}(c), \operatorname{Dir}(c+e_j)) \le \frac{1}{2}\sqrt{\frac{n-m}{m(n+1)}} \le \frac{1}{2\sqrt{m}}.$$

（当 $b=n-m>0$ 时作者还给出了闭式精确值 $\frac{(m/n)^m(1-m/n)^b}{mB(m,b)}$。）由此，对已出现过的类别，损失取值在 $[-1,1]$ 内时每步稳定性至多为 $2\operatorname{TV}\le 1/\sqrt{m}$；对每个类别的首次出现则直接用平凡上界 $2$。将每类 $i$ 的 $N_i$ 次出现分别求和并对 $S_T$ 个活跃类别应用 Cauchy–Schwarz，得到 $\operatorname{Reg}_\ell(T) \le 2S_T + 2\sum_{i:N_i>0}\sqrt{N_i} \le 4\sqrt{S_T T} \le 4\sqrt{KT}$，从而在任意有界恰当损失上达到极小极大最优速率。

**4. 中心化方差与单侧光滑 FTL 分析：零额外维度代价的 $O(\beta\log T)$ 自适应**

同一分布为何还能无损适配光滑损失？关键在于 Dirichlet 采样的前二阶矩天然匹配经验 FTL：对所有 $t \ge 2$，均值精确等于经验频率 $\mathbb{E}P_t = q_{t-1}$，且均方偏离满足 $\mathbb{E}\|P_t - q_{t-1}\|_2^2 = \frac{1-\|q_{t-1}\|_2^2}{t} \le \frac{1}{t}$（协方差矩阵为 $\frac{\operatorname{diag}(q_{t-1})-q_{t-1}q_{t-1}^\top}{t}$）。在 Frongillo et al. (2026) 采用的单侧 $\beta$-光滑定义 $\ell(q,y)-\ell(p,y)\le \langle \nabla_p\ell(p,y), q-p\rangle + \frac{\beta}{2}\|q-p\|_2^2$ 下，对 $P_t$ 取期望时中心化直接消去了一阶梯度项，使相对 FTL 的扰动代价每轮仅为 $\frac{\beta}{2t}$，累和至多 $\frac{\beta}{2}(H_T-1)$。

为避免暗中假设“单侧光滑推出双侧梯度 Lipschitz”，本文在 Lemma 4 中给出了一段精炼的纯单侧光滑 FTL 遗憾证明：利用恰当性与边界可微性证明 $\ell(\cdot,e_j)$ 在顶点 $e_j$ 处沿所有切方向导数为零，再沿 $q_{t-1}$ 到 $e_j$ 的线段利用 $\beta$-半凹性积分，证明每轮 FTL 步长代价 $\ell(q_{t-1},e_j)-\ell(q_t,e_j)\le \frac{2\beta}{t}$。结合标准事后领跑不等式即得 FTL 遗憾 $\le 2\beta H_T$，与扰动代价相加便给出无任何 $K$ 依赖的 $\frac{5}{2}\beta H_T \le \frac{5}{2}\beta(1+\log T)$ 上界。

## 实验关键数据

本文为纯理论研究，未包含大规模真实数据集上的实证评测；下文表格汇总了主定理与现有方法的理论速率对比，以及不同理论机制/场景下的拆解与 Appendix C 数值核验结果。

### 主实验

| 算法 / 下界 | 最坏有界恰当损失 ($\operatorname{PUCal}_T$) | $\beta$-光滑恰当损失遗憾 | 额外假设 / 参数依赖 |
|---|---|---|---|
| **Dirichlet FTL（本文）** | **$4\sqrt{S_T T} \le 4\sqrt{\min\{K,T\}T}$** | **$\frac{5}{2}\beta H_T \le \frac{5}{2}\beta(1+\log T)$** | 无视野、无 $\beta$、无学习率、无优化预言机 |
| 自协调扰动 (Frongillo et al., 2026) | $\widetilde{O}(K^{5/4}\sqrt{T})$ | $O(\beta\log T + \beta\sqrt{K}\log K)$ | 需自协调扰动设计；另支持 log-barrier 光滑损失 |
| 最优伪 U-校准 (Luo et al., 2024) | $\Theta(\sqrt{KT})$ | $\Omega(\sqrt{T})$（无法自适应） | 针对最坏情形设计，不适配光滑损失 |
| 经验 FTL（基线） | $\Omega(T)$（非光滑损失失效） | $\le 2\beta H_T$（本文 Lemma 4 显式界） | 无随机扰动，对 V 型等不连续损失脆弱 |
| 信息论下界 (Luo et al., 2024 等) | $\Omega(\sqrt{KT})$（$K\le T$，多分类 V 型损失） | $\Omega(\log T)$（平方损失） | 对应两类损失的非平凡极小极大下界 |

### 消融实验

| 理论构件 / 检验场景 | 对应上界或结论 | 说明 |
|---|---|---|
| 事后扰动领跑项（Lemma 2） | $T(F(c_T)-f(q_T)) \le 0$ | 计数删除恒等式使其精确伸缩并由凹性消去 |
| 单计数稳定性（Lemma 3） | $\operatorname{TV} \le \frac{1}{2\sqrt{m}}$，汇总 $\le 4\sqrt{S_T T}$ | 首次出现贡献 $2S_T$，后续按类累加 $2\sum\sqrt{N_i}$ |
| 中心化扰动代价（Eq. 9） | $\sum_{t=2}^T \frac{\beta}{2t} = \frac{\beta}{2}(H_T-1)$ | $\mathbb{E}P_t=q_{t-1}$ 消去一阶项，方差 $\le 1/t$ |
| 单侧光滑 FTL 项（Lemma 4） | $\le 2\beta H_T$ | 仅依赖单侧光滑定义，不依赖梯度 Lipschitz |
| 自适应对手扩展（Appendix A） | 与 oblivious 情形同阶同常数 | 仅需每轮独立新鲜抽样，对手非预见性 |
| 数值健全性核验（Appendix C） | 恒等式与 TV 界全部吻合 | 检验 Brier/球面/二元 V 型/多面体损失及 $T\le 8$ 二元穷举 |

### 关键发现
- **计数删除恒等式是连接非光滑与光滑分析的枢纽**：正是它把原本需要复杂路径长度分析的扰动领跑项直接化简为非正的 Jensen 间隙，从而让两个极其朴素的局部几何性质（单计数 TV 与中心化方差）直接主导全局遗憾。
- **实例依赖的支撑集自适应免费获得**：将 Dirichlet 分布限定在活跃面而非全单纯形上，使一般恰当损失上界自然收紧为 $4\sqrt{S_T T}$，在类别总数 $K$ 极大但实际活跃类别 $S_T \ll K$ 时优势显著。
- **常数极小且零调参**：两项上界的显式常数分别为 $4$ 与 $5/2$，且算法本身不包含任何待调超参数、时间视野 $T$ 或光滑参数 $\beta$，这在同时最优在线学习算法中非常罕见。

## 亮点与洞察
- **极简算法解决前沿难题**：全篇算法仅有一行核心操作 $P_t \sim \operatorname{Dir}(c_{t-1})$，直接复用了 1981 年 Rubin 提出的贝叶斯自助法，却一次性关闭了 2026 年最新自协调扰动方法遗留的 $K^{3/4}$ 与 $\sqrt{K}\log K$ 两处维度间隙。
- **TV 收敛与弱收敛的精细区分**：在证明计数删除恒等式的边界奇异情形 $\alpha_j=1$ 时，作者敏锐地指出左侧恰当损失可能存在跳跃不连续，必须依赖总变差收敛，而右侧贝叶斯风险天然具有 $\ell_1$-Lipschitz 连续性，只需弱收敛即可，使证明严密覆盖所有不可微与不连续恰当损失。
- **对广义在线预测的启发**：当面临“需同时适配非光滑最坏情形与光滑良性情形”的单纯形预测问题时，按历史计数自适应缩放的乘性/Dirichlet 扰动比各向同性或全局自协调加性扰动更贴合单纯形边界几何，这一思路值得迁移到多类校准、swap regret 等相关问题中探索。

## 局限与展望
- **仅保证伪 U-校准而非强 U-校准**：本文控制的是 $\sup_{\ell\in\mathcal{L}} \mathbb{E}\operatorname{Reg}_\ell$（即先取期望再对损失取上确界），而非把上确界移入期望内部的真实 U-校准 $\mathbb{E}\sup_{\ell\in\mathcal{L}} \operatorname{Reg}_\ell$；后者涉及无穷损失类的一致收敛与复杂度控制，需要不同的高概率或覆盖论证。
- **尚未覆盖对数障碍光滑（log-barrier-smooth）损失**：作者坦承本文未处理相对对数障碍光滑的更宽损失类（Frongillo et al., 2026 的自协调框架覆盖了该类），因为 Dirichlet 分布的欧氏协方差未必与对数障碍几何匹配。
- **纯理论工作与有限数值验证**：论文目前仅在 Appendix C 中对若干典型损失和 $T\le 8$ 的二元序列做了脚本核验，未来可进一步研究高概率界、对数损失（无界恰当损失）下的表现，以及在真实多分类在线决策任务中与自协调扰动的实证对比。

## 相关工作与启发
- **vs Frongillo et al. (2026)**：他们用自协调预测空间扰动首次实现同时适配，并覆盖 log-barrier 光滑损失，但在有界恰当损失与欧氏 $\beta$-光滑损失上遗留了 $\widetilde{O}(K^{5/4}\sqrt{T})$ 与额外 $O(\beta\sqrt{K}\log K)$ 的维度间隙；本文用更简单的无参 Dirichlet 采样彻底消除了这两处间隙，代价是暂未覆盖 log-barrier 光滑子类。
- **vs Luo et al. (2024)**：他们确立了多分类伪 U-校准的最优 $\Theta(\sqrt{KT})$ 速率与 V 型损失下界，但其最坏情况最优算法在光滑损失上可能退化至 $\Omega(\sqrt{T})$；本文在保持最优 $4\sqrt{KT}$（甚至 $4\sqrt{S_T T}$）最坏界的同时，自动获得了 $O(\beta\log T)$ 的光滑自适应能力。
- **vs 经典贝叶斯自助法与后验采样（Rubin, 1981; Lyddon et al., 2019; Watanabe et al., 2013）**：Dirichlet 随机加权与零先验后验采样在统计推断和通用编码（对数损失）中早已经典，但既往工作未建立针对未知对抗性恰当损失的一致遗憾分析；本文的新贡献在于面向任意恰当损失的计数删除恒等式及其同时最优遗憾框架。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用一行经典 Dirichlet 采样配以全新的计数删除恒等式，干净利落地解决了同时多分类 U-校准的维度间隙问题。
- 实验充分度: ⭐⭐⭐ 作为纯理论论文，定理证明严密完整并附带 Appendix C 数值脚本核验，但缺乏真实或合成大规模在线实证对比。
- 写作质量: ⭐⭐⭐⭐⭐ 篇幅极度精炼、直奔主题，核心引理与边界细节交代清晰无冗余。
- 价值: ⭐⭐⭐⭐⭐ 不仅给出了极小极大最优且零超参的实用基准算法，也揭示了单纯形扰动几何匹配非光滑与光滑双体制的深刻机制。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Smooth Calibration Error: Uniform Convergence and Functional Gradient Analysis](../../ICLR2026/learning_theory/smooth_calibration_error_uniform_convergence_and_functional_gradient_analysis.md)
- [\[ICLR 2026\] Practical Estimation of the Optimal Classification Error with Soft Labels and Calibration](../../ICLR2026/learning_theory/practical_estimation_of_the_optimal_classification_error_with_soft_labels_and_ca.md)
- [\[ICLR 2026\] Trained on Tokens, Calibrated on Concepts: The Emergence of Semantic Calibration in LLMs](../../ICLR2026/learning_theory/trained_on_tokens_calibrated_on_concepts_the_emergence_of_semantic_calibration_i.md)
- [\[ICLR 2026\] Theoretical Modeling of Large Language Model Self-Improvement Training Dynamics Through Solver-Verifier Gap](../../ICLR2026/learning_theory/theoretical_modeling_of_large_language_model_self-improvement_training_dynamics_.md)
- [\[ICLR 2026\] Dimension-Free Decision Calibration for Nonlinear Loss Functions](../../ICLR2026/learning_theory/dimension-free_decision_calibration_for_nonlinear_loss_functions.md)

</div>

<!-- RELATED:END -->
