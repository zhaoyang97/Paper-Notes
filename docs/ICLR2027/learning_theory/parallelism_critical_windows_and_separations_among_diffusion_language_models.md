---
title: >-
  [论文解读] Parallelism, critical windows, and separations among diffusion language models
description: >-
  [ICLR 2027][学习理论][扩散语言模型] 本文在分数预言机（score oracle）查询复杂度框架下证明：均匀扩散与高斯扩散同样能达到与分布对偶总相关（DTC）成正比的少步采样复杂度，且在随机经验测度族上以 $\widetilde{\Theta}(\sqrt{d})$ 步严格分离于掩码扩散的 $\widetilde{\Omega}(d)$ 下界，揭示了决定并行能力差异的本质机制是临界窗口宽度而非“不可反悔的 token 承诺”。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "扩散语言模型"
  - "并行采样"
  - "对偶总相关"
  - "临界窗口"
  - "查询复杂度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/parallelism_critical_windows_and_separations_among_diffusion_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/parallelism_critical_windows_and_separations_among_diffusion_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Parallelism, critical windows, and separations among diffusion language models

**会议**: ICLR 2027  
**arXiv**: [2609.20539](https://arxiv.org/abs/2609.20539)  
**OpenReview**: [https://openreview.net/forum?id=oH5aAnTAvR](https://openreview.net/forum?id=oH5aAnTAvR)  
**领域**: 学习理论  
**关键词**: 扩散语言模型, 并行采样, 对偶总相关, 临界窗口, 查询复杂度  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/parallelism_critical_windows_and_separations_among_diffusion_language_models/](https://papernotes.org/ICLR2027/learning_theory/parallelism_critical_windows_and_separations_among_diffusion_language_models/)  

## 一句话总结
本文在分数预言机（score oracle）查询复杂度框架下证明：均匀扩散与高斯扩散同样能达到与分布对偶总相关（DTC）成正比的少步采样复杂度，且在随机经验测度族上以 $\widetilde{\Theta}(\sqrt{d})$ 步严格分离于掩码扩散的 $\widetilde{\Omega}(d)$ 下界，揭示了决定并行能力差异的本质机制是临界窗口宽度而非“不可反悔的 token 承诺”。

## 研究背景与动机
扩散大语言模型（dLLM）之所以被视作自回归大语言模型（LLM）的有力替代方案，核心卖点在于少步并行生成：自回归模型生成长度为 $d$ 的序列必须逐词元前向传播 $d$ 次，而扩散模型理论上可以在 $o(d)$ 次前向传播内并行解噪整段序列。然而，扩散语言模型并非单一范式，主流路线围绕不同的前向加噪过程分化为三支——基于独立擦除的掩码扩散（masked diffusion）、基于随机替换词元的均匀扩散（uniform diffusion），以及在连续嵌入空间执行布朗运动的高斯扩散（Gaussian diffusion）。实践界长期流行一种直觉：掩码扩散在离散解码步中必须直接锁定词元取值，若并行提交多个词元时出错则无法在后续步骤修改，因此更难实现高并行度；相反，均匀扩散与高斯扩散允许逐步修正状态，被普遍认为更适合少步生成。

尽管经验观察和启发式解释层出不穷，理论层面的理解却严重失衡。近期一系列理论工作（如 Chen et al., 2025; Lavenant & Zanella, 2025）已经证明，只要配合恰当的推理步长调度，掩码扩散的采样步数只需随数据分布的内在复杂度指标——对偶总相关 $\mathsf{DTC}(q)$——线性增长，而无需随序列长度 $d$ 线性增长。相比之下，均匀扩散与高斯扩散能否同样自适应于 $\mathsf{DTC}(q)$，以及三种主流加噪过程在并行采样能力上究竟是否存在严格的理论分离，此前均悬而未决。

本文选择在统一的“近似分数预言机查询”模型下对这三种范式展开细粒度对比：单次模型前向传播等价于在任意选定噪声水平与状态上查询一次近似分数（即各坐标的后验边缘分布）。**核心 idea：先借助单坐标逆向数据处理不等式（reverse DPI）和望远镜求和证明均匀扩散与高斯扩散均能匹配掩码扩散的 $\widetilde{O}(\mathsf{DTC}(q)/\varepsilon)$ 复杂度，再在布尔超立方体随机经验测度族上通过“临界窗口宽度”差异证明均匀/高斯扩散仅需 $\widetilde{\Theta}(\sqrt{d})$ 次查询，而掩码扩散存在近似分数预言机迫使任何采样器付出 $\widetilde{\Omega}(d)$ 次查询。**

## 方法详解

### 整体框架
本文的理论框架由前后承接的两大部分组成，均以“近似分数预言机查询次数”作为并行生成步数的统一衡量标准。第一部分面向任意有限字母表 $\Sigma^d$ 上的离散分布 $q$，考察均匀扩散（连续时间马尔可夫链半群 $K_t^{\sf U}$）与高斯扩散（对 one-hot 编码施加 Ornstein–Uhlenbeck 过程并作加性噪声重参数化 $Z_u = X_0 + B_u$）在一步并行解码中的离散化误差与分数估计误差。作者绕开了掩码扩散文献中依赖精确误差闭式刻画的路线，改为证明单步丢弃坐标间条件相关性所引入的条件总相关 $\mathsf{TC}(X_s \mid X_t)$ 可被该步内对偶总相关 $\mathsf{DTC}$ 的下降量控制，从而设计非均匀时间网格使误差望远镜式抵消，得到 $\widetilde{O}(\mathsf{DTC}(q)/\varepsilon)$ 的查询上界。

第二部分转向布尔超立方体 $\{\pm 1\}^d$ 上的随机经验测度族 $q^{\mathcal{C}} = \mathrm{Unif}(\mathcal{C})$，其中码本 $\mathcal{C}$ 由 $M = \lceil e^{\kappa d}\rceil$ 个均匀随机抽取的码字构成，且采样器仅知速率区间 $[\kappa_-, \kappa_+]$ 而不知未知的 $\kappa$ 与 $\mathcal{C}$。对于这一分布族，$\mathsf{DTC}(q^{\mathcal{C}}) = \Theta(d)$，常规的 DTC 自适应界已无法提供次线性步数。作者通过定量刻画三种前向过程在临界噪声水平附近的相变窗口宽度（均匀与高斯扩散为 $O(\sqrt{\log d/d})$，而掩码扩散仅为 $O(\log d/d)$），为均匀与高斯扩散构造了“高噪扫描定位窗口 → 跨窗短区间逆向模拟 → 窗下符号一步解码”的 $\widetilde{O}(\sqrt{d}/\varepsilon^2)$ 查询算法，同时为掩码扩散构造了在窄窗口外几乎恒返回均匀边缘的合法近似预言机，通过耦合论证确立了 $\widetilde{\Omega}(d)$ 的查询下界，从而给出首个严格的 dLLM 并行度分离。

### 关键设计

**1. 逆向数据处理不等式与 DTC 自适应望远镜界：在无闭式误差公式下控制离散化误差**

在并行采样的单步更新（从高噪声 $t$ 到低噪声 $s$）中，按各坐标后验边缘独立采样所产生的 KL 离散化误差恰好等于条件总相关 $\mathsf{TC}(X_s \mid X_t)$。掩码扩散此前依赖信息曲线的精确恒等式直接代入步长调度，但均匀与高斯扩散缺乏此类精确刻画。本文发现，只要在单坐标信道上建立一个“逆向数据处理不等式”（reverse DPI）——即当两个分布只经历微弱加噪时，它们之间的 KL 散度不会收缩得太快——就能把条件互信息 $I((X_s)_{i+1:d}; (X_s)_i \mid X_t)$ 反向上界为噪声更大一侧的互信息 $I((X_s)_{i+1:d}; (X_t)_i \mid (X_t)_{-i})$ 乘以一个仅与步长和噪声水平有关的因子，而后者对所有坐标求和恰好不超过对偶总相关的增量 $\mathsf{DTC}(q_s) - \mathsf{DTC}(q_t)$（Lemma 2.10）。

具体到两种过程，逆向 DPI 的证明路径各有巧思。在均匀扩散中，任何噪声时刻 $s>0$ 下的 Gibbs 边缘分布在每个字母上的概率都天然有下界 $\beta_s = (1-e^{-s})/S$（Proposition 3.3），利用 KL 散度的积分表示即可直接推出单 token 逆向 DPI（Lemma 3.4），进而得到：

$$\mathsf{TC}(X_s \mid X_t) \leqslant \frac{e^{2(t-s)}-1}{1-e^{-s}}\bigl(\mathsf{DTC}(q_s) - \mathsf{DTC}(q_t)\bigr)$$

配合在 $u = e^t - 1$ 坐标系下的几何步长调度，以及将近似分数经 Bregman 投影映射回合法凸集 $\mathcal{S}_{t, y_i}$ 以利用毕达哥拉斯不等式控制分数熵误差，所有步的 $\mathsf{DTC}$ 增量望远镜式抵消，总查询次数收敛到 $O\bigl((1 + \overline{\mathsf{DTC}}/\varepsilon)\log(edS/\varepsilon)\bigr)$（Theorem 3.1）。在高斯扩散中，连续混合高斯分布没有全局概率下界，作者转而在加性噪声参数 $u = e^{2t}-1$ 下结合热方程的 de Bruijn 恒等式（$\partial_u \mathsf{KL} = -\frac{1}{2}\mathsf{FI}$）与相对 Fisher 信息的微分下界 $\partial_u \mathsf{FI} \geqslant -(2/u + 3/u^2)\mathsf{FI}$，通过 Grönwall 不等式证明了高斯混合的逆向 DPI（Lemma 4.3），并选取势函数 $F_{\sf G}(u) = \log u - 3/u$ 作为时钟等距划网格，再以单纯形欧氏投影与最终软解码（$Q_{u_0}$）控制误差，同样达到 $O\bigl((1 + \overline{\mathsf{DTC}}/\varepsilon)\log(edS/\varepsilon)\bigr)$ 查询复杂度（Theorem 4.1）。

**2. 随机经验测度的临界窗口刻画：揭示决定并行度分离的相变宽度差异**

为了检验三种范式是否超越 DTC 界并产生本质分化，作者考察了支持在 $M = \lceil e^{\kappa d}\rceil$ 个随机布尔码字上的经验测度 $q^{\mathcal{C}}$。将三种前向过程统一用单比特互信息 $\mathsf{I}$ 标度（掩码扩散为 $(m/d)\log 2$，均匀与高斯扩散分别为 $\mathsf{I}_{\sf unif}(t)$ 与 $\mathsf{I}_{\sf gauss}(t)$），三者的临界点均落在 $\mathsf{I} = \kappa$ 处：在临界点上方（高噪声），加噪分布已充分混合并与已知的均匀参考分布难以区分；在临界点下方（低噪声），贝叶斯最优解码器几乎可以零误差地从带噪样本唯一还原原始码字。

核心差异在于完成这一相变所需的“临界窗口”半宽。对均匀扩散（Proposition 6.4）与高斯扩散（Proposition 7.4），每个坐标独立叠加随机翻转或高斯噪声，由 $d$ 个独立坐标的中心极限定理与 Hoeffding/高斯集中不等式可知，对数似然比绕均值波动的尺度为 $\Theta(\sqrt{d})$，因此临界窗口宽度占整个噪声谱的比例为 $w = \Theta(\sqrt{\Lambda/d})$（当 $\Lambda = \Theta(\log d)$ 时为 $\widetilde{\Theta}(1/\sqrt{d})$）。反观掩码扩散（Proposition 8.6），观测到的 $m$ 个坐标是精确无噪声的比特，匹配子立方体内的码字数期望为 $2^{k-m}$，只要 $m$ 偏离 $k = \log_2 M$ 超过 $\ell = O(\log d)$ 个坐标，分布便已从近均匀骤变为唯一可解码，临界窗口仅占总噪声谱的 $O(\log d / d)$——比均匀和高斯扩散窄了 $\widetilde{\Theta}(\sqrt{d})$ 倍。

**3. 临界窗口定位、短区间跨窗模拟与一步符号解码：突破 DTC 界的 $\widetilde{O}(\sqrt{d})$ 采样算法**

在随机经验测度上 $\mathsf{DTC}(q^{\mathcal{C}}) = \Theta(d)$，但宽临界窗口使得均匀与高斯扩散只需 $\widetilde{O}(\sqrt{d}/\varepsilon^2)$ 次查询即可完成高精度采样（Theorems 6.1 和 7.1）。整个算法分为三个紧密衔接的阶段。首先，由于算法不知道未知的码本速率 $\kappa$，无法直接定位临界时间 $t^\star$，作者构造了一个仅依赖已知参考分布样本（均匀扩散取 $\mathrm{Unif}(\mathcal{X})$，高斯扩散取 $\nu_t = \mathrm{law}(e^{-t}U + \sigma_t G)$）的检验统计量 $T_t(x)$——衡量样本与目标去噪均值之内积相对于零假设参考分布去噪内积的偏差。在临界窗口上方，$T_t(x)$ 集中在 $0$ 附近；一旦进入窗口下方，$T_t(x)$ 显著变负（至少为 $-\Omega(dw)$）。算法从高噪声向低噪声以步长 $w/20$ 扫描，每步取 $R = \Theta(\Lambda)$ 个随机样本计算中位数，在找到临界窗口时只需 $O(\Lambda/w) = O(\sqrt{d\Lambda})$ 次查询（Algorithms 1 和 3）。

定位到 $\widehat{t} \in [t^\star - 3w, t^\star + 2w]$ 后，算法直接跳过窗口上方的全部高噪声区间，从参考分布出发，仅在长度为 $\Delta = 8w = O(\sqrt{\Lambda/d})$ 的窄区间 $[t_-, t_+]$ 内执行均匀网格逆向模拟（Algorithms 2 和 4）。由于逆向路径长度仅为 $O(\sqrt{\Lambda/d})$，均匀扩散结合 Lemma 3.2 的望远镜界、高斯扩散结合后验协方差迹 $V(t) = \mathbb{E}[\mathrm{Tr}\,\Sigma_t(X_t)] \in [0, d]$ 的 Girsanov 定理分析，均只需 $N = O(dw/\varepsilon^2) = O(\sqrt{d\Lambda}/\varepsilon^2)$ 步即可保证到达 $t_-$ 时的分布与真实 $q_{t_-}^{\mathcal{C}}$ 的 TV 距离小于 $O(\varepsilon)$。最后在窗口下沿 $t_-$ 处，后验概率高度集中在单一码字上，算法不再继续迭代，仅需额外 1 次分数查询取估计后验均值的逐坐标符号 $\mathrm{sgn}(\widetilde{m}_{t_-}(Y_0))$ 即可完成解码。

**4. 对抗性掩码分数预言机与耦合论证：确立 $\widetilde{\Omega}(d)$ 查询下界**

为了证明掩码扩散无法达到 $o(\sqrt{d})$ 甚至 $\widetilde{o}(d)$ 步，作者构造了一族满足全噪声层级误差上界 $\max_m \varepsilon_{\sf mask}(\mathcal{O}_{k,\mathcal{C}}; q^{\mathcal{C}}, m) \leqslant \eta$ 的对抗性预言机 $\mathcal{O}_{k,\mathcal{C}}$（Definition 8.3）。对于绝大多数“好”码本，在已揭示坐标数 $m \leqslant k - \ell$ 时，由于匹配码字集合在未揭示位上近乎均匀平衡，预言机直接返回恒定的均匀分布 $\mathcal{O}_0$，其期望 KL 误差不超过 $2^{m-k}$（Lemma 8.2）；而在 $m > k - \ell$ 时，预言机仅在一致的部分赋值上返回真实边缘，在不一致的赋值上仍返回均匀分布。

在耦合证明（Proposition 8.5）中，作者将任意自适应随机算法与 $\mathcal{O}_{k,\mathcal{C}}$ 的交互和它与恒定均匀预言机 $\mathcal{O}_0$ 的交互用同一内部随机性 $R$ 耦合。在 $\mathcal{O}_0$ 下查询序列完全固定且独立于未知的 $(k, \mathcal{C})$：低揭示区（$m < k - \ell$）两侧回答完全一致；高揭示区（$m > k + \ell$）内任意预先选定的部分赋值命中随机码本的概率不超过 $2^{k-m} \leqslant 2^{-\ell}$，因此大概率是不一致赋值，两侧回答同样一致。算法唯一能获取关于 $\mathcal{C}$ 信息的机会，是某次查询的揭示数 $m_j$ 恰好落入宽度仅为 $2\ell + 1 = O(\log(d/\eta))$ 的窄带 $[k-\ell, k+\ell]$。由于 $k$ 在规模为 $\Theta(d)$ 的集合 $\mathcal{K}_d^{\sf M}$ 中均匀随机，任何查询次数 $Q \leqslant c\rho^2 d/\ell$ 的算法以高概率全程只看到均匀回答，从而输出分布与真实 $q^{\mathcal{C}}$ 的 TV 距离不低于 $1-\rho$（Theorem 8.1）。作者在 Appendix A 中用类似思想补齐了均匀扩散的 $\Omega(\sqrt{d/\log d})$ 匹配下界（Theorem A.1）。

## 实验关键数据

### 主实验
本文为理论研究，核心成果表现为三种 dLLM 范式在一般离散分布与随机经验测度族上的查询复杂度及临界窗口宽度的严格上下界对比：

| 问题设定 / 评估维度 | 指标 / 量级 | 掩码扩散（Masked） | 均匀扩散（Uniform） | 高斯扩散（Gaussian） | 对应定理 |
|---|---|---|---|---|---|
| 任意分布 $q \in \Delta(\Sigma^d)$ | KL 误差 $\varepsilon$ 查询上界 | $\widetilde{O}(\mathsf{DTC}(q)/\varepsilon)$（前人 [7, 22]） | $O\bigl((1+\overline{\mathsf{DTC}}/\varepsilon)\log(edS/\varepsilon)\bigr)$ | $O\bigl((1+\overline{\mathsf{DTC}}/\varepsilon)\log(edS/\varepsilon)\bigr)$ | Thm. 3.1, 4.1 |
| 随机经验测度（$M=\lceil e^{\kappa d}\rceil$） | 临界窗口相对宽度 | $O(\log d / d)$ | $O(\sqrt{\log d / d})$ | $O(\sqrt{\log d / d})$ | Prop. 8.6, 6.4, 7.4 |
| 随机经验测度（TV 误差 $\varepsilon$） | 近似分数查询上界 | — | $O(\sqrt{d\Lambda}/\varepsilon^2)$ | $O(\sqrt{d\Lambda}/\varepsilon^2)$ | Thm. 6.1, 7.1 |
| 随机经验测度（多项式分数误差） | 近似分数查询下界 | $\Omega(d / \log d)$ | $\Omega(\sqrt{d / \log d})$ | $\widetilde{\Omega}(\sqrt{d})$（前人 [56]） | Thm. 8.1, A.1 |

### 消融实验
在 $\widetilde{O}(\sqrt{d}/\varepsilon^2)$ 跨窗采样算法中，各阶段对查询次数与总变差误差的贡献分工明确，且 Appendix C 通过泊松化数值模拟（$\kappa = 0.2$，码本规模 $M = e^{\kappa d}$）验证了临界窗口宽度的渐近标度：

| 组件 / 数值实验维度 | 查询复杂度 / 测量指标 | 理论界或模拟表现 | 说明 |
|---|---|---|---|
| 阶段 1：临界窗口扫描（Alg. 1 / 3） | $O(\Lambda / w) = O(\sqrt{d\Lambda})$ | 以 $\geqslant 1-\varepsilon/8$ 概率定位至 $[t^\star-3w, t^\star+2w]$ | 依赖中位数统计量 $\widehat{T}_t$，无需接触目标样本 |
| 阶段 2：跨窗逆向模拟（Alg. 2 / 4） | $N = O(dw/\varepsilon^2) = O(\sqrt{d\Lambda}/\varepsilon^2)$ | 仅覆盖长度 $\Delta = 8w$ 的窗口，TV 误差 $\leqslant O(\varepsilon)$ | 跳过窗口上方高噪区，避免 $\Theta(d)$ 步长代价 |
| 阶段 3：窗下符号解码（Lemma 6.13 / 7.15） | $1$ 次查询 | 输出 $\mathrm{sgn}(\widetilde{m}_{t_-}(Y_0))$，错误率 $\leqslant 5\,\mathrm{err}_{\mathcal{C}}(t_-) + O(\varepsilon_{\sf score})$ | 窗口下方后验集中于单一码字，无需继续细化 |
| 数值模拟（Fig. 4, Appendix C） | 恢复概率从 $0.2$ 升至 $0.8$ 的信息带宽 | 掩码扩散按 $1/d$ 衰减；均匀与高斯扩散按 $1/\sqrt{d}$ 衰减 | 统一以单比特互信息 $\mathsf{I}=\kappa$ 对齐三类临界点 |

### 关键发现
- **临界窗口宽度直接决定查询复杂度下界与上界**：在随机经验测度族上，窗口越宽反而越容易在未知噪声标度下被定位，且定位后只需跨越窄带 $[t^\star-3w, t^\star+2w]$ 即可完成采样；掩码扩散因窗口窄达 $O(\log d / d)$，导致搜索临界点本身就耗尽 $\Omega(d/\log d)$ 次查询。
- **超越 DTC 界的可行性**：随机经验测度的对偶总相关高达 $\mathsf{DTC}(q^{\mathcal{C}}) = \Theta(d)$，但均匀与高斯扩散借助临界窗口跳步达到了 $\widetilde{O}(\sqrt{d})$ 的次线性复杂度，证明 DTC 并非特定结构分布下少步采样的终极极限。
- **对流行“承诺不可逆”直觉的纠偏**：三类范式的分离并非源于掩码扩散在解码中无法修改已选 token，而是源于不同加噪信道在信息瓶颈处相变锐度的数学差异——离散擦除信道的无噪观测导致相变极端陡峭，而均匀翻转与高斯噪声的独立涨落将相变平滑展宽至 $O(1/\sqrt{d})$。

## 亮点与洞察
- **以逆向 DPI 打通均匀与高斯扩散的 DTC 自适应分析**：以往针对离散/连续扩散的收敛分析往往依赖全局维度 $d$ 或严格的分数平滑性假设，而本文通过单坐标逆向数据处理不等式（以及高斯情形下的 de Bruijn + Grönwall 微分不等式）将单步条件总相关直接锚定到 $\mathsf{DTC}$ 增量，使证明既简洁又适用于任意离散分布。
- **首次将“临界窗口 / 物种分化相变”转化为新的采样上界算法**：此前文献多把扩散模型的临界窗口作为现象学特征或用来推导下界，本文反其道而行之，利用窗口上方近均匀、窗口下方可一步解码的双侧结构，设计出“跳过高噪区 + 仅跨窗模拟 + 一步取符号”的完整算法，在随机经验测度上严格匹配了 $\widetilde{\Theta}(\sqrt{d})$ 下界。
- **可迁移的窗口检测统计量思路**：通过比较目标去噪器与简单参考分布（如均匀分布）在参考样本上的内积偏差来无监督定位相变窗口，这一思路有望启发实际 dLLM 推理时的自适应步长分配（在临界窗口内加密步数、窗口外大幅跳步）。

## 局限与展望
- **分离构造依赖理想化的随机码本与对抗性预言机**：$\widetilde{\Omega}(d)$ 下界针对的是存在误差 $\eta = 1/\mathrm{poly}(d)$ 的最坏情况近似掩码预言机，且目标分布为无自然语言语法结构的随机经验测度；在实际训练得到的神经网络去噪器及自然语言分布上，这种最坏情况分离未必直接等价于经验上的速度差距。
- **仅考察查询复杂度而未覆盖其他关键轴**：正如作者在 Outlook 中坦承，本文未比较不同范式在去噪学习难度（计算/样本复杂度）、任意顺序生成（any-order generation）灵活性等方面的权衡，且高斯扩散仅采用了最基础的 one-hot 编码而未涵盖连续词向量或潜在空间嵌入。
- **未来改进方向**：探索自然语言这类具有层级依赖结构分布上的非最坏情况临界窗口行为，将临界窗口自适应调度引入实际均匀/高斯/混合扩散语言模型推理器，并研究不同嵌入映射如何影响高斯 dLLM 的离散化复杂度。

## 相关工作与启发
- **vs Chen, Cong, and Li (2025) [7] & Lavenant and Zanella (2025) [22]**: 两篇工作率先证明了掩码扩散的采样步数可随总相关与对偶总相关 $\mathsf{DTC}(q)$ 线性缩放；本文利用逆向 DPI 与望远镜论证将这一 DTC 自适应保证拓展到了均匀扩散与高斯扩散，并进一步在随机经验测度上展示了超越 DTC 界的 $\widetilde{O}(\sqrt{d})$ 上界。
- **vs Xun and Price (2026) [56]**: 该工作在随机经验测度上证明了高斯扩散的 $\widetilde{\Omega}(\sqrt{d})$ 查询下界；本文沿用其构造，不仅证明了 $\widetilde{O}(\sqrt{d})$ 对均匀和高斯扩散均是紧的（配以匹配算法与均匀下界），还证明了同一问题在掩码扩散下需要 $\widetilde{\Omega}(d)$ 次查询，从而建立范式间分离。
- **vs 同期工作 Dmitriev, Huang, and Wei [12] & Wainwright [53]**: 这两篇同期工作独立建立了均匀扩散（及重掩码扩散）的 DTC/TC 自适应界；相比之下，本文额外给出了高斯扩散的 DTC 自适应界，并推进到三类 dLLM 范式间的查询复杂度严格分离。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立掩码、均匀与高斯三类扩散语言模型之间的严格并行采样复杂度分离，并给出反直觉的“临界窗口宽度”机制解释。
- 实验充分度: ⭐⭐⭐⭐☆ 作为纯理论论文，定理体系完备且上下界紧密闭合，辅以泊松化数值模拟直观印证相变宽度标度，但未包含真实 dLLM 的实证验证。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、直觉与严格证明兼顾，信息论工具与算法设计衔接流畅，并坦诚披露了 AI 在证明简化与仿真中的辅助角色。
- 价值: ⭐⭐⭐⭐⭐ 为扩散语言模型的加噪过程选择与非均匀推理步长调度提供了坚实的理论基石，对离散扩散采样理论影响深远。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Provable Separations between Memorization and Generalization in Diffusion Models](../../ICLR2026/learning_theory/provable_separations_between_memorization_and_generalization_in_diffusion_models.md)
- [\[ICLR 2026\] Diffusion Language Models are Provably Optimal Parallel Samplers](../../ICLR2026/learning_theory/diffusion_language_models_are_provably_optimal_parallel_samplers.md)
- [\[ICLR 2027\] Benign Overfitting Does Not Occur in Diffusion Models](benign_overfitting_does_not_occur_in_diffusion_models.md)
- [\[ICLR 2027\] Mistake-Bounded Language Generation](mistake-bounded_language_generation.md)
- [\[ICLR 2027\] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size](uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio.md)

</div>

<!-- RELATED:END -->
