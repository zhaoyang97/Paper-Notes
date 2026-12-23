---
title: >-
  [论文解读] Optimal VC Dimension of Contrastive Learning With Margin
description: >-
  [ICLR 2027][学习理论][对比学习] 本文通过一维随机高斯投影近似与一维 Rademacher 复杂度上界的反证组合，将带间隔对比学习三元组分类概念类的 VC 维紧致刻画为 $\Theta(\max\{n/\alpha^2, n\})$，彻底消除了前人基于 Johnson-Lindenstrauss 引理遗留的 $\log n$ 因子与维度 $d$ 依赖。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "对比学习"
  - "VC 维"
  - "间隔泛化"
  - "随机投影"
  - "样本复杂度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Optimal VC Dimension of Contrastive Learning With Margin

**会议**: ICLR 2027  
**arXiv**: [2609.38834](https://arxiv.org/abs/2609.38834)  
**OpenReview**: [https://openreview.net/forum?id=cRvwvthrBO](https://openreview.net/forum?id=cRvwvthrBO)  
**领域**: 学习理论  
**关键词**: 对比学习, VC 维, 间隔泛化, 随机投影, 样本复杂度  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/](https://papernotes.org/ICLR2027/learning_theory/optimal_vc_dimension_of_contrastive_learning_with_margin/)  

## 一句话总结
本文通过一维随机高斯投影近似与一维 Rademacher 复杂度上界的反证组合，将带间隔对比学习三元组分类概念类的 VC 维紧致刻画为 $\Theta(\max\{n/\alpha^2, n\})$，彻底消除了前人基于 Johnson-Lindenstrauss 引理遗留的 $\log n$ 因子与维度 $d$ 依赖。

## 研究背景与动机
对比学习通过锚点-正样本-负样本三元组 $(i, j^+, k^-)$ 学习 $d$ 维欧氏嵌入，让锚点与正样本的距离小于与负样本的距离。在实际表示学习中，嵌入维度 $d$ 往往达到数百甚至数千，然而模型从有限三元组中学到的表示依然具有良好的泛化能力。此前 Alon 等人（ICLR 2024）从 PAC 学习视角出发，证明在无间隔（$\alpha=0$）设定下，学习 $n$ 个点的 $d$ 维欧氏嵌入所需的 VC 维是紧致的 $\Theta(\min(nd, n^2))$；但现实中常用的三元组损失（如 Triplet Loss 或序数嵌入）都会在正负距离之间强制引入乘法间隔 $\alpha > 0$，即要求负样本距离超过正样本距离的 $(1+\alpha)$ 倍。

在存在间隔时，直接沿用 Alon 等人基于多项式符号模式计数（Warren 定理）的代数方法会彻底失效，因为把多项式里的距离项乘上 $(1+\alpha)^2$ 并不会改变变量数与多项式次数，所得上界依然退化为依赖维度的 $O(nd)$。另一条显而易见的路线是先用 Johnson-Lindenstrauss（JL）引理将维度压到 $O(\log n / \alpha^2)$，再套用无间隔界得到 $O(n \log n / \alpha^2)$ 的上界；而此前的下界也停留在 $\Omega(n/\alpha)$。Alon 等人因此提出了一个核心开放问题：当存在间隔 $\alpha > 0$ 时，带间隔对比学习的 VC 维能否突破 $O(n \log n / \alpha^2)$？

本文跳出低失真度量嵌入与多项式符号计数的老路，转而把几何近似算法的思想引入学习理论分析。**核心 idea：利用间隔 $\alpha$ 构造一维随机高斯投影，保证任意满足间隔的高维嵌入都能在实数轴上满足至少 $\frac{1}{2}+\frac{\alpha}{5}$ 比例的无间隔三元组，再与一维无间隔概念类无法在 $m=\Omega(n/\alpha^2)$ 个随机标签上拟合超过 $\frac{1}{2}+\varepsilon$ 比例的 Rademacher 复杂度上界形成矛盾，从而证明对任意 $\alpha>0$ 均成立最优且与维度无关的 $\Theta(\max\{n/\alpha^2, n\})$ VC 维界。**

## 方法详解

### 整体框架
本文将带间隔对比学习建模为部分概念类（partial concept class）$\mathcal{H}(n, d, \alpha)$：给定 $n$ 个点的 $d$ 维嵌入 $\phi: [n] \to \mathbb{R}^d$，对任意三元组 $(i,j,k)$，若 $\|\phi(i)-\phi(k)\|_2 > (1+\alpha)\|\phi(i)-\phi(j)\|_2$ 则输出 $+1$，若 $\|\phi(i)-\phi(j)\|_2 > (1+\alpha)\|\phi(i)-\phi(k)\|_2$ 则输出 $-1$，否则输出未定义符号 $\star$（打散时不允许输出 $\star$）。整个理论证明由两部分构成：上界证明通过“高维带间隔嵌入 $\to$ 一维随机投影近似”与“一维无间隔概念类抗噪上界”两路夹击得出反证，锁定 $\mathrm{VCdim}(\mathcal{H}(n,d,\alpha)) \le C \max\{n/\alpha^2, n\}$；下界证明则分大间隔与小间隔两种情形显式构造可被打散的三元组集合，借助标准基向量与带间隔线性分类器构造匹配下界 $\Omega(\max\{n/\alpha^2, n\})$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["假设存在 m >= c*n/alpha^2<br/>个三元组被 H(n,d,alpha) 打散"] --> B["一维高斯随机投影舍入<br/>对任意标签得 >= 1/2 + alpha/5 满足率"]
    A --> C["一维概念类抗噪上界<br/>存在标签使一维满足率 <= 1/2 + eps"]
    B --> D["取 eps < alpha/5 触发矛盾<br/>确立上界 O(max(n/alpha^2, n))"]
    C --> D
    E["大间隔与标准基超平面构造<br/>显式打散 Theta(max(n/alpha^2, n)) 三元组"] --> F["上下界闭环<br/>紧致 VC 维 Theta(max(n/alpha^2, n))"]
    D --> F
```

### 关键设计

**1. 一维高斯随机投影舍入：把高维间隔优势转化为维度无关的一维近似优势**

面对高维欧氏嵌入，若追求像 JL 引理那样同时保住所有 $O(n^2)$ 对距离的相对大小，不可避免会付出 $\log n$ 维度的代价。本文的关键洞察在于：证明 VC 维上界根本不需要高保真低失真嵌入，也不需要在降维后保留间隔，只要能在 1 维空间里找到一个比随机猜测（$1/2$）高出 $\Omega(\alpha)$ 的无间隔嵌入就足够了。作者借鉴 Goemans-Williamson 解决 MAX-CUT 的半定规划随机超平面舍入思路，采样标准高斯向量 $g \sim \mathcal{N}(0, I_n)$，直接定义一维嵌入 $\hat{\phi}_g(i) = \langle \phi(i), g \rangle$。

对于任意满足间隔条件的单个三元组，记锚点到负样本的差向量为 $u = \phi(i)-\phi(k)$、到正样本的差向量为 $v = \phi(i)-\phi(j)$，条件 $\|u\|_2 > (1+\alpha)\|v\|_2$ 在将 $g$ 正交投影到 $u, v$ 张成的二维平面后，可完全化归为角度积分问题。作者在平面上用极角推导出投影后保持序关系的精确概率下界函数 $F(\theta)/\pi$，并证明其关于夹角 $\theta$ 在 $\theta = \pi/2$ 处取到全局最小值，从而对任意维度 $d$ 均有：

$$\mathbb{P}\!\left(|\langle u, g \rangle| > |\langle v, g \rangle|\right) \ge \frac{2}{\pi}\arctan(1+\alpha)$$

再利用 $\arctan(x)$ 在 $x \ge 0$ 上的凹性做割线放缩，当 $\alpha \in [0, 1]$ 时有 $\frac{2}{\pi}\arctan(1+\alpha) \ge \frac{1}{2} + \frac{2}{\pi}(\arctan 2 - \frac{\pi}{4})\alpha \ge \frac{1}{2} + \frac{\alpha}{5}$。由期望线性性，必存在一个确定的一维嵌入 $\hat{\phi} \in \mathcal{H}(n, 1)$ 至少满足 $(\frac{1}{2} + \frac{\alpha}{5})m$ 条无间隔三元组约束，且该过程完全不依赖原始维度 $d$。

**2. 一维概念类抗噪上界：用 Rademacher 复杂度与概率法封锁一维拟合能力**

有了降维到实数轴的桥梁后，剩下的问题只需在 $d=1$ 的无间隔概念类 $\mathcal{H}(n,1)$ 上解决。由于 Alon 等人已经证明无间隔情形的 VC 维满足 $\mathrm{VCdim}(\mathcal{H}(n,1)) = O(n)$，一维嵌入在样本量远大于 $n$ 时表达能力严重受限。作者使用概率法，对任意 $m \ge cn/\varepsilon^2$ 个对抗选定的未标注三元组赋予独立均匀随机标签 $y(t) \in \{-1, +1\}$，将一维概念类的最大拟合准确率转化为经验 Rademacher 复杂度 $\mathcal{R}_m(\mathcal{H}(n,1))$。

借助经典统计学习理论中经验 Rademacher 复杂度与 VC 维的联系 $\mathcal{R}_m \le c'\sqrt{\mathrm{VCdim}(\mathcal{H})/m}$，代入 $\mathrm{VCdim}(\mathcal{H}(n,1)) = O(n)$ 与 $m \ge cn/\varepsilon^2$，在选取足够大的常数 $c$ 后可直接推得期望最大一致率不超过 $\frac{1}{2} + \varepsilon$。因此必然存在某组确定标签 $y^*$，使得任何一维嵌入 $h \in \mathcal{H}(n,1)$ 最多只能满足 $(\frac{1}{2}+\varepsilon)m$ 条三元组。将此结论与上一节的随机投影下界结合：若这 $m$ 个三元组能被 $\mathcal{H}(n,d,\alpha)$ 打散，则针对 $y^*$ 必存在高维带间隔嵌入，投影后得到满足率 $\ge \frac{1}{2}+\frac{\alpha}{5}$ 的一维嵌入；取 $\varepsilon < \alpha/5$ 即产生矛盾，从而对 $\alpha \in (0,1]$ 证明了 $O(n/\alpha^2)$ 上界，再结合 VC 维随 $\alpha$ 单调递减立刻覆盖 $\alpha > 1$ 时的 $O(n)$。

**3. 大间隔与标准基超平面构造：建立匹配下界 $\Omega(\max\{n/\alpha^2, n\})$**

为了证明上界在常数因子意义下不可再改进，作者在假设 $\alpha \ge \max(n^{-1/2}, d^{-1/2})$ 下分两种情形显式构造被打散的三元组集合。当 $\alpha \ge 1/4$ 时，固定两个基准点 $i, j$ 映射到实轴上的 $0$ 和 $1$，对其余 $n-2$ 个点 $k_t$ 构造三元组 $(i, j, k_t)$：根据标签将 $k_t$ 分别放置在远端 $\kappa > 1+\alpha$ 或近端 $\tau < 1/(1+\alpha)$（并施加微小扰动消除等距），即可打散 $\Theta(n)$ 个三元组。

当 $\alpha < 1/4$ 时，作者令 $\gamma = 4\alpha$，借鉴 Alon 等人（FOCS 2021/2022）关于带间隔线性分类器的下界构造：取前 $1/\gamma^2$ 个点 $k_1, \dots, k_{1/\gamma^2}$ 固定映射到 $\mathbb{R}^d$ 的标准正交基向量 $e_l$（此处用到 $1/\alpha^2 \le d$），将剩余点配对为 $(i_t, j_t)$（此处用到 $1/\alpha^2 \le n$），构成总数为 $\frac{1}{2\gamma^2}(n - 1/\gamma^2) = \Theta(n/\alpha^2)$ 的三元组集合 $\{(i_t, j_t, k_l)\}$。由于不同 $t$ 之间完全解耦，对每个固定的 $(i_t, j_t)$ 及其对 $k_l$ 的任意二元划分 $(A, B)$，定义超平面法向量 $w = \sum_{l \in A} e_l - \sum_{l \in B} e_l$，令 $\phi(i_t) = \gamma w$ 并将 $\phi(j_t)$ 放在距 $\phi(i_t)$ 恰好为 $\sqrt{2}$ 的位置。计算可得对 $l \in A$ 有 $\|\phi(i_t)-e_l\|_2 = \sqrt{2-2\gamma}$，从而 $\|\phi(i_t)-\phi(j_t)\|_2 \ge (1+2\alpha)\|\phi(i_t)-\phi(k_l)\|_2$；对 $l \in B$ 有 $\|\phi(i_t)-e_l\|_2 = \sqrt{2+2\gamma} \ge (1+\alpha)\|\phi(i_t)-\phi(j_t)\|_2$，成功打散全部 $\Theta(n/\alpha^2)$ 个三元组，将前人 $\Omega(n/\alpha)$ 的下界紧致提升至 $\Omega(n/\alpha^2)$。

### 损失函数 / 训练策略
本文的核心贡献为纯理论证明；在用于验证理论预测的配套实验中，作者采用与 $(1+\alpha)$ 乘法间隔定义自然对应的连续代理目标——乘法间隔三元组损失（multiplicative-margin triplet loss）：

$$\mathcal{L}(\hat{\phi}) = \frac{1}{m}\sum_{t=1}^{m}\left[(1+\alpha)^2 \|\hat{\phi}(i_t) - \hat{\phi}(j_t)\|_2^2 - \|\hat{\phi}(i_t) - \hat{\phi}(k_t)\|_2^2\right]_+$$

实验使用 Adam 优化器（学习率 $0.01$，训练 $1000$ 步），在随机采样的 $(1+\alpha)$-分离训练三元组上优化嵌入，并在 $5{,}000$ 个留出的 $(1+\alpha)$-分离测试三元组上评估经验泛化误差 $\hat{\varepsilon}$，所有配置均在 $5$ 个随机种子上取结果。

## 实验关键数据

### 主实验
本文的核心结果是理论界突破，下表汇总本文与前人工作在对比学习 VC 维上下界上的对比：

| 设定 | 之前上界（Alon et al., 2024） | 本文上界 | 之前下界 | 本文下界 | 结论 |
|------|------|------|------|------|------|
| 无间隔（$\alpha = 0$） | $O(\min(nd, n^2))$ | — | $\Omega(\min(nd, n^2))$ | — | 维度依赖不可消除 |
| 带间隔 $\alpha \in (0, 1)$ | $O(n \log n / \alpha^2)$（JL 引理） | $O(n / \alpha^2)$ | $\Omega(n / \alpha)$ | $\Omega(n / \alpha^2)$（$\alpha \ge \max(n^{-1/2}, d^{-1/2})$） | 紧致 $\Theta(n/\alpha^2)$，去掉 $\log n$ 且维度无关 |
| 大间隔 $\alpha \ge 1$ | $O(n \log n)$ | $O(n)$ | $\Omega(n)$ | $\Omega(n)$ | 紧致 $\Theta(n)$，线性样本复杂度 |

### 消融实验
作者在合成高斯数据与真实图像特征（CIFAR-100 + 冻结的 ImageNet 预训练 ResNet18 倒数第二层 512 维 $L_2$ 归一化特征 + 线性投影头）上开展多维扫描，检验理论预测的有效样本量标度 $m\alpha^2 / n$ 与维度无关性（注：原文以趋势曲线图 Figure 1 及 Figure 3–6 展示，未给出逐点数值表）：

| 实验组 | 数据与模型设定 | 扫描范围 | 核心观测结果 |
|------|------|------|------|
| 维度无关性验证（Fig. 1, Fig. 5） | 合成 $\mathcal{N}(0, I_{50})$ 直接优化嵌入；CIFAR-100 / ResNet18 线性头 | $d \in \{16, 64, 256\}$，$\alpha \in \{0.05, 0.1, 0.2, 0.4\}$ | 固定 $m\alpha^2/n$ 时，不同维度 $d$ 的误差曲线在各 $n$ 轨迹内几乎完全重合 |
| 合成 $\alpha$ 标度扫描（Fig. 3） | 合成数据，固定 $d=50$ | $\alpha \in \{0.1, 0.2, 0.4\}$，$n \in \{100, 300, 1000\}$，$m \in [10^2, 10^5]$ | 横轴取 $m\alpha^2/n$ 时 9 条 $(n,\alpha)$ 曲线坍缩为单条曲线，在 $m\alpha^2/n \gtrsim 1$ 后误差骤降至近 $0$；去掉 $\alpha^2$ 改为 $m/n$ 则按 $\alpha$ 明显分离 |
| 真实数据 $\alpha$ 标度扫描（Fig. 4） | CIFAR-100 / ResNet18，固定 $d=64$ | $\alpha \in \{0.1, 0.2, 0.4\}$，$n \in \{500, 2000, 5000\}$，$m \in [300, 10^5]$ | 按 $m\alpha^2/n$ 排列时曲线同步收敛至 $0$，去掉 $\alpha^2$ 后分离；同标度下误差远低于合成数据且 $n$ 越大误差越低 |
| 间隔满足率检查（Fig. 6） | 留出测试集三元组后验验证 | $m$ 从最小扫至 $10^5$ | 学习到的嵌入满足 $(1+\alpha)$ 间隔的测试三元组比例从约 $0.5$ 攀升至 $m\alpha^2/n \gtrsim 1$ 时的 $>95\%$ |

### 关键发现
- 无论在合成高斯嵌入还是 CIFAR-100 / ResNet18 真实特征上，经验泛化误差曲线都高度服从 $m\alpha^2/n$ 标度律，当 $m\alpha^2/n \gtrsim 1$ 时误差从随机猜测迅速下降至接近零，直接印证了 $1/\alpha^2$ 因子与线性于 $n$ 的紧致性。
- 维度无关性在真实数据与合成数据上均清晰成立，唯一的轻微偏离出现在 $\alpha$ 很小（如 $0.05$）且 $d=16$、样本量较大时，此时 16 维空间本身不足以无失真嵌入 50 维合成真值或 512 维 ResNet18 特征，导致轻度欠拟合。
- 在 CIFAR-100 线性头设定下，相同 $m\alpha^2/n$ 处 $n$ 越大误差反而越低，这是因为线性头仅含 $O(512 d)$ 个与 $n$ 无关的参数，探索的是 $\mathcal{H}(n,d,\alpha)$ 中更有结构的子空间，更多的数据点 $n$ 意味着更多三元组约束同一个固定维度的参数矩阵。

## 亮点与洞察
- **用极弱的一维近似绕开 JL 引理的 $\log n$ 瓶颈**：传统思路试图将高维嵌入低失真压缩到 $O(\log n / \alpha^2)$ 维，而本文只需投影到 1 维并换取比 $1/2$ 多出 $\alpha/5$ 的微弱优势，再把重活交给一维 Rademacher 复杂度上界完成反证。这种“弱近似算法 + 强抗噪界 = 紧致 VC 维”的组合极为凝练，思路本身与 Blum (2005) 的带间隔线性分类随机投影一脉相承。
- **论证天然兼容四元组比较（quadruplet comparisons）**：核心几何引理 Claim 3.3 只针对任意满足 $\|u\|_2 > (1+\alpha)\|v\|_2$ 的一对向量 $(u, v)$，并不要求 $u, v$ 共享同一个锚点 $i$。这意味着相同的 1 维随机投影论证可以直接迁移到形式为 $\|\phi(i)-\phi(j)\|_2 < \|\phi(k)-\phi(l)\|_2$ 的序数嵌入四元组比较设定中。
- **证明极简且常数显式**：从二维极角积分求极小值到 Rademacher 复杂度代入，整套上界证明几乎没有繁重技术工具，却一次性拿到了带显式常数 $1/5$ 的最优结果，并同时解决了 Alon 等人原本只敢对“大间隔”提出的开放问题。

## 局限与展望
- **部分概念类可学习性与不当学习器（improper learner）的算法缺口**：本文在 Alon 等人（2022）的部分概念类框架下给出了紧致 VC 维刻画，并指出带间隔设定下 PAC 学习可能需要不当预测器，但并未给出在多项式时间内达到该 $O(n/\alpha^2)$ 样本复杂度的可实现学习算法。
- **下界存在参数区间限制**：匹配下界 $\Omega(n/\alpha^2)$ 要求 $\alpha \ge \max(n^{-1/2}, d^{-1/2})$，当间隔极小（$\alpha < \max(n^{-1/2}, d^{-1/2})$）过渡到无间隔界 $\Theta(\min(nd, n^2))$ 时，过渡区间的精确刻画仍有待补全。
- **理论对象仍局限于离散有限点集与固定欧氏三元组**：理论分析围绕固定 $n$ 个点的无假设映射 $\phi:[n]\to\mathbb{R}^d$ 展开，尚未显式刻画深度神经网络参数化带来的归纳偏置（如实验中线性头表现远好于最坏情况界），也未推广至 InfoNCE 多负样本或余弦相似度归一化球面等更贴近现代大模型的对比目标。

## 相关工作与启发
- **vs Alon et al. (ICLR 2024, Optimal Sample Complexity of Contrastive Learning)**：前作建立了三元组对比学习的 PAC 学习框架，用多项式符号模式计数证明了无间隔时的紧致界 $\Theta(\min(nd, n^2))$，但在带间隔时仅能通过 JL 引理给出 $O(n\log n/\alpha^2)$ 上界和 $\Omega(n/\alpha)$ 下界。本文彻底改用一维随机投影与 Rademacher 复杂度反证，将上下界同时收紧到最优的 $\Theta(\max\{n/\alpha^2, n\})$。
- **vs Alon et al. (FOCS 2021/2022, Partial Concept Classes) & Blum (2005)**：本文在问题形式化上直接采用部分概念类的打散定义，在下界证明上复用其带间隔线性分类器的标准基超平面分离技巧，在上界直觉上呼应了 Blum 用随机投影将间隔转化为低维弱分类器的经典范式，并成功将其从线性分类器推广到了非线性距离比较的欧氏嵌入。
- **vs 序数嵌入与对比学习优化复杂度研究（Vankadara et al., 2023; Arvanitakis et al., 2026; Yan et al., 2026）**：这些工作指出在不可实现情形下最大化满足三元组具有 UGC 下的 $1/2$-近似抗性，连续局部搜索具有 CLS-完全性；本文则从统计泛化侧给出积极回答——只要数据满足正间隔，统计样本复杂度对维度完全免疫且仅线性依赖于点数 $n$。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用一维高斯投影弱近似结合 Rademacher 复杂度反证，巧妙绕开 JL 引理的 $\log n$ 瓶颈并给出紧致上下界。
- 实验充分度: ⭐⭐⭐⭐ 作为理论论文，合成数据与 CIFAR-100 / ResNet18 实验清晰验证了 $m\alpha^2/n$ 标度律与维度无关性，但缺少具体数值汇总表与更深层非线性网络验证。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、直觉与形式化证明衔接顺畅，核心证明简洁优雅，易于复现和核验。
- 价值: ⭐⭐⭐⭐⭐ 完整解决了对比学习样本复杂度领域的重要开放问题，为理解高维对比表示为何泛化良好提供了坚实的理论注脚。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] The Parameterized Complexity of Computing the VC-Dimension](../../NeurIPS2025/learning_theory/the_parameterized_complexity_of_computing_the_vc-dimension.md)
- [\[ICLR 2027\] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory](bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory.md)
- [\[ICLR 2027\] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity](arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi.md)
- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)
- [\[NeurIPS 2026\] Contrastive Identification and Generation in the Limit](../../NeurIPS2026/learning_theory/contrastive_identification_and_generation_in_the_limit.md)

</div>

<!-- RELATED:END -->
