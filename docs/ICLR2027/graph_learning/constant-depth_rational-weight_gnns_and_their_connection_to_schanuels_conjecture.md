---
title: >-
  [论文解读] Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture
description: >-
  [ICLR 2027][图学习][图神经网络表达力] 本文在超越数论著名猜想 Schanuel 猜想成立的条件下，证明了仅使用常数深度、内部维度为 1 和简单有理（乃至整数）权重的聚合-组合图神经网络即可在所有图规模上统一匹配 1-WL 测试的节点级与图级表达力，并借助虚拟节点建立了指向受限 Schanuel 猜想的部分逆定理及高精度浮点实验验证。
tags:
  - "ICLR 2027"
  - "图学习"
  - "图神经网络表达力"
  - "Weisfeiler-Leman 测试"
  - "Schanuel 猜想"
  - "有理权重"
  - "超越数论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture

**会议**: ICLR 2027  
**arXiv**: [2610.16993](https://arxiv.org/abs/2610.16993)  
**OpenReview**: [https://openreview.net/forum?id=NudM6zc90a](https://openreview.net/forum?id=NudM6zc90a)  
**领域**: 图学习  
**关键词**: 图神经网络表达力, Weisfeiler-Leman 测试, Schanuel 猜想, 有理权重, 超越数论  
**网页版**: [https://papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/](https://papernotes.org/ICLR2027/graph_learning/constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture/)  

## 一句话总结
本文在超越数论著名猜想 Schanuel 猜想成立的条件下，证明了仅使用常数深度、内部维度为 1 和简单有理（乃至整数）权重的聚合-组合图神经网络即可在所有图规模上统一匹配 1-WL 测试的节点级与图级表达力，并借助虚拟节点建立了指向受限 Schanuel 猜想的部分逆定理及高精度浮点实验验证。

## 研究背景与动机
消息传递图神经网络（GNN）的表达力以一维 Weisfeiler-Leman（1-WL，又称颜色细化）测试为上界，这一结论早已成为图学习理论的基石。围绕「GNN 究竟在何种条件下能真正达到 1-WL 上界」，已有研究给出了几条截然不同的路径：Xu et al. (2019) 的 GIN 与 Aamand et al. (2022) 构造了常数深度的 ReLU 网络，但均为非统一（non-uniform）结果，网络构造依赖于输入图的最大规模；Khalife & Basu (2026) 进一步证明，使用 ReLU 等分段多项式激活函数的常数深度 GNN 甚至无法统一匹配 2 轮 1-WL。另一条路线由 Rosenbluth & Grohe (2026) 开辟，他们用有限精度有理权重与 ReLU 达到了 1-WL 极限，但必须依赖循环（recurrent）架构，迭代步数随输入图变化，而非固定深度。

在统一常数深度设置下，最接近目标的成果来自 Bravo et al. (2024)（改进自 Amir et al., 2023）：他们证明对任意非多项式解析激活函数（如 logistic sigmoid），内部维度仅为 1 的 $L$ 层 GNN 在「几乎所有实数权重」下都能统一匹配 $L$ 轮 1-WL。然而，这一测度意义下的结论无法保证存在有理数或有限可表示权重——事实上，几乎所有实数都是不可计算的超越数，而实际计算机只能存储有限精度的有理权重。这就引出了一个悬而未决的核心矛盾：常数深度、统一跨图规模、内部维度为 1 的 GNN，能否仅凭有理权重达到 1-WL 上界？

本文从求和聚合（sum aggregation）的算术本质切入：如果某一层的标量节点嵌入在有理数域 $\mathbb{Q}$ 上线性无关，那么它们的求和就能无冲突地唯一编码任意有限多重集；而要将这一性质逐层传递下去，激活函数就必须把线性无关的标量映射到新的 $\mathbb{Q}$-线性无关集合。以指数激活 $e^x$ 为例，多重集求和经过指数后会转化为此前嵌入指数值的不同单项式乘积，而保证这些指数值具备代数独立性所需的数论工具正是 Schanuel 猜想。**核心 idea：将常数深度有理权重 GNN 的 1-WL 表达力问题与超越数论中的 Schanuel 猜想双向打通——正向在 Schanuel 猜想下证明一类指数有理分式激活函数（含 sigmoid、tanh、exp、sinh、cosh）仅用简单整数权重即可统一匹配 1-WL，逆向则通过虚拟节点证明此类 GNN 达到 1-WL 表达力必然蕴含计算过程中所产生数值上的受限 Schanuel 猜想。**

## 方法详解

### 整体框架
本文研究针对非负有理节点特征有向图 $G=(V,E,\lambda)$ 的 $L$ 层聚合-组合图神经网络（AC-GNN），输入先经初始化前馈网络 $I$ 映射为 1 维标量嵌入 $\lambda^{(0)}(v)$，再经 $L$ 层求和聚合与组合更新得到 $\lambda^{(L)}(v)$，图级读出为全局求和 $\lambda_G = \sum_{v \in V}\lambda^{(L)}(v)$。整篇论文的理论框架分为正向构造与部分逆定理两部分：正向先定义 Schanuel 就绪激活函数与标量有理权重架构，再构造跨层过近似集合并用 Schanuel 猜想归纳证明代数与线性独立性，从而推导出各层更新的有效单射性与图级可读出性；逆向则在引入虚拟节点的扩展模型下，将嵌入间的多项式依赖关系编码为两张 1-WL 可分但 GNN 不可分的图，反推出受限形式的 Schanuel 猜想。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["输入：非负有理特征图 G<br/>与目标层数 L"] --> D1["Schanuel 就绪激活函数与<br/>标量有理权重架构"]
    D1 -->|假设 Schanuel 猜想| D2["跨层过近似集合与<br/>代数独立性归纳"]
    D2 --> D3["有效单射性与<br/>图级可读出性"]
    D3 --> Out1["正向结论：统一匹配<br/>L 轮 1-WL（节点/图级）"]
    Out1 -.->|扩展至虚拟节点与<br/>exp/sinh/cosh 激活| D4["基于虚拟节点的<br/>部分逆定理构造"]
    D4 --> Out2["逆向结论：蕴含计算值上的<br/>受限 Schanuel 猜想"]
```

### 关键设计

**1. Schanuel 就绪激活函数与标量有理权重架构：用极简有理权重统一编码特征与消息传递**

为了摆脱此前结论对不可计算实数权重的依赖，同时涵盖常用平滑激活函数，作者定义了「Schanuel 就绪（Schanuel-ready）」激活函数族：函数 $\sigma:\mathbb{R}\to\mathbb{R}$ 需可写为 $\sigma(x) = P(e^x)/Q(e^x)$（记 $R(y)=P(y)/Q(y)$），其中 $P, Q$ 为有理系数多项式，满足在 $y>1$ 上非恒定、严格递增且取正值，且对所有 $y>0$ 有 $Q(y)\neq 0$。这一函数族自然覆盖了 $\exp(x)$、logistic sigmoid、$\tanh$、$\sinh$ 与 $\cosh$。

在此基础上，作者构造了内部维度 $d_0=\dots=d_L=1$ 的 $L$ 层 Schanuel 就绪 GNN。对于 $N$ 维非负有理输入特征，初始化网络 $I=(B_1,B_2,c_1,c_2)$ 先对每个特征分量加 1 后过一次激活 $\sigma$，再用二进制位权 $(2^1, 2^2, \dots, 2^N)$ 加权求和并再次过 $\sigma$，即 $\lambda^{(0)}(v) = \sigma(\sum_{j=1}^{N} 2^j \sigma(\lambda(v)[j]+1))$。其中加 1 保证输入为正，而 $2^j$ 充当各特征值的二进制位置编码，配合不同有理数对应的 $\sigma(q+1)$ 在 $\mathbb{Q}$ 上线性无关的性质，防止不同分量的特征在求和中相互抵消。在每个消息传递层中，只需选取满足 $C_i/A_i \notin \mathbb{N}$ 的正有理自环权重 $C_i$、聚合权重 $A_i$ 与非负有理偏置 $b_i$——最简单的整数配置为所有层共享 $C_i=1, A_i=2, b_i=0$，不仅权重取值集合规模仅与输入维度 $N$ 有关、与深度 $L$ 无关，也在 Schanuel 猜想下回答了 Bravo et al. (2024) 关于各层共享权重的公开问题。

**2. 跨层过近似集合与代数独立性归纳：借助 Schanuel 猜想逐层传递线性无关性**

由于 Schanuel 猜想仅适用于有限复数集合，而跨所有图规模可能产生的 GNN 嵌入集合是无限的，直接对全体嵌入应用猜想并不可行。作者的解法是为每一层 $i$ 构造随样本数 $k$ 和度数界 $r$ 递增的有限过近似集合 $\widehat{Z}_{i,k,r}$ 与 $Z_{i,k,r}$：枚举正有理数 $l_1, l_2, \dots$，取 $l_1,\dots,l_k$ 与全部网络权重的最小公分母 $\kappa = \kappa_k$，令 $\widehat{Z}_{-1,k,r}=\{e^{1/\kappa}\}$、$Z_{-1,k,r}=\{\sigma(l_1),\dots,\sigma(l_k)\}$，此后归纳定义 $\widehat{Z}_{i+1,k,r}=\{e^{z/\kappa}\mid z\in Z_{i,k,r}\}$ 以及 $Z_{i+1,k,r}=\{R(z_1\cdots z_r)\}$。引入 $\kappa$ 后，任意有理权重的线性组合经指数运算都会变成 $\widehat{Z}_{i+1,k,r}$ 与 $e^{1/\kappa}$ 中元素的正整数幂乘积，从而确保任意图上第 $i$ 层的节点嵌入都落入足够大 $k$ 对应的 $Z_{i,k}$ 中。

证明的核心是一个双轨归纳：先证明只要 $\bigcup_{j=-1}^{i}\widehat{Z}_{j,k}$ 的任意有限子集在 $\mathbb{Q}$ 上代数独立，则 $\{1\}\cup\bigcup_{j=-1}^{i}Z_{j,k}$ 的任意有限子集在 $\mathbb{Q}$ 上线性无关；再由线性无关反推下一层 $\widehat{Z}_{i+1,k}$ 的代数独立性。从代数独立到线性无关的关键在于排除有理分式 $R(y)$ 的意外抵消：作者将多元单项式指数通过 $\beta$ 进制编码压成单变量幂次 $x^{B_\ell}$，再利用 $R(x)$ 在 $x\to 0^+$ 处的首项渐近行为（存在 $t\in\mathbb{Q}, r\in\mathbb{Z}\setminus\{0\}$ 使 $\lim_{x\to 0^+}(R(x)-t)/x^r \neq 0$）证明函数 $1, R(x^{B_1}), \dots, R(x^{B_m})$ 在 $\mathbb{Q}$ 上线性无关。反向一步则直接对 $S=\{1/\kappa\}\cup\{z/\kappa \mid z\in\bigcup_{j=-1}^{i}Z_{j,k,r}\}$ 应用 Schanuel 猜想：

$$\operatorname{trdeg}_{\mathbb{Q}}\bigl(\mathbb{Q}(S \cup \bigcup_{j=-1}^{i+1}\widehat{Z}_{j,k,r})\bigr) \ge |S| = \sum_{j=-1}^{i+1}|\widehat{Z}_{j,k,r}|$$

由于 $S$ 中元素均可由已有代数独立基经有理运算生成，该域恰好等于 $\mathbb{Q}(\bigcup_{j=-1}^{i+1}\widehat{Z}_{j,k,r})$，再由超越次数界（Lemma 1）立即得到所有层指数集合的联合代数独立性及各层集合两两不交。

**3. 有效单射性与图级可读出性：用 $C_i/A_i \notin \mathbb{N}$ 切断自环与邻居的混叠**

拥有跨层 $\mathbb{Q}$-线性无关性后，还必须确保每层更新函数 $\tilde{\lambda}^{(i)}$ 在实际可达输入上单射，才能应用 Xu et al. (2019) 风格的等价引理（Lemma 4）。在消息传递层中，若两个节点输出相同，因输入均严格为正且 $\sigma$ 在正半轴严格递增，激活前的线性组合必然相等。设节点 $v, u$ 的上一层嵌入分别为 $s_r, s_t \in Z_{i-1,k}$，邻居多重集中各嵌入 $s_\ell$ 的重数分别为 $\alpha_\ell, \beta_\ell \in \mathbb{N}$，则有：

$$C_i s_r + A_i \sum_{\ell=1}^{n}\alpha_\ell s_\ell = C_i s_t + A_i \sum_{\ell=1}^{n}\beta_\ell s_\ell$$

当 $s_r = s_t$ 时，$\mathbb{Q}$-线性无关性直接迫使所有 $\alpha_\ell = \beta_\ell$，即邻居多重集完全一致。而当 $s_r \neq s_t$ 时，比较 $s_r$ 的系数会得到 $C_i + A_i \alpha_r = A_i \beta_r$，即 $\beta_r - \alpha_r = C_i / A_i$；由于左右两侧的 $\alpha_r, \beta_r$ 均为自然数，条件 $C_i/A_i \notin \mathbb{N}$（且 $A_i, C_i > 0$ 故 $C_i/A_i \notin \mathbb{Z}$）立刻导出矛盾！这一简洁的数论条件正是防止「自身状态」被误认成「若干个同值邻居」的关键防线。进一步地，对任意有限批图取不交并，第 $L$ 层所有可能出现的节点嵌入仍落入同一个 $Z_{L,k}$ 且在 $\mathbb{Q}$ 上线性无关，因此简单的全局求和读出 $\lambda_G = \sum_{v \in V}\lambda^{(L)}(v)$ 也自动保持单射，使节点级与图级表达力同时对齐 $L$ 轮 1-WL。

**4. 基于虚拟节点的部分逆定理构造：将多项式依赖编译为 1-WL 与 GNN 的反例图对**

为了说明 Schanuel 猜想并非证明技巧的偶然产物，作者在略微增强的「带虚拟节点图」设定下证明了部分逆定理（Theorem 11 与 Corollary 12）。这里的虚拟节点使用独立权重 $A'_i, b'_i$ 且更新不依赖自身状态：$\lambda^{(i)}(u) = \sigma(A'_i \sum_{v\in N(u)}\lambda^{(i-1)}(v)+b'_i)$。当激活函数为 $\exp$ 且最终层输出维度为 1 时，虚拟节点的最终嵌入恰好是 $\exp(b'_L)$ 乘以各邻居对应值 $z_k = \exp(A'_L \lambda^{(L-1)}(v_k))$ 的单项式，指数即为邻居重数。

假设某图 $G$ 产生的集合 $\{z_1,\dots,z_n\}$ 在 $\mathbb{Q}$ 上代数相关，即存在非零整系数多项式 $P(z_1,\dots,z_n)=0$。把负系数项移到等号右侧即可得到两个单项式集合完全不交、系数均为正整数的多项式恒等式 $Q(z_1,\dots,z_n) = R(z_1,\dots,z_n)$。随后，作者把等式两边分别构造为两张图 $G_Q$ 和 $G_R$：每个单项式 $z_1^{\beta_{i,1}}\cdots z_n^{\beta_{i,n}}$ 用一个虚拟节点连向对应数量的点图副本 $(G, v_k)$ 来实现（有向边从虚拟节点指向副本，因而不改变副本内部节点的 1-WL 颜色与 GNN 嵌入），常数项用孤立虚拟节点实现，并在两侧补齐对方用到的普通图副本以抵消非虚拟节点的读出贡献。由于 $Q$ 与 $R$ 的单项式集合不交，$G_Q$ 与 $G_R$ 的虚拟节点邻居多重集不同，必定被 $L$ 轮 1-WL 区分；然而两者的全局求和读出恰好相差 $Q(z)-R(z)=0$，无法被该 GNN 区分，从而与「GNN 匹配 1-WL」的前提矛盾。对于 $\sinh$ 与 $\cosh$，作者先构造对称多项式 $R(x)=P(x)P(x^{-1})$ 并乘以公共单项式 $N$ 消去负幂得到 $S(x)$，再组合成 $T_{\pm}(x) = (e^{b'_L}S(x) \pm e^{-b'_L}S(x^{-1}))/2$，将其直接化为 $\sinh$ 或 $\cosh$ 虚拟节点读出的整系数线性组合，从而在相同反例图框架下完成推广。最终由 $\{e^{x_1},\dots,e^{x_n}\}$ 的代数独立性直接推得 $\operatorname{trdeg}_{\mathbb{Q}}\mathbb{Q}(x_1,\dots,x_n,e^{x_1},\dots,e^{x_n}) \ge n$，即 Schanuel 猜想在 GNN 计算所生数值上的受限版本成立。

### 一个完整示例
以最简设定 $\sigma = \exp$、各层共享 $C_i=1, A_i=2, b_i=0$ 且输入为 $N$ 维 one-hot 特征为例，初始化函数简化为 $\lambda^{(0)}(v) = \exp(\sum_{j=1}^N j\lambda(v)[j])$，于是第 0 层所有节点嵌入落在 $Z_0 = \{e^1, e^2, \dots, e^N\}$ 中，由于 $e$ 是超越数，它们在 $\mathbb{Q}$ 上线性无关。到了第 1 层，若某节点自身嵌入为 $z_0 = e^1$，且有 2 个嵌入为 $e^1$ 的邻居和 1 个嵌入为 $e^2$ 的邻居，则消息传递输出为 $\exp(e^1 + 2(e^1 + e^1 + e^2)) = (e^{e^1})^5 (e^{e^2})^2$。这里 $z_0$ 贡献的奇数次幂 $1$ 与邻居贡献的偶数次幂 $2\alpha$ 绝不可能混叠（体现 $C_1/A_1 = 1/2 \notin \mathbb{N}$），同时 Schanuel 猜想保证 $\{e, e^{e^1}, \dots, e^{e^N}\}$ 代数独立，因此不同 $(z_0, \text{邻居多重集})$ 对应不同的单项式，进而第 1 层所有可达嵌入再次在 $\mathbb{Q}$ 上线性无关，可以继续向第 $2, \dots, L$ 层递归传递。

## 实验关键数据
实验在 $N=500$ 张随机 Erdős–Rényi 图（顶点数 $n\in[20,100]$，连边概率 $2/n$，4 维 one-hot 特征 $\mathbb{Q}^4$）上进行。对每张图先运行 1-WL 直至第 $L$ 轮稳定，再构造对应 $L$ 层 AC-GNN，固定 $b_i=0$、共享权重 $C_i=C, A_i=A$，遍历 $\{0.01,\dots,0.1\}$、$\{0.1,\dots,1.0\}$、$\{1,\dots,10\}$ 三档权重，初始化为 $\tilde{\lambda}^{(0)}(x)=\sigma((2^{-1},2^{-2},2^{-3},2^{-4})\times x)$。判定采用严格二进制无舍入相等，出现 $\pm\infty$ 或 NaN 记为失败；在 `float32`、`float64` 以及软件模拟的 IEEE 754 `float128` 三种精度下测试 5 种 Schanuel 就绪激活函数与非 Schanuel 就绪基线 `ReLU`。

### 主实验
下表汇总了 `float32`、`float64` 与 `float128` 下各激活函数在严格无舍入判定时的 1-WL 精确匹配区间（来自正文 Figure 1 与附录 Figure 2–3 的完整热力图结果）：

| 激活函数 | 是否 Schanuel 就绪 | `float128` 100% 匹配区间（$C/A \notin \mathbb{N}$） | `float64` 表现（$C=0.01/0.1/1$） | `float32` 表现 |
|----------|--------------------|-----------------------------------------------------|----------------------------------|----------------|
| `sigmoid` | 是 | $A, C \in [0.1, 1.0]$ 及 $<0.1$ 全部达到 1.000 | $C=0.01$ 时 9/10 达到 1.000；大权重因趋近 1 精度不足而退化 | 小权重部分达到 1.000，大权重明显退化 |
| `tanh` | 是 | $A, C \in [0.1, 1.0]$ 及 $<0.1$ 全部达到 1.000 | $C=0.01, 0.1$ 多个配置达到 1.000；大权重饱和退化 | 整体略优于 `sigmoid`（表 1 中 $0.998$） |
| `sinh` | 是 | $A, C < 0.1$ 全部达到 1.000；$A,C \in [0.1,1.0]$ 部分达到 | 仅小权重达到 1.000，大权重快速退化 | 仅极小权重有效，权重增大后溢出 |
| `cosh` | 是 | $A, C < 0.1$ 全部达到 1.000 | 仅极小权重达到 1.000，中等权重即大面积溢出 | $C=0.1, A=0.7$ 时成功率仅 0.634 |
| `exp` | 是 | $A, C < 0.1$ 全部达到 1.000 | 仅小权重达到 1.000，大权重迅速溢出 | $C=0.1, A=0.7$ 时成功率仅 0.116 |
| `ReLU` | 否 | 几乎所有权重区间均无法达到 1.000 | 显著弱于 Schanuel 就绪激活函数 | 与 `float64`/`float128` 相比无明显变化 |

### 消融实验
附录 Table 1 在 `float32`、固定 $C=0.1, A=0.7$ 下定量拆解了不同 Schanuel 就绪激活函数的成功率与非有限值（`NaN`/`+∞`/`-∞`）溢出失败率，揭示了有界饱和与无界溢出两类数值瓶颈的本质差异：

| 配置（激活函数） | 1-WL 匹配成功率 | 非有限值失败率（溢出/NaN） | 说明 |
|------------------|-----------------|----------------------------|------|
| `tanh` | 0.998 | 0.000 | 有界函数，无溢出；剩余 0.002 为低精度舍入碰撞 |
| `sigmoid` | 0.982 | 0.000 | 有界函数，无溢出；随权重增大值趋近 1 导致区分度下降 |
| `sinh` | 0.974 | 0.022 | 无界函数，开始出现少量指数溢出 |
| `cosh` | 0.634 | 0.366 | 无界函数，全部失败（36.6%）均来自溢出 |
| `exp` | 0.116 | 0.884 | 增长最快，88.4% 的图发生指数溢出 |

### 关键发现
- **理论例外 $C/A \in \mathbb{N}$ 被实验精确复现**：在 `float128` 的完整 $A,C \in \{0.1, \dots, 1.0\}$ 网格（Figure 3）中，`sigmoid` 与 `tanh` 除了对角线及整数倍比值 $C/A \in \mathbb{N}$ 外，成功率全部精确等于 1.000，与理论条件丝毫不差。
- **浮点位宽结构决定不同激活函数的收益**：从 `float64`（11 位指数、53 位尾数）升级到 `float128`（15 位指数、113 位尾数）后，尾数位宽翻倍让有界函数 `sigmoid` 和 `tanh` 能分辨极其接近 1 的数值，因此在 $A, C > 1$ 区域也显著提分；而指数位仅增加 4 位，面对无界快速增长的 `sinh`/`cosh`/`exp` 仍很快耗尽动态范围，因而收益相对有限。
- **`ReLU` 的失效与精度无关**：即使提升到 `float128`，`ReLU` GNN 也没有实质改善，因为其数值在 `float32` 中本就已能精确表示，瓶颈来自 Khalife & Basu (2026) 指出的分段多项式表达力缺陷，而非浮点精度。

## 亮点与洞察
- **首次将超越数论猜想与神经网络表达力双向关联**：此前 Schanuel 猜想在机器学习中仅用于研究 sigmoid 前馈网络训练或验证的可判定性（计算复杂性层面），本文首次揭示它在 GNN 精确区分能力上的核心作用，并用虚拟节点反例证明这不是单向的证明技巧，而是结构性等价的征兆。
- **极其干净的 $C_i/A_i \notin \mathbb{N}$ 充分条件与共享整数权重**：无需针对每层或图规模精心调参，只要所有层共用 $C=1, A=2, b=0$ 即可在理论上实现任意深度的 1-WL 精确模拟，顺带给出了 Bravo et al. (2024) 公开问题的条件解答。
- **$\beta$ 进制降维与 $x \to 0^+$ 渐近分析的证明技巧**：在将 $\exp$ 推广到一般有理分式激活 $R(e^x)=P(e^x)/Q(e^x)$ 时，作者通过把多元指数编码为一元整数幂次，再用零点附近的首项展开证明函数线性无关，这一代数-分析结合的套路对其他指数型激活函数的单射性分析具有很强参考价值。
- **对精确区分 vs. 固定间隔分类的深刻对照**：结合 Khalife & Tonelli-Cueto (2025) 的结果（固定间隔下 ReLU 可表达 sigmoid 无法表达的一阶逻辑性质），本文说明激活函数的优劣高度依赖任务定义——追求零误差精确区分时平滑超越激活占优，而追求一致间隔分类时分段线性激活反而更强。

## 局限与展望
- **核心结论以未解猜想为前提**：正向定理完全依赖 Schanuel 猜想，目前数论界距离无条件证明该猜想仍有极大距离，且部分逆定理只推出了「GNN 计算所生数值上的受限 Schanuel 猜想」，尚未等价于无限制的完整猜想。
- **部分逆定理的附加假设偏强**：Theorem 11 要求存在特殊的无自环虚拟节点、最终层维度为 1，且仅覆盖 $\exp, \sinh, \cosh$，尚未推广到最常用的 `sigmoid`、`tanh` 或无虚拟节点的标准 AC-GNN。
- **有限精度下的数值可分辨性瓶颈**：实验表明，即便理论上是单射的，当层数加深或权重偏大时，标量嵌入会迅速饱和到 1 或发生浮点溢出，在 `float32`/`float64` 实际训练与推理中难以保持足够间隔；未来可探索结合归一化、多维嵌入或更高阶 $k$-GNN / 全局读出架构的扩展。

## 相关工作与启发
- **vs Xu et al. (2019) / Aamand et al. (2022) (GIN 等非统一 ReLU 构造)**：他们用常数深度 ReLU GNN 匹配 $L$ 轮 1-WL，但网络构造依赖图规模上界（非统一）；本文在 Schanuel 猜想下实现了对所有图规模统一的常数深度 1 维有理权重构造，代价是需要超越型激活函数且缺乏固定分类间隔。
- **vs Bravo et al. (2024) / Amir et al. (2023) (解析激活统一实数权重构造)**：他们证明内部维度 1 的解析激活 GNN 对几乎所有实数权重可统一匹配 1-WL，但无法保证存在有理权重或各层共享权重；本文补上了有理/整数权重与跨层共享权重两块关键拼图，但依赖 Schanuel 猜想且限定在指数有理分式激活族。
- **vs Rosenbluth & Grohe (2026) (循环有理权重 ReLU GNN)**：他们无条件地用有限精度有理权重和 ReLU 达到了 1-WL 极限，但必须允许循环步数随输入图动态增长（并通常需要图规模特征或全局聚合）；本文坚持严格的常数深度 $L$ 层模拟 $L$ 轮 1-WL，代价是从 ReLU 转向 Schanuel 就绪激活并引入数论假设。
- **vs Khalife & Basu (2026) / Khalife & Tonelli-Cueto (2025) (激活函数表达力对比)**：前者证明常数深度分段多项式（如 ReLU）GNN 连 2 轮 1-WL 都无法统一匹配，后者证明带一致间隔分类时 ReLU 强于 sigmoid；本文补齐了无间隔精确区分这一侧的拼图，完整勾勒出两类激活函数在不同表达力判据下的权衡。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将常数深度有理权重 GNN 表达力与 Schanuel 猜想建立双向联系，视角极其独特且结果深刻。
- 实验充分度: ⭐⭐⭐⭐ 作为理论工作，跨三种浮点精度与六种激活函数的网格实验清晰验证了理论边界与数值退化机制，若能补充更多图族与不同深度 $L$ 的定量分析会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 正文先给 one-hot 与 `exp` 的精简证明再将完整技术细节放附录，主线清晰、论证严谨。
- 价值: ⭐⭐⭐⭐⭐ 填补了统一常数深度 GNN 有理权重表达力的关键理论空白，并为理解激活函数与浮点精度在图学习中的角色提供了持久洞察。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Constant-Factor Local Approximation for Bipartite Densest Subgraph](constant-factor_local_approximation_for_bipartite_densest_subgraph.md)
- [\[ICLR 2026\] On the Expressive Power of GNNs for Boolean Satisfiability](../../ICLR2026/graph_learning/on_the_expressive_power_of_gnns_for_boolean_satisfiability.md)
- [\[ICLR 2027\] Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria](multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria.md)
- [\[NeurIPS 2025\] Elastic Weight Consolidation for Knowledge Graph Continual Learning: An Empirical Evaluation](../../NeurIPS2025/graph_learning/elastic_weight_consolidation_for_knowledge_graph_continual_learning_an_empirical.md)
- [\[ACL 2026\] Autonomous Knowledge Graph Exploration with Adaptive Breadth-Depth Retrieval](../../ACL2026/graph_learning/autonomous_knowledge_graph_exploration_with_adaptive_breadth-depth_retrieval.md)

</div>

<!-- RELATED:END -->
