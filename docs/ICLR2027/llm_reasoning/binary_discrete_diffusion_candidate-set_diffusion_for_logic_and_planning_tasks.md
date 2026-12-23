---
title: >-
  [论文解读] Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks
description: >-
  [ICLR 2027][Reasoning][离散扩散模型] 本文提出二值离散扩散（Binary Discrete Diffusion），将每个位置的噪声状态表示为词表上的候选词元集合（二值成员向量），在 $O(V)$ 计算复杂度下支持推理过程中的假设消除与恢复，在 Sudoku-Extreme、Boxoban 和图四着色等逻辑规划任务上持续超越掩码与均匀扩散基线，且在无条件语言建模上保持竞争力。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "离散扩散模型"
  - "候选集扩散"
  - "二值对称扩散"
  - "逻辑与规划推理"
  - "置信度引导采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/binary_discrete_diffusion_candidate-set_diffusion_for_logic_and_planning_tasks/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/binary_discrete_diffusion_candidate-set_diffusion_for_logic_and_planning_tasks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks

**会议**: ICLR 2027  
**arXiv**: [2610.28543](https://arxiv.org/abs/2610.28543)  
**OpenReview**: [https://openreview.net/forum?id=HT2l0P1E04](https://openreview.net/forum?id=HT2l0P1E04)  
**领域**: Reasoning  
**关键词**: 离散扩散模型, 候选集扩散, 二值对称扩散, 逻辑与规划推理, 置信度引导采样  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/binary_discrete_diffusion_candidate-set_diffusion_for_logic_and_planning_tasks/](https://papernotes.org/ICLR2027/llm_reasoning/binary_discrete_diffusion_candidate-set_diffusion_for_logic_and_planning_tasks/)  

## 一句话总结
本文提出二值离散扩散（Binary Discrete Diffusion），将每个位置的噪声状态表示为词表上的候选词元集合（二值成员向量），在 $O(V)$ 计算复杂度下支持推理过程中的假设消除与恢复，在 Sudoku-Extreme、Boxoban 和图四着色等逻辑规划任务上持续超越掩码与均匀扩散基线，且在无条件语言建模上保持竞争力。

## 研究背景与动机
离散扩散模型通过迭代去噪生成离散序列，天生支持任意顺序生成、并行更新与后期修正，因此被广泛视为逻辑推理、规划和约束生成任务的潜力范式。为了在有限推理步数下提升求解质量，近期研究大多聚焦于采样顺序优化、重掩码（remasking）、规划去噪或测试时搜索，却较少反思一个更底层的环节：前向加噪核本身以及它所定义的中间状态表示。

在当前主流的掩码扩散（masked diffusion）和均匀扩散（uniform diffusion）中，单个位置的词元身份在一次加噪事件中就会被彻底抹除——要么变成毫无信息的掩码符，要么跳变为另一个单一词元。这种表示在全局约束推理任务中存在明显错配：例如求解数独时，推理者往往先将某个格子从 $\{2,7,9\}$ 缩小到 $\{7,9\}$，随着相邻格子的决策修正再重新打开候选 $2$，最终收敛到唯一解 $7$。然而现有离散扩散核无法在状态本身显式表达"仍有若干候选合理"的局部不确定性，而一旦把状态空间直接扩展到所有候选子集 $\{0,1\}^V$，又会面临 $2^V$ 状态空间的组合爆炸难题。

本文从加噪过程本身切入，指出加噪核不仅决定如何破坏数据，更决定了中间时刻保留哪些信息以及网络预测如何转化为逆向转移速率，从而实质性改变模型学到的迭代计算模式。**核心 idea：将每个位置的候选词元集合（编码为 $\{0,1\}^V$ 二值成员向量）直接作为连续时间离散扩散的状态空间，利用腔体参数化（cavity parameterization）从常规 $V$ 路洁净词元预测中以 $O(V)$ 代价导出全部单比特翻转速率与精确采样更新，并结合置信度引导的 $\Psi$-采样器实现可逆的候选假设剪枝与重启。**

## 方法详解

### 整体框架
二值离散扩散将长度为 $L$、词表大小为 $V$ 的离散序列映射到二值超立方体 $(\{0,1\}^V)^L$ 上：洁净词元 $c$ 对应单元素集 $\{c\}$（独热向量），前向连续时间马尔可夫链（CTMC）通过独立翻转成员比特逐步向集合中加入或移除候选词元。在逆向生成阶段，网络输入当前候选集序列与重参数化时间 $\xi$，通过候选集嵌入层编码后，经与基线完全相同的 Diffusion Transformer 骨干输出每个位置的 $V$ 路腔体分布 $\mu_i^\theta$，再经重加权得到去噪分布 $\pi_i^\theta$，并由置信度引导的 $\Psi$-采样器在祖先桥更新与重加噪修订之间动态混合，最终在 $t_1$ 时刻解码出确定序列。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["洁净序列 Z_0<br/>单元素候选集 {c}"] --> B["二值候选集前向与逆向扩散<br/>对称/吸收比特翻转核"]
    B --> C["对数时间重参数化<br/>按互信息衰减分配训练时刻"]
    C --> D["腔体参数化与 O(V) 高效嵌入<br/>归一化求和嵌入 + V 路分布导出速率"]
    D --> E["置信度引导的 Psi-采样器<br/>位置置信度 + 候选置信度混合更新"]
    E --> F["最终去噪解码<br/>输出确定词元序列"]
```

### 关键设计

**1. 二值候选集前向与逆向扩散：用单比特翻转承载假设的消除与恢复**

为了让扩散状态本身保留部分已解出的不确定性，作者在二值超立方体 $\{0,1\}^V$ 上构造了两种连续时间前向过程：主打的二值对称扩散（binary symmetric diffusion）与作为单调对照的二值吸收扩散（binary absorbing diffusion）。在二值对称扩散中，给定洁净词元 $c$，每个成员比特以概率 $1-t$ 保持洁净值，否则从 $\{0,1\}$ 均匀重采样，等价于每个比特以概率 $t/2$ 偏离洁净值；在 $t \uparrow 1$ 时趋近于均匀随机子集。在二值吸收扩散中，洁净比特永不关闭，其余比特以概率 $t$ 独立激活，在 $t \uparrow 1$ 时趋近于全词表 $\mathbf{1}_V$。

由于两种过程的前向转移都只沿超立方体的边移动（每次仅翻转单个比特），每个状态在 $2^V$ 空间中仅有 $V$ 个汉明邻居。在二值对称扩散下，令前向翻转速率 $r_t = \frac{1}{2(1-t)}$、信噪比因子 $\rho_t = \frac{2-t}{t}$，通过去噪分布 $\pi_i^\theta(u \mid Z_t; t)$ 对洁净条件逆向速率求期望，即可直接得到关闭已有候选或重新打开非活跃候选的解析模型速率：

$$a_{i,u}^{\theta,\mathrm{sym}}(Z_t; t) = \begin{cases} r_t \big[\rho_t (1 - \pi_i^\theta(u \mid Z_t; t)) + \rho_t^{-1} \pi_i^\theta(u \mid Z_t; t)\big], & u \in Z_t^i, \\ r_t \big[\rho_t \pi_i^\theta(u \mid Z_t; t) + \rho_t^{-1} (1 - \pi_i^\theta(u \mid Z_t; t))\big], & u \notin Z_t^i. \end{cases}$$

修复错配的翻转相对引入噪声的翻转享有 $\rho_t^2$ 倍优势，且在 $0 < t < 1$ 内双向翻转均保持正速率，因此模型在推理早期误删正确候选后仍能在后续步骤中将其恢复；相比之下，二值吸收扩散的逆向过程只能单调剪枝候选集，一旦剪错无法回头，这正是对称核在困难推理实例上大幅领先吸收核的根本原因。

**2. 对数时间重参数化：校正大词表下二值扩散过快的信息流失**

二值扩散在大词表下面临一个独特痛点：第一个错误候选的加入就会把候选集规模翻倍，而后续错误候选只是扩大已然庞大的集合，且错误候选以与 $V$ 成正比的速率涌入。作者以独立均匀参考分布上的互信息 $I(Z_0^i; Z_t^i)$ 量化信息保留率，发现当 $V=1024$ 时，掩码与均匀扩散的信息损失大致随 $t$ 线性下降，而二值扩散则近似对数式陡降，若在线性时钟上均匀采样 $t$，绝大多数训练步都会落在几乎没有剩余信息的无效区间。

为此，作者引入时钟变换 $\xi \mapsto t$（$\xi \sim \mathrm{Unif}[0,1]$），并用雅可比权重 $dt/d\xi$ 重加权路径积分，从而在完全不改变连续时间 ELBO 目标的前提下重新分配训练时刻。采用对数映射 $t_{\log}(\xi) = t_1 (t_2 / t_1)^\xi$ 并将 $\xi$ 作为网络的时间条件输入后，二值核的信息保留率随 $\xi$ 近似呈线性衰减，在大词表文本建模（$V \ge 1024$）上显著改善了优化稳定性；而在小词表逻辑任务（$V \le 9$）上线性时钟即可充分训练。

**3. 腔体参数化与 $O(V)$ 高效嵌入：免去 $2^V$ 状态枚举的训练与表征**

直接对 $2^V$ 个候选子集建模在计算和显存上均不可行。本文采用腔体参数化：网络在每个位置仍只需输出常规的 $V$ 路正分布 $\mu_i^\theta(c \mid Z_t; t)$（理论上对应给定序列其余位置 $Z_t^{-i}$ 时洁净词元的条件分布），再将 $\mu_i^\theta$ 在当前活跃候选上乘以 $\rho_t^2$（对称核）或限制到活跃候选（吸收核）并归一化，即可在 $O(V)$ 时间内得到去噪分布 $\pi_i^\theta$ 及全部 $V$ 条单比特翻转速率，路径 ELBO 损失也只需对每个位置的 $V$ 个汉明邻居求和。

在输入侧，为避免构建 $2^V$ 大小的嵌入表，作者直接复用常规词表嵌入矩阵 $E \in \mathbb{R}^{V \times d}$，将候选集成员向量做 $\ell_2$ 归一化后映射为候选集嵌入：

$$e(z) = \frac{1}{\sqrt{|z|}} \sum_{c \in z} E_c, \qquad e(\emptyset) = 0.$$

当候选集退化为单元素 $\{c\}$ 时该式自然还原为标准词元嵌入 $E_c$，计算复杂度仍为 $O(V)$。除这一输入层外，二值扩散与掩码、均匀基线使用完全相同的 Transformer 架构，从而确保所有性能差异均来自加噪核与状态表示本身。

**4. 置信度引导的 $\Psi$-采样器：精准决定“重审哪些位置”与“重启哪些候选”**

在逆向采样中，祖先采样（ancestral sampling）利用洁净条件桥分布 $q_{s \mid t,0}(y \mid z, c)$ 按比特独立分解的特性，只需先从 $\pi_i^\theta$ 采一个洁净提案 $\widehat{Z}_0^i$，再独立采样各比特即可在 $O(V)$ 时间内实现精确一步多比特更新。但纯粹的祖先采样强依赖当前状态 $Z_t$，容易被早期决策错误锁死；相反，重加噪采样（re-corrupt sampling）通过遗忘当前状态并对洁净提案 $\widetilde{Z}_0^i$ 重新加噪到 $s$ 时刻，使每个位置在每一步都可修订。

本文在 $\Psi$-采样器框架下以逐位置权重 $\kappa_i$ 混合祖先更新与重加噪更新，并引入两层置信度引导。一是位置置信度：依据洁净提案在腔体或去噪分布下的置信度 $\mathrm{conf}_i$，按 $\kappa_i \propto \exp(-\gamma\,\mathrm{conf}_i)$ 与 $s_i \propto \exp(-\lambda\,\mathrm{conf}_i)$（保持全序列均值分别为 $\eta$ 和 $s$）把更多修订预算和更高噪声回退集中在不确定位置上。二是候选置信度：传统重加噪会均匀随机地重新打开替代候选，而本文记录每个候选 $u$ 最后一次出现在候选集时的去噪概率 $p_{i,u}$，在重加噪时按正比于 $p_{i,u}^\beta$ 的概率优先恢复更合理的候选，使自我修正更具针对性。

### 一个完整示例
以数独求解中的单个空格为例，初始高噪声时刻 $t=0.9$ 时该格可能包含随机子集 $\{1,2,4,7,9\}$；网络将所有格子的归一化候选嵌入求和送入 Transformer，结合同行同列同宫的已知提示与其他格的候选分布，给出该格的 $V=9$ 路去噪分布 $\pi_i^\theta$。随着时间推进，低概率候选 $1, 4$ 的关闭速率占优，候选集收缩为 $\{2,7,9\}$ 并进一步收窄到 $\{7,9\}$。若相邻格子的更新使得原假设发生冲突，位置置信度下降会提高该格的重加噪概率 $\kappa_i$，而候选置信度会根据历史记录的 $p_{i,2}$ 优先重新打开候选 $2$（而非随机引入明显违法的数字），在后续步中重新评估并最终稳定收敛为单元素 $\{7\}$。

### 损失函数 / 训练策略
模型通过最小化连续时间负 ELBO 的路径积分项进行训练，采用 Bregman 散度 $\Phi(a,b) = a\log(a/b) - a + b$ 对齐模型翻转速率与洁净条件目标速率；为避免 $t=0$ 与 $t=1$ 附近的速率奇异性，训练在内部时间窗口 $[t_1, t_2] = [0.01, 0.9999]$ 上进行，并结合低差异采样与基于梯度 RMS（EMA 0.99）的自适应时间重要性采样。逻辑规划任务统一采用 12 层、隐藏维度 512、8 头注意力的 43M 参数 Diffusion Transformer（AdamW，batch size 512，EMA 0.9999，每个核 5 个随机种子，Sudoku 训练 1M 步、Boxoban 2.5M 步、图四着色 300k 步）；文本任务采用约 92M（Text8 / TinyStories）和 214M（OpenWebText）非嵌入参数的 DiT，统一训练 131B tokens，其中 $V=1024$ 的 BPE 语料使用对数时间调度。

## 实验关键数据

### 主实验
逻辑与规划任务采用严格的单次尝试、无验证器求解率（Sudoku 与 Boxoban 参考预算 256 NFE，图四着色 64 NFE，5 种子均值与标准误）；困难子集分别为提示数 $\le 22$ 的 Sudoku（占 4.1%）、解长 $\ge 40$ 步的 Boxoban（占 19.8%）以及规模为训练集 10 倍（640 顶点、同平均度 9.6）的大图四着色。

| 任务 / 子集 | Binary Symmetric（本文） | Uniform | Binary Absorbing | Masked | 相对最强基线提升 |
|---|---|---|---|---|---|
| Sudoku-Extreme (All) | **96.27** (0.21) | 95.47 (0.21) | 91.24 (0.11) | 87.96 (0.16) | +0.80% |
| Sudoku-Extreme (Hard) | **92.66** (0.39) | 89.81 (0.47) | 81.08 (0.26) | 76.12 (0.10) | +2.85% |
| Boxoban (All) | **94.29** (0.30) | 92.38 (0.64) | 87.30 (0.81) | 91.26 (0.31) | +1.91% |
| Boxoban (Hard) | **84.65** (0.56) | 78.73 (1.20) | 69.13 (1.66) | 75.47 (0.69) | +5.92% |
| Graph Coloring (All) | **99.35** (0.00) | 99.01 (0.02) | 98.83 (0.02) | 97.44 (0.04) | +0.34% |
| Graph Coloring (Hard, 10×规模) | **64.13** (1.10) | 61.41 (0.34) | 54.77 (0.39) | 4.85 (0.33) | +2.72% |

无条件文本生成任务在验证集选定采样器后报告测试集 MAUVE（GPT-2 Large 特征，2 采样种子均值与标准误）：

| 数据集（长度 / 词表） | Binary Symmetric（本文） | Uniform | Binary Absorbing | Masked |
|---|---|---|---|---|
| Text8 ($L=256, V=27$) | **0.913** (0.001) | 0.896 (0.006) | 0.821 (0.000) | 0.854 (0.008) |
| TinyStories ($L=512, V=1024$) | 0.882 (0.006) | **0.904** (0.001) | 0.585 (0.011) | 0.850 (0.009) |
| OpenWebText ($L=1024, V=1024$) | 0.840 (0.001) | 0.822 (0.004) | 0.747 (0.004) | **0.871** (0.013) |

### 消融实验
下表汇总附录 Table 10 中采样器各组件逐级叠加对 Binary Symmetric 与主要基线在困难子集求解率（%）上的影响：

| 采样配置 | Sudoku Hard (Bin. Sym.) | Boxoban Hard (Bin. Sym.) | Graph Hard (Bin. Sym.) | Graph Hard (Bin. Abs.) | 说明 |
|---|---|---|---|---|---|
| Ancestral | 59.22 (0.34) | 64.17 (0.57) | 4.70 (0.24) | 0.00 (0.00) | 纯祖先采样，早期错误难修正 |
| Re-corrupt | 87.78 (0.40) | 81.89 (0.85) | 55.00 (1.01) | 0.58 (0.09) | 仅加入重加噪即带来最大跃升 |
| $\Psi$-sampler | 87.78 (0.40) | 81.89 (0.85) | 55.10 (1.00) | 0.58 (0.09) | 无置信度的固定混合 |
| + position conf. | 87.47 (0.21) | 83.60 (0.78) | 64.49 (1.20) | 19.96 (0.97) | 聚焦不确定位置，显著拉升大图与 Boxoban |
| + candidate conf. | **92.66** (0.39) | **84.14** (0.61) | 64.13 (1.10) | **54.77** (0.39) | 优先恢复高概率候选，Sudoku Hard +5.19% |

### 关键发现
- **对称核在困难外推场景优势持续放大**：三个逻辑规划任务呈现出完全一致的排序——Binary Symmetric > Uniform > Masked / Binary Absorbing，且随着数独提示数减少、Boxoban 步数变长或图规模外推至训练集的 10 倍，Binary Symmetric 相对 Uniform 的领先幅度进一步扩大（如 Boxoban Hard 领先 +5.92%），而 Masked 在 640 顶点大图上几乎完全崩溃（4.85%）。
- **重加噪与置信度引导缺一不可，且不同核受益维度不同**：从祖先采样切换到重加噪采样贡献了最大的单步增益（Sudoku Hard 从 59.22% 跃升至 87.78%，Graph Hard 从 4.70% 跃升至 55.00%）；在此基础上，候选置信度让 Binary Symmetric 在 Sudoku Hard 再涨 +5.19%，并让 Binary Absorbing 在大图四着色上从 19.96% 飙升至 54.77%。
- **负 ELBO 与最终求解率并不单调对齐**：尽管各核在测试集上的负 ELBO 十分接近（例如图四着色上 Masked 的 NELBO 为 0.0837 反而略优于 Binary Symmetric 的 0.0860），但最终单次求解率差距悬殊，说明中间状态表示与非祖先采样机制共同决定了实际推理能力。
- **文本生成保持竞争力**：在三个语料上没有单一核全面通吃，Binary Symmetric 在 Text8 取得最高 MAUVE（0.913），在统一熵工作点下于 Text8 和 TinyStories 均排名第一，在 OpenWebText 上高于 Uniform 而略逊于 Masked。

## 亮点与洞察
- **用状态空间设计而非外部搜索解锁推理能力**：在完全不引入候选集监督标签、符号推导规则或验证器重排序的前提下，仅通过把扩散状态改为候选集二值向量，就让同一套 43M Transformer 学会了类似约束传播的迭代假设维护。
- **将 $2^V$ 状态空间压缩回 $O(V)$ 的数学优雅性**：借助洁净条件下的比特独立性与腔体参数化，网络输出维度、输入嵌入、逆向翻转速率、路径 ELBO 乃至精确祖先桥采样全部保持 $O(V)$ 复杂度，工程接入成本极低。
- **从互信息视角诊断并修正噪声调度**：作者没有凭经验盲调调度，而是用独立均匀参考分布上的互信息曲线定量揭示了大词表下二值扩散的对数式信息坍塌，并用保持 ELBO 不变的对数时钟映射精准化解，这一分析工具可直接迁移到任意新型离散加噪核的设计中。
- **可迁移的候选级自我修正思路**：记录候选最后一次活跃时的去噪概率并按 $p_{i,u}^\beta$ 定向重启的机制，天然适合代码补全、程序合成或分子/生物序列设计等需要维护局部替代方案的约束生成场景。

## 局限与展望
- **大词表与大规模模型的扩展性尚未验证**：文本实验仅覆盖到 $V=1024$ 的自建 BPE 词表与 214M 参数规模；面对现代 LLM 常见的 $V \in [32\text{k}, 128\text{k}]$ 词表时，尽管单步复杂度为 $O(V)$，但归一化求和嵌入在候选集较大时可能出现严重表征拥挤，信息衰减也会更加剧烈。
- **前向加噪仍是语义无关的随机比特翻转**：当前对称核以相同概率引入任意错误候选，尚未利用词元间的语义相似性或任务结构先验来优先注入“合理干扰项”。
- **采样超参较多且依赖验证集网格调优**：置信度引导 $\Psi$-采样器包含温度 $T$、重加噪比例 $\eta$、置信度坐标以及 $\gamma, \lambda, \beta$ 等多个超参，虽然实验在公平预算下验证了增益，但在开放域任务上自动适配这些参数仍是待解问题。
- **改进方向**：未来可探索结构化/语义感知的候选加噪核、用二值索引或纠错码替换独热成员向量以压缩大词表维度，以及更精细的候选集聚合架构（如注意力加权或低秩投影）来支持更大规模的数学、代码与生物序列推理。

## 相关工作与启发
- **vs Masked / Uniform 离散扩散（MDLM, UDLM, SEDD）**：传统方法在词表（加掩码符）上做单词元跳变，难以表达局部未决的多个候选；本文在 $\{0,1\}^V$ 上维护候选集，并以相同架构与训练预算证明对称二值核在全局约束任务上具备系统性优势。
- **vs ShortListing Model（Song et al., 2025）**：ShortListing 在离散时间下逐步扩充候选短名单，在合适噪声调度下可视为本文二值吸收扩散的离散时间对应物；本文进一步提出连续时间统一框架，并证明允许候选“删而复现”的对称过程才是突破困难逻辑与规划任务的关键。
- **vs 连续单纯形扩散与部分掩码（Dirichlet / Simplex Diffusion, Partial Masking）**：单纯形方法通过连续概率向量保留不确定性，而本文坚持离散状态空间并用二值成员向量表达候选集，既保留了连续时间离散马尔可夫链的精确 ELBO 与桥采样解析解，又避免了连续松弛到离散词元的量化鸿沟。
- **vs 专用递归推理与搜索方法（HRM, TRM, Lattice Deduction Transformers）**：后者依赖专用递归架构、测试时搜索或策略内推导训练；本文刻意隔离加噪核变量，展示单靠改变离散扩散的中间状态表示即可在无验证器单次采样下大幅拉升推理上限，且与搜索/规划采样器正交可叠加。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将离散扩散状态提升为候选词元集合，并在 $O(V)$ 复杂度下给出完整的对称/吸收 CTMC 理论与候选置信度采样器，切入点非常扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 在三大逻辑规划基准（含困难外推子集）与三大文本语料上严格控制架构、训练预算和采样调优预算，5 种子统计与逐级消融完整。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨清晰，从状态表示错配、互信息时钟分析到采样机制层层递进，附录复现细节详尽。
- 价值: ⭐⭐⭐⭐☆ 为推理型离散扩散模型提供了极具启发性的新轴线（加噪核与中间表示），若后续能解决超大词表扩展问题，潜力巨大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)
- [\[ICLR 2026\] Improving Reasoning for Diffusion Language Models via Group Diffusion Policy Optimization](../../ICLR2026/llm_reasoning/improving_reasoning_for_diffusion_language_models_via_group_diffusion_policy_opt.md)
- [\[ICLR 2026\] On the Reasoning Abilities of Masked Diffusion Language Models](../../ICLR2026/llm_reasoning/on_the_reasoning_abilities_of_masked_diffusion_language_models.md)
- [\[ICML 2026\] Prism: Efficient Test-Time Scaling via Hierarchical Search and Self-Verification for Discrete Diffusion Language Models](../../ICML2026/llm_reasoning/prism_efficient_test-time_scaling_via_hierarchical_search_and_self-verification_.md)
- [\[ICLR 2026\] LaDiR: Latent Diffusion Enhances LLMs for Text Reasoning](../../ICLR2026/llm_reasoning/ladir_latent_diffusion_enhances_llms_for_text_reasoning.md)

</div>

<!-- RELATED:END -->
