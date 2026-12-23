---
title: >-
  [论文解读] Transformers Can Implement Preconditioned Richardson Iteration for In-Context Gaussian Kernel Regression
description: >-
  [ICLR 2027][优化/理论][上下文学习] 本文显式构造了一个标准单头 Softmax 注意力 + ReLU MLP Transformer，通过前向传播近似执行对偶高斯核线性系统的行和预处理 Richardson 迭代，以 $\mathcal{O}(\log(1/\epsilon))$ 层深和 $\mathcal{O}(\sqrt{N/\epsilon})$ MLP 宽度给出端到端预测误差保证，并在从零预训练的 GPT-2 模型上通过逐层探针与诱导权重验证了模型随深度逐步逼近精确高斯 KRR 解。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "上下文学习"
  - "高斯核岭回归"
  - "预处理 Richardson 迭代"
  - "Softmax 注意力"
  - "ReLU 样条逼近"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Transformers Can Implement Preconditioned Richardson Iteration for In-Context Gaussian Kernel Regression

**会议**: ICLR 2027  
**arXiv**: [2605.08475](https://arxiv.org/abs/2605.08475)  
**OpenReview**: [https://openreview.net/forum?id=q8pW2J584L](https://openreview.net/forum?id=q8pW2J584L)  
**领域**: 优化/理论  
**关键词**: 上下文学习, 高斯核岭回归, 预处理 Richardson 迭代, Softmax 注意力, ReLU 样条逼近  
**网页版**: [https://papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/](https://papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/)  

## 一句话总结
本文显式构造了一个标准单头 Softmax 注意力 + ReLU MLP Transformer，通过前向传播近似执行对偶高斯核线性系统的行和预处理 Richardson 迭代，以 $\mathcal{O}(\log(1/\epsilon))$ 层深和 $\mathcal{O}(\sqrt{N/\epsilon})$ MLP 宽度给出端到端预测误差保证，并在从零预训练的 GPT-2 模型上通过逐层探针与诱导权重验证了模型随深度逐步逼近精确高斯 KRR 解。

## 研究背景与动机
上下文学习（in-context learning, ICL）让预训练 Transformer 在不更新参数的前提下，仅靠单次前向传播即可根据提示中的输入-输出示例预测新查询。在线性回归等线性任务上，现有理论已经较为清晰地将 Transformer 的逐层计算解释为梯度下降、预处理梯度下降或牛顿类迭代等经典优化算法。然而，一旦进入非线性上下文学习场景，这一算法视角的机理仍不明确。核岭回归（kernel ridge regression, KRR）是最自然的非线性检验对象：它在输入上是非线性的，但数学形式显式，且在高斯过程（Gaussian process, GP）回归任务上与贝叶斯后验均值严格一致。

既有非线性 ICL 理论大多从原问题（primal RKHS）出发，将注意力机制解释为再生核希尔伯特空间（RKHS）中的核梯度下降或泛函梯度下降。但这类分析存在关键缺口：若要给出严格的收敛保证，往往需要把标准 Softmax 注意力替换为无归一化分母的核化注意力；而一旦保留标准 Softmax，它对应的是带上下文自适应学习率的核梯度下降，既缺少端到端预测误差界，也未明确在不魔改架构、不直接暴露注意力分母的前提下，标准 Softmax 注意力加 ReLU MLP 能否构成一个收敛的 KRR 求解器。同时，从零训练的 GPT 风格模型在实证上到底在多大程度上逐层逼近精确高斯 KRR，也缺乏细粒度的逐层诊断。

本文跳出原空间梯度下降视角，转而直接求解 KRR 的对偶核线性系统 $({\bm{K}}+\lambda {\bm{I}}){\bm{w}}={\bm{y}}$。作者注意到，当注意力原始打分为高斯核对数 $-\|{\bm{x}}_i-{\bm{x}}_j\|^2/(2v^2)$ 时，Softmax 归一化恰好输出行归一化核矩阵 ${\bm{D}}^{-1}{\bm{K}}$（其中 ${\bm{D}}=\mathrm{diag}({\bm{K}}\mathbf{1})$ 为行和矩阵），这天然就是对偶系统的行和预处理器。**核心 idea：利用标准 Softmax 注意力承担跨 token 的行归一化核矩阵乘法，配合虚拟 token 与单隐层 ReLU 样条 MLP 近似 token 内的标量算术，从而在标准 Transformer 前向传播中端到端实现非精确行和预处理 Richardson 迭代来求解高斯 KRR。**

## 方法详解

### 整体框架
给定上下文训练样本 $\{({\bm{x}}_i, y_i)\}_{i=1}^N$、查询点 ${\bm{x}}_{N+1}$ 以及前置的虚拟 token ${\bm{x}}_0=\mathbf{0}$，本文构造的输入矩阵 ${\bm{Z}}\in\mathbb{R}^{(d+11)\times(N+2)}$ 为每个 token 预留了样本特征、标签、待更新对偶权重 $w_i$、平方范数 $\|{\bm{x}}_i\|^2$、5 维中间缓存槽以及虚拟/测试 token 指示位 $s_i, t_i$ 和常数位 $1$。整个单头标准 Transformer 由 $2L+5$ 个标准块顺序组成，分为读入、迭代、读出三个阶段：前向传播先提取行和预处理器的近似逆，再反复执行 $L$ 步非精确行和预处理 Richardson 更新以逼近精确对偶系数 ${\bm{w}}^*$，最后在测试 token 位置去除 Softmax 归一化缩放并输出预测值 $\sum_{i=1}^N w_i^* \mathcal{K}({\bm{x}}_i, {\bm{x}}_{N+1})$ 的近似。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入序列 Z<br/>虚拟 token + N 个样本 + 查询 token"] --> B["对偶系统与行和预处理<br/>3 块读入：借虚拟 token 还原 D⁻¹ 与 ηD⁻¹y"]
    B --> C["迭代求解阶段<br/>2L 块循环：Softmax 算 -D⁻¹Kw，MLP 更新 w"]
    C --> D["单维 ReLU 样条标量逼近<br/>各阶段 MLP 用自适应样条拟合 x/(1-x)、x²、1/x"]
    D --> E["读出阶段与反归一化<br/>2 块读出：恢复无归一化核加权预测"]
    E --> F["查询预测 readout(TF(Z))<br/>端到端 ε 误差界"]
```

### 关键设计

**1. 对偶系统与行和预处理：把 Softmax 归一化直接转化为预处理器**

在原 RKHS 空间用标准 Softmax 注意力做泛函梯度下降时，分母上的行和会引入难以控制的上下文相关步长；而如果强行暴露分母做精确除法，又会破坏标准 Transformer 架构。本文转而求解对偶线性系统 $({\bm{K}}+\lambda{\bm{I}}){\bm{w}}={\bm{y}}$（其中 $\lambda=\lambda_0 N$），并在左端乘以行和逆矩阵 ${\bm{D}}^{-1}=\mathrm{diag}({\bm{K}}\mathbf{1})^{-1}$，得到行和预处理 Richardson 迭代：

$${\bm{w}}^{(\ell+1)}={\bm{w}}^{(\ell)}+\eta\bigl({\bm{D}}^{-1}{\bm{y}}-{\bm{D}}^{-1}({\bm{K}}+\lambda{\bm{I}}){\bm{w}}^{(\ell)}\bigr)$$

这样一来，Softmax 注意力的归一化不再是障碍，反而恰好对应预处理所需的跨 token 算子 ${\bm{D}}^{-1}{\bm{K}}$。此外，与普通 Richardson 迭代相比，行和预处理使得稳定步长阈值 $2/\mathrm{eig}_{\max}({\bm{S}})$ 在不同上下文长度 $N$ 下几乎保持恒定（普通 Richardson 的阈值会随 $N$ 增大显著缩小），从而允许网络用单一固定步长 $\eta$ 适配不同提示长度。

为了在不修改 Softmax 的前提下拿到对角元 ${\bm{D}}_{ii}^{-1}$，读入阶段第 1 块利用前置虚拟 token ${\bm{x}}_0=\mathbf{0}$（标记 $s_0=1$）：通过构造查询与键投影，使得任意样本间内积为 $-\|{\bm{x}}_i-{\bm{x}}_j\|^2/(2v^2)$、与虚拟 token 内积为 $0$，且仅虚拟 token 的值向量非零。经过标准 Softmax 后，每个 token 精确得到 $k_i = 1/(1+\sum_{j'=1}^N \mathcal{K}({\bm{x}}_i,{\bm{x}}_{j'}))$。随后该块的 MLP 拟合一维函数 $x/(1-x)$ 得到 $\alpha_i \approx {\bm{D}}_{ii}^{-1}$，紧接着用两个仅含 MLP 的块将测试位 $\alpha_{N+1}$ 清零，并近似计算固定数据项 $\beta_i \approx \eta y_i \alpha_i$。

**2. 迭代求解阶段：注意力和 MLP 分工完成非精确 Richardson 更新**

每一轮 Richardson 迭代需要同时做跨 token 的核矩阵乘法和 token 内的标量组合。本文用一对标准 Transformer 块实现单步更新，清晰划分了两个子层的功能边界：第 1 个块的单头 Softmax 注意力屏蔽掉虚拟 token 和测试 token，值向量取 $-w_j$，直接精确输出 $p_i = -{\bm{D}}_{ii}^{-1}\sum_{j=1}^N \mathcal{K}({\bm{x}}_i,{\bm{x}}_j)w_j$，其后的 MLP 负责把测试位 $p_{N+1}$ 清零，防止测试 token 参与对偶系数更新。

第 2 个仅含 MLP 的块在每个训练 token 内部完成剩余的局部更新：利用恒等式 $uv = \frac{1}{4}[(u+v)^2-(u-v)^2]$ 将乘法 $w_i \alpha_i$ 转化为平方函数逼近，结合读入阶段缓存的 $\beta_i$ 和刚算出的 $p_i$，通过残差连接将 $w_i$ 更新为 $w_i + \Delta w_i$，同时顺手把缓存槽 $p_i$ 清零以便下一轮复用。由于 ReLU 逼近会引入微小扰动，实际执行的是带误差项的非精确预条件 Richardson 迭代。作者通过谱分析（Weyl 不等式）证明，只要步长 $\eta$ 满足 $0 < \eta < (\lambda_0 \epsilon_{\mathrm{flip}} + 1 + \lambda_0/\kappa_{\min})^{-1}$，误差传播矩阵 ${\bm{A}}$ 的算子范数严格小于 $1$，且每步迭代权重 $\|{\bm{w}}^{(\ell)}\|_\infty$ 一致有界，因此仅需 $L=\mathcal{O}(\log(1/\epsilon))$ 轮（即 $2L$ 个块）即可将迭代误差压到 $\epsilon$ 量级。

**3. 单维 ReLU 样条标量逼近：把 MLP 宽度压到 $\mathcal{O}(\sqrt{N/\epsilon})$**

以往 ICL 理论常引用与输入维度无关的通用单层 ReLU 逼近界，达到精度 $\epsilon$ 需要 $\mathcal{O}(\log(1/\epsilon)/\epsilon^2)$ 宽度，不仅阶数松弛，而且是非构造性的。本文指出，整个求解器中 MLP 只需要在已知有界区间上拟合三个具体的一维光滑函数：$x/(1-x)$（读入阶段还原 ${\bm{D}}_{ii}^{-1}$）、$x^2$（实现标量乘法 $y_i\alpha_i$、$w_i\alpha_i$ 与最终乘积）以及 $1/x$（读出阶段反归一化）。

因此，作者采用连续分段线性样条插值（配合 de Boor 均分原则选取自适应网格节点）来显式构造单隐层 ReLU 权重，将单个一维函数的逼近宽度从 $\mathcal{O}(\epsilon^{-2})$ 锐减至 $\mathcal{O}(\epsilon^{-1/2})$。综合各阶段区间尺度与误差容忍度后，全网最大 MLP 宽度满足 $W=\mathcal{O}(\sqrt{N/\epsilon}/(\lambda_0^{3/2}\kappa_{\min}))$；当固定实际正则化参数 $\lambda=\sigma^2$（即 $\lambda_0=\lambda/N$）时，所需深度和宽度分别退化为 $L=\mathcal{O}(N\log(N/\tilde{\epsilon}))$ 和 $W=\mathcal{O}(N^{11/4}/\sqrt{\tilde{\epsilon}})$，定量解释了为何更长上下文需要更深网络。

**4. 读出阶段与反归一化：从 Softmax 概率加权还原精确核预测**

经过 $L$ 轮迭代后，训练 token 中已存有逼近精确解的对偶系数 ${\bm{w}}^{(L)}$，但测试 token 若直接对训练样本做 Softmax 注意力，得到的输出仍带有归一化分母，即 $\widehat{p}_{N+1} = k_{N+1}\sum_{j=1}^N \mathcal{K}({\bm{x}}_{N+1},{\bm{x}}_j)w_j^{(L)}$（这里仅屏蔽虚拟 token，保留测试 token 自身使得分母恰好为 $1+\sum_{j'=1}^N \mathcal{K}({\bm{x}}_{N+1},{\bm{x}}_{j'})=1/k_{N+1}$）。

读出阶段用最后 2 个块消除这一缩放偏差：第 1 块用单头注意力算得 $\widehat{p}_{N+1}$，再用 MLP 拟合 $1/x$ 得到 $\widehat{k}_{N+1}\approx 1/k_{N+1}$；第 2 个仅含 MLP 的块对 $\widehat{k}_{N+1}/N$ 与 $\widehat{p}_{N+1}$ 用平方差恒等式近似二者乘积，并将结果写入测试 token 的标签槽位。结合迭代误差界与各阶段样条误差界，最终满足端到端预测误差 $|\mathrm{readout}(\mathrm{TF}({\bm{Z}})) - \sum_{i=1}^N w_i^*\mathcal{K}({\bm{x}}_i,{\bm{x}}_{N+1})| \le C_{\mathrm{sys}}\epsilon$，其中系统常数 $C_{\mathrm{sys}}$ 与提示长度 $N$ 无关。

### 损失函数 / 训练策略
在实证部分，作者并未按构造权重初始化，而是从零预训练标准 GPT-2 架构（12 层、8 头、$d_{\mathrm{model}}=256$、$d_{\mathrm{ff}}=1024$、Pre-LN、GELU、因果掩码、可学习绝对位置编码）。数据由零均值高斯过程 $f\sim\mathrm{GP}(0,\mathcal{K})$ 动态采样（输入维度 $d=5$，最大上下文 $N=40$，高斯核带宽 $v=1$，观测噪声 $\sigma_{\mathrm{train}}=0.05$），覆盖 Uniform $[-1,1]^d$、Gaussian $\mathcal{N}(0,0.6^2{\bm{I}}_d)$ 和 Spherical $\mathrm{Unif}(\mathbb{S}^{d-1})$ 三种输入分布。训练使用 AdamW 优化器（初始学习率 $10^{-4}$ 余弦退火至 $10^{-5}$、权重衰减 $10^{-4}$、批大小 64、共 500,000 步），对所有因果查询位置最小化带噪标签 MSE，并采用上下文长度课程（从 $n_{\mathrm{start}}=11$ 每 2,000 步增 2 直至 40）。为了诊断各中间层，作者冻结骨干并在每层隐藏状态上单独训练线性探针（同样 500,000 步）。

## 实验关键数据

### 主实验
论文实证结果主要以跨 5 个随机种子（每种 256 条全新 GP 序列）的逐层曲线图呈现（原文未提供汇总数值表格）。下表整理了核心理论复杂度与主实验（逐层预测误差对齐、诱导权重相似度 $\mathrm{SimW}$ 对齐及 5 种经典求解器对比）的关键设定与定性/定量结论：

| 评估维度 / 方法 | 设定或复杂度 | 关键观测与结论 |
|---|---|---|
| 显式构造 Transformer（固定 $\lambda_0$） | 深度 $2L+5$，$L=\mathcal{O}(\log(1/\epsilon)/\lambda_0)$；宽度 $W=\mathcal{O}(\sqrt{N/\epsilon}/(\lambda_0^{3/2}\kappa_{\min}))$ | 端到端预测误差 $\le C_{\mathrm{sys}}\epsilon$，$C_{\mathrm{sys}}$ 与上下文长度 $N$ 无关 |
| 显式构造 Transformer（固定 $\lambda=\sigma^2$） | $L=\mathcal{O}(N\log(N/\tilde{\epsilon}))$；$W=\mathcal{O}(N^{11/4}/\sqrt{\tilde{\epsilon}})$ | 所需深度随提示长度 $N$ 增长，与实证中长上下文需更深层收敛一致 |
| GPT-2 逐层 MSE（Spherical / Gaussian / Uniform） | $n\in\{2,10,15,20,25,30,35,40\}$，12 层探针读出 | MSE 随层深整体单调下降（前几层最陡）；短上下文更快贴近精确 KRR 基准线，末层在所有长度上均逼近精确 KRR |
| GPT-2 逐层诱导权重 $\mathrm{SimW}$ | $P=200$ 探测查询，$\tau=10^{-5}$ 岭回归恢复对偶权重，$n=40$ | 三种输入分布下，与精确高斯 KRR 对偶权重的余弦相似度随层深持续单调上升；长上下文需要更多层达到同等对齐度 |
| 对比 5 种经典迭代求解器 | Plain/Preconditioned Richardson、CG、GD、Nesterov GD | 更深 Transformer 层普遍匹配各求解器更靠后的迭代步；末层与 5 种求解器的最佳匹配 $\mathrm{SimW}$ 高度聚拢（因均收敛到同一精确 KRR 解） |

### 消融实验

| 消融配置 | 实验设置 | 关键现象与结论 |
|---|---|---|
| 随机初始化骨干 + 迁移探针 | 冻结随机骨干，直接复用训练骨干上训好的线性探针（$n=40$） | 三种分布下全层 $\mathrm{SimW}$ 接近 0，MSE 停留在首层水平，未出现逐层逼近趋势 |
| 随机初始化骨干 + 重训探针 | 冻结随机骨干，重新训练 500,000 步逐层线性探针（$n=40$） | 全层 $\mathrm{SimW}$ 仍接近 0，MSE 无明显下降，排除探针凭空拟合 KRR 的可能 |
| 原生末层读出（w/o 线性探针） | 去掉探针，直接将训练好的末层 LayerNorm 和预测头用于各中间层（Spherical, $n=40$） | 中间层 MSE 轨迹噪声更大，但末几层紧密逼近探针预测，且逐层 $\mathrm{SimW}$ 上升趋势与探针一致 |
| 核失配消融（Arc-cosine 核） | 模型与高斯过程数据不变，评估时改用 Arc-cosine 核做精确 KRR 与权重恢复 | 与 Arc-cosine KRR 的 $\mathrm{SimW}$ 显著偏低，且在后半层先升后降；预测误差也清晰分离，说明深层专门逼近数据生成所用的高斯核 |
| 测试噪声失配消融（$\sigma_{\mathrm{test}}$ 扫描） | 固定训练噪声 $\sigma_{\mathrm{train}}=0.05$，变化测试噪声计算 $\mathrm{MSE}_{\mathrm{TF}}/\mathrm{MSE}_{\mathrm{KRR}}$（$\lambda=\sigma_{\mathrm{train}}^2$） | 末层比值普遍趋近 1；$\sigma_{\mathrm{test}}$ 很小时比值略大于 1、很大时小于 1，符合有限层数（早停）充当额外正则化的解释 |

### 关键发现
- 逐层线性探针并未制造假象：无论是把训练好的探针迁到随机骨干，还是在随机骨干上重训探针，$\mathrm{SimW}$ 均停留在零附近；直接复用原生末层读出头也能复现相同的 $\mathrm{SimW}$ 逐层攀升趋势，说明探针主要只起到把中间隐状态校准到标量空间的作用。
- 核特异性与有限步早停效应：核失配实验证明深层计算并不是泛化地逼近任意核回归，而是精准对齐训练分布对应的高斯核；噪声扫描则揭示了有限深度 Transformer 相当于带固定正则化 $\lambda=\sigma_{\mathrm{train}}^2$ 的有限步迭代求解器，在极低噪声下因早停欠拟合略逊于精确 KRR，在高噪声下反而因隐式正则化略优于精确 KRR。
- 仅凭输出端 $\mathrm{SimW}$ 无法唯一辨认内部算法：因为 5 种经典求解器（普通/预处理 Richardson、CG、GD、Nesterov GD）都收敛到相同的精确 KRR 端点，末层 Transformer 与它们的最佳匹配相似度高度聚拢；同时普通与预处理 Richardson 在该任务下的谱条件数与迭代收敛速度相近。因此，“预处理 Richardson”这一具体机理定位主要源自本文的架构构造理论，而非单纯由输出相似度唯一反推。

## 亮点与洞察
- **从原空间转向对偶系统化解 Softmax 归一化难题**：以往工作把 Softmax 的分母看成实现核梯度下降的干扰项，而本文直接将行和归一化解释为对偶系统 $({\bm{K}}+\lambda{\bm{I}}){\bm{w}}={\bm{y}}$ 的行和预处理器 ${\bm{D}}^{-1}$，顺水推舟地完成了架构与算法的自然对接。
- **单维样条插值显著收紧 MLP 宽度界**：通过把所有跨特征算术拆解为 $x/(1-x)$、$x^2$、$1/x$ 三个一维光滑函数并利用自适应线性样条显式构造 ReLU 权重，作者把常见维度无关逼近的 $\mathcal{O}(\epsilon^{-2})$ 宽度压缩到 $\mathcal{O}(\sqrt{N/\epsilon})$，且给出了完整的参数构造配方。
- **虚拟 token 与平方差乘法的可复用构造技巧**：利用前置虚拟 token（类比 BOS token）在不暴露 Softmax 分母的前提下精确读出归一化因子 $k_i$，再借助 $(u+v)^2-(u-v)^2=4uv$ 让单隐层 ReLU 网络完成局部乘法，这套设计可直接迁移到其他需要在标准 Transformer 中模拟迭代线性系统求解器的理论构造中。
- **克制且诚实的实证解读**：作者没有过度宣称 $\mathrm{SimW}$ 曲线证明了 GPT-2 内部一定在跑预处理 Richardson，而是通过与 5 种经典求解器的对照清楚界定了“实证支持逐层逼近精确 KRR”与“理论建立预处理 Richardson 可行机理”之间的边界。

## 局限与展望
- 理论构造与实际预训练模型之间仍有鸿沟：构造网络依赖输入中显式附加 $\|{\bm{x}}_i\|^2$、前置虚拟 token、特定掩码模式以及单头/MLP-only 块交替结构，而实验验证使用的是标准多头因果 GPT-2，尚未在参数或内部表征层面证明预训练模型确实自发学出了预处理 Richardson 迭代。
- 仅适用于高斯核与有界 RKHS 设定：构造核心依赖 $\|{\bm{x}}_i-{\bm{x}}_j\|^2$ 可分解为内积与范数项的特殊性质（用于匹配 Softmax 指数），且误差界依赖于下界 $\kappa_{\min}=\exp(-2B_x^2/v^2)$，当数据范数 $B_x$ 较大或核带宽 $v$ 较小时，常数 $C_{\mathrm{sys}}$ 与宽度界会指数级恶化。
- 实证实验的规模与形式较受限：实验均在低维（$d=5$）、短上下文（$N=40$）合成高斯过程任务上进行，且结果全部以折线图展示，未报告表格化的精确数值误差或对更高维度、非高斯核以及更长上下文的扩展验证。
- 未来可探索的改进方向包括：作者在讨论中提到的将基于 RKHS 表示定理的求解器构造推广至再生核巴拿赫空间（RKBS），以及设计能够区分不同迭代求解器（例如借助中间层表征因果干预或动态步长分析）的机理可解释性实验。

## 相关工作与启发
- **vs Cheng et al. (2024) / Sander & Peyré (2024) / Dragutinović et al. (2025)**：这一系列工作在原 RKHS 空间将注意力解释为核或泛函梯度下降，但严格收敛保证需要去掉 Softmax 分母改用核化注意力；本文改从对偶核线性系统切入，在完整保留标准 Softmax 注意力与 ReLU MLP 的前提下给出端到端预测误差界。
- **vs Kang et al. (2026)（同期独立工作）**：该工作同样把注意力归一化与预处理 Richardson 迭代联系起来求解高斯过程后验，但其构造修改了 Transformer 架构，假设每步更新可直接读取上下文相关的注意力分母并做精确除法；本文坚持标准架构，用虚拟 token 恢复归一化信息、用 ReLU 样条近似算术，并完整分析了非精确迭代中的误差传播，同时补充了标准 GPT-2 的逐层实证诊断。
- **vs Ahn et al. (2023) / Fu et al. (2024) / Cole et al. (2026)**：前人针对线性回归或线性动力系统构造了实现预处理梯度下降、牛顿法或修正 Richardson 迭代的线性注意力 Transformer；本文将“迭代线性求解器 + 量化误差界”范式推广到了非线性高斯核回归与标准 Softmax 注意力，并揭示了注意力与 MLP 在跨 token 算子与 token 内算术上的清晰分工。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 Softmax 行归一化直接对应对偶 KRR 系统的行和预处理器，并结合虚拟 token 与自适应 ReLU 样条给出标准架构下的端到端构造，思路非常清晰巧妙。
- 实验充分度: ⭐⭐⭐☆☆ 围绕 GPT-2 设计了逐层探针、随机骨干/原生读出/核失配/噪声扫描及 5 种经典求解器对比，逻辑严密，但均局限于 $d=5, N=40$ 合成 GP 且缺少精确数值汇总表。
- 写作质量: ⭐⭐⭐⭐⭐ 结构工整，理论直觉与完整证明（附录 A–C）衔接紧密，对实证结论的边界表述尤为克制诚实。
- 价值: ⭐⭐⭐⭐☆ 为理解标准 Softmax Transformer 在非线性上下文学习中的算法机理和深度-宽度缩放规律提供了扎实的理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Can Transformers Learn Full Bayesian Inference In Context?](../../ICML2025/optimization/can_transformers_learn_full_bayesian_inference_in_context.md)
- [\[ICLR 2027\] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps](a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)

</div>

<!-- RELATED:END -->
