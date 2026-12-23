---
title: >-
  [论文解读] Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width
description: >-
  [ICLR 2027][预训练][层级残差] 本文提出极简架构 Hierarchical Residuals（HiRes），将 Transformer 按层分块，在块内维持标准 $d$ 维 PreNorm 残差流、在块间维护更宽的 $D$ 维 PostNorm 外层残差流并通过可学习读写投影衔接，在仅使用标准稠密矩阵乘与归一化的前提下实现 1.30x 预训练算力效率提升，并在 500B token 的 OLMoE-1B-7B 预训练上降低 0.0208 训练损失、提升 1.14 个百分点下游平均准确率。
tags:
  - "ICLR 2027"
  - "预训练"
  - "层级残差"
  - "残差宽度解耦"
  - "预训练架构"
  - "缩放定律"
  - "PostNorm 边界归一化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width

**会议**: ICLR 2027  
**arXiv**: [2610.41711](https://arxiv.org/abs/2610.41711)  
**OpenReview**: [https://openreview.net/forum?id=LNuSGjmfwK](https://openreview.net/forum?id=LNuSGjmfwK)  
**领域**: 预训练  
**关键词**: 层级残差, 残差宽度解耦, 预训练架构, 缩放定律, PostNorm 边界归一化  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi/](https://papernotes.org/ICLR2027/llm_pretraining/hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi/)  

## 一句话总结
本文提出极简架构 Hierarchical Residuals（HiRes），将 Transformer 按层分块，在块内维持标准 $d$ 维 PreNorm 残差流、在块间维护更宽的 $D$ 维 PostNorm 外层残差流并通过可学习读写投影衔接，在仅使用标准稠密矩阵乘与归一化的前提下实现 1.30x 预训练算力效率提升，并在 500B token 的 OLMoE-1B-7B 预训练上降低 0.0208 训练损失、提升 1.14 个百分点下游平均准确率。

## 研究背景与动机
标准 PreNorm Transformer 依靠单一的恒等残差路径将隐藏状态逐层向深处传递，每个注意力或前馈子层都从归一化后的状态读取输入并将更新加回同一向量。这种设计极大降低了深层网络优化难度，但也隐式地把「跨深度传递信息的残差宽度」与「每层内部执行计算的工作宽度」锁死在同一维度 $d$ 上。近年兴起的残差扩展架构（如 AltUp、Hyper-Connections、VWN、mHC 和 Attention Residuals）从不同路径松绑了这一约束，它们的共同规律一是扩大了有效残差状态容量，二是显式或隐式地约束了残差幅度的增长。

然而，这些方法几乎都在每一个子层维护多流或历史状态并引入复杂的动态混合算子，导致严重的激活显存占用与带宽受限的 I/O 流量，实际训练中必须依赖算子融合、重计算、通信掩盖甚至定制 Triton 内核才能挽回吞吐。如果残差扩展的收益主要来自「更宽的残差状态」和「受控的残差尺度」本身，而非逐层精细设计的混合算子，那么是否存在一种改动极小、完全由标准算子构成且无需专用内核的方案？

本文选择按块而非逐层进行残差扩展：将相邻若干层打包为一个层块，块内完全保留原版 $d$ 维 PreNorm Transformer 层，只在块边界通过稠密线性投影与更宽的 $D$ 维外层残差交互，并在外层残差相加后施加 PostNorm 归一化来周期性重置幅度。**核心 idea：提出两级层级残差架构 HiRes，用块级稠密读写投影与边界 PostNorm 将外层残差宽度 $D$ 与单层计算宽度 $d$ 彻底解耦，在几乎不增加显存 I/O 且零定制内核的情况下释放残差宽度作为独立缩放维度的潜力。**

## 方法详解

### 整体框架
HiRes 将一个 $L$ 层、单层计算宽度为 $d$ 的解码器 Transformer 均匀划分为 $B$ 个连续层块，每块包含 $\ell_b = L/B$ 层（默认 $n = D/d = 2, B = 4$）。输入 token 嵌入先经由写入投影 $E \in \mathbb{R}^{D \times d}$ 升维至外层残差空间 $D$；随后依次经过 $B$ 个层块，每个块在入口处通过读取投影将 $D$ 维外层状态降维至 $d$ 维，在块内运行 $\ell_b$ 层原封不动的标准 PreNorm 注意力与 FFN 子层，再在出口处通过写入投影升维回 $D$ 维、与块前外层状态相加并执行边界 RMSNorm；全部块结束后，最终外层状态经由头部读取投影 $H \in \mathbb{R}^{d \times D}$ 映射回 $d$ 维并送入最终归一化与 LM Head 输出 logits。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入 Token 嵌入<br/>Embed Proj 升维 d -> D"] --> B
    subgraph B["两级层级残差循环（重复 B 个层块）"]
        direction TB
        B1["恒等偏置的读写接口<br/>读取投影 R_b 降维 D -> d"] --> B2["块内标准 PreNorm 层<br/>连续 2L/B 个 d 维子层"]
        B2 --> B3["恒等偏置的读写接口<br/>写入投影 W_b 升维 d -> D"]
        B3 --> B4["块边界 PostNorm 归一化<br/>与外层残差相加并做 RMSNorm"]
    end
    B --> C["Head Proj 降维 D -> d<br/>Final Norm + LM Head 输出"]
```

### 关键设计

**1. 两级层级残差循环：把稠密接口开销按深度摊销到块边界**

如果直接在每一个子层都引入从 $D$ 维到 $d$ 维的稠密读写矩阵，额外参数量和 FLOPs 高达 $\Theta(LDd)$，与 Transformer 本身的 $\Theta(Ld^2)$ 同阶，代价难以承受；而现有残差扩展方法（HC、VWN、mHC）为了压低每层开销，不得不采用跨流权重共享或低自由度混合，同时付出每层读写宽状态的显存 I/O 代价。HiRes 反其道而行之，直接采用表达力最无约束的全连接稠密投影，但将其调用频率从「每子层一次」降为「每块边界一次」。

具体来说，第 $b$ 个层块内部完整保留标准 $d$ 维 PreNorm 递推（记作复合映射 $\Phi_b$），块与块之间则维护一条 $D$ 维外层残差流：

$$x_{b,0} = R_b h_{b-1}, \qquad h_b = \mathrm{RMSNorm}_b\big(h_{b-1} + W_b \Phi_b(x_{b,0})\big)$$

其中读取投影 $R_b \in \mathbb{R}^{d \times D}$ 与写入投影 $W_b \in \mathbb{R}^{D \times d}$ 仅在块首尾各执行一次，将接口参数与算力开销从 $\Theta(LDd)$ 压缩至 $\Theta(BDd)$，且全网仅需在 $B+1$ 个块边界额外保存宽激活状态。这种设计不仅把 $D/d$ 暴露为独立于单层计算宽度 $d$ 的缩放变量，也让块内各层共享同一个子空间坐标系，在低 I/O 下即可达到与 4 倍宽结构化残差方法相当的表征质量。

**2. 块边界 PostNorm 归一化：融合块内 PreNorm 易优化性与块间尺度约束**

纯 PreNorm 架构虽然在反向传播时拥有畅通的恒等梯度路径，但前向传播中残差范数会随层数单调膨胀；在 HiRes 中，如果不对块间外层残差做任何约束，宽状态的幅度同样会无界增长。作者将「残差尺度调控」与「残差宽度扩展」剥离开来，在块内坚持标准 PreNorm 保证细粒度梯度稳定，仅在块出口的外层残差相加之后施加一次 PostNorm 风格的 RMSNorm。

为了验证这一机制的独立贡献，论文构造了等宽无外层残差的对照变体 HiNorm（即每 $L/B$ 层在残差流上插入一个 RMSNorm）。实验表明，单靠边界归一化就能在所有规模上稳定拉低缩放曲线，并在 $B=4$ 处达到最优；而 HiRes 在此基础上叠加外层残差扩展，使残差幅度只在块内适度增长、在每个块边界被周期性重置，显式实现了类似 HC/VWN/AttnRes 逐层混合所带来的隐式尺度调节效果。

**3. 恒等偏置的读写接口：消除训练初期坐标系与层参数的跷跷板效应**

在直接随机初始化稠密读写投影 $R_b, W_b$ 时，作者观察到模型在训练前期明显落后于基线，直到中后期才反超。其根源在于一种「跷跷板动态」：边界接口正在摸索该层块应当读取的子空间坐标系，而块内 Transformer 层同时在试图适配这个不断漂移的坐标系。

受 ReZero 与 LayerScale 等恒等偏置残差门控启发，HiRes 为每个读写接口引入独立的可学习标量门控 $\alpha_b^R, \alpha_b^W$，在截断/零填充恒等映射与可学习稠密矩阵之间插值：

$$R_b = \big(1 - \sigma(\alpha_b^R)\big)\Pi + \sigma(\alpha_b^R)\widetilde{R}_b, \qquad W_b = \big(1 - \sigma(\alpha_b^W)\big)\Pi^\top + \sigma(\alpha_b^W)\widetilde{W}_b$$

其中 $\Pi = [I_{d\times d}, 0_{d\times(D-d)}]$ 将 $D$ 维外层状态截断至前 $d$ 维，$\Pi^\top$ 负责零填充回 $D$ 维，所有门控在初始化时设为 $\sigma(\alpha) = 0.1$。这一参数化让训练起步阶段退化为近似标准残差流，为块内各层提供稳定坐标系，随后再平滑过渡到充分利用 $D$ 维扩展空间。

### 损失函数 / 训练策略
所有稠密与 MoE 实验均沿用标准自回归语言模型交叉熵损失与 OLMoE 训练配方（无额外辅助损失，MoE 沿用原版路由配置）。主架构实验基于 OLMo2 stage-1 语料（Dolma2 100,352 词表）、4,096 上下文长度、RMSNorm、RoPE、GQA（head dim 64, 4 KV heads, QK-norm）与 SwiGLU（$d_{\mathrm{ff}} = 4d$）；优化器为 AdamW（$\beta_1=0.9, \beta_2=0.95$, weight decay 0.1, grad clip 1.0），采用 2% 线性预热加余弦衰减至峰值学习率的 0.1，权重初始化标准差 0.02。默认超参为 $n = D/d = 2, B = 4, \sigma(\alpha)=0.1$。验证损失在 Paloma 11 个保留领域上取平均，下游准确率在 MMLU、ARC、HellaSwag、PIQA 等 12 项任务上取平均。

## 实验关键数据

### 主实验
在模型规模缩放实验（70M–626M，30B–350B tokens）中，拟合的损失-算力缩放定律 $L_f(C) = L_\infty + A_f(C/C_0)^{-\alpha_f}$（$L_\infty=2.101$）显示，达到验证损失 3.00 时基线所需 FLOPs 是 HiRes（$n=2, B=4$）的 **1.30x**。表 1 给出三种骨干规模下与主流残差扩展方法（均采用统一 Agent 优化后的 Triton 实现）的精度与系统效率对比，表 2 给出 500B-token OLMoE-1B-7B 长程预训练结果。

| 骨干 $(d, L)$ | 方法 | 训练损失 | 验证损失 | 下游平均准确率 (%) | 激活 I/O (每子层) | 峰值显存 (GiB) | 吞吐 (M tok/s) |
|---------------|------|----------|----------|---------------------|-------------------|----------------|----------------|
| (768, 12) | Baseline | 3.2228 | 3.1941 | 46.91 | $3d$ | 16.31 | 0.682 |
| (768, 12) | mHC-4 | 3.1625 | 3.1459 | **47.33** | $17d$ | 19.71 | 0.590 |
| (768, 12) | VWN-4 | **3.1578** | **3.1228** | 45.86 | $17d$ | 20.89 | 0.556 |
| (768, 12) | Block AttnRes-4 | 3.1943 | 3.1649 | 46.13 | $5.25d$ | 17.18 | **0.639** |
| (768, 12) | **HiRes (n=2, B=4)** | 3.1645 | 3.1300 | 47.15 | **4.58d** | **16.86** | 0.625 |
| (1024, 16) | Baseline | 3.0108 | 2.9734 | 48.76 | $3d$ | 21.49 | 0.419 |
| (1024, 16) | mHC-4 | **2.9633** | **2.9205** | 49.16 | $17d$ | 27.28 | 0.370 |
| (1024, 16) | VWN-4 | 2.9678 | 2.9231 | **49.57** | $17d$ | 28.84 | 0.354 |
| (1024, 16) | Block AttnRes-4 | 2.9912 | 2.9547 | 49.45 | $5.19d$ | 22.96 | **0.398** |
| (1024, 16) | **HiRes (n=2, B=4)** | 2.9663 | 2.9271 | 49.15 | **4.19d** | **22.22** | 0.389 |
| (1280, 20) | Baseline | 2.8524 | 2.8158 | 51.90 | $3d$ | 28.07 | 0.279 |
| (1280, 20) | mHC-4 | 2.8157 | 2.7671 | 52.49 | $17d$ | 36.89 | 0.240 |
| (1280, 20) | VWN-4 | **2.8068** | **2.7533** | 52.30 | $17d$ | 38.85 | 0.224 |
| (1280, 20) | Block AttnRes-4 | 2.8366 | 2.7871 | 51.48 | $5.15d$ | 30.33 | **0.263** |
| (1280, 20) | **HiRes (n=2, B=4)** | 2.8097 | 2.7697 | **52.76** | **3.95d** | **28.99** | 0.259 |

| 长程 MoE 预训练 (OLMoE-1B-7B, 500B tokens) | 训练损失 | 验证损失 | 12 任务平均准确率 (%) | ARC-C (%) | BoolQ (%) | HellaSwag (%) |
|--------------------------------------------|----------|----------|------------------------|-----------|-----------|---------------|
| Baseline (6.9B total / 1.3B active) | 2.3663 | 2.3491 | 64.24 | 44.70 | 66.39 | 73.19 |
| **HiRes (n=2, B=4, +83.9M params)** | **2.3455** (-0.0208) | **2.3311** (-0.0180) | **65.38** (+1.14) | **49.61** | **70.09** | **74.29** |

### 消融实验
在 $(d, L) = (768, 12)$、50B tokens 配置下逐项移除 HiRes（$n=2, B=4$）组件以及扫描扩展比 $n$ 与分块数 $B$ 的结果如下：

| 配置 | 参数量 | 训练损失 | 验证损失 | 说明 |
|------|--------|----------|----------|------|
| Baseline | 138.4M | 3.2228 | 3.1941 | 标准 PreNorm 基线 |
| HiNorm ($B=4$) | 138.4M | 3.1956 | 3.1714 | 仅边界 RMSNorm，验证损失降 0.0227 |
| HiRes ($n=1, B=4$) | 144.3M | 3.1869 | 3.1573 | 等宽接口与外层残差，略优于 HiNorm |
| **HiRes ($n=2, B=4$, 完整模型)** | 150.2M | **3.1645** | **3.1300** | 质量-开销拐点，比基线降 0.0641 |
| – Frozen random R/W | 150.2M | 3.1905 | 3.1614 | 冻结接口后升 0.0314，说明可学习投影必要 |
| – w/o boundary RMSNorm | 150.2M | 3.1874 | 3.1552 | 去掉边界归一化后升 0.0252，但仍优于基线 0.0389 |
| – w/o outer residual | 150.2M | 3.1899 | 3.1616 | 去掉外层残差后升 0.0316，退化为块间瓶颈 MLP |
| – w/o interface stabilization | 150.2M | 3.1686 | 3.1375 | 去掉门控升 0.0075，且训练前 5B tokens 明显落后基线 |
| HiRes ($n=0.75, B=4$) | 142.9M | 3.2034 | 3.1735 | 窄于计算宽度时劣于 HiNorm，印证收益核心来自增宽 |
| HiRes ($n=3 / 4, B=4$) | 156.1M / 162.0M | 3.1586 / 3.1591 | 3.1242 / 3.1251 | 超过 $n=2$ 后边际收益递减，基本沿平移缩放律走 |
| HiRes ($n=2, B=6 / 12$) | 155.0M / 169.1M | 3.1557 / 3.1540 | 3.1249 / 3.1172 | 超过 $B=4$ 后边际收益趋缓 |

### 关键发现
- **增益来自「尺度调控 + 残差增宽」的互补叠加**：HiNorm 单独贡献了约三分之一以上的损失下降，而将外层宽度从 $n=1$ 扩至 $n=2$ 带来同样显著的二次跃升；反过来把外层压窄至 $n=0.75$ 时即使参数更多也打不过 HiNorm，直接排除了「纯靠多加参数赢」的解释。
- **极深网络下缩放直线保持更好**：在固定宽度 $d=512$、深度从 8 层扩到 128 层的实验中，基线在 64→128 层出现明显收益折弯（验证损失 3.0555→2.9765），而 HiRes（$n=2, B=8$）几乎保持对数坐标下的直线下降（2.9986→2.9017），表明深层模型应同步增大分块数 $B$。
- **无需定制 Triton 内核即可逼近最优吞吐**：在 8 卡 FSDP 评测中，纯 PyTorch 实现的 HiRes 已达到基线 91.7%–93.0% 吞吐（显存仅增 5.5%–5.7%），而 mHC-4、VWN-4 和 Block AttnRes-4 在纯 PyTorch 下吞吐仅剩 55.2%–80.3%，必须依赖定制 Triton 融合才能提速 2–6 倍。HiRes 额外耗时主要落在 cuBLAS 稠密 GEMM，本身就是 GPU 高度优化的算子。

## 亮点与洞察
- **极简主义与工程可落地性的典范**：整个前向传播仅需在原版 Transformer 里改动不到 10 行代码，不触碰注意力与 FFN 内部结构，也不需要 Sinkhorn 迭代或跨层在线 Softmax 等定制内核，天然兼容现有分布式训练框架与编译器。
- **与潜空间压缩的对偶视角（Appendix G）**：从 $D$ 维持久外层状态的视角看，HiRes 等价于让注意力与 FFN 在压缩 $n$ 倍的 $d$ 维潜空间中连续演化多层后再写回主状态，把 MLA、LatentMoE 等模块级潜空间压缩思想自然推广到了残差层级。
- **对残差扩展文献的「去魅」式拆解**：通过引入 HiNorm 和 $n=1$ 两个精细对照，清晰回答了「复杂跨层混合算子的收益究竟有多少来自尺度调节、有多少来自增宽状态」，并给出可迁移的排查范式——凡是改动残差路径的工作，都值得先测等宽边界归一化基线。

## 局限与展望
- **未在固定算力预算下联合优化 $(d, D, L)$ 分配**：作者指出目前仅在给定骨干 $(d, L)$ 上外挂扩展比 $n=D/d$，尚未探索在总 FLOPs 恒定时「窄计算宽残差」与「标准宽计算」的最优帕累托前沿。
- **均分块边界与机制可解释性待深究**：当前将 $L$ 层等距划分为 $B$ 块，未研究网络浅层、中层、深层对宽残差读写频率的不同需求；宽外层状态究竟跨块保留了哪些信息、各子空间如何分工也仍缺乏表征层面剖析。
- **纯稠密接口在大规模与推理阶段的开销**：尽管在 6.9B MoE 中新增参数仅占总参数 1.2%，但仍占激活参数的 6.5%（83.9M），且块边界的 $D$ 维状态在超长上下文或流水线并行切分时（尤其块边界与 PP stage 不对齐时）的通信与推理解码带宽影响尚未评测。

## 相关工作与启发
- **vs HC / mHC / VWN**：三者在每层维护多条并行残差流并学习动态流间混合权重（mHC 额外做双随机流形投影以防发散），虽在个别规模上验证损失略低 0.005–0.016，但每子层激活 I/O 高达 $17d$（HiRes 仅 $3.95d$–$4.58d$）且峰值显存高出 20%–38%；HiRes 用块级稠密投影以 $2\times$ 宽度就追平它们的 $4\times$ 变体，工程门槛低得多。
- **vs Attention Residuals (AttnRes)**：AttnRes 通过沿深度维度的注意力检索历史层/块输出，其块级版本（Block AttnRes-4）在定制 Triton 下吞吐略高于 HiRes（93.7%–94.9% vs 91.7%–93.1%），但验证损失和 1280 宽下游准确率明显落后于 HiRes，且纯 PyTorch 吞吐落后约 11–18 个百分点。
- **vs Peri-LN / Mix-LN / HybridNorm**：这些工作通过调整归一化位置来调和 PreNorm 与 PostNorm 的矛盾，均保持残差宽度等于计算宽度；HiRes 的 HiNorm 变体与它们一脉相承，但进一步把边界 PostNorm 作为宽外层残差的尺度锚点，把归一化设计与宽度解耦结合到了一起。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 思路极其克制优雅，用块级两级残差与边界 PostNorm 抓住残差扩展的本质，而非堆叠复杂算子。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖模型尺寸缩放律、128 层深度缩放、四大竞品统一 Triton 基准、500B MoE 长程预训练与完整因子消融，非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、推导严谨、正反对照（HiNorm / $n=0.75$）极具说服力，附录的 I/O 推导与 Agent 调优轨迹信息量极高。
- 价值: ⭐⭐⭐⭐⭐ 代码改动不到 10 行、零定制内核即带来 1.30x 算力效率和明显 MoE 收益，对工业界大模型预训练架构设计具有很强实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)
- [\[ICLR 2026\] Pre-training under Infinite Compute](../../ICLR2026/llm_pretraining/pre-training_under_infinite_compute.md)
- [\[ICML 2026\] Decoupling the "What" and "Where" With Polar Coordinate Positional Embeddings](../../ICML2026/llm_pretraining/decoupling_the_what_and_where_with_polar_coordinate_positional_embeddings.md)
- [\[NeurIPS 2025\] Differentiable Hierarchical Visual Tokenization](../../NeurIPS2025/llm_pretraining/differentiable_hierarchical_visual_tokenization.md)
- [\[ICLR 2026\] Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](../../ICLR2026/llm_pretraining/dynamic_chunking_for_end-to-end_hierarchical_sequence_modeling.md)

</div>

<!-- RELATED:END -->
