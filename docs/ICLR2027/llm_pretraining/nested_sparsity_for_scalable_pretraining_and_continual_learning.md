---
title: >-
  [论文解读] Nested Sparsity for Scalable Pretraining and Continual Learning
description: >-
  [ICLR 2027][预训练][嵌套稀疏性] 本文提出具有嵌套稀疏性的 Transformer 架构 NESTOR，通过按块进行的列路由同时实现注意力权重稀疏、注意力图稀疏与专家稀疏的层级组合，在 100M 至 1B 激活参数规模的语言模型预训练中相比同稀疏度 MoE 节省 1.13–1.29× 算力，并在持续预训练的领域适配与长上下文扩展中显著降低遗忘且随长度扩大算力优势。
tags:
  - "ICLR 2027"
  - "预训练"
  - "嵌套稀疏性"
  - "条件计算"
  - "混合专家"
  - "列路由注意力"
  - "持续预训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Nested Sparsity for Scalable Pretraining and Continual Learning

**会议**: ICLR 2027  
**arXiv**: [2610.31818](https://arxiv.org/abs/2610.31818)  
**OpenReview**: [https://openreview.net/forum?id=iSO6eRGxSg](https://openreview.net/forum?id=iSO6eRGxSg)  
**领域**: 预训练  
**关键词**: 嵌套稀疏性, 条件计算, 混合专家, 列路由注意力, 持续预训练  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/](https://papernotes.org/ICLR2027/llm_pretraining/nested_sparsity_for_scalable_pretraining_and_continual_learning/)  

## 一句话总结
本文提出具有嵌套稀疏性的 Transformer 架构 NESTOR，通过按块进行的列路由同时实现注意力权重稀疏、注意力图稀疏与专家稀疏的层级组合，在 100M 至 1B 激活参数规模的语言模型预训练中相比同稀疏度 MoE 节省 1.13–1.29× 算力，并在持续预训练的领域适配与长上下文扩展中显著降低遗忘且随长度扩大算力优势。

## 研究背景与动机
条件计算（conditional computation）已成为现代大语言模型突破算力瓶颈的核心路线，但主流混合专家（MoE）Transformer 几乎只把稀疏性放在 MLP 层：每个 token 虽然只激活少数专家 MLP，却在每一层都共用同一套注意力参数并对整个序列执行全局注意力。随着模型规模和上下文长度增长，注意力算子不仅占用了相当比例的激活参数，在长序列场景下更成为计算开销的主体。

现有针对注意力的稀疏化方法大多走向两个割裂的分支：以滑窗、哈希聚类或 top-K 块选择为代表的稀疏注意力（如 NSA、MoBA）只稀疏化注意力图，所有 token 仍共享同一组注意力权重；而混合注意力头（如 SwitchHead、MoH）只稀疏化注意力参数，token 仍需关注完整上下文。即便少数工作同时尝试稀疏化注意力与 MLP，也往往在每一层各自独立路由，既难以与 MoE 形成结构协同，在持续预训练中还会因共享注意力权重被新领域梯度反复改写而引发灾难性遗忘。

本文的切入角度是将 MoE 泛化 MLP 的思路对称地推广到注意力算子，并让两层路由按块层级嵌套：先由列路由器决定 token 进入哪些独立的「列」，每列内部维护专属的多层注意力与专属专家池，使单次路由同时稀疏化注意力参数、注意力上下文以及下级专家候选集。**核心 idea：构建块级列路由注意力与列内 MoE 层级嵌套的 NESTOR 架构，以随深度递增的活跃列调度和列注意力残差整合多路信息流，同步提升预训练算力效率、长上下文扩展收益与持续学习抗遗忘能力。**

## 方法详解

### 整体框架
NESTOR 将整个网络划分为 $B$ 个块（block），每个块包含 $M_\ell$ 层、$C$ 个并行「列」（column）。输入 token 序列进入每个块后，先由块首的列路由器一次性选出每个 token 的 $K_c$ 个活跃列；随后在块内全部 $M_\ell$ 层中，该 token 仅参与所选列的子序列因果注意力计算，并只激活这些列内部的专属专家以及少量跨列共享专家。每个活跃列维护独立的残差流，通过列注意力残差在层间聚合均值并在输出头处融合各列偏差，最终预测下一 token 概率分布。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入 Token 序列"] --> B["块级列路由与子序列注意力<br/>选 K_c 列，仅在同列 Token 间算因果注意力"]
    B --> C["列内嵌套专家与共享专家门控<br/>列专属专家路由 + 共享专家双路融合"]
    C --> D["渐进全局化的活跃列调度<br/>K_c 随块深度由 3 增至 C=8"]
    D --> E["列注意力残差与输出偏差融合<br/>跨块均值聚合 + 输出头引入各列残差偏差"]
    E --> F["下一 Token Logits 输出"]
```

### 关键设计

**1. 块级列路由与子序列注意力：一次路由同时稀疏化注意力参数与注意力图**

传统 MoE 所有 token 共用同一套注意力权重且关注全序列，导致长上下文下注意力计算呈二次增长且不同领域梯度相互干扰。NESTOR 将单个注意力算子替换为 $C$ 个参数独立的列注意力，并在每个块的入口处通过一个隐藏维度 128 的两层 GELU 路由器（训练期加输入依赖噪声、评测期关闭）为每个 token $x_j$ 选出 $K_c$ 个活跃列集合 $C_j$ 与归一化门控权重 $w_{jc}$。关键在于，每一列 $c$ 只收集被路由到该列的 token 子序列 $U_c = \{i \in [S] : c \in C_i\}$，并在 $U_c$ 内部执行标准因果多头注意力（RoPE 仍使用全局位置索引 $j$）。

$$a_j = x_j + \sum_{c \in C_j} w_{jc}\,\mathrm{Attn}_c\!\left(x_j,\,(x_i)_{i \in U_c,\, i \le j}\right)$$

这种设计让单次列路由同时决定了 token 使用的注意力参数和可见上下文，并沿用整个块内的 $M$ 层（等效于每列是一个深度为 $M$ 的小型 MoE Transformer）。在负载均衡条件下，每列子序列长度约为 $SK_c/C$，当每列分配 $H/K_c$ 个注意力头以对齐线性投影 FLOPs 时，注意力的二次项计算量从 $S^2D$ 降为 $\frac{K_c}{C}S^2D$。相比固定滑窗，列内上下文由内容动态决定，可跨任意距离聚合相关 token。

**2. 列内嵌套专家与共享专家门控：将 MLP 稀疏性绑定到列级结构上**

仅做列路由注意力而继续使用全局共享的专家池并不能带来稳定的预训练收益（消融实验表明其与标准 MoE 持平）。因此，NESTOR 给每一列 $c$ 配备各自独立的 $E$ 个 SwiGLU 专属专家与专属路由器 $r_c$，使每个专家由二元组 $(c, e)$ 索引：token 进入列 $c$ 后，仅在该列的 $E$ 个专家中选出 $K_e$ 个（权重在列内全部 $E$ 个专家上做 softmax，保证 $K_e=1$ 时仍有梯度信号）。同时，每层保留 $E_s=8$ 个跨列共享专家（激活 $K_s=2$ 个），并通过一个线性 softmax 门控 $(\lambda_j^s, \lambda_j^p)$ 动态权衡共享专家与列专属专家的贡献：

$$u_{jc}^m = u_{jc}^{m-1/2} + \lambda_j^s \sum_{e \in E_j^s} \alpha_{je}^s\,\mathrm{MLP}_e^s(h'_j) + \lambda_j^p w_{jc} \sum_{e \in E_{jc}} \alpha_{jce}\,\mathrm{MLP}_{c,e}(h'_j)$$

共享专家宽度设为 $2D/K_s$、列专属专家宽度设为 $2D/(K_c K_e)$，保证每个 token 在任意块中的总激活 MLP 宽度恒为 $4D$。这种双层嵌套把「粗粒度上下文与特征子空间选择（列）」和「细粒度变换（列内专家）」解耦又对齐：理论分析指出，同列下的所有专家共享该列的注意力模式与值投影行空间，既减少了待估计的自由参数数量，又在持续学习时阻断了新领域梯度通过共享注意力值映射污染其他列的路径。

**3. 渐进全局化的活跃列调度：浅层稀疏降本、深层全量聚合**

若全网采用恒定较小的 $K_c$，模型在早期和深层都会因信息隔离过强而损失表征能力（如恒定 $K_c=2$ 损失高达 3.582）。作者在 200M 规模对比了 10 种 $K_c$ 调度方案后发现，固定 $C=8$ 并让活跃列数随块深度单调递增（7 个块依次取 $K_c = 3, 4, 5, 6, 6, 7, 8$，末块 $K_c=C$ 等价于全序列全局注意力）能在同等 FLOPs 预算下取得最优损失，且大部分层数集中在后半段较大 $K_c$ 的块中。这种「渐进全局化」策略与现代 LLM 交替使用局部与全局注意力的思路异曲同工，但早期局部操作是基于内容动态路由的列子序列而非固定位置窗口。

**4. 列注意力残差与输出偏差融合：稳定多列残差流的跨层交互**

由于每个 token 在块内同时激活 $K_c$ 条独立列流 $u_{jc}^m$，直接相加容易冲淡不同列的特有信息。NESTOR 将普通残差替换为改进的块级注意力残差（Attention Residual）：每一层的输入 $h_j$ 和 $h'_j$ 通过学习到的静态查询向量 $q$ 对 token 嵌入、所有先前块的输出以及当前块各列流的均值 $\bar{u}_j$ 做单位 RMS 归一化后的 softmax 加权求和（logits 除以 $\sqrt{D}$ 并乘以可学习标量增益 $g_i$ 以实现宽度无关缩放）。在最终输出头处，额外将每个块各活跃列相对于块均值的偏差 $u_{jc}^\ell - \bar{u}_j^\ell$ 作为候选源送入输出注意力残差（偏差增益初始化为 0），既避免归一化后重复累加相似均值流，又能保留各列特有的预测信号。

### 损失函数 / 训练策略
所有模型均仅使用标准下一 token 交叉熵损失，不加任何辅助负载均衡损失；列路由器与所有专家路由器均采用无梯度偏置更新（auxiliary-loss-free load balancing，步长 $\gamma = 10^{-3}$）维持负载均衡。优化器采用混合策略：注意力与专家权重矩阵使用 Muon（预训练基础学习率 0.01，动量 0.95 + Nesterov，5 次 Newton–Schulz 迭代，按 $\sqrt{D_{\text{out}}/D_{\text{in}}}$ 缩放更新）；嵌入层、输出头、路由器、归一化与残差参数使用 AdamW（预训练基础学习率 $3\times 10^{-4}$，$\beta=(0.9, 0.95)$），其中列路由器末层学习率额外除以 $128\sqrt{M}$ 以抵消跨 $M$ 层梯度累加。预训练在 DCLM-baseline（长度 4096）上按每激活参数 50 token 的比例训练；领域适配阶段冻结两个稀疏模型的路由器与偏置（关闭路由噪声）并更新其余参数；长上下文扩展阶段（8k–64k）将 RoPE 基频从 $10^4$ 依次提升至 $5\times 10^5$–$5\times 10^6$ 并微调全部参数。

## 实验关键数据

### 主实验
在 DCLM-baseline 4k 上下文预训练中，NESTOR 在 100M、200M、500M、1B 四个激活参数规模上均以不超过基线的训练 FLOPs（0.979–0.989×）和近似相等的总参数量取得最低留出集损失，按拟合缩放律 $L(F)=AF^{-\alpha}+L_\infty$ 折算，MoE 与稠密基线需消耗 1.13–1.29× 和 3.1–4.1× 算力才能追平：

| 规模（训练 Token） | 模型 | 总参数量 | 留出集损失 (nats) ↓ | 达到同等损失所需算力 |
|---|---|---|---|---|
| 100M (5B) | Dense Transformer | 0.14B | 3.578 | 3.1× |
| 100M (5B) | MoE Transformer | 0.37B | 3.386 | 1.17× |
| 100M (5B) | **NESTOR (本文)** | 0.38B | **3.356** | **1.00×** |
| 200M (10B) | Dense Transformer | 0.23B | 3.293 | 3.2× |
| 200M (10B) | MoE Transformer | 0.79B | 3.108 | 1.13× |
| 200M (10B) | **NESTOR (本文)** | 0.76B | **3.092** | **1.00×** |
| 500M (25B) | Dense Transformer | 0.55B | 2.953 | 4.1× |
| 500M (25B) | MoE Transformer | 2.41B | 2.793 | 1.29× |
| 500M (25B) | **NESTOR (本文)** | 2.44B | **2.758** | **1.00×** |
| 1B (50B) | Dense Transformer | 1.10B | 2.743 | 4.1× |
| 1B (50B) | MoE Transformer | 5.49B | 2.592 | 1.22× |
| 1B (50B) | **NESTOR (本文)** | 5.53B | **2.571** | **1.00×** |

在持续预训练两项任务上同样表现突出：
- **领域适配（32k 上下文，0.5B token，4 领域均值：Books / Math / Code / German）**：无回放时，500M NESTOR 平均目标域收益为 0.732 nats（与 500M MoE 的 0.734 及 1B Dense 的 0.735 持平），但 DCLM 遗忘仅为 **0.254 nats**（比 MoE 的 0.261 少 3%，而 1B Dense 高达 0.316，多遗忘 21%），且前向 FLOPs 仅为 MoE 的 0.84×；加入 25% 预训练数据回放后，NESTOR 平均遗忘降至 **0.073**（MoE 为 0.076，少 5%；Dense 为 0.087，多 13%），在 4 个领域上遗忘均最低。
- **长上下文扩展（4k → 64k）**：等 token（0.5B）下，NESTOR 在各长度上稳定保持预训练时的损失优势（64k 下 1B 模型 2.607 vs MoE 2.632）；等 FLOPs 下，因注意力计算占比随 $S$ 增大，NESTOR 相对 MoE 的 FLOPs 降至 0.80–0.84×，可多训练约 1.2× token，在 64k 长度使用新文档时 100M/200M/500M/1B 相对 MoE 的损失优势扩大至 **−0.047 / −0.037 / −0.061 / −0.058 nats**（即使仅重复原有文档也扩大至 −0.023 至 −0.047 nats）。

### 消融实验
在 200M（10B token）与 500M（25B token）规模拆解 NESTOR 各组件的贡献（Table 4，双种子以 `/` 分隔）：

| 配置（200M / 500M） | 总参数量 | 相对 FLOPs | 留出集损失 (nats) ↓ | 说明 |
|---|---|---|---|---|
| 200M MoE 基线 ($E=24, K_e=3$) | 787M | 1.00× | 3.108 / 3.113 | 全注意力 + 单一专家库 |
| 200M 细粒度 MoE ($E=48, K_e=6$, 半宽) | 781M | 1.00× | 3.107 | 拆小专家无额外收益 |
| 200M NESTOR ($C=1$, 仅保留双专家库与门控) | 787M | 1.00× | 3.116 / 3.113 | 无列路由时与 MoE 持平 |
| 200M 列路由注意力 + 跨列共享 MoE 专家库 | 843M | 0.98× | 3.097 | 仅注意力稀疏而无嵌套专家，优势有限 |
| **200M 完整 NESTOR（列路由 + 嵌套专家）** | 762M | 0.98× | **3.092 / 3.088** | 较 MoE 降 0.016–0.025 nats |
| 500M MoE 基线 | 2.41B | 1.00× | 2.793 | 较大规模基线 |
| 500M NESTOR ($C=1$) | 2.41B | 1.00× | 2.794 | 验证非双专家库带来的增益 |
| **500M 完整 NESTOR** | 2.44B | 0.98× | **2.758** | 较 MoE 降 0.035 nats |

### 关键发现
- **嵌套结构本身是核心增益来源**：单独拆细专家、单独引入共享/私有双专家库（$C=1$）、或仅做列路由注意力而共用 MoE 专家库，均无法复现完整 NESTOR 的损失下降，说明「列路由注意力 + 列内专属专家」的层级嵌套缺一不可。
- **列注意力残差与活跃列调度至关重要**：去掉注意力残差会使损失在各规模上升 0.073–0.086 nats（相当于 1.5–2× 算力损失），而列级注意力残差在 1B 规模开始显著优于合并版注意力残差；活跃列调度上，恒定 $K_c$（即便全注意力 $K_c=8$）均不如随深度渐进递增的 ramp-up 调度。
- **路由反事实与语料互信息分析揭示分工机制**：评测时打乱列路由会使损失暴增 0.40–0.74 nats（为 NESTOR 与 MoE 差距的 18–28 倍），证明列路由器确实学到了非平凡的上下文划分；有趣的是，列选择对语料来源的互信息极低（仅 0.05 bits），而列内专家路由携带主要领域信息（0.28 bits），且领域适配时冻结路由器后列分配仅变化 4.7%，体现出极高的跨领域稳定性。
- **对比滑窗注意力基线**：同等注意力计算量的滑窗 MoE 虽然在中小规模接近 NESTOR，但随规模增大相对效率下降且拟合的不可约损失 $L_\infty$ 更高（1.38–1.69 vs NESTOR 的 1.36），表明内容驱动的动态列上下文比固定局部窗口更具扩展性。

## 亮点与洞察
- **注意力与 MoE 的对称统一及元架构视角**：将 MoE 泛化 MLP 的条件计算范式原样推广到注意力算子并按块嵌套，不仅把 Dense 与标准 MoE 统一为 $C=1$ 的特例，还提供了一个可把任意序列模型（如线性注意力、状态空间模型）塞入单列的通用元架构。
- **一箭双雕的路由设计与清晰理论闭环**：单次块级列路由同时实现注意力权重稀疏与注意力图稀疏，避免额外 token 级 Top-K 索引开销；第 5 节构建的层级潜变量线性统计模型（粗标签 $c$ 决定注意力模式与读子空间，细标签 $e$ 决定写映射）在解析上精准复现了预训练样本/算力乘数、长上下文收益增长 $R(S)=(S_0+S)/(S_0+\rho S)$ 以及共享值映射行空间重叠引发的遗忘机制。
- **可迁移的工程技巧**：输出头引入「各流相对均值的偏差」并零初始化其残差增益、列路由器末层学习率按 $1/(D_{\text{in}}\sqrt{M})$ 缩放以适配跨 $M$ 层梯度聚合、以及无辅助损失偏置负载均衡的层级复用，都可直接迁移到其他多分支或块级路由架构。

## 局限与展望
- **实验规模与下游评测覆盖不足**：作者坦承最大模型仅到 1B 激活参数（5.5B 总参数），且全部主实验和持续学习实验仅汇报留出集交叉熵损失，尚未验证该算力乘数在更大规模（如 10B+ 激活参数）、指令微调/RL 后训练以及真实下游基准（数学、代码、长文档 QA）上是否保持。
- **系统实现与硬件效率未充分报告**：论文以理论 FLOPs（含注意力二次项）作为主要对比基准，未报告真实 GPU 墙钟时间（wall-clock speed）和分布式通信开销；跨列 gather/scatter 与变长子序列因果注意力内核在实际集群上的吞吐率以及推理阶段 KV cache 的动态路由管理仍待验证。
- **单列内仍采用全因果注意力**：当前每列内部执行完整因果注意力，长上下文下理论 FLOPs 下界受限于平均活跃比例 $\rho$（约 0.75–0.81×）；后续可在列内结合稀疏注意力或线性注意力，形成双重长上下文加速，并探索动态调整 $K_c$ 调度或与任务自适应路由结合。

## 相关工作与启发
- **vs 稀疏注意力（NSA / MoBA / 滑窗注意力）**：它们通过固定窗口或查询级 Top-K 仅稀疏化注意力图、所有 token 仍共用同一套注意力参数，目标是低成本近似全注意力；NESTOR 通过列路由同时稀疏化参数与注意力图，且在预训练损失上直接超越全注意力 MoE 基线，两者可正交组合。
- **vs 混合注意力头（MoA / SwitchHead / MoH / ModuleFormer）**：这类方法仅把注意力头参数路由化，token 仍对全序列做注意力，且每层独立于 MLP 重新路由；NESTOR 在块级将列注意力与列内 MoE 绑定嵌套，消融证明只有这种嵌套而非单纯路由注意力才能带来稳定收益。
- **vs Expert-Choice 稀疏注意力（Piekos et al., 2025）**：后者由每个注意力头在每层独立选择固定数量 token 构成子序列注意力；NESTOR 改由 token 侧在块首一次选择多列并贯穿 $M$ 层，同时管辖注意力与专家，使稀疏结构具备层级一致性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将条件计算从 MLP 对称推广到注意力并与 MoE 形成块级层级嵌套，架构优雅且具元架构通用性。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 100M–1B 四档缩放律、四领域持续适配、4k–64k 长上下文扩展及细致路由反事实消融，但缺少下游任务指标与实测吞吐数据。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事清晰克制，主文直观、附录数学定义与超参完整，理论分析与实证现象一一对应。
- 价值: ⭐⭐⭐⭐⭐ 为下一代稀疏大模型架构开辟了超越纯 MLP MoE 的新维度，在长上下文与持续预训练场景具有很强启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] ADEPT: Continual Pretraining via Adaptive Expansion and Dynamic Decoupled Tuning](../../ICLR2026/llm_pretraining/adept_continual_pretraining_via_adaptive_expansion_and_dynamic_decoupled_tuning.md)
- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)
- [\[ACL 2026\] Data Mixing Agent: Learning to Re-weight Domains for Continual Pre-training](../../ACL2026/llm_pretraining/data_mixing_agent_learning_to_re-weight_domains_for_continual_pre-training.md)
- [\[ICLR 2027\] Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)
- [\[NeurIPS 2025\] Scalable Fingerprinting of Large Language Models](../../NeurIPS2025/llm_pretraining/scalable_fingerprinting_of_large_language_models.md)

</div>

<!-- RELATED:END -->
