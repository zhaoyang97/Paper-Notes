---
title: >-
  [论文解读] Copy-Paste Language Models
description: >-
  [ICLR 2027][预训练][语言模型预训练] 本文提出 Copy-Paste Language Models（CPLM），在标准 LM 头旁并联一个轻量级 Copy-Paste 指针头，以不到 1% 的参数与吞吐开销绕开 LM 头的低秩梯度瓶颈，在 135M 至 1.7B 规模的全注意力、滑动窗口、混合及 Gated DeltaNet 主干上全面提升预训练收敛速度、困惑度、SFT 推理与长上下文检索表现。
tags:
  - "ICLR 2027"
  - "预训练"
  - "语言模型预训练"
  - "拷贝粘贴机制"
  - "指针网络"
  - "Softmax 瓶颈"
  - "长上下文效率"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Copy-Paste Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.19247](https://arxiv.org/abs/2610.19247)  
**OpenReview**: [https://openreview.net/forum?id=RsR9OqpcE9](https://openreview.net/forum?id=RsR9OqpcE9)  
**领域**: 预训练  
**关键词**: 语言模型预训练, 拷贝粘贴机制, 指针网络, Softmax 瓶颈, 长上下文效率  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/](https://papernotes.org/ICLR2027/llm_pretraining/copy-paste_language_models/)  

## 一句话总结
本文提出 Copy-Paste Language Models（CPLM），在标准 LM 头旁并联一个轻量级 Copy-Paste 指针头，以不到 1% 的参数与吞吐开销绕开 LM 头的低秩梯度瓶颈，在 135M 至 1.7B 规模的全注意力、滑动窗口、混合及 Gated DeltaNet 主干上全面提升预训练收敛速度、困惑度、SFT 推理与长上下文检索表现。

## 研究背景与动机
自然语言和代码中充满了词元复现——在主流预训练语料 FineWeb-Edu 的 4k 上下文里，约 60% 的词元此前已经出现过。直觉上，拥有自注意力、归纳头（induction heads）和检索头（retrieval heads）的 Transformer 理应非常擅长从上下文中拷贝，但标准神经语言模型的输出端却让这一基础操作意外地难学。每个位置的输出都要经过维度远小于词表大小 $V$ 的线性 LM 头（隐藏维 $D \ll V$），这一低秩投影不仅在前向触发经典的 Softmax 瓶颈、限制可表达分布，更在反向传播时将 $V$ 维 logit 梯度大幅压缩到 $D$ 维空间，导致超过 99% 的梯度范数在到达主干之前就落入零空间。因此，即便主干本身足以建模拷贝机制，大词表下的标准 Transformer 在极简的合成重复任务上也会彻底失效。

这种困境背后的核心矛盾在于：拷贝的障碍并不在主干的上下文交互能力，而在输出端共享且静态的低秩 LM 头；过去面向 RNN 和编码器-解码器的指针网络（pointer networks）在 Transformer 时代被视为多余，近期将其重新引入解码器 LMs 的尝试又多局限于预训练之后的续训或无门控强制拷贝，既无法改善预训练期主干收到的梯度质量，也容易在目标词元未出现在上下文中时出错。

本文的切入角度是从输出侧开辟一条动态的、目标空间远小于词表的第二预测与梯度通路，将其直接纳入从头预训练。**核心 idea：在标准 LM 头旁增设一个指向历史上下文位置的轻量级 Copy-Paste（CP）头，由 LM 头通过虚拟 `<copy>` 词元决定是否开启拷贝、由 CP 头内置的可学习 `<sink>` 键在上下文无合适目标时回退至 LM 头，从而以极低开销同时缓解前向表达与反向梯度瓶颈，并顺带为局部主干提供全局上下文记忆。**

## 方法详解

### 整体框架
CPLM 在任意自回归语言模型主干的最终隐藏表示 $h_t \in \mathbb{R}^D$ 之上，将标准 LM 头与新增的 Copy-Paste（CP）头并联：LM 头负责从静态词表分布中预测下一词元，同时输出一个虚拟 `<copy>` 词元的概率作为开启拷贝通路的门控；CP 头则像单层自注意力一样，将当前查询与所有历史位置的拷贝键做点积，再把指向同一词元的历史位置概率聚合为上下文拷贝分布，并通过可学习的 `<sink>` 键保留回退至 LM 头的出口。最终的下一词元分布是两个头的凸组合，整个模型仅用标准下一词元交叉熵端到端训练，不需要任何辅助损失或拷贝监督。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    H["主干最终隐藏态 h_t"] --> LM["标准 LM 头<br/>词表分布 p_LM 与拷贝门控"]
    H --> CP["Copy-Paste 指针头<br/>历史位置注意力与词元边际化"]
    LM -->|开启门控 c_t| MIX["<copy>-<sink> 双向门控混合<br/>有效权重 λ_t = c_t (1 - s_t)"]
    CP -->|拷贝分布 p_CP 与回退率 s_t| MIX
    MIX --> OUT["混合下一词元分布 p(v|x_≤t)<br/>标准交叉熵端到端训练"]
```

### 关键设计

**1. Copy-Paste 指针头：用动态上下文位置替代静态大词表输出**
标准 LM 头的投影矩阵形状为 $V \times D$，当词表很大时，反向传播中 logit 梯度被严重压缩。CP 头不再锚定静态词表矩阵，而是将目标空间设为已出现的历史位置 $1, \dots, t$：它仅引入两组轻量投影矩阵 $W_Q, W_K \in \mathbb{R}^{D \times D}$（甚至降到 64 维也几乎无损），将当前隐藏态映射为查询、将各历史隐藏态映射为拷贝键，计算缩放点积注意力权重 $\alpha_t(\tau)$ 后，对发射相同词元的所有历史位置求和得到上下文拷贝分布：

$$p_{\mathrm{CP}}(v \mid x_{\leq t}) = \sum_{\tau \leq t\,:\,x_{\tau}=v} \alpha_t(\tau)$$

这一设计的关键不仅在于前向能直接把上下文里的词元搬到输出端，更在于反向传播时拷贝键矩阵的形状是 $t \times D$ 而非 $V \times D$。由于常见上下文长度远小于词表大小，CP 头在反向传播中保留的梯度范数远高于 LM 头（在序列早期位置可保留高达 85% 的梯度范数，而 LM 头损失超过 99%），为主干开辟了一条压缩极小的梯度通路。同时，对于滑动窗口或线性循环主干，仅需为每个历史词元缓存一个拷贝键，就能让输出头直接触达整个上下文。

**2. `<copy>`-`<sink>` 双向门控混合：兼顾零拷贝开销决策与安全回退**
如果直接把拷贝分布与词表分布做共享归一化（如 CopyNet）或无门控分区（如 Chang et al., 2023），模型在每一步解码都必须先算完拷贝注意力，且当目标词元不在上下文中时容易被强行拉向错误位置。CPLM 采用两级控制：首先在 LM 头词表中加入一个永不作为真实标签的虚拟词元 `<copy>`，将其在 $\mathcal{V} \cup \{\texttt{<copy>}\}$ 上 softmax 得到的概率 $c_t$ 作为拷贝开关，而词表分布 $p_{\mathrm{LM}}$ 仍在原词表 $\mathcal{V}$ 上计算；其次在 CP 头的键集合中增加一个可学习的 `<sink>` 键，其注意力概率 $s_t$ 表示"上下文里没有合适目标，退回 LM 头"。两者组合得到有效拷贝权重与最终混合分布：

$$p(v \mid x_{\leq t}) = (1 - \lambda_t)\,p_{\mathrm{LM}}(v \mid x_{\leq t}) + \lambda_t\,p_{\mathrm{CP}}(v \mid x_{\leq t}), \qquad \lambda_t = c_t\,(1 - s_t)$$

这种双向门控带来两项实用优势：一是在小窗口主干上，主干无法提前确认目标是否在远端上下文里，`<sink>` 提供了触发拷贝后的安全撤回机制；二是在推理采样或贪心解码时，由于 $c_t$ 由 LM 头先于拷贝注意力给出，采样可严格分为两阶段——仅当采到 `<copy>` 时才计算拷贝注意力，而在贪心解码下只要 LM 头前两名概率差满足 $(1 - c_t)(p_1 - p_2) \ge c_t$ 即可直接跳过拷贝计算。

### 损失函数 / 训练策略
CPLM 不引入任何额外辅助损失或显式拷贝标签，完全以混合分布 $p(v \mid x_{\leq t})$ 上的标准下一词元交叉熵端到端优化，超参数与基线完全一致（遵循 SmolLM2 配方，使用 AdamW 与 WSD 学习率调度，bf16 混合精度，词表大小 49,152，词嵌入与 LM 头权重绑定）。训练期通过融合核函数（fused kernel）计算 CP 头分布及其对损失的贡献，避免显式物化 $T \times T$ 的词表级拷贝矩阵；1.7B 规模下训练吞吐达到基线的 96.9%，而在 9B 和 30B 规模下吞吐差异收敛到 1% 以内，新增参数分别仅占 0.5% 与 0.2%。

## 实验关键数据

### 主实验
作者在 FineWeb-Edu 上从头预训练了 135M（20B tokens）、360M（20B tokens）和 1.7B（200B tokens）三个规模的模型，覆盖全注意力（Full）、滑动窗口（SW-256）、混合注意力（Hybrid 3:1）以及 135M 规模的 Gated DeltaNet（GDN / Hybrid-GDN）主干。下表汇总 1.7B 模型在预训练零样本评测（Table 1）、Tulu-3 监督微调（Table 2）及长上下文评测（Table 3 与 64k 单针检索）中的核心结果：

| 主干配置 | 变体 | 预训练零样本 Avg (%) | SFT Avg (%) | MATH / GSM8K (%) | LongBench 16k Avg | RULER / BABILong (0–16k) | NIAH 1k–64k Avg (%) |
|----------|------|----------------------|-------------|------------------|-------------------|--------------------------|---------------------|
| Full | Vanilla | 62.45 | 24.2 | 13.9 / 28.9 | 10.4 | 33.6 / 26.4 | 49.7 |
| Full | CPLM | **63.06** | **26.4** | **17.5 / 33.1** | **12.2** | **39.6 / 32.0** | **54.8** |
| Hybrid 3:1 | Vanilla | 62.22 | 24.3 | 16.5 / 27.9 | 9.5 | 33.2 / 27.7 | 58.2 |
| Hybrid 3:1 | CPLM | **62.59** | **25.5** | **17.4 / 30.4** | **14.3** | **37.8 / 32.9** | **83.6** |
| SW-256 | Vanilla | 61.63 | 18.9 | 7.2 / 18.6 | 7.4 | 7.9 / 13.8 | 14.3 |
| SW-256 | CPLM | **62.48** | **24.0** | **16.4 / 25.2** | **13.4** | **29.2 / 16.1** | **99.4** |

在收敛速度与内存前沿上，1.7B Full 和 Hybrid CPLM 达到基线最终损失的速度快 $1.25\times$，SW-256 CPLM 快 $2\times$；在 4k 上下文下，SW-256 CPLM 凭借每词元仅缓存一个拷贝键，以 $12\times$ 更低的每词元显存占用追平全注意力基线，且在 16k FinePDFs 外推评测中困惑度持续下降至 6.5–7（而所有基线在 1k 后反弹或发散）。此外，在极度优化的 NanoGPT speedrun 上，引入 CPLM 将既有纪录提速 11.3%。

### 消融实验
为验证收益究竟来自指针结构本身还是绕开 LM 头梯度瓶颈，作者在 135M 全注意力与 SW-256 主干上进行了输出机制对比（Table 8）、梯度阻断（Table 15）与无瓶颈的字节级语言建模（Table 16）干预实验：

| 实验配置（135M） | 评测指标 | 结果 | 说明 |
|------------------|----------|------|------|
| Vanilla（Full / SW-256） | FineWeb-Edu 验证 PPL | 16.34 / 16.88 | 基线（3 种子 std 为 0.015–0.037） |
| Chang et al. (2023) CPR（Full / SW-256） | FineWeb-Edu 验证 PPL | 16.33 / 16.62 | 无门控分区，落后于所有指针变体 |
| Sigmoid 门控 / Shared Softmax（Full） | FineWeb-Edu 验证 PPL | 15.94 / 15.88 | 与 CPLM 接近，但 Shared Softmax 无法跳过拷贝计算 |
| CPLM w/o sink（Full / SW-256） | FineWeb-Edu 验证 PPL | 15.87 / 16.10 | 小窗口下缺 sink 时 SW-256 性能下降明显 |
| CPLM w/ sink（Full / SW-256） | FineWeb-Edu 验证 PPL | **15.85 / 16.02** | 综合最优；FinePDFs @2k 达 13.31 / 13.82 |
| CPLM + stop-gradient（Full） | 验证 NLL / PPL | 2.786 / 16.22 | 切断 CP 头到主干的梯度后，相对基线仅剩约 25% 收益（−0.008 vs −0.031 nats） |
| 字节级 Vanilla vs CPLM（$V=257 < D=576$） | 验证 NLL（nats/byte） | 0.6908 vs 0.6918 | LM 头满秩无瓶颈时，即便模型仍高频触发拷贝（$c_t=0.339$）也几乎零收益 |

### 关键发现
- **梯度通路是核心归因，而非单纯的输出层增强**：切断 CP 头向主干的梯度后，模型不仅丢掉了约 75% 的 NLL 收益，还主动将拷贝概率从 0.21 压低到 0.046；而在无 Softmax 瓶颈的字节级模型中，CP 头几乎没有带来任何困惑度改善。这直接坐实了"缓解 LM 头反向梯度瓶颈"的机制解释，也解释了为何在 $c_t \approx 0$、完全不拷贝的词元上 CPLM 的 NLL 同样优于基线。
- **极小的拷贝键维度与独立文档 RAG 潜力**：将 CP 头查询/键维度从默认 $D=576$ 压缩到 64（缓存缩小 $9\times$），135M SW CPLM 的验证困惑度波动仍在 0.02 以内。在 HotpotQA 多文档检索微调中，即使完全对主干隐藏文档 KV、只让问题和回答通过独立编码好的文档拷贝键检索，CPLM 仍在 5 个干扰文档下保留 90–97% 精度，在 500 个干扰文档下达到 34–38% EM（与可见完整文档 KV 的模型持平或更优），缓存体积比全注意力 KV 缓存小 $50\times$。
- **主干归纳头大幅精简，且分布外泛化更强**：在随机重复序列探测中，1.7B CPLM 几乎完美拷贝，而主干在 $T=128$ 时仅学出 4 个归纳头（基线为 13–15 个），说明拷贝负担成功从主干卸载到 CP 头。在未训练过的多语言 FineWeb2 数据上，仅用英文预训练的 135M CPLM 困惑度相对下降 14%（阿拉伯语）至 22%（中文）。
- **局部与线性主干获益最大，但无法修复全注意力自身的位置外推崩溃**：SW-256 CPLM 在 1k–64k 单针检索上从 14.3% 跃升至 99.4%，GDN 与 Hybrid-GDN 同样在 OOD 文档上下降 1–6 PPL；然而全注意力 CPLM 在 16k 之后的 RULER 与 NIAH 中仍随主干一起失效，说明 CP 头不能替代主干本身的长度泛化能力。

## 亮点与洞察
- **用严谨的双向干预证伪直觉解释**：多数拷贝机制论文止步于"显式拷贝帮助罕见词或长距离复现"，本文通过 stop-gradient 阻断与字节级无瓶颈对照两项干净的实验，将主要收益锁定在"绕开 LM 头低秩反向梯度压缩"上，给出了极具说服力的机制解释。
- **将 `<copy>` 嵌入 LM 头词表实现两阶段按需计算**：把门控做成 LM 头的一个虚拟词元而非独立层，使解码器在运行拷贝注意力之前就能得知拷贝概率上限，既保持精确混合采样，又让贪心解码能在多数高置信度步骤直接跳过拷贝计算。
- **拷贝键作为独立、可复用的极简外置文档记忆**：在 HotpotQA 实验中展示文档可以彼此独立编码并仅保留单个拷贝键向量供跨查询复用，为亚二次方主干和低显存 RAG 提供了远轻于逐层 KV 缓存的新范式，且进一步结合 64 维拷贝键还能把显存再压一个量级。

## 局限与展望
- **实验规模上限与瓶颈随规模演变的未知性**：作者明确指出完整预训练只做到 1.7B 参数（9B/30B 仅测了速度与显存），随着模型隐藏维 $D$ 增大、$D/V$ 比值变大，LM 头梯度瓶颈会相对减弱，CPLM 在 7B–70B 乃至更大词表上的净收益幅度仍需实证。
- **仅支持单词元上下文内拷贝与长度外推边界**：CP 头只能缓解已出现在当前上下文中的词元瓶颈，尚不支持短语级（span）拷贝或跨语料外部检索；此外，在全注意力模型超出 YaRN 有效长度（如 32k/64k）时，CP 头无法挽救主干表示退化。
- **安全性与版权复现风险**：由于 CPLM 显著增强了逐字拷贝能力，在面对敏感信息或受版权保护的输入文本时，模型可能更忠实地原样复现上下文内容，部署前需要配套的对齐与防泄露评估。

## 相关工作与启发
- **vs Pointer-Generator (See et al., 2017) & CopyNet (Gu et al., 2016)**: 它们面向编码器-解码器架构从源序列拷贝，本文将其改造为解码器自回归上下文指针并系统验证于现代大规模预训练；虽然在困惑度上三者相近，但本文的 `<copy>`-`<sink>` 门控支持跳过不必要的拷贝计算，且首次揭示了其核心价值在于缓解 LM 头梯度瓶颈。
- **vs Chang et al. (2023) 指针分区**: 他们从前向 Softmax 表达瓶颈出发，在预训练后的 GPT-2/T5 上用无门控上下文分区续训；本文将其纳入从头预训练并加入 `<copy>`-`<sink>` 门控，实验表明无门控分区在 135M 预训练上全面落后于门控指针变体，且预训练后再加头无法弥补预训练期主干的梯度损失。
- **vs Neural Cache (Grave et al., 2017) & 预计算 KV 缓存 RAG（如 TurboRAG / CacheBlend）**: 推理期直接外挂调优后的 Neural Cache 在 1.7B 基线上几乎无收益（最优权重 $\gamma \le 0.002$），证明拷贝头必须与主干联合训练；与预计算全层 KV 缓存的 RAG 方案相比，CPLM 的独立文档拷贝键只需单层单向量，缓存开销缩小约 $50\times$。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 指针机制本身并不全新，但将其与 LM 头反向梯度瓶颈理论打通、并用于现代多主干从头预训练与极简 RAG 记忆的视角非常敏锐。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 135M–1.7B 预训练、多主干（Full/SW/Hybrid/GDN）、SFT、长上下文、HotpotQA 独立编码检索、NanoGPT speedrun 以及 stop-gradient 和字节级机制归因，证据链极其严密。
- 写作质量: ⭐⭐⭐⭐⭐ 问题提出清晰，公式克制，机制分析与消融设计环环相扣，几乎没有冗余表述。
- 价值: ⭐⭐⭐⭐⭐ 改动极小（仅两块线性投影与融合核）、开销近乎为零，既能直接提速预训练，又能显著抬升滑动窗口与线性注意力主干的记忆上限，工程与研究复用价值都很高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Tapered Language Models](tapered_language_models.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)
- [\[NeurIPS 2026\] Looped Diffusion Language Models](../../NeurIPS2026/llm_pretraining/looped_diffusion_language_models.md)
- [\[ICML 2025\] Scaling Inference-Efficient Language Models](../../ICML2025/llm_pretraining/scaling_inference-efficient_language_models.md)
- [\[ACL 2026\] Compact Example-Based Explanations for Language Models](../../ACL2026/llm_pretraining/compact_example-based_explanations_for_language_models.md)

</div>

<!-- RELATED:END -->
