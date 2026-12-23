---
title: >-
  [论文解读] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models
description: >-
  [ICLR 2027][LLM 其他][离散扩散模型] 本文提出 Learned Relay Representations（Relay），通过在掩码扩散模型的相邻去噪步之间引入可微的加性中继通道并用截断 BPTT 端到端训练，消除步间计算“硬重置”问题，在数独推理与 Fast-dLLM v2 代码生成上全面推进准确率-延迟帕累托前沿（最高降低 32% NFE）。
tags:
  - "ICLR 2027"
  - "LLM 其他"
  - "离散扩散模型"
  - "掩码扩散语言模型"
  - "中继表示"
  - "截断 BPTT"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learned Relay Representations for Forward-Thinking Discrete Diffusion Models

**会议**: ICLR 2027  
**arXiv**: [2605.22967](https://arxiv.org/abs/2605.22967)  
**OpenReview**: [https://openreview.net/forum?id=m2EFE8Uq8O](https://openreview.net/forum?id=m2EFE8Uq8O)  
**领域**: LLM 其他  
**关键词**: 离散扩散模型, 掩码扩散语言模型, 中继表示, 截断 BPTT, 推理加速  
**网页版**: [https://papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/](https://papernotes.org/ICLR2027/llm_nlp/learned_relay_representations_for_forward-thinking_discrete_diffusion_models/)  

## 一句话总结
本文提出 Learned Relay Representations（Relay），通过在掩码扩散模型的相邻去噪步之间引入可微的加性中继通道并用截断 BPTT 端到端训练，消除步间计算“硬重置”问题，在数独推理与 Fast-dLLM v2 代码生成上全面推进准确率-延迟帕累托前沿（最高降低 32% NFE）。

## 研究背景与动机
掩码扩散模型（Masked Diffusion Models, MDMs）通过从全掩码画布出发进行多步迭代解掩码来生成离散序列，近年来已在 Fast-dLLM v2、Dream、LLaDA 等大语言模型规模上展现出强劲潜力。然而，标准 MDM 在每一次前向传播中都会为所有位置（包括尚未解掩码的位置）计算丰富的深层隐藏状态，但步末只保留新提交的离散 token，其余连续中间表示被全部丢弃。作者将这一现象称为“硬重置（hard reset）”问题：下一步去噪只能从更新后的部分掩码序列重新算起，无法累积和复用前几步的中间计算。

这一缺陷在需要多步推理的任务上尤为致命。循环计算（将固定参数模型跨步展开）已被证明能有效扩展模型可逼近的函数类、提升复杂推理能力，而 MDM 在生成时本就执行多次前向传播，硬重置却使其每次只能消耗恒定 FLOPs 重新推导。近期虽有 Loopholing、RCD 等方法尝试把上一步的隐藏状态直接残差注入下一步输入，但它们在步间截断梯度（stop-gradient），模型只能被动学会“消费”上一步碰巧留下的特征，而没有动力主动“写出”对未来解掩码最有用的潜表示；另一些方法（如 CADD、VADD）则额外引入连续扩散或 VAE 目标，增加了训练复杂度。

本文的切入角度是让 MDM 在每一步去噪时具备“前瞻性（forward-thinking）”：既要有一条轻量的连续状态通道把未落盘的中间推理传递下去，更要让未来多步的离散预测损失直接反向指导当前步生成更有信息量的隐状态。**核心 idea：在 MDM 的相邻去噪步之间引入逐位置可微的加性中继通道，将上一步末层隐藏态经 LayerNorm 注入下一步输入，并通过在策略教师强制展开上的 $K=2$ 截断 BPTT 端到端训练，使模型在不改动推理采样流程的前提下实现跨步潜空间思维链。**

## 方法详解

### 整体框架
Relay 将标准 MDM 的离散序列演化扩展为增广状态轨迹 $\bm{s}_k = (\bm{x}_{t_k}, \bm{h}_k)$，其中 $\bm{x}_{t_k}$ 是第 $k$ 步的部分掩码序列，$\bm{h}_k$ 是携带上一步连续计算的中继状态（初始全掩码且 $\bm{h}_0 = \bm{0}$）。在每一步中，模型将当前 token 嵌入与经中继模块变换后的 $\bm{h}_k$ 相加送入 Transformer 主干，输出的末层隐藏态 $\bm{h}_{k+1}$ 一方面经解码头映射为当前步 logits 用于选位解掩码，另一方面作为中继状态直接传给下一步。训练时以 $K=2$ 步窗口做在策略教师强制展开并沿中继通道执行截断 BPTT；扩展到块扩散语言模型（Fast-dLLM v2）时，仅在当前活跃块的掩码位置更新中继状态以无缝兼容分层 KV Cache。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：部分掩码序列 x_k<br/>与上一轮中继状态 h_k"] --> B["加性中继通道<br/>Emb(x_k) + LN_relay(h_k)"]
    B --> C["Transformer 主干 f_θ<br/>生成新隐状态 h_{k+1} 与 Logits ℓ_k"]
    C -->|第 k 步解掩码| D["在策略教师强制展开<br/>按置信度选位, 训练填真值/推理采样"]
    D -->|回送 x_{k+1} 与 h_{k+1}| B
    C -->|累积 K=2 步掩码损失| E["截断 BPTT 跨步优化<br/>冻结离散选位, 沿 h 通道回传梯度"]
    D -->|扩展至块扩散 DLM| F["块扩散与 KV Cache 兼容适配<br/>仅活跃块掩码位更新 h, 复用历史块缓存"]
```

### 关键设计

**1. 加性中继通道：以极低参数开销在步间传递未提交的连续计算**

为了打破步间硬重置同时避免复杂桥接模块带来的优化困难，Relay 在第 0 层 Transformer 之前把上一步的末层隐藏态以加性残差方式注入输入流。具体而言，中继模块 $R_\theta$ 仅由一个仿射 LayerNorm（$\text{LN}_{\text{relay}}$）构成，对上一步输出的末层状态归一化后直接加到当前 token 嵌入上：

$$\bm{h}_{k+1} = f_\theta\!\left(\text{Emb}_\theta(\bm{x}_{t_k}) + R_\theta(\bm{h}_k)\right), \quad \bm{\ell}_k = \text{UnEmb}_\theta(\bm{h}_{k+1})$$

这种设计几乎不增加额外参数（7M 数独模型仅增加 768 个参数），并且保留了原有解码采样流程不变。在从头训练的数独实验中，$\text{LN}_{\text{relay}}$ 使用默认初始化（缩放参数为 1、偏置为 0）；而在微调预训练模型 Fast-dLLM v2 时，作者将缩放参数零初始化（$\bm{\gamma}_{\text{relay}}=\bm{0}$），使模型在适配初期平滑退化为原预训练 MDM，避免突然注入陌生特征破坏已有表征。消融实验也证实，简单的加性注入在准确率上显著优于瓶颈 MLP 桥接和交叉注意力桥接。

**2. 在策略教师强制展开：对齐训练分布与推理轨迹并阻断误差累积**

标准 MDM 训练每次独立采样随机时间步 $t$ 和均匀随机掩码，这与推理时按置信度逐步解掩码的轨迹严重错配，也无法为跨步中继状态提供连续上下文。Relay 改为从全掩码序列出发，在 $K$ 步窗口内沿着模型自身的解掩码策略 $u(\cdot \mid \bm{\ell}_k, \bm{x}_{t_k})$ 滚动展开：每一步根据当前 logits 的置信度采样待揭晓的位置集合 $\mathcal{U}_k$，当序列全部解掩码后自动重置为新样本与零初始状态。

关键在于展开过程中的“位置在策略、词元教师强制”分离：选哪些位置解掩码由模型自己的后验置信度决定，但被选中位置填入的 token 值强制取自真值 $\bm{x}_0$ 而非模型采样结果。如果直接填入模型采样 token，早期错误会被永久锁死且滚动过程缺乏纠错机制；而教师强制既消除了误差级联，又保持了与标准 MDM 一致的理想极小值点。

**3. 截断 BPTT 跨步优化：显式激励模型生成服务于未来步骤的隐状态**

仅仅把上一步隐藏态传给下一步（即 stop-gradient 版本 `Relay (sg)`）只能让模型学会利用历史特征，却无法教它“为了帮下一步算得更准，这一步该把什么信息写进 $\bm{h}_{k+1}$”。Relay 在每个 $K$ 步展开窗口上累加所有掩码位置的交叉熵损失，将离散选位决策视为固定（即不对采样位置求导），仅让梯度沿着连续可微的中继路径 $\bm{h}_k \to \bm{h}_{k+1}$ 跨步回传。以本文采用的最优窗口 $K=2$ 为例，梯度可拆解为即时的局部交叉熵梯度与来自下一步损失的跨步回传项：

$$\nabla_\theta (L_k + L_{k+1}) = \sum_{j=k}^{k+1} (\partial_\theta \bm{\ell}_j)\nabla_{\bm{\ell}_j} L_j(\bm{\ell}_j, \bm{x}_0) + (\partial_\theta \bm{h}_{k+1})\lambda_{k+1}$$

其中 $\lambda_{k+1} = (\partial_{\bm{h}_{k+1}} \bm{\ell}_{k+1})\nabla_{\bm{\ell}_{k+1}} L_{k+1}(\bm{\ell}_{k+1}, \bm{x}_0)$ 是下一步损失对中继态的伴随梯度。作者通过消融发现 $K=2$ 已经足够捕获跨步时序信用分配；将窗口拉长到 $K=3,4$ 不仅不会提升准确率，还会使截断前全局梯度范数放大约 3 倍并引发部分训练发散。

**4. 块扩散与 KV Cache 兼容适配：无缝落地工业级加速 DLM**

现代高效扩散语言模型（如 Fast-dLLM v2）采用块自回归扩散（BD3-LM 双倍序列注意力拓扑）配合分层 KV Cache，直接套用全序列中继会破坏前缀缓存的有效性。Relay 为此做出两项针对性约束：第一，将 $K=2$ 中继展开严格限制在当前活跃块内，已解码完成的历史块保持冻结，使其块间只读 KV Cache 在两步前向中直接复用；第二，在活跃块内部仅更新仍处于掩码状态位置的中继向量 $\bm{h}$，已提交的干净子块 token 虽参与注意力计算，但其对应的中继槽位不被覆写，从而保证块内子块 DualCache 持续有效。

### 损失函数 / 训练策略
总训练目标是展开轨迹上各步掩码位置交叉熵损失的期望和，仅通过离散 token 提供监督，不引入任何连续扩散或重构辅助损失。数独实验在 7M 参数的 4 层 RoPE Transformer 上从头训练 300k 步（batch size 512，AdamW，学习率 $5\times 10^{-4}$ ⚠️ 原文排版缺失负号，以原文为准，2k 步线性预热，梯度裁剪 0.5），训练时对置信度阈值 $\tau=0.15$ 施加 $\mathcal{N}(0, 0.1)$ 高斯扰动以增强推理鲁棒性。Fast-dLLM v2 1.5B 适配在 2 张 A100 80GB 上使用 DeepSpeed ZeRO-3、bf16 与梯度检查点微调 200 步（有效 batch size 64），数据为 60k 条去污染的 OpenCodeInstruct 与 OpenMathInstruct-2（40/60 配比），序列截断长度 2048。

一个反直觉的显存分析结果是：在 Fast-dLLM v2 上做 $K=2$ BPTT 并未使峰值显存翻倍（Relay 峰值 20.1 GiB vs. Vanilla SFT 21.2 GiB）。原因是 Vanilla SFT 采用 BD3-LM 互补掩码在 batch 维翻倍，导致反向传播经 `lm_head` 时分配了约 4.6 GiB 的 fp32 logits 梯度瞬时缓冲；而 Relay 每步按单倍 batch 运行，该峰值缓冲减半至 2.3 GiB，恰好抵消了第二步前向保留激活值带来的约 5 GiB 增量。

## 实验关键数据

### 主实验
下表汇总了 Fast-dLLM v2 (1.5B) 在代码生成基准 HumanEval / MBPP（含 EvalPlus 扩展测试集 Plus）上的微调对比（块长 32、子块长 8、置信度阈值 $\tau=0.85$；加粗与下划线仅在微调方法间评选）：

| 方法 | HumanEval Base↑ | HumanEval Plus↑ | HumanEval NFE↓ | MBPP Base↑ | MBPP Plus↑ | MBPP NFE↓ |
|------|-----------------|-----------------|----------------|------------|------------|-----------|
| Fast-dLLM-v2 (1.5B) | 38.4% | 35.4% | 178.1 | 46.8% | 39.7% | 133.0 |
| Vanilla SFT | 38.4% | 34.1% | 130.7 | <u>43.9%</u> | 38.1% | 84.8 |
| Rollout | **42.7%** | **39.6%** | 118.4 | **46.6%** | <u>39.9%</u> | **76.6** |
| Relay (sg) | 38.4% | 35.4% | <u>104.4</u> | 43.1% | 39.2% | 80.1 |
| Relay | <u>42.1%</u> | <u>37.2%</u> | **88.3** | **46.6%** | **41.5%** | <u>78.8</u> |

在数独规划任务 Sudoku-Extreme（7M 模型，2,000 条测试集，3 种子均值±标准差，$\tau=0.15$）上，Relay 在未过滤测试集和纯逻辑推理子集（deduction-only，不含回溯搜索）上均取得最高精确匹配率与最低平均 NFE：

| 训练目标 | 词表权重绑定 | 未过滤 Acc (%)↑ | 未过滤 NFE↓ | 纯推理 Acc (%)↑ | 纯推理 NFE↓ |
|----------|--------------|-----------------|-------------|-----------------|-------------|
| MLM | ✓ | 20.27±0.25 | 13.76±0.56 | 32.23±1.87 | 9.27±0.17 |
| Rollout | ✓ | 38.70±2.09 | 12.54±0.31 | 52.93±3.08 | 10.45±0.33 |
| Relay (sg) | ✓ | 58.42±0.11 | 7.62±0.05 | 70.75±0.92 | 6.13±0.09 |
| Relay | ✓ | **62.67±2.40** | 7.43±0.18 | **76.42±2.47** | 5.86±0.08 |
| Relay | × | 62.07±0.70 | **7.20±0.18** | 73.10±2.64 | **5.80±0.08** |

### 消融实验
作者在 Sudoku-Extreme 上系统消融了中继连接方式（单种子，$\tau=0.15$）与 BPTT 展开步数 $K$（51,200 条验证前缀精确匹配率及 2,000 题 NFE）：

| 消融维度 | 配置 | 关键指标 (Exact Match) | NFE / 梯度稳定性说明 |
|----------|------|------------------------|----------------------|
| 中继机制 | 加性注入 + BPTT (Relay) | **65.1%** | 最简且精度最高 |
| 中继机制 | 瓶颈 MLP 桥接 + BPTT | 62.3% | 比加性注入低 2.8 pp |
| 中继机制 | 瓶颈交叉注意力桥接 + BPTT | 46.9% | 掉点显著（-18.2 pp） |
| 中继机制 | 加性注入 + 截断梯度 (Relay sg) | 60.4% | 缺少跨步梯度掉 4.7 pp |
| BPTT 步数 | $K=2$ | **64.8±1.0%** | NFE 7.12±0.15；300k 步梯度范数 0.56±0.06 |
| BPTT 步数 | $K=3$ | 64.4±0.6% | NFE 7.46±0.29；梯度范数增至 0.93±0.09 |
| BPTT 步数 | $K=4$ | 63.6±1.3% | NFE 7.21±0.12；梯度范数 1.66±0.19，1/6 种子发散 |

### 关键发现
- **三大组件层层叠加且机制清晰**：在数独上，仅把均匀掩码换成在策略展开（Rollout）就把准确率从 20.27% 拉升到 38.70%；加上无梯度中继通道（Relay sg）再跃升至 58.42% 并将 NFE 砍半；开启 $K=2$ BPTT 后进一步提升到 62.67%（纯推理集提升 +5.67 pp 至 76.42%），且每个环节都在精度与步数上同时向帕累托外侧推进。
- **BPTT 提升的本质是更激进解掩码下的全局约束一致性**：在相同阈值 $\tau=0.15$ 的纯推理数独子集上，Relay 的最终盘面合法率达到 74.8%，比 `Relay (sg)` 的 70.7% 高出 4.1 pp，且平均每题的行/列/宫冲突数减少 15%（0.90 vs. 1.06）。这说明端到端 BPTT 教会了中继状态提前编码全局约束，从而在单步提交更多格子的同时减少自相矛盾。
- **大模型适配中显著改善准确率-延迟帕累托前沿**：在 Fast-dLLM v2 上，Relay 在 HumanEval 上比 Vanilla SFT 高出 +3.7 pp（Base）和 +3.1 pp（Plus），同时 NFE 降低 32%（88.3 vs. 130.7）；相比 Rollout，HumanEval 精度略低 0.6 pp 但 NFE 减少 25%，而在 MBPP Plus 上以 41.5% 取得所有微调方法最高分。
- **词表权重绑定影响温和**：在数独小词表场景下，绑定 `Emb` 与 `UnEmb` 权重仅带来不超过 3.5 pp 的小幅增益，说明残差流本身有足够容量同时承载词表预测与中继信息。

## 亮点与洞察
- **用极简加性残差 + 零初始化解决预训练 DLM 适配痛点**：不需要额外设计复杂的交叉注意力或连续扩散分支，一个仿射 LayerNorm 加零初始化缩放因子就能把已有块扩散大模型平滑改造成带循环隐状态的前瞻式模型，几乎零额外推理参数开销。
- **揭示并验证了 $K=2$ BPTT 与互补掩码之间的显存“零和抵消”**：针对外界对多步 BPTT 显存爆炸的天然顾虑，论文给出了细粒度逐层显存剖面分析，指出在 BD3-LM 互补掩码训练范式下，Relay 省下的 `lm_head` 反向 fp32 缓冲恰好抵消第二步前向的激活占用，这一工程洞察对后续循环扩散训练很有参考价值。
- **将“潜空间思维链”自然融入非自回归扩散轨迹**：与在自回归 LLM 中强行插入连续 latent token 不同，MDM 天生有多步前向传播，Relay 只是把原本被浪费的步间隐藏态重新接通并赋予梯度监督，这一思路可直接迁移到离散图像生成（如 MaskGIT/离散 VQ 扩散）与分子/蛋白质离散扩散任务中。

## 局限与展望
- **训练吞吐与单步计算开销**：虽然峰值显存与 Vanilla SFT 持平，但 $K=2$ BPTT 仍需执行两次前向与跨步反向传播，训练耗时高于标准 MLM；同时推理时每步需读写中继张量，会带来轻微的单步延迟开销（需靠减少总 NFE 来净赚延迟）。
- **大模型侧评测维度与规模有限**：预训练适配仅在 1.5B 的 Fast-dLLM v2 上微调了 200 步，且仅汇报了 HumanEval 与 MBPP 两个代码基准（尽管训练数据含 60% 数学样本，正文未给出数学推理基准结果），在 7B+ 规模及更长上下文推理任务上的表现仍有待验证。
- **中继状态的可解释性与可控性未探索**：目前仅通过数独盘面合法率间接印证了中继态携带全局约束，未来可对 $\bm{h}_k$ 进行线性探针分析或推理时干预（steering），进一步揭示离散扩散模型内部的潜推理机制。

## 相关工作与启发
- **vs Loopholing / Residual Context Diffusion (RCD)**：二者同样将上一步隐藏态或残差注入下一步输入以绕过“采样墙”，但对应本文消融中的 `Relay (sg)`，在步间截断梯度；本文进一步通过截断 BPTT 端到端优化中继态生成，在数独和代码生成上均证明跨步梯度能显著降低冲突并压低 NFE。
- **vs MetaState**：MetaState 为冻结的 dLLM 外挂固定大小的持久工作记忆并在多步展开上训练；Relay 则直接复用逐位置的末层隐藏态做轻量加性传递并支持全参数端到端微调，结构更简单且天然保持逐 token 空间对齐。
- **vs CADD / Soft-Masked Diffusion / VADD**：这些方法通过连续嵌入空间扩散、回传软概率分布或叠加 VAE 来跨步传递连续信息，引入了额外的连续生成目标；Relay 仅依赖标准离散交叉熵监督，训练管线与原有 MDM 高度一致。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将截断 BPTT 引入 MDM 步间隐状态传递的思路直击硬重置痛点，虽与 Loopholing/RCD 脉络相近，但端到端前瞻优化与块扩散 KV Cache 适配非常扎实。
- 实验充分度: ⭐⭐⭐⭐☆ 从 7M 数独详尽消融、盘面合法性剖析、$K$ 值梯度稳定性到 1.5B Fast-dLLM v2 适配与显存剖面环环相扣，但大模型评测缺少数学基准与更大参数规模验证。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义（hard reset）直观犀利，公式推导克制清晰，实验叙事与工程细节（如显存峰值成因）交代得非常透彻。
- 价值: ⭐⭐⭐⭐☆ 几乎无痛兼容现有块扩散与 KV Cache 生态，在提升精度的同时显著削减 NFE，对下一代高效离散扩散语言模型具有很高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Online Class Posteriors for Interpretable and Controllable Discrete Diffusion](online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion.md)
- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)
- [\[ICLR 2027\] Self-Conditioned Flow Map Language Models via Fixed-Point Flows](self-conditioned_flow_map_language_models_via_fixed-point_flows.md)

</div>

<!-- RELATED:END -->
