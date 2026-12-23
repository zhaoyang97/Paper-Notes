---
title: >-
  [论文解读] DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning
description: >-
  [NeurIPS 2026][Reasoning][Transformer] 针对循环Transformer在隐式多跳推理中因中间连续隐状态与离散嵌入表征失配导致的泛化瓶颈，DiscoLoop在循环残差流中联合传递连续隐状态与经软解码重编码的离散嵌入通道，实现了低训练步数下接近100%的分布外多跳泛化并在预训练大模型上取得持续增益。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "Transformer"
  - "隐式多跳推理"
  - "离散嵌入对齐"
  - "软解码操作算子"
  - "表示失配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/discoloop_looping_discrete_embeddings_and_continuous_hidden_states_for_multi_hop/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/discoloop_looping_discrete_embeddings_and_continuous_hidden_states_for_multi_hop/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning

**会议**: NeurIPS 2026  
**arXiv**: [2607.00341](https://arxiv.org/abs/2607.00341)  
**领域**: Reasoning  
**关键词**: 循环Transformer, 隐式多跳推理, 离散嵌入对齐, 软解码操作算子, 表示失配  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/discoloop_looping_discrete_embeddings_and_continuous_hidden_states_for_multi_hop/](https://papernotes.org/NeurIPS2026/llm_reasoning/discoloop_looping_discrete_embeddings_and_continuous_hidden_states_for_multi_hop/)  

## 一句话总结
针对循环Transformer在隐式多跳推理中因中间连续隐状态与离散嵌入表征失配导致的泛化瓶颈，DiscoLoop在循环残差流中联合传递连续隐状态与经软解码重编码的离散嵌入通道，实现了低训练步数下接近100%的分布外多跳泛化并在预训练大模型上取得持续增益。

## 研究背景与动机
当前大语言模型（LLM）在面对复杂数学与代码等任务时，主要依赖显式长思维链（Chain-of-Thought, CoT）展开外部推理；然而在大量实用场景下，模型需要在生成首个答案Token前于单次前向传播内隐式完成多步事实检索与知识组合。传统的非循环Transformer在面对隐式两跳推理任务时表现极差，先验工作将其归结为“深度局部存储问题（depth-local storage problem）”：早层负责抽取第一跳的桥梁实体，而晚层由于缺乏两跳组合训练信号的直接监督，并未在所需深度存储对应的第二跳原子事实，导致难以跨层组合原子知识。

循环Transformer（Looped Transformer）通过在前后步间重复调用同一组Transformer参数块，成功打破了参数深度孤岛，使得任意一步推理均可复用全量参数化记忆。然而实验表明，标准循环Transformer即便解决了存储共享问题，在更严格的分布外（OOD）实体不相交图谱测试中泛化性能依然大幅受挫。深层矛盾在于：第一轮循环结束后，虽然通过LM Head能够以近乎100%的极高置信度解码出正确的中间桥梁实体，但该位置的连续隐状态向量在几何空间中与目标实体的离散嵌入严重偏离，其余弦相似度往往仅维持在0.3左右。这迫使后续循环步骤面对分布严重偏移、充满噪声的连续向量，而不是该模块在第一轮处理输入时所习惯的清晰离散Token嵌入。

针对这一表征失配瓶颈，实验发现仅需在循环间隙将桥梁位置的隐状态与正确实体的离散嵌入进行免训练凸组合，便能直接将OOD准确率从8.3%大幅推升至近100%。**核心 idea：设计一种混合双通道循环架构DiscoLoop，在保留连续隐状态残差流的同时，通过可微的软解码-再编码算子显式注入离散词元嵌入通道，从架构底层消除循环步间的表征分布偏移。**

## 方法详解

### 整体框架
DiscoLoop旨在使循环网络在步与步之间不仅传递平滑的深层连续隐状态，而且同步注入对齐到词表离散嵌入空间的语义先验。模型以离散Token嵌入矩阵初始化的特征序列作为初始循环状态输入，在每一个循环步内，首先通过共享参数块计算当前层的连续深层表示；随后利用基于温度缩放的LM Head概率分布对离散嵌入矩阵进行加权求和，得到可微的软解码重构向量，并通过Token维度的门控权重注入到残差流中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["输入序列 Token 嵌入<br/>H~(0) = W[x]"] --> Blk["共享 Transformer 参数块<br/>H(k+1) = f_theta(H~(k))"]
    Blk --> SoftDec["软解码与离散嵌入重构<br/>Phi(H) = Sum p_v * W[v]"]
    Blk --> GateCalc["自适应门控与规范化<br/>alpha = sigmoid(w_alpha * Phi + b_alpha)"]
    SoftDec --> Inject["混合双通道残差注入<br/>H~(k+1) = H(k+1) + alpha * RMSNorm(Phi)"]
    GateCalc --> Inject
    Inject -->|k < K-1 循环迭代| Blk
    Inject -->|k = K-1 最终循环结束| Head["LM 预测头输出<br/>logits = H(K) * W^T"]
```

### 关键设计

**1. 软解码与离散嵌入重构算子：消除离散与连续空间的几何表征失配**
在标准循环结构中，第 $k+1$ 轮循环接收到的隐状态 $\mathbf{H}^{(k)}$ 是未经离散约束的高维向量，而共享权重块 $f_\theta$ 最初接收的是词表硬嵌入 $\mathbf{W}[x]$。为了让后续循环步能够接收到几何空间对齐的离散语义，同时保证端到端反向传播可微，DiscoLoop设计了软解码重编码算子 $\Phi(\mathbf{h})$。对于任意位置的隐状态向量 $\mathbf{h} \in \mathbb{R}^d$，首先通过共享的嵌入投影矩阵 $\mathbf{W} \in \mathbb{R}^{V \times d}$ 计算词表对数几率，并在温度参数 $\tau > 0$ 下经由 Softmax 归一化为连续词元分布概率 $p_v(\mathbf{h})$，进而以该概率加权求和词表嵌入：

$$\Phi(\mathbf{h}) = \sum_{v=1}^{V} p_v(\mathbf{h}) \mathbf{W}[v], \quad p_v(\mathbf{h}) = \frac{\exp((\mathbf{W}\mathbf{h})_v / \tau)}{\sum_{v'=1}^{V} \exp((\mathbf{W}\mathbf{h})_{v'} / \tau)}$$

该算子构成了免训练硬离散替换 $\mathbf{W}[v_{\text{max}}]$ 的完全可微连续松弛，使网络能在反向传播中直接优化隐状态对离散嵌入投影的对齐梯度。

**2. 混合双通道残差注入机制：自适应平衡连续推理痕迹与离散知识基元**
模型并未盲目抛弃深层连续隐状态（因为连续隐状态携带着上下文注意力交互历史与复杂的推理推断痕迹），而是采用混合残差设计：

$$\widetilde{\mathbf{H}}^{(k+1)} = \mathbf{H}^{(k+1)} + \alpha^{(k)} \odot \text{RMSNorm}\big(\Phi(\mathbf{H}^{(k+1)})\big)$$

其中 $\odot$ 表示序列长度维度的逐行点乘。对于门控向量 $\alpha^{(k)}$，DiscoLoop提供了固定常数门控与基于解码内容感知的数据自适应门控两种方案。在自适应门控下，每个序列位置 $t$ 的注入强度由软解码表示自身经轻量线性投影与 Sigmoid 激活决定：

$$\alpha_t^{(k)} = \sigma\Big(\langle \mathbf{w}_\alpha, \Phi(\mathbf{H}_t^{(k+1)}) \rangle + b_\alpha\Big)$$

该门控仅引入 $d+1$ 个额外参数（参数量可忽略不计）。在需要精确定位具体实体桥梁的位置（如第一跳推理结尾），门控自动放大离散嵌入的注入强度；在语法结构或无实体意义的位置，门控主动关闭注入以保留原有的连续特征流动。在最终循环步 $k=K-1$ 时，强制令 $\alpha^{(K-1)} \equiv \mathbf{0}$，保证最终预测由原生 LM Head 无损读出。

**3. 抑制单步记忆捷径的强化归纳偏置：加速组合推理的相变涌现**
循环模型在训练早期容易退化为非循环模式：即参数块 $f_\theta$ 试图通过参数记忆硬编码两跳训练样本的直接答案，表现为仅跑单轮循环（Stage-1）即在训练集上取得100%准确率，但分布外（OOD）泛化性能为0。随着训练推进，循环架构会出现单步记忆向双步组合转移的“相变”塌缩。DiscoLoop通过离散通道的显式注入，使得模型在第一轮更容易产出高纯度的桥梁语义，从而剧烈强化了第二轮执行组合检索的归纳偏置。实验显示，DiscoLoop在训练约400-500个epoch时即可迅速将Stage-1两跳准确率主动压低至接近0%，迫使多跳推理完全卸载至跨循环步的组合路径上，比标准循环模型提前千余轮完成相变。

## 实验关键数据

### 主实验
在符号化两跳推理（500个实体、50种关系、10000个原子事实）与真实语言模型预训练（440M参数模型在FineWeb-Edu与FineMath构成的20B Token上预训练）中，DiscoLoop相比非循环堆叠Transformer、标准循环Transformer以及仅在嵌入空间循环的PonderLM均展现出显著优势。

| 模型设置 / 评测基准 | 两跳 ID 测试准确率 | 两跳 OOD 测试准确率 | 预训练零样本平均分 (Avg.) | ARC-C 归一准确率 | SciQ 准确率 |
|---|---|---|---|---|---|
| 非循环 Transformer (Non-looped, $2\times$ 参数) | < 20.0% | ~ 0.0% | - | - | - |
| 标准循环基线 (Vanilla Loop, $K=2/4$) | 71.1% | 8.3% | 49.3 | 30.5 | 79.5 |
| PonderLM (纯嵌入空间循环) | - | - | 49.8 | 31.7 | 80.5 |
| **DiscoLoop (本文, 双通道循环)** | **~ 100.0%** | **~ 95.0%** | **50.5** | **32.6** | **81.5** |

### 消融实验
基于符号数据集第一轮循环后的中间桥梁位置隐状态分析，以及人工干预强度 $\alpha$（公式3）在无训练条件下的表现验证了离散对齐的核心作用：

| 干预强度 / 模型配置 | 测试集分布 | 桥梁Token解码概率 $P(b \mid \mathbf{H}_1^{(1)})$ | 余弦相似度 $\cos(\mathbf{H}_1^{(1)}, \mathbf{W}[b])$ | 两跳最终测试准确率 |
|---|---|---|---|---|
| 标准循环（无干预，$\alpha = 0.0$） | test_id | 1.000 | 0.327 | 71.1% |
| 标准循环（无干预，$\alpha = 0.0$） | test_ood | 1.000 | 0.266 | 8.3% |
| 免训练嵌入注入（$\alpha = 0.1$） | test_ood | - | - | 25.9% |
| 免训练嵌入注入（$\alpha \approx 0.5$） | test_ood | - | - | ~ 100.0% |
| DiscoLoop 扩展至三跳推理 ($K=3$) | 3-hop OOD | - | - | ~ 65.0% (基线均为0%) |

### 关键发现
- **桥梁实体高解码率与低几何对齐的悖论**：标准循环模型在第一轮结束后对正确桥梁Token的Softmax输出概率已达到1.000，但隐状态余弦相似度仅有0.266-0.327。这证明模型内部并非“不知道”桥梁是谁，而是表征几何与嵌入矩阵脱节导致第二轮无法有效检索第二跳事实。
- **三跳扩展泛化鸿沟剧烈放大**：在三跳符号推理任务上，由于每增加一跳都会级联放大表征失配误差，标准循环基准和非循环基准的OOD准确率全部彻底归零，而DiscoLoop仍能取得约65%的OOD泛化，证明双通道设计的误差容忍度极强。
- **预训练语言建模平稳迁移**：在440M参数规模的实际文本预训练中，通过Top-128的截断近似，DiscoLoop在13B Token后全局平均Loss全面超越标准循环模型，并在7项权威评测任务中的6项取得最优或平手。

## 亮点与洞察
- 诊断极为精准：指出了循环Transformer隐式多跳推理泛化不足的根源不是记忆容量，而是跨循环步之间“离散嵌入空间”与“连续隐状态空间”的几何表征失配。
- 架构设计简洁且即插即用：提出的软解码重编码算子 $\Phi$ 配合自适应轻量门控，仅引入 $d+1$ 个可学习参数即可全微分训练，并天然兼容Top-k截断加速工程实现。
- 深度机制启示：实验揭示循环架构需要通过“相变”主动打破单层前向的浅层记忆捷径，而显式注入离散通道可以大幅加快这一归纳偏置的建立。

## 局限与展望
- **推理步数自适应能力受限**：目前对于两跳、三跳或通用预训练依然固定了先验循环步数 $K$，缺乏像动态思考（adaptive computation time）那样根据问题复杂度自适应提前终止循环的弹性机制。
- **预训练规模有待扩展**：实验受算力限制仅在440M模型规模与20B Token上进行了验证，在数十亿参数（7B/13B+）以及数万亿Token上能否持续保持收益仍需更大规模算力检验。
- **大模型持续预训练迁移方案需探索**：当前工作主要基于从头训练（scratch training），如何将该混合循环机制通过轻量后训练（post-training）注入现成的标准非循环开源大模型仍有待研究。

## 相关工作与启发
- **vs Vanilla Looped Transformer (Wang et al., 2024; Zeng et al., 2025)**: 标准循环模型仅复用参数块并在循环间沿用纯连续隐状态残差流，在OOD组合实体上受困于连续与离散表示的不对齐；DiscoLoop在此基础上架设了平行的软解码离散嵌入通道，彻底打通跨步表征壁垒。
- **vs PonderLM (Zeng et al., 2025)**: PonderLM将所有的中间循环状态完全限制在离散嵌入空间中，丧失了深层连续隐状态携带上下文丰富注意力记忆的优势；DiscoLoop采用连续隐状态与离散嵌入相加的双通道设计，在理论与实证上均证明优于单通道方案。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [清晰定位了循环Transformer在隐式推理中的几何表征失配机理，提出优雅可微的双通道循环机制]
- 实验充分度: ⭐⭐⭐⭐⭐ [从符号双图到合成自然语言再到440M预训练大模型，辅以详细的Logit Lens与干预消融实验]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑层层递进，从现象、机制分析到免训练干预再到通用架构设计，行文一气呵成]
- 价值: ⭐⭐⭐⭐⭐ [为提升模型无需显式CoT的内在隐式推理能力及循环轻量化架构落地提供了极具启发性的路径]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Why Struggle with Continuous Latents? Interpretable Discrete Latent Reasoning via Rendered Compression](https://papernotes.org/NeurIPS2026/llm_reasoning/why_struggle_with_continuous_latents_interpretable_discrete_latent_reasoning_via/)
- [\[NeurIPS 2026\] Correct but Unselectable: The Hidden Interface Tax in Multi-Candidate Reasoning](https://papernotes.org/NeurIPS2026/llm_reasoning/correct_but_unselectable_the_hidden_interface_tax_in_multi_candidate_reaso/)
- [\[NeurIPS 2026\] Beyond What Seems Necessary: Hidden Gains from Scaling Training-Time Reasoning Length](https://papernotes.org/NeurIPS2026/llm_reasoning/beyond_what_seems_necessary_hidden_gains_from_scaling_training_time_reasoning_le/)
- [\[NeurIPS 2026\] Why Deterministic PRM Guidance Underperforms in Discrete Diffusion Reasoning](https://papernotes.org/NeurIPS2026/llm_reasoning/why_deterministic_prm_guidance_underperforms_in_discrete_diffusion_reasoning/)
- [\[NeurIPS 2026\] Diversity Combining for Multi-Path LLM Reasoning](https://papernotes.org/NeurIPS2026/llm_reasoning/diversity_combining_for_multi-path_llm_reasoning/)

</div>

<!-- RELATED:END -->
