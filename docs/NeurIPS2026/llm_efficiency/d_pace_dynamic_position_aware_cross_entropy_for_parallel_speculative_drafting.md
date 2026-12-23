---
title: >-
  [论文解读] D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM效率][投机微调] 针对基于块扩散的单前向并行投机起草模型在训练时采用固定位置衰减权重无法反映真实接受瓶颈的问题，本文通过对期望接受长度的可微代理求导推导出动态位置感知交叉熵损失 D-PACE，在仅引入 2.3% 训练开销且不改变推理架构的前提下显著提升发射长度与端到端解码加速比。
tags:
  - "NeurIPS 2026"
  - "LLM效率"
  - "投机微调"
  - "并行起草"
  - "动态位置感知交叉熵"
  - "期望接受长度"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting

**会议**: NeurIPS 2026  
**arXiv**: [2605.18810](https://arxiv.org/abs/2605.18810)  
**代码**: [https://github.com/Lucas-TY/D-PACE](https://github.com/Lucas-TY/D-PACE)  
**领域**: LLM效率  
**关键词**: 投机微调, 并行起草, 动态位置感知交叉熵, 期望接受长度, 推理加速  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/](https://papernotes.org/NeurIPS2026/llm_efficiency/d_pace_dynamic_position_aware_cross_entropy_for_parallel_speculative_drafting/)  

## 一句话总结
针对基于块扩散的单前向并行投机起草模型在训练时采用固定位置衰减权重无法反映真实接受瓶颈的问题，本文通过对期望接受长度的可微代理求导推导出动态位置感知交叉熵损失 D-PACE，在仅引入 2.3% 训练开销且不改变推理架构的前提下显著提升发射长度与端到端解码加速比。

## 研究背景与动机
自回归解码作为大语言模型（LLM）推理的主要时延瓶颈，在现代 GPU 上常常面临低计算强度和显存带宽受限的问题，特别是在长思维链（Chain of Thought）推理任务中表现尤为突出。为了打破这种逐词生成的串行瓶颈，投机解码（Speculative Decoding）应运而生：利用小规模草稿模型（Drafter）并行生成若干候选 token，再由大规模目标模型（Target）单次前向验证。以 EAGLE 为代表的传统自回归树状解码起草模型在起草阶段仍受制于逐 token 的自回归依赖，限制了更深更强草稿模型的采用；而最新基于块扩散（Block Diffusion）理念的并行起草方案（如 DFlash）能够仅用单次前向推理同时预测出完整的 $B$ 个候选 token，极大地释放了草稿模型的深度与表达能力。

然而，并行块起草模型的验证机制在本质上仍然是严格的前缀依赖模式：验证时一旦某前置位置预测错误，后续所有起草 token 将被立即截断拒绝。现有并行起草方法普遍采用静态预设的损失加权策略，例如 Medusa 依赖预测头特定的固定权重，而 DFlash 则直接应用固定超参的指数衰减曲线。这种静态加权割裂了训练信号分配与实际推理接受动态：当草稿模型在前期位置已经训练得高度精确时，实际限制接受长度的瓶颈已经后移，但固定衰减机制依然将大部分梯度分配给前面无瓶颈的 token；反之，若某一样本在靠前位置预测失败，分配给后续位置的监督信号也无法在推理中兑现为有效前缀。

本文正是从这一根本矛盾切入：由于推理阶段实际优化的核心指标是每个起草块的期望接受长度，训练损失中每个位置的权重应当精准对齐该位置对期望接受长度的边际贡献。**核心 idea：将起草置信度的累积前缀积作为期望接受块长度的光滑可微代理，通过对其直接求导推导出闭式动态位置权重，并配合非对称平滑机制设计出无需改动推理流程的动态位置感知交叉熵损失 D-PACE。**

## 方法详解

### 整体框架
给定上下文，DFlash 草稿模型一次前向预测块内全部 $B$ 个位置；训练时从每个位置的输出分布中取目标模型选定 token 的概率。D-PACE 用**接受长度代理**推导位置权重，再用**动态加权交叉熵**训练：一条支路用平滑概率计算权重，另一条用原始概率计算交叉熵。图中的虚线表示推导关系，训练不另算代理的梯度；推理时仍由 DFlash 并行起草、目标模型验证连续前缀，不计算这些权重。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["上下文 → 草稿模型<br/>单次前向预测整块"] --> B["读取各位置的草稿置信度<br/>监督标签：目标模型选定 token"]
    B -.-> C["接受长度代理<br/>对各长度的前缀积求和"]
    C -.->|推导权重形式| W["动态加权交叉熵<br/>平滑 → 前缀积 → 后缀和"]
    B --> W
    B --> E["原始置信度 → 逐位置交叉熵"]
    W -->|停止权重梯度| F["加权求和 → 更新草稿模型"]
    E --> F
```

### 关键设计

**1. 接受长度代理：每个能通过验证的前缀多贡献一个 token**

令 $X$ 为一轮实际接受的草稿 token 数。接受至少 $k$ 个 token，要求前 $k$ 个位置全部通过；若 $a_i$ 是前 $i-1$ 个位置已通过时第 $i$ 个位置的条件接受率，则 $\Pr(X\ge k)=\prod_{i=1}^k a_i$。对这些尾概率求和即得 $\mathbb E[X]$，不需要假设各位置的接受事件独立。

训练不执行逐块验证来估计 $a_i$。论文改用 $q_i=q_\psi(z_i^*\mid\text{prefix})$，即草稿模型给目标模型选定 token $z_i^*$ 的概率，把期望近似为 $\tilde S=\sum_{k=1}^B\prod_{i=1}^k q_i$（§3.1）。单个 $q_i$ 并非真实接受率；证据是整块代理与实际输出长度的相关性，而不是逐位置概率校准。

**2. 动态加权交叉熵：平滑前缀贡献，保留原始 token 监督**

位置 $j$ 的置信度只出现在长度至少为 $j$ 的前缀乘积里。对 $\log q_j$ 求导时，每个包含它的乘积原样贡献一次，因此梯度系数为 $w_j=\sum_{m=j}^B\prod_{i=1}^m q_i=(\prod_{i=1}^j q_i)f_j$（§3.2）。第一项衡量前缀通过到第 $j$ 位（含该位）的置信度；延续价值 $f_j$ 则计入第 $j$ 位本身的一个 token，再加上从第 $j+1$ 位开始各段后续连续通过的代理概率。靠前位置变可靠时，靠后位置的权重可以相对增大；同一块内权重仍随位置不增，并非把最大权重移动到某个后置位置。

较低的概率连乘会压小后段权重。算法 1 只在权重支路把每个概率向 1 插值，$\tilde q_i=(1-\alpha)q_i+\alpha$，再正向计算前缀积 $P_m=\prod_{i=1}^m\tilde q_i$、反向求其后缀和。前缀积至少为 $\alpha^m$；这缓解了小概率连乘的问题，但下界仍随块内位置衰减。交叉熵支路保留原始 $q_j$，并把每步重算的权重视为常数：

$$
\mathcal L_{\text{D-PACE}}=\sum_{j=1}^B\operatorname{sg}\left(\sum_{m=j}^B P_m\right)(-\log q_j).
$$

$\operatorname{sg}$ 表示停止梯度。反向传播只缩放各位置原有的交叉熵梯度，不通过权重求导；平滑后也不再等同于直接优化未平滑的 $-\tilde S$。一旦目标模型生成的训练 token 已备好，计算权重不需要额外的目标模型前向。

### 损失函数 / 训练策略
默认平滑系数为 $\alpha=0.5$，主要对比用第 6 轮检查点。论文在配对实验中只替换训练目标，保持该配置的草稿模型、数据与解码设置不变；DFlash 基线仍使用固定的块内指数衰减（§4.1、附录 C）。

## 实验关键数据

### 主实验
实验基于开源框架 SpecForge，在 Qwen3-4B（3L 和 5L 草稿层数，块长度 $B=16$）、Qwen3-8B（3L，$B=16$）以及 Llama-3.1-8B-Instruct（3L，$B=10$）上进行了详尽评测。测试涵盖数学推理（GSM8K、MATH-500）、代码生成（HumanEval、MBPP）及通用对话（MT-Bench、Alpaca）共 6 个基准任务。下表摘录表 1 的第 6 轮结果：Qwen3-4B 在贪婪解码（$T=0$）和采样解码（$T=1$）时，相对自回归解码的实际用时加速比（SR），以及每轮平均输出 token 数（$\tau$）。$\tau$ 是报告的输出长度指标，不应与只数被接受草稿 token 的 $X$ 混用。

| 模型深度 / 温度 | 方法 | GSM8K (SR / $\tau$) | MATH-500 (SR / $\tau$) | HumanEval (SR / $\tau$) | MBPP (SR / $\tau$) | MT-Bench (SR / $\tau$) | Alpaca (SR / $\tau$) | 综合平均 (SR / $\tau$) |
|---|---|---|---|---|---|---|---|---|
| **3L / T=0** | DFlash (固定衰减) | 3.40 / 4.57 | 3.86 / 5.44 | 3.38 / 4.66 | 3.20 / 4.31 | 2.03 / 3.22 | 1.72 / 2.41 | 2.93 / 4.10 |
| | Top-3 前缀掩码 | 3.29 / 4.44 | 3.67 / 5.19 | 3.22 / 4.43 | 3.06 / 4.13 | 1.95 / 3.11 | 1.62 / 2.29 | 2.80 / 3.93 |
| | Accept-rate (直接优化) | 0.76 / 1.01 | 0.75 / 1.01 | 0.77 / 1.03 | 0.79 / 1.03 | 0.76 / 1.04 | 0.79 / 1.04 | 0.77 / 1.03 |
| | **D-PACE (本文)** | **3.75 / 5.09** | **4.32 / 6.12** | **3.71 / 5.12** | **3.47 / 4.68** | **2.16 / 3.54** | **1.79 / 2.54** | **3.20 / 4.52** |
| **5L / T=0** | DFlash (固定衰减) | 3.52 / 4.98 | 3.96 / 5.85 | 3.45 / 4.98 | 3.24 / 4.56 | 2.01 / 3.43 | 1.68 / 2.49 | 2.98 / 4.38 |
| | **D-PACE (本文)** | **3.91 / 5.54** | **4.47 / 6.61** | **3.81 / 5.54** | **3.53 / 4.99** | **2.18 / 3.79** | **1.73 / 2.61** | **3.27 / 4.85** |
| **3L / T=1** | DFlash (固定衰减) | 3.23 / 4.37 | 3.41 / 4.91 | 3.16 / 4.37 | 3.04 / 4.11 | 1.93 / 3.05 | 1.67 / 2.32 | 2.74 / 3.86 |
| | **D-PACE (本文)** | **3.54 / 4.79** | **3.70 / 5.41** | **3.48 / 4.83** | **3.26 / 4.38** | **2.04 / 3.30** | **1.73 / 2.45** | **2.96 / 4.19** |
| **5L / T=1** | DFlash (固定衰减) | 3.32 / 4.71 | 3.43 / 5.22 | 3.25 / 4.71 | 3.08 / 4.32 | 1.92 / 3.23 | 1.62 / 2.39 | 2.77 / 4.10 |
| | **D-PACE (本文)** | **3.72 / 5.31** | **3.80 / 5.73** | **3.58 / 5.19** | **3.33 / 4.73** | **2.03 / 3.49** | **1.71 / 2.56** | **3.03 / 4.50** |

表 2 针对另外两个目标模型分别用其生成的响应重新训练 3 层草稿模型，只在 $T=0$ 下评测，并非把同一个草稿检查点直接迁移到新目标。相对各自的 DFlash 基线，在 Llama-3.1-8B 上平均 $\tau$ 提升约 +12.5%（GSM8K 加速比从 2.21 升至 2.52，MATH-500 从 2.17 升至 2.47）；在 Qwen3-8B 上平均 $\tau$ 提升 +12.8%（GSM8K 加速比从 2.85 升至 3.25，MATH-500 从 2.64 升至 3.04）。

### 消融实验
为了剖析 D-PACE 中前缀累积置信度与后缀延续价值两大核心成分的作用，作者在 Qwen3-4B（3L 草稿）上进行组件消融分析（以 MATH-500 上的发射长度 $\tau$ 随 Epoch 演变展示）。同时对比了权重平滑参数 $\alpha$ 与块长度 $B$ 的敏感性。

| 消融配置 / 轮次 | Epoch 1 | Epoch 3 | Epoch 6 | Epoch 9 | 说明 |
|---|---|---|---|---|---|
| DFlash 基线 (固定指数衰减) | 4.27 | 5.01 | 5.44 | 5.48 | 静态位置衰减权重 |
| 仅延续价值项 (continuation-only: $\bar{w}_j = \tilde{f}_j$) | 4.20 | 5.10 | 5.60 | 5.58 | 忽略前缀是否可达，仅偏好后缀潜力 |
| 仅累积前缀项 (cumulative-only: $\bar{w}_j = \prod_{i \le j} \tilde{q}_i$) | 4.75 | 5.62 | 6.00 | 6.04 | 捕捉前缀可达性，提供主要动态增益 |
| **完整 D-PACE 模型** | **4.76** | **5.63** | **6.12** | **6.13** | 动态耦合前缀到达概率与后缀价值 |

表 5 中，Qwen3-4B（3L、$B=16$）在第 6 轮的六任务平均 $\tau$ 随 $\alpha=0,0.3,0.5,0.7,0.9$ 分别为 1.02、4.51、4.52、4.47、4.32，DFlash 为 4.10。无平滑时信号很弱；过度平滑使概率接近 1，削弱权重对样本的依赖，但并不让各位置权重趋于相等：当 $\alpha=1$ 时，权重为 $B-j+1$。默认的 0.5 也不是所有设置的最优值：表 5 中，Qwen3-4B（$B=8$）与 Llama-3.1-8B（$B=10$）均在 0.3 时获得略高的平均 $\tau$。

### 关键发现
- **前缀置信度贡献了大部分增益**：MATH-500 第 6 轮（表 3），仅累积前缀项就把 $\tau$ 从 5.44 提至 6.00，仅延续价值项为 5.60；加入延续价值后完整损失达到 6.12。这是在该配置下观察到的增益分布。
- **代理的证据来自整块，而非逐位置校准**：3L DFlash 在 128 条 MATH-500 提示词上，接受长度代理与每块实际输出长度的 Spearman 相关系数为 0.84，直接求和各位置置信度则为 0.79（图 1、附录 A）。保持加权交叉熵、仅把权重输入换成目标模型对同一 token 的概率，平均 SR / $\tau$ 为 3.01 / 4.25，低于使用草稿概率的 3.20 / 4.52（表 6）。
- **直接优化未平滑代理的对照表现很差**：表 1 的 3L、$T=0$ 设置中，Accept-rate 的平均 $\tau$ 为 1.03，SR 为 0.77（低于不使用推测解码的自回归速度）。无平滑但保留停止梯度和交叉熵的 D-PACE 也只有 1.02（表 5），因此不能把失败单独归因于未停止梯度。
- **块长趋势有明确的实验边界**：Qwen3-4B 的 3L 草稿模型按各块长重新训练后，相对对应 DFlash 基线的平均 SR 增益在 $B=8,12,16$ 时分别为 +4.2%、+7.1%、+9.2%（表 4）。
- **训练与推理计时分开报告**：在单卡 H200 上，3L、$B=16$ 配置的平均训练步耗时由 173 ms 增到 177 ms（+2.3%，表 7）；表 1 的推理解码 SR 在 L40S 上测量。

## 亮点与洞察
- **并行预测不等于位置贡献可以相加**：起草时各位置可以一次预测，但验证时只有连续前缀有用。这也解释了为什么对置信度直接求和不如对前缀积求和。
- **改训练目标，不改推理流程**：配对实验保持草稿结构和验证过程不变，因此无需为动态权重改造推理引擎；实测额外开销发生在训练时。

## 局限与展望
- **验证范围限于无损、单轨迹并行起草**：真实接受事件的概率链式分解不依赖独立性。难以照搬的是固定前缀下用并行置信度替代条件接受率的做法；自回归草稿的后续状态依赖前面生成的 token，树状草稿还存在多条候选路径（§7）。
- **代理不能视为校准后的接受概率**：草稿对目标 token 的置信度在训练早期可能更难反映实际接受事件，论文未单独评估这一阶段的偏差。
- **软标签蒸馏仍待验证**：附录 E 推导了 KL 蒸馏版本 D-PAKL，但没有给出其实验结果。

## 相关工作与启发
- **vs DFlash**: DFlash 用固定的块内指数衰减 $\exp(-(j-1)/\gamma)$；D-PACE 改为按当前草稿置信度重算权重，保留原有草稿结构和解码流程。
- **vs GRIFFIN**: 论文只借用其 Top-$K$ 前缀掩码（取 $K=3$）作对照，不比较完整方法。只要有一个更早位置的目标 token 不在草稿前 3 名，当前位置的损失就置零；D-PACE 改用连续权重，反向传播不经过权重。
- **vs Accept-rate 直接优化**: 对照直接最大化未平滑的接受长度代理；D-PACE 则将代理导出的系数平滑后用作交叉熵权重，不把代理本身当作训练损失。

## 评分
- 新颖性: ⭐⭐⭐⭐ [从期望接受长度可微代理严谨推导动态位置交叉熵损失，理论优美且切中并行起草痛点]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖多模型、多参数深度、多温度及跨领域 6 个基准，消融实验与动态权重分析极详实]
- 写作质量: ⭐⭐⭐⭐⭐ [动机明确、数学推导清晰严密、图表设计与行文结构逻辑流畅]
- 价值: ⭐⭐⭐⭐⭐ [训练开销极低且完全零推理代价，对基于块扩散的并行投机解码落地具有显著实用价值]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SpecBlock: Block-Iterative Speculative Decoding with Dynamic Tree Drafting](https://papernotes.org/NeurIPS2026/llm_efficiency/specblock_block-iterative_speculative_decoding_with_dynamic_tree_drafting/)
- [\[ICLR 2026\] SpecBranch: Speculative Decoding via Hybrid Drafting and Rollback-Aware Branch Parallelism](../../ICLR2026/llm_efficiency/specbranch_speculative_decoding_via_hybrid_drafting_and_rollback-aware_branch_pa.md)
- [\[NeurIPS 2026\] Dynamic Delayed Tree Expansion for Improved Multi-Path Speculative Decoding](https://papernotes.org/NeurIPS2026/llm_efficiency/dynamic_delayed_tree_expansion_for_improved_multi_path_speculative_decoding/)
- [\[NeurIPS 2026\] Verification-Aware Training for Speculative Decoding](verification-aware_training_for_speculative_decoding.md)
- [\[NeurIPS 2026\] TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees](talon_confidence-aware_speculative_decoding_with_adaptive_token_trees.md)

</div>

<!-- RELATED:END -->
