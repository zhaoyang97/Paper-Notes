---
title: >-
  [论文解读] Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling
description: >-
  [ICLR 2027][LLM效率][扩散大语言模型] 针对扩散大语言模型（dLLM）固定分块与静态置信度阈值导致的推理低效，本文提出即插即用的早鸟解码框架 EB-Decode，通过轻量级可学习块划分器 LBS 与位置感知并行采样器 LPS 动态聚类同难度 token 并提前提交已收敛预测，在冻结基座权重的前提下实现最高 $18.76\times$ 的吞吐加速（相对最强基线 Fast-dLLM 最高 $1.58\times$）且保持精度基本不变。
tags:
  - "ICLR 2027"
  - "LLM效率"
  - "扩散大语言模型"
  - "并行解码"
  - "可学习块划分"
  - "早鸟解码"
  - "推理加速"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling

**会议**: ICLR 2027  
**arXiv**: [2609.16450](https://arxiv.org/abs/2609.16450)  
**OpenReview**: [https://openreview.net/forum?id=WcUj2Wloi5](https://openreview.net/forum?id=WcUj2Wloi5)  
**领域**: LLM 效率  
**关键词**: 扩散大语言模型, 并行解码, 可学习块划分, 早鸟解码, 推理加速  
**网页版**: [https://papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/](https://papernotes.org/ICLR2027/llm_efficiency/early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p/)  

## 一句话总结
针对扩散大语言模型（dLLM）固定分块与静态置信度阈值导致的推理低效，本文提出即插即用的早鸟解码框架 EB-Decode，通过轻量级可学习块划分器 LBS 与位置感知并行采样器 LPS 动态聚类同难度 token 并提前提交已收敛预测，在冻结基座权重的前提下实现最高 $18.76\times$ 的吞吐加速（相对最强基线 Fast-dLLM 最高 $1.58\times$）且保持精度基本不变。

## 研究背景与动机
扩散大语言模型（dLLM，如 LLaDA、Dream、Gemini Diffusion）通过迭代去噪并行生成掩码位置，理论上能够打破自回归（AR）模型逐 token 解码的串行瓶颈并利用双向上下文。然而在开源部署场景下，dLLM 的实际效率与精度权衡仍显著落后于同规模 AR 模型：在单张 A100-40GB 上，LLaMA3-8B-Instruct 可达 48.0 tokens/s，而 LLaDA-8B-Instruct 仅 3.5 tokens/s；若直接削减去噪步数（如从 1,024 步降至 256 步），准确率又会从 83.5% 骤降至 54.1%。现有的推理加速方案——包括半自回归分块解码、KV 缓存复用（如 Fast-dLLM、dLLM-Cache）、启发式动态分块（如基于标点分隔符的 AdaBlock-dLLM 或基于熵边界的 Swordsman）以及步数蒸馏——普遍沿用固定块大小或静态置信度阈值，或者仅在固定块内学习采样策略（如 Learn2PD）。

这些静态规则隐含了一个与自然语言相悖的假设：序列中各位置的预测难度是均匀的。本文对 dLLM 去噪轨迹的实证分析揭示了两个被忽略的「早鸟（Early-Bird）」现象：其一是**阶梯状熵模式（Staircase Entropy Pattern）**，低熵且语义连贯的简单区域（如数学推理连接词、代码函数签名）往往形成长平台，其间夹杂着短暂的高熵尖峰（难预测 token），固定分块不仅会生硬切分简单平台、浪费并行度，还强迫模型先解决块内难词而无法借用右侧简单语境；其二是**早期收敛现象（Early Convergence）**，GSM8K 上高达 96.3%（原始解码）和 62.5%（置信度解码）的 token 在最终提交前至少 1 步其 top-1 预测就已经正确（平均提前 13.4 步与 2.3 步），却因置信度未达固定阈值而被反复重掩码，造成严重的步级冗余。

为了在不改动预训练 dLLM 权重的前提下充分释放这两类并行潜力，本文的切入点是将「在哪里解码」和「何时提交」两个静态决策都替换为极轻量的可学习路由器。**核心 idea：提出即插即用的 EB-Decode 框架，先由可学习块大小路由器（LBS）基于归一化熵与预测 token 语义动态选出变长、可非连续的同难度活跃块，再由位置感知的可学习并行采样器（LPS）联合块内相对位置与多维不确定性特征，在置信度越过固定阈值之前提前并行提交已收敛 token。**

## 方法详解

### 整体框架
EB-Decode 完全冻结预训练 dLLM 的参数，仅在标准迭代去噪循环中插入两个极轻量的 Transformer 路由器（LBS 约 0.6M 参数，LPS 约 0.03M 参数），并直接复用基座模型每一步前向传播得到的输出分布。解码开始时，当当前没有活跃块，LBS 读取所有掩码位置的归一化熵与 top-1 预测 token，预测每个位置被选入当前块的概率，并经由推理过滤规则生成一个变长、可非连续的活跃块；随后在求解该活跃块的每一步中，LPS 联合块内相对位置与四维不确定性特征计算提前提交概率，与原有置信度阈值取并集完成并行提交，直至该块全部解出后再触发 LBS 选出下一块。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt + 掩码序列<br/>冻结 dLLM 前向传播"] --> B["可学习块大小路由 LBS<br/>融合熵与预测 token 选候选块"]
    B --> C["三阶段推理过滤<br/>去 EOS / 最大间隔 / 最小块回退"]
    C --> D["位置感知并行采样 LPS<br/>Transformer 联合块内位置与不确定性"]
    D --> E["并集提交规则<br/>高置信度或高 LPS 概率并行解掩码"]
    E -->|当前块未解完| D
    E -->|当前块已解完且仍有掩码| B
    E -->|全部位置已解出| F["最终生成序列"]
```

### 关键设计

**1. 可学习块大小路由（LBS）：按难度与语义动态划分非连续变长块**

固定块大小会切断语义连贯的低熵平台，并迫使高熵难词阻塞后续简单 token 的并行生成。为此，LBS 路由器 $\mathcal{R}_{\phi}$ 在每个新块启动时，对所有当前掩码位置预测是否纳入当前活跃块的概率 $p_{\phi}^{i}=\sigma(\mathcal{R}_{\phi}(\tilde{H}^{i},\hat{x}^{i}))$。输入刻意结合了两路互补信号：一路是经过两层 MLP 编码的归一化香农熵 $\tilde{H}^{i}$，刻画局部不确定性；另一路是直接查表自冻结基座词嵌入矩阵的 top-1 预测 token $\hat{x}^{i}$ 经线性投影后的语义特征。单看熵无法区分「在几个可互换虚词间犹豫」与「依赖未解语境的关键实词」，引入语义嵌入使路由器能准确识别同难度且语义一致的平台。两路 64 维特征拼接融合并叠加可学习位置编码后，送入 2 层 128 维、4 头的轻量 Transformer 编码器输出逐位置 logits。由于路由器逐位置独立给出选择，它天然支持非连续分块，允许跳过夹在简单平台中间的高熵尖峰，先解出右侧简单语境再回头利用更丰富的双向上下文攻克难词。

**2. 三阶段推理过滤：保障非连续选块的空间连贯性与生成完整性**

LBS 路由器输出的初始候选集 $\mathcal{C}=\{i:p_{\phi}^{i}>0.5\}$ 虽然灵活，但在推理期会暴露出三种典型失效模式，因此 EB-Decode 在选块后串联了三道过滤规则。首先是 **EOS 剔除**：序列尾部的 `<|endoftext|>` 几乎在所有步都处于极低熵（在末尾 5 个位置上 top-5 出现率高达 96.30%），路由器极易将其选入并提前解掩码，导致推理或代码生成被过早截断，因此需将所有预测为 EOS 的位置直接从候选集中移除。其次是**最大间隔约束（$g_{\max}$）**：若相邻被选位置间隔超过 $g_{\max}$（双向 dLLM 设为 5），说明候选块跨越了大片尚未解决的困难区域，违背局部平滑假设，因而从最左被选位置起，一旦遇到间隔超限便截断该位置及之后所有候选。最后是**最小块长度回退（$L_{\min}$）**：若过滤后剩余 token 数少于 $L_{\min}$（如 8 或 16），则回退至从左到右选取前 32 个掩码位置，防止路由器退化为在全序列中零星挑拣孤立简单词而破坏生成质量。当扩展至仅计算活跃窗口 logits 的块因果（block-forward）dLLM（如 LLaDA 2.0、SDAR）时，只需将 $g_{\max}$ 从 5 收紧为 1 即可无缝适配连续填充。

**3. 位置感知并行采样（LPS）与并集提交：提前收敛 token 的变长块并行提交**

即使块边界与难度对齐，沿用静态置信度阈值仍会让大量早已预测正确的 token 反复重掩码。LPS 路由器 $\mathcal{R}_{\psi}$ 旨在学习何时提前提交块内掩码位置，且必须原生适配 LBS 产生的变长活跃块。相比基于 MLP 只能处理固定长度的 Learn2PD，LPS 采用 2 层 32 维、4 头的 pre-norm Transformer 编码器（仅约 27k 参数）对活跃块内所有位置联合建模，从而捕捉位置间的决策相关性。每个位置的输入由归一化块内相对位置 $\mathrm{pos}^{i}=(i-b)/|\mathcal{B}|\in[0,1]$（$b$ 为块左边界）与四维特征 $f_{t}^{i}=(\kappa_{t}^{i},\tilde{H}_{t}^{i},\Delta_{t}^{i},\rho_{t})$ 构成：除 top-1 置信度 $\kappa_{t}^{i}$ 外，还引入归一化熵 $\tilde{H}_{t}^{i}$ 刻画绝对不确定性、top-1 与 top-2 概率差 $\Delta_{t}^{i}$ 刻画相对竞争优势、以及块内掩码比例 $\rho_{t}$ 反映全局去噪进度。推理时采用**并集提交规则**：块内只要满足原置信度 $\kappa^{i}\ge\tau$ 或 LPS 概率 $p_{\psi}^{i}>\tau_{\psi}$ 即并行提交；若两者皆不满足，则回退提交块内最高置信度的单个位置以防停滞。这种并集设计保留了高置信度 token 的既有路径，同时精准捞出「已正确但置信度尚未达标」的早鸟 token。

### 一个完整示例
以 GSM8K 数学推理中一段 256 或 512 token 的生成为例：在某去噪步，基座 dLLM 给出所有掩码位置的分布。LBS 观察到紧邻前沿的一段推理连接词（如 "To solve this problem, we first need to ..."）呈低熵平台，中间夹杂 1-2 个高熵数字槽位，而末尾 5 个位置则是极低熵的 `<|endoftext|>`。LBS 首先输出高概率候选集，三阶段过滤立即剔除末尾 EOS，跳过间隔不超过 $g_{\max}=5$ 的高熵数字槽位并截断其后跨度过大的远处候选，形成一个非连续活跃块 $\mathcal{B}$。在随后的块内迭代中，某些连接词的 top-1 预测在第 2 步就已稳定正确，但其置信度仅 0.82（低于 $\tau=0.9$）；LPS 结合其较低的归一化熵、较大的 top-1/top-2 间隔与块内相对位置，给出超过 $\tau_{\psi}=0.89$ 的提交概率，将其提前并行解出。待 $\mathcal{B}$ 全部解完后，LBS 启动下一块，此时原先被跳过的难词两侧均已有清晰语境，得以在更少步数内准确解出。

### 损失函数 / 训练策略
两个路由器均在冻结基座 dLLM 的前提下独立、低成本训练，且无需人工标注：

- **LBS 路由器训练**：在 92,000 条数学 prompt（采自 GSM8K、PRM12K 与 Numina-Math）由基座 dLLM 生成的响应上采用块式掩码训练。单次冻结前向传播即可获得每个掩码位置的熵、预测 token 以及相对目标响应的逐 token 交叉熵 $\ell_{\mathrm{CE}}^{i}$。损失函数由加权交叉熵与正则项相减构成：

$$\mathcal{L}_{\mathrm{LBS}} = \frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}}\sigma(O_{\phi}^{i})\cdot \ell_{\mathrm{CE}}^{i} - \frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}}\sigma(O_{\phi}^{i})$$

第一项促使路由器给基座模型已经预测准确（低 $\ell_{\mathrm{CE}}^{i}$）的位置分配高入选概率，第二项防止路由器退化为「什么都不选」的平凡解，两项反向拉扯从而稳定块大小。在 8×A100 上用 AdamW（lr=$5\times 10^{-5}$）训练 6 epoch 仅需约 2 小时。

- **LPS 路由器自监督训练**：采用「生成—回放（generate-then-replay）」流水线，在 10,000 条 AQUA-RAT prompt 上运行 LBS 解码并记录最终输出 $x_{0}$ 作为自监督收敛目标；回放每一步轨迹时，令标签 $y_{t}^{i}=\mathbf{1}[\hat{x}_{t}^{i}=x_{0}^{i}]$，并用 oracle 规则保持中间状态与 $x_{0}$ 对齐。由于错误提前提交不可逆，训练采用非对称加权二元交叉熵（负样本权重 $w^{-}=2$，正样本权重为 1）：

$$\mathcal{L}_{\mathrm{LPS}} = \frac{1}{|\mathcal{M}_{t}|}\sum_{i\in\mathcal{M}_{t}} w_{t}^{i}\cdot \mathrm{BCE}\Bigl(\sigma\bigl(\mathcal{R}_{\psi}(f_{t}^{i},\mathrm{pos}_{t}^{i})\bigr),\, y_{t}^{i}\Bigr)$$

轨迹收集约 2 小时，路由器本体训练（AdamW，lr=$10^{-3}$，batch size 512，按验证召回率早停）仅需约 10 分钟。推理阈值 $\tau_{\psi}$ 在验证集上按 $1\%\pm 0.5\%$ 的假阳性率预算搜索确定（LLaDA-8B 为 0.89，Dream-7B 为 0.90，LLaDA-1.5 为 0.87）。

## 实验关键数据

### 主实验
在 3 个开源 dLLM（LLaDA-8B-Instruct、Dream-v0-Instruct-7B、LLaDA-1.5）与 4 个基准（HumanEval 0-shot、MBPP 3-shot、GSM8K-CoT 0-shot、MATH500-CoT 0-shot）上，统一在生成长度 $L=512$、基础块大小 32、$\tau=0.9$、无 KV 缓存、batch size 1、4×H100 环境下评测吞吐（TPS，tokens/s per GPU）、相对 Vanilla 的加速比与准确率（%）：

| 基准 | 方法 | LLaDA-8B TPS (Sp.up) | LLaDA-8B Acc (%) | Dream-7B TPS (Sp.up) | Dream-7B Acc (%) | LLaDA-1.5 TPS (Sp.up) | LLaDA-1.5 Acc (%) |
|---|---|---|---|---|---|---|---|
| **HumanEval** | Vanilla | 23.70 (1.00×) | 43.90 | 11.33 (1.00×) | 54.88 | 23.79 (1.00×) | 43.90 |
| | Fast-dLLM | 63.08 (2.66×) | 43.90 | 48.57 (4.29×) | 53.66 | 64.60 (2.72×) | 42.68 |
| | AdaBlock-dLLM | 56.33 (2.38×) | 42.68 | 45.88 (4.05×) | 52.44 | 59.95 (2.52×) | 41.46 |
| | Learn2PD | 65.92 (2.78×) | 42.68 | 24.31 (2.15×) | 53.66 | — | — |
| | EB-Decode (LBS) | 68.83 (2.90×) | **45.73** | 50.55 (4.46×) | **55.49** | 63.73 (2.68×) | 41.46 |
| | **EB-Decode (LBS+LPS)** | **83.69 (3.53×)** | 43.29 | **63.53 (5.61×)** | 54.88 | **85.19 (3.58×)** | 42.68 |
| **MBPP** | Vanilla | 11.95 (1.00×) | 40.00 | 2.23 (1.00×) | 53.40 | 8.28 (1.00×) | 40.80 |
| | Fast-dLLM | 49.31 (4.13×) | 40.20 | 26.49 (11.88×) | 53.00 | 53.13 (6.41×) | 40.20 |
| | AdaBlock-dLLM | 48.02 (4.02×) | 41.20 | 25.74 (11.54×) | 52.40 | 49.82 (6.01×) | 40.60 |
| | Learn2PD | 56.37 (4.72×) | 40.00 | 9.01 (4.04×) | 52.00 | — | — |
| | EB-Decode (LBS) | 53.37 (4.47×) | 40.40 | 32.77 (14.70×) | **54.80** | 52.94 (6.39×) | 40.60 |
| | **EB-Decode (LBS+LPS)** | **64.18 (5.37×)** | 40.20 | **41.83 (18.76×)** | 53.60 | **64.26 (7.76×)** | 39.80 |
| **GSM8K-CoT** | Vanilla | 17.04 (1.00×) | 79.07 | 12.03 (1.00×) | 77.78 | 16.94 (1.00×) | 79.76 |
| | Fast-dLLM | 79.20 (4.65×) | 78.70 | 54.20 (4.51×) | 77.86 | 87.27 (5.15×) | 79.45 |
| | AdaBlock-dLLM | 71.22 (4.18×) | 79.00 | 54.97 (4.57×) | 78.70 | 82.87 (4.89×) | 79.00 |
| | Learn2PD | 83.64 (4.91×) | 78.24 | 24.96 (2.07×) | 78.09 | — | — |
| | EB-Decode (LBS) | 86.80 (5.09×) | **79.68** | 59.22 (4.92×) | 78.10 | 81.20 (4.79×) | **80.36** |
| | **EB-Decode (LBS+LPS)** | **104.55 (6.14×)** | 78.24 | **76.47 (6.36×)** | 77.33 | **105.91 (6.25×)** | 79.53 |
| **MATH500-CoT** | Vanilla | 21.72 (1.00×) | 42.40 | 24.97 (1.00×) | 51.00 | 15.10 (1.00×) | 43.20 |
| | Fast-dLLM | 70.77 (3.26×) | 42.00 | 77.39 (3.10×) | 51.40 | 75.59 (5.00×) | 42.80 |
| | AdaBlock-dLLM | 66.63 (3.07×) | 41.60 | 77.00 (3.08×) | 48.80 | 70.88 (4.69×) | 42.20 |
| | Learn2PD | 82.11 (3.78×) | 41.80 | 28.05 (1.12×) | 49.80 | — | — |
| | EB-Decode (LBS) | 72.03 (3.32×) | 41.20 | 73.91 (2.96×) | 49.80 | 74.24 (4.92×) | 42.60 |
| | **EB-Decode (LBS+LPS)** | **83.79 (3.86×)** | **42.40** | **89.06 (3.57×)** | 49.40 | **83.79 (5.55×)** | 42.40 |

### 消融实验
在 LLaDA-8B-Instruct 与 GSM8K-CoT 上逐步叠加 LBS 过滤规则、对比无路由器随机选块，并逐步升级 LPS 架构与特征（表 2–4 汇总）：

| 模块 | 配置 | Acc (%) | TPS | 说明 |
|---|---|---|---|---|
| **LBS 过滤** | LBS Router（无过滤） | 74.53 | 42.25 | 易选中末尾 EOS 导致早停掉点 |
| | + EOS 剔除 | 77.33 | 90.31 | 精度 +2.80%，吞吐翻倍以上 |
| | + 最大间隔约束 ($g_{\max}$) | 78.70 | 86.92 | 抑制跨难区选块，精度再 +1.37% |
| | + 最小块回退 ($L_{\min}$) | **79.68** | 86.80 | 完整 LBS，防止零星散点退化 |
| **无 LBS 对照** | 随机选块 + 全部三道过滤 | 76.80 | 23.96 | 仅靠过滤比完整 LBS 低 2.88% 且慢 3.62× |
| **LPS 架构与特征** | LPS Router (MLP，仅置信度) | 78.39 | 87.40 | 固定形态编码，无法利用位置关系 |
| | + MLP → Transformer | 78.25 | 97.31 | 跨位置联合建模，吞吐 +11.3% |
| | + 块内相对位置 | 77.94 | 104.18 | 吞吐进一步提升至 104.18 TPS |
| | + 熵 + Gap + 掩码比例 | 78.24 | **104.55** | 完整 LPS，同时挽回精度并达最高吞吐 |

此外，与 KV 缓存正交叠加实验（4×A100，LLaDA-8B-Instruct，GSM8K-CoT，$L=512$）表明：

| 方法 ($L=512$) | 无缓存 Acc / TPS | Prefix Cache Acc / TPS | Dual Cache Acc / TPS |
|---|---|---|---|
| Fast-dLLM | 78.70% / 50.90 | 78.92% / 62.03 | 78.70% / 56.92 |
| **EB-Decode** | 78.24% / **65.27** (1.28×) | 77.93% / **75.95** (1.22×) | 77.93% / **78.43** (1.38×) |

### 关键发现
- **LBS 本身兼具提速与提点效应**：仅开启 LBS 时，多个基准的准确率甚至超过 Vanilla（如 LLaDA-8B HumanEval 从 43.90% 升至 45.73%，Dream-7B MBPP 从 53.40% 升至 54.80%）；且若去掉语义输入仅给 LBS 喂熵，四基准平均准确率会下降 1.2 个百分点，证明语义特征与非连续块带来的右侧语境都起到了实质作用。
- **路由开销极低且长序列收益放大**：在 A100 上，LBS 与 LPS 合计仅占单步前向耗时的 6.21%（LBS 3.80% + LPS 2.41%）；随着生成长度从 $L=256$ 增至 $L=512$，EB-Decode 的相对加速比从 $3.86\times$ 扩大到 $6.14\times$，显示出良好的长序列扩展性。
- **可迁移性与跨范式兼容**：两个路由器仅在数学数据上训练，却可直接零样本迁移到 HumanEval 与 MBPP 代码任务；同系列模型（LLaDA-8B → LLaDA-1.5）可直接复用 LBS+LPS，跨系列模型（LLaDA-8B → Dream-7B）和跨长度（256 ↔ 512）下与词表无关的 LPS 仍可无损迁移。在块因果 dLLM（LLaDA 2.0、SDAR-1.7B）上收紧 $g_{\max}=1$ 后，8 组测试配置全部获得 $+0.5\%$ 至 $+2.4\%$ 的准确率提升。
- **缩小与 AR 模型的单卡差距**：在相同 HuggingFace `transformers` 后端（batch size 1，4×A100）的 GSM8K-CoT 对比中，EB-Decode 驱动的 LLaDA-8B 达到 69.54 TPS，约为 LLaMA3-8B-Instruct（28.94 TPS）的 $2.4\times$，而 Vanilla dLLM 仅 10.24 TPS。

## 亮点与洞察
- **首次系统刻画 dLLM 解码期的「早鸟现象」**：将训练期的 Early-Bird 视角迁移到扩散解码，通过熵热力图与步级提前收敛统计（平均提前 13.4 / 2.3 步）精准定位了固定分块与静态阈值两大根源性浪费，问题定义清晰且直击痛点。
- **非连续分块利用双向上下文反哺难词**：传统动态分块仍受限于从左到右的连续划分，LBS 允许跳过高熵尖峰先解出周围低熵平台，相当于让模型主动「先易后难」并免费为难词构造右侧上下文，从而在加速的同时反而提升了部分任务的准确率。
- **双轴解耦的极轻量即插即用设计**：LBS（0.6M）管「解码哪里」、LPS（0.03M）管「何时提交」，全程冻结基座模型且无需人工标注，既能与 Prefix/Dual KV Cache 正交叠加再提速 $1.20\times$，又能作为低成本插件快速迁移到不同任务、长度和同系模型。
- **面向推理失效模式的工程约束很扎实**：EOS 剔除、$g_{\max}$ 间隔截断与 $L_{\min}$ 回退并非拍脑袋启发式，每一条都对应具体失效机制并经由消融表与序列尾部 EOS 分布统计验证，这种「学习路由器 + 显式安全护栏」的范式对其他动态推理调度任务具有直接迁移价值。

## 局限与展望
- **长上下文与高并发服务场景尚未验证**：主实验限于 $L\in\{256,512\}$ 且均为 batch size 1 的 `transformers` 后端；在更长生成长度（如 4K+）以及类似 vLLM 的连续批处理、PagedAttention 推理引擎下（文末指出 Qwen3-8B 在 vLLM 上可达 5689.70 TPS），EB-Decode 与 dLLM 服务框架（如 dInfer）结合后的真实系统吞吐仍有待验证。
- **LBS 的跨词表与跨长度迁移受限**：由于 LBS 依赖基座模型的词嵌入表且使用与生成长度绑定的可学习位置编码，跨模型系列（词表不同）或跨生成长度时无法像 LPS 那样直接复用，需要重新训练或引入相对位置编码与词表无关的语义代理特征。
- **超参数与组件较多、缺乏可撤回纠错机制**：框架引入了两个路由器及 $g_{\max}$、$L_{\min}$、$\tau$、$\tau_{\psi}$ 等多个超参，部署复杂度高于单阈值方法；同时 LPS 的提前提交仍是不可逆操作（依赖 $w^{-}=2$ 和 1% 假阳性预算压低误判），未来可与可撤回解码（revocable decoding）或轻量重掩码机制结合，进一步放宽提前提交的激进程度。

## 相关工作与启发
- **vs Fast-dLLM [53]**：Fast-dLLM 采用固定块大小 + 静态置信度阈值 + Prefix/Dual KV 缓存，属于纯免训练加速；EB-Decode 通过轻量可学习路由同时替代固定分块与静态阈值，在无缓存与叠加相同 KV 缓存下均超越 Fast-dLLM（最高 $1.58\times$，带 Dual Cache 仍达 $1.38\times$），代价是需约 4 小时的轻量离线路由训练。
- **vs AdaBlock-dLLM [35] / Swordsman [60]**：二者分别利用标点分隔符置信度或熵边界启发式动态调整连续块大小，但提交规则仍为静态阈值且不支持非连续块；EB-Decode 用数据驱动的 LBS 学习块边界并支持跳过高熵尖峰的非连续分组，同时叠加 LPS 实现块内提前提交，在全部 12 组模型×基准配置上显著领先 AdaBlock-dLLM。
- **vs Learn2PD [4]**：Learn2PD 同样学习并行解码过滤器，但基于 MLP 架构且绑定固定块大小，难以利用跨位置上下文；EB-Decode 的 LPS 改用轻量 Transformer 联合建模变长块内相对位置与四维不确定性特征，并与 LBS 协同工作，在 Dream-7B 上相对 Learn2PD 的吞吐优势尤其明显（如 MBPP 上 41.83 vs 9.01 TPS）。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次系统揭示 dLLM 解码期的阶梯熵与早期收敛「早鸟」现象，并提出支持非连续分块与变长并行采样的双路由器框架，思路鲜明且自然。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 3 个主流 dLLM、4 个数学/代码基准及详尽消融、KV 缓存叠加、跨模型/跨长度迁移与块因果 dLLM 适配，唯独缺少 batch>1 与超长上下文系统级评测。
- 写作质量: ⭐⭐⭐⭐⭐ 动机到方法层层递进，实证可视化与量化分析到位，算法伪代码、超参和架构细节在附录交代清晰完整。
- 价值: ⭐⭐⭐⭐☆ 极轻量即插即用且不改基座权重，与 KV 缓存正交，对推动开源 dLLM 逼近 AR 模型实用推理效率具有较高工程与研究参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Learning to Parallel: Accelerating Diffusion Large Language Models via Learnable Parallel Decoding](../../ICLR2026/llm_efficiency/learning_to_parallel_accelerating_diffusion_large_language_models_via_learnable_.md)
- [\[ICLR 2026\] NI Sampling: Accelerating Discrete Diffusion Sampling by Token Order Optimization](../../ICLR2026/llm_efficiency/ni_sampling_accelerating_discrete_diffusion_sampling_by_token_order_optimization.md)
- [\[ACL 2026\] CreditDecoding: Accelerating Parallel Decoding in Diffusion Large Language Models with Trace Credit](../../ACL2026/llm_efficiency/creditdecoding_accelerating_parallel_decoding_in_diffusion_large_language_models.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[ICLR 2026\] Parallel Sampling from Masked Diffusion Models via Conditional Independence Testing](../../ICLR2026/llm_efficiency/parallel_sampling_from_masked_diffusion_models_via_conditional_independence_test.md)

</div>

<!-- RELATED:END -->
