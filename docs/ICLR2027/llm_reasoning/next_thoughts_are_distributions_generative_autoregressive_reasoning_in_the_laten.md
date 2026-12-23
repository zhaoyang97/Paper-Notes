---
title: >-
  [论文解读] Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space
description: >-
  [ICLR 2027][Reasoning][潜空间推理] 本文提出自回归思维流（Autoregressive Thought Flow, ATF），用因果 Transformer 产出条件状态并由轻量级 Rectified Flow 扩散头将下一步连续思维建模为多模态分布，在保留自回归变长推理与测试时探索能力的同时，在 OlympiadBench 上将 Pass@100 较最强基线提升 34.6 个百分点，并实现相对文本 CoT 最高 6.40× 的端到端推理加速。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "潜空间推理"
  - "自回归思维流"
  - "扩散头"
  - "Rectified Flow"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space

**会议**: ICLR 2027  
**arXiv**: [2609.33271](https://arxiv.org/abs/2609.33271)  
**OpenReview**: [https://openreview.net/forum?id=dPh6tE8IQm](https://openreview.net/forum?id=dPh6tE8IQm)  
**领域**: Reasoning  
**关键词**: 潜空间推理, 自回归思维流, 扩散头, Rectified Flow, 强化学习  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/](https://papernotes.org/ICLR2027/llm_reasoning/next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/)  

## 一句话总结
本文提出自回归思维流（Autoregressive Thought Flow, ATF），用因果 Transformer 产出条件状态并由轻量级 Rectified Flow 扩散头将下一步连续思维建模为多模态分布，在保留自回归变长推理与测试时探索能力的同时，在 OlympiadBench 上将 Pass@100 较最强基线提升 34.6 个百分点，并实现相对文本 CoT 最高 6.40× 的端到端推理加速。

## 研究背景与动机
复杂推理任务往往不存在唯一的“下一步”：同一道数学题可以沿多条合法的中间推导路径推进。显式思维链（Chain-of-Thought, CoT）通过离散词表上的 Softmax 天然支持多路径采样与监督，但每一步都必须序列化为冗长的自然语言 token，推理开销高昂。连续潜空间推理（如 Coconut、CODI、Soft Thinking、CoLaR 等）试图将中间计算压缩到紧凑的连续向量序列中，但摆脱固定词表后也带来了根本难题：当多个截然不同的下一步思维都合理时，连续空间该如何表示这种不确定性？

现有潜空间方法在这一问题上面临两难。一类方法用确定性回归（MSE）或单峰高斯头预测下一个潜向量，在多解分支处容易发生模态坍缩——把多条可行路径平均成一条模糊且无用的单一轨迹，导致连续推理退化为事实上的“单线程”计算；另一类工作（如 LaDiR）引入扩散模型来刻画多峰连续分布，却采用整段序列级的双向去噪，不仅破坏了预训练语言模型的因果自回归结构、难以自然支持变长思考，还需要在每一步去噪中重复调用完整主干网络，计算代价高昂。

本文的切入点在于把“决定哪些后续合理”与“从多个合理后续中采样实现”解耦：继续用预训练因果 Transformer 负责逐步累积上下文并保持自回归接口，仅在输出端接一个极轻量的生成式流匹配头来建模下一步思维的多峰条件分布。**核心 idea：提出自回归思维流（ATF），以冻结的因果寄存器 VAE（CR-VAE）构造无冗余的连续思维目标，在因果自回归主干上挂载轻量级 Rectified Flow 扩散头逐拍采样连续思维并写回 KV 缓存，从而在不牺牲自回归变长推理的前提下，原生获得多模态路径覆盖、无分类器引导（CFG）探索控制以及端到端潜空间强化学习能力。**

## 方法详解

### 整体框架
ATF 将一次完整的推理组织为混合序列 `[Prompt] <latent> z_1, ..., z_T </latent> [Answer]`，其中离散文本 token 走主干原有词嵌入表，连续思维向量 $z_t$ 经投影进入同一输入嵌入空间。训练前，先离线训练并冻结一个因果寄存器 VAE（CR-VAE），将长文本推理过程按块压缩为有序、无重复的连续潜向量序列 $Z$ 作为监督目标。

在监督微调与推理阶段，因果 Transformer 主干读取提示词与已生成的历史连续思维，在每一步输出条件隐状态 $h_t$；轻量级 Rectified Flow 头以 $h_t$ 为条件从高斯噪声积分采样出下一个连续思维 $z_t$，再将其追加回历史序列并更新 KV 缓存，如此循环直至触发自适应停止条件或达到最大步数预算，随后拼接结束标记 `</latent>` 并由语言模型头解码最终文本答案。推理时可通过无分类器引导（CFG）调节分布集中度，还可在 SFT 之后接入双层潜空间-文本强化学习（ATF-RL）进一步优化多路径推理质量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入问题 + 文本推理轨迹"] --> B["因果寄存器离线编码<br/>CR-VAE 提取残差潜序列 Z（冻结）"]
    B -->|SFT 连续目标| C["自回归思维流<br/>因果 Backbone + 轻量 Rectified Flow 头"]
    C -->|推理时采样下一步思维| D["无分类器引导与自适应停止<br/>CFG 调节多峰集中度 + Stop Margin 判定"]
    D -->|继续思考：写回 KV Cache| C
    D -->|触发停止：拼接 /latent| E["语言模型头解码最终答案"]
    E -->|可选后训练：N 条潜轨迹 × M 个答案| F["双层潜空间-文本强化学习<br/>Flow-GRPO 联合优化潜策略与文本策略"]
```

### 关键设计

**1. 因果寄存器离线编码：构造无冗余的因果连续思维目标**

训练自回归潜推理模型首先需要高质量的连续思维真值序列，但传统分块 VAE 独立编码每个文本片段，会在相邻潜向量间重复编码前缀上下文并破坏因果依赖，与自回归预测天然冲突。为此，本文设计了因果寄存器 VAE（CR-VAE），把整段推理视为累积因果过程：将原始文本推理切分为固定长度（512 token）的有序分块，在每个分块末尾插入随机寄存器潜变量，并显式以其之前的提示词、文本前缀和所有历史寄存器为条件参数化高斯后验：

$$q_\phi(z_t \mid X, x_{\le t}, z_{<t}) = \mathcal{N}\!\left(\mu_t, \operatorname{diag}(\sigma_t^2)\right)$$

这种条件化迫使每个新寄存器只编码当前分块引入的**残差推理信息**，而非重复复述历史。CR-VAE 通过标准 ELBO 目标 $\mathcal{L}_{\mathrm{CR\text{-}VAE}} = \mathcal{L}_{\mathrm{rec}} + \beta \mathcal{L}_{\mathrm{KL}}$ 并配合从 2:1 渐进到 128:1 的压缩课程（最终每 512-token 块仅保留 4 个寄存器）训练完成后即完全冻结。在训练阶段它作为离线“推理分词器”生成连续监督轨迹；在评测阶段绝不参与答案选择，仅作为可解释性探针将任意生成的潜向量还原为自然语言以便观察模型内部思维。

**2. 自回归思维流：用轻量 Rectified Flow 头建模多模态下一步思维**

点估计 MSE 回归会把多个合法的下一步推导平均成无效均值，而整段序列扩散（如 LaDiR）又迫使全主干在每个去噪步重复前向且固定了推理长度。ATF 沿用自回归分解 $p_\theta(Z \mid X) = \prod_{t=1}^{T} p_\theta(z_t \mid z_{<t}, X)$，让因果 Transformer 每步只跑一次主干产出条件状态 $h_t$，再由一个参数极轻量的条件 Rectified Flow 头建模 $p_\theta(z_t \mid h_t)$。给定目标寄存器 $z_t$ 与标准高斯噪声 $\epsilon$，在流时间 $\tau \in [0,1]$ 上构造线性插值 $Z_\tau = \tau z_t + (1-\tau)\epsilon$，由速度场网络 $v_\psi(Z_\tau, \tau, h_t)$ 预测从噪声指向目标的直线方向：

$$\mathcal{L}_{\mathrm{flow}} = \mathbb{E}_{t,\tau,\epsilon}\!\left[\left\|v_\psi(Z_\tau, \tau, h_t) - (z_t - \epsilon)\right\|_2^2\right]$$

训练时对同一条件状态 $h_t$ 并行评估多个流时间步以降低梯度方差；推理时从新采样的高斯噪声出发，在轻量头内部沿学习到的向量场积分 24 步即可生成下一步思维 $z_t$ 并写回主干 KV 缓存。由于主干与生成头职责分离，既保留了多峰采样的表达力，又让每步生成开销远低于全主干去噪，同时自然支持动态延长思维步数。

**3. 无分类器引导与自适应停止：灵活权衡测试时探索与利用**

连续潜空间没有现成的温度采样接口，如何在单样本精度（利用）与多样本覆盖率（探索）之间平滑切换是测试时扩展的关键。借助扩散/流匹配框架，ATF 零架构改造成本地继承了无分类器引导（CFG）：训练时以一定概率 $p_{\mathrm{uncond}}$ 丢弃条件状态 $h_t$ 以同时学习无条件速度场，推理时按引导系数 $\gamma$ 外推速度场：

$$\tilde{v}_\tau = v_\psi(Z_\tau, \tau, \emptyset) + \gamma\left(v_\psi(Z_\tau, \tau, h_t) - v_\psi(Z_\tau, \tau, \emptyset)\right)$$

增大 $\gamma$ 会使采样向高置信度模式收敛（提升 Pass@1），减小 $\gamma$ 则保留更宽的多模态支撑（提升多样性与 Pass@16 / Pass@100）。此外，模型直接基于因果隐状态 $h_t$ 监督是否终止潜思考，推理时每 4 步检查一次停止标记是否为 top-1 预测且 top-1 与 top-2 的 logit 间隔超过阈值 $m$（上限 32 步）。这一设计使测试时计算既可“纵向扩展”（调大 $m$ 让单条轨迹多想几步），也可“横向扩展”（独立采样多条潜轨迹，即使最终文本完全贪心解码也能覆盖多种解法）。

**4. 双层潜空间-文本强化学习：解耦潜轨迹与文本解码的信用分配**

SFT 之后的潜推理同时存在两层随机性——先采样潜轨迹、再从中解码文本答案。若只按最终答案对错直接更新，单次“碰巧蒙对”的文本采样会错误放大平庸潜轨迹的权重；更棘手的是，流匹配生成的连续思维没有可解析计算的离散 token 概率。ATF-RL 扩展了 GRPO，对每个问题采样 $N$ 条潜轨迹，再为每条潜轨迹解码 $M$ 个文本答案，以同轨迹平均正确率 $\bar{r}_n$ 评估潜路径质量，并用组内基线 $b$ 构造两套解耦的优势函数：

$$A_n^{\mathrm{lat}} = \bar{r}_n - b, \qquad A_{n,m}^{\mathrm{text}} = r_{n,m} - \bar{r}_n$$

文本优势只比较共享同一潜历史下的兄弟答案，从而剥离潜路径好坏对解码器的干扰；潜优势则平均多个答案以抑制文本随机性。为给无解析密度的流采样分配梯度，本文借鉴 Flow-GRPO，在选定的去噪步注入固定方差的高斯噪声，将对应转移建模为可解析计分的高斯跃迁，进而在冻结 CR-VAE 的前提下，以统一裁剪代理目标联合更新潜策略与文本策略。

### 损失函数 / 训练策略
SFT 阶段在混合序列上联合优化离散 token 交叉熵损失与连续思维流匹配损失：

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}}(X_{\mathrm{discrete}}) + \lambda \mathcal{L}_{\mathrm{flow}}(Z_{\mathrm{latent}})$$

同时对终止标记施加分类监督。Qwen3 系列实验在过滤掉思维链超过 4096 token 的样本后，基于 OpenMathReasoning、OpenR1Math 与 DeepScaleR 混合数据训练：先以学习率 $3\times 10^{-5}$ 训练 CR-VAE 一个 epoch（从 2:1 渐进压缩至 128:1），冻结后再训练 ATF 一个 epoch。

可选的 RL 后训练阶段最大化双层裁剪目标：

$$\mathcal{J}_{\mathrm{RL}} = \lambda_z \langle \mathcal{C}(\rho^z, A^{\mathrm{lat}}) \rangle_z + \lambda_y \langle \mathcal{C}(\rho^y, A^{\mathrm{text}}) \rangle_y$$

其中 $\lambda_z=0$ 对应仅优化共享主干的答案策略（用于表 1 的 Qwen3 ATF-RL），启用 $\lambda_z>0$ 则联合更新流匹配头与主干条件表示（用于表 2 的 LLaMA-3.1-8B 对比）。

## 实验关键数据

### 主实验
在 Qwen3-1.7B 与 Qwen3-4B 上，表 1 对比了无预算/有预算离散 CoT、同配置确定性 MSE 回归与 ATF/ATF-RL（默认最大潜步数 $\le 32$，统一使用 Math-Verify v0.9.0 重评）：

| 模型与方法 | 预算 | GSM8K Acc / $N_{\text{think}}$ | MATH-500 Acc / $N_{\text{think}}$ | OlympiadBench Acc / $N_{\text{think}}$ | AMC 12 Acc / $N_{\text{think}}$ |
|---|---|---|---|---|---|
| **Qwen3-1.7B** Discrete CoT | $\infty$ | 79.15 / 1252 | 64.40 / 2582 | 27.37 / 4132 | 33.73 / 4127 |
| **Qwen3-1.7B** Discrete CoT | $\le 500$ | 76.65 / 438 | 63.20 / 494 | 22.20 / 501 | 25.30 / 501 |
| **Qwen3-1.7B** MSE regression | $\le 32$ | **82.41** / 4.0 | 62.40 / 4.1 | 27.88 / 4.6 | 37.35 / 4.6 |
| **Qwen3-1.7B** ATF (Ours) | 0 | 28.05 / 0 | 30.00 / 0 | 14.63 / 0 | 15.66 / 0 |
| **Qwen3-1.7B** ATF (Ours) | $\le 32$ | 79.76 / 4.2 | 66.80 / 4.9 | 30.46 / 6.5 | **42.17** / 6.4 |
| **Qwen3-1.7B** ATF-RL (Ours) | $\le 32$ | 81.73 / 4.0 | **69.00** / 4.9 | **32.19** / 6.1 | **42.17** / 5.7 |
| **Qwen3-4B** Discrete CoT | $\infty$ | 91.21 / 804 | 79.40 / 2020 | 44.58 / 3721 | 56.63 / 3469 |
| **Qwen3-4B** Discrete CoT | $\le 500$ | 72.18 / 430 | 36.00 / 492 | 6.88 / 501 | 13.25 / 501 |
| **Qwen3-4B** MSE regression | $\le 32$ | 90.98 / 4.0 | 75.40 / 15.4 | 39.59 / 8.6 | 44.58 / 4.0 |
| **Qwen3-4B** ATF (Ours) | 0 | 48.07 / 0 | 25.60 / 0 | 15.49 / 0 | 19.28 / 0 |
| **Qwen3-4B** ATF (Ours) | $\le 32$ | 91.28 / 4.1 | 78.40 / 6.8 | 42.51 / 8.1 | 56.63 / 8.0 |
| **Qwen3-4B** ATF-RL (Ours) | $\le 32$ | **92.04** / 5.3 | **78.60** / 12.9 | **44.41** / 21.4 | **57.83** / 20.8 |

在 LLaMA-3.1-8B 跨方法多样本覆盖对比（表 2，基线分数引自 LaDiR，ATF 使用 DART-MATH 衍生数据与联合 RL）中，ATF 的多模态分布优势在 Pass@100 上大幅拉开差距（注：跨论文训练配方不同，属跨协议对比而非严格受控消融）：

| 方法类别 | 方法 | MATH-500 Pass@1 / Pass@100 | GSM8K Pass@1 / Pass@100 | OlympiadBench Pass@1 / Pass@100 |
|---|---|---|---|---|
| 隐状态迭代 | Coconut | 37.3 / 39.3 | 68.3 / 74.3 | 5.8 / 6.3 |
| 隐状态迭代 | CODI | 38.5 / 45.1 | 76.3 / 81.7 | 7.6 / 14.8 |
| 隐状态迭代 | TaH+ | 46.1 / 49.4 | **85.9** / 89.7 | 12.2 / 15.2 |
| Token 级潜推理 | Disc. Latent | 43.2 / 47.3 | 83.9 / 88.6 | **13.3** / 17.8 |
| Token 级潜推理 | Soft Think | 44.3 / 46.7 | 83.7 / 86.6 | 10.4 / 13.1 |
| 序列块扩散 | LaDiR | **46.2** / 63.7 | 84.8 / 93.7 | 12.9 / 15.3 |
| 下一步思维流 | ATF (Greedy, $T_{\text{text}}=0$) | 43.2 / 71.6 | 84.9 / 93.1 | 13.0 / 38.9 |
| 下一步思维流 | ATF ($T_{\text{text}}=0.7$) | 42.2 / **83.2** | 84.6 / **97.6** | 12.7 / **52.4** |

此外，在 LLaMA-3.2-1B-Instruct 上与单峰高斯潜推理方法 CoLaR 严格同配置对比（表 3，5 次运行均值±标准差），ATF 在 GSM8K 上由 26.8% 提升至 **30.17%**，在 MATH 上由 7.08% 提升至 **8.59%**，同时 MATH 平均潜步数从 16.1 降至 **7.17**。

### 消融实验
在 Qwen3-4B-Base 的 AIME 24/25 上调节无分类器引导系数 $\gamma$（表 4），清晰呈现了利用与探索的权衡：

| 配置（CFG $\gamma$） | AIME 24 Pass@1 / Pass@16 / 多样性 | AIME 25 Pass@1 / Pass@16 / 多样性 | 说明 |
|---|---|---|---|
| $\gamma = 1.0$ | 8.54 / **30.00** / **0.7503** | 6.25 / **23.33** / **0.7518** | 低引导保留更广多峰模式，覆盖率与多样性最高 |
| $\gamma = 2.5$ | 9.38 / 26.67 / 0.6357 | **7.08** / 20.00 / 0.6407 | 中等引导提升单样本精度，覆盖率小幅回落 |
| $\gamma = 5.0$ | **9.58** / 26.67 / 0.4147 | 6.88 / 20.00 / 0.4499 | 强引导向高置信模式坍缩，多样性显著下降 |

在 Qwen3-1.7B-Base 上消融 CR-VAE 压缩比（附录表 8），揭示了“重构保真度”与“推理效用”的明显分离：

| CR-VAE 压缩比 | 自回归 Token 重构准确率 (%) | GSM8K Acc (%) | OlympiadBench Acc (%) | 说明 |
|---|---|---|---|---|
| 16:1 | 99.1 | 76.80 | 20.31 | 几乎无损还原表层文本，但潜空间冗余较高 |
| 64:1 | 75.2 | 78.09 | **22.03** | 舍弃部分词面细节后难题推理反而更优 |
| 128:1 | 25.7 | **80.52** | 21.17 | 词面重构大幅下降但仍保留核心推理结构 |

### 关键发现
- **潜空间采样本身是多样性的核心来源**：在表 2 中，即使最终答案采用完全确定性的贪心解码（`ATF (Greedy)`），仅靠独立采样潜轨迹的初始噪声就已在 MATH-500（71.6% vs 63.7%）和 OlympiadBench（38.9% vs 15.3%）上全面超过 LaDiR 的 Pass@100；叠加 $T_{\mathrm{text}}=0.7$ 后三数据集平均 Pass@100 较各自最强基线高出 19.3 个百分点，OlympiadBench 单项领先 34.6 个百分点。
- **极紧凑的潜轨迹即可逼近甚至超越无预算长 CoT，且 RL 能学会按难度分配思考步数**：在 Qwen3-4B 上，ATF 仅用 4–8 个潜步就在 GSM8K（91.28%）与 AMC 12（56.63%）上追平或超过需 800–3500 token 的无预算离散 CoT；加入 ATF-RL 后，模型在简单题（GSM8K 5.3 步）保持短思考，在竞赛难题（OlympiadBench 21.4 步、AMC 12 20.8 步）自动延长潜推理并进一步提点至 44.41% 与 57.83%。
- **零潜步消融验证了潜思考的真实作用**：将潜步数设为 0 后，Qwen3-4B 在 MATH-500 上从 78.40% 暴跌至 25.60%，说明性能并非来自直接记忆答案，而是依赖中间潜计算。
- **单步轻量头带来显著端到端与单步效率优势**：在单张 RTX PRO 6000（batch size=1，每步 24 次流头去噪）上，Qwen3-4B ATF 相比文本 CoT 在四个基准上取得 **3.49×–6.40×** 的端到端加速（OlympiadBench 从 51.86 s 降至 8.15 s，其中潜思考仅占 0.26 s）；在同配置的 LLaMA-3.1-8B（5.5:1 压缩）单步开销对比中，ATF 每步仅需 25.2 GFLOPs / 35.8 ms，远低于 LaDiR 50 步去噪的 697.9 GFLOPs / 207.0 ms。
- **高压缩比反利推理与高难题自一致性权衡**：CR-VAE 压缩到 128:1 时尽管词面重构准确率仅剩 25.7%，GSM8K 却达到最高的 80.52%，表明离散 CoT 含大量表层冗余；此外在附录表 11 的 K=16 采样中，ATF 在 MATH-500 上 Pass@16（79.80% vs 77.60%）与自一致性投票（73.00% vs 69.00%）均优于 MSE，但在 AMC 12 上虽然 Pass@16 更高（74.70% vs 72.29%），自一致性却略低于 MSE（57.83% vs 62.65%），说明更广的模式覆盖并不自动等价于多数票集中度更高。

## 亮点与洞察
- **把“条件推理”与“多峰采样”解耦到主干与轻量流头**：受 MAR/Next-token Diffusion 启发，主干每思考一步只需前向一次，把 24 步去噪全部局限在极轻量的条件流头内。这不仅天然保留了预训练因果 LLM 的 KV 缓存与变长自回归能力，还把单步计算量压到全主干块扩散（LaDiR 50 步）的不到 1/27。
- **CR-VAE 的残差因果编码与“重构-推理分离”洞察**：通过让每个潜寄存器显式条件化于历史寄存器，消除了分块 VAE 的上下文重复；更令人惊喜的是消融证明 128:1 极高压缩比下词面重构跌到 25.7% 时下游数学准确率反而更高，说明潜空间推理真正需要的是压缩后的语义状态跃迁而非逐字保真。
- **双层优势解耦（$A^{\mathrm{lat}}$ 与 $A^{\mathrm{text}}$）可广泛迁移**：任何“先生成隐式计划/潜状态、再解码显式输出”的两阶段生成系统（如潜空间规划、层次化 Agent、代码草图生成）都面临两层随机性混淆的问题，用 $N \times M$ 嵌套采样并分别以组均值和轨迹均值做基线，是一套干净且通用的低方差 RL 信用分配方案。

## 局限与展望
- **Pass@1 相对部分强基线仍有提升空间**：在 LLaMA-3.1-8B 对比中，ATF 的 Pass@100 遥遥领先，但单样本 Pass@1（MATH-500 42.2%，OlympiadBench 12.7%）略低于 LaDiR（46.2%）或 Discrete Latent（13.3%）；在 AMC 12 上其多数票自一致性也低于 MSE 回归，说明如何从多峰潜轨迹中精准筛选出最佳模式（例如引入过程验证器或潜空间奖励模型）仍是关键瓶颈。
- **端到端耗时已转移至答案文本解码**：从效率剖析表可见，ATF 的潜思考本身仅耗时 0.22–0.41 s，而最终文本答案仍需 3.80–9.56 s（占总耗时 90% 以上），因此进一步缩短答案侧冗余解释或结合投机解码，才能释放更大的端到端加速潜力。
- **离线 CR-VAE 与纯数学评测范围的局限**：潜空间几何完全受限于离线冻结的 CR-VAE，缺乏与 ATF 端到端联合演化机制；此外本文实验全部集中在数学推理基准上，尚未验证在代码生成、多跳问答或开放域规划等非数学推理任务上的泛化能力。
- **跨论文基线协议差异**：表 2 中与 LaDiR 等方法的对比直接复用了原论文汇报分数，彼此训练数据（如 DART-MATH 衍生集）与 RL 配方并不完全对齐，未来有必要在完全统一的语料和算力预算下做端到端受控基准测试。

## 相关工作与启发
- **vs Coconut / CODI / Soft Thinking**：这些方法通过回传隐状态或软 token 分布实现连续推理，但在每一步仍偏向单一确定性轨迹或单线程演化；ATF 将下一步思维显式建模为条件多模态分布，在保持自回归接口的同时把多样本覆盖率大幅拉高。
- **vs CoLaR**：CoLaR 是最接近的随机下一步潜推理工作，使用单峰高斯头建模下一步潜向量；ATF 将单峰高斯升级为可表达任意多峰分布的 Rectified Flow 头，在完全相同的 LLaMA-3.2-1B-Instruct 配方下准确率更高、MATH 潜步数少了一半以上。
- **vs LaDiR**：LaDiR 将扩散引入潜推理，但采用固定长度的序列级块扩散并在每个去噪步重复调用完整 LLM 主干；ATF 保留逐拍因果自回归与动态停止，并把去噪下沉到轻量流头，在大幅降低单步算力的同时获得了高得多的 Pass@100。
- **vs LatentLM / MAR**：此类工作已将因果主干与 next-token diffusion 结合用于连续图像/多模态生成；ATF 将同一范式迁移至抽象推理领域，并补齐了因果残差编码（CR-VAE）、自适应停止以及基于 Flow-GRPO 的双层强化学习闭环。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将“下一步连续思维”建模为多模态流分布并与自回归因果主干、CFG 探索控制及双层 Flow-GRPO 严密结合，切中潜推理模态坍缩痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 Qwen3-1.7B/4B、LLaMA-3.1-8B、LLaMA-3.2-1B 多底座与多项竞赛数学基准，含 CFG、压缩比、耗时剖析与 PCA/解码可视化，但仅限数学领域且部分跨方法对比协议未完全统一。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式克制准确、图表与定性案例相互印证，正文与附录对实现细节（含 RL 计分近似边界）交代诚实透明。
- 价值: ⭐⭐⭐⭐⭐ 为潜空间推理的测试时扩展（test-time scaling）与高效思考提供了清晰可复用的新范式，工程效率与多路径覆盖潜力都很突出。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)
- [\[ICLR 2026\] ∇-Reasoner: LLM Reasoning via Test-Time Gradient Descent in Latent Space](../../ICLR2026/llm_reasoning/nabla-reasoner_llm_reasoning_via_test-time_gradient_descent_in_latent_space.md)
- [\[EMNLP 2026\] LatentEvolve: Self-Evolving Test-Time Scaling in Latent Space](../../EMNLP2026/llm_reasoning/latentevolve_self-evolving_test-time_scaling_in_latent_space.md)
- [\[ICLR 2026\] FlowRL: Matching Reward Distributions for LLM Reasoning](../../ICLR2026/llm_reasoning/flowrl_matching_reward_distributions_for_llm_reasoning.md)
- [\[ICLR 2026\] Adaptive Thinking: Large Language Models Know When to Think in Latent Space](../../ICLR2026/llm_reasoning/adaptive_thinking_large_language_models_know_when_to_think_in_latent_space.md)

</div>

<!-- RELATED:END -->
