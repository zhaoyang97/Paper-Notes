---
title: >-
  [论文解读] Sparrow: Sparse Rollout for Stable and Efficient Long-context RL of Large Language Models
description: >-
  [ICLR 2027][强化学习][稀疏采样] Sparrow 揭示了长上下文 RL 中稀疏采样崩溃的根源在于少数尾部 token 的稀疏-稠密分布失配，据此提出基于 5% 分位接受率的动态稀疏度调度与在线 LoRA 蒸馏（DistillSparse），在 Qwen3 思考模型（1.7B–14B）上实现 1.48×–2.41× 采样加速且保持与稠密训练一致的收敛表现。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "稀疏采样"
  - "长上下文强化学习"
  - "稀疏注意力"
  - "策略分布失配"
  - "在线蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Sparrow: Sparse Rollout for Stable and Efficient Long-context RL of Large Language Models

**会议**: ICLR 2027  
**arXiv**: [2606.08446](https://arxiv.org/abs/2606.08446)  
**代码**: [https://github.com/Infini-AI-Lab/Sparrow](https://github.com/Infini-AI-Lab/Sparrow)  
**领域**: 强化学习  
**关键词**: 稀疏采样, 长上下文强化学习, 稀疏注意力, 策略分布失配, 在线蒸馏  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/](https://papernotes.org/ICLR2027/reinforcement_learning/sparrow_sparse_rollout_for_stable_and_efficient_long-context_rl_of_large_languag/)  

## 一句话总结
Sparrow 揭示了长上下文 RL 中稀疏采样崩溃的根源在于少数尾部 token 的稀疏-稠密分布失配，据此提出基于 5% 分位接受率的动态稀疏度调度与在线 LoRA 蒸馏（DistillSparse），在 Qwen3 思考模型（1.7B–14B）上实现 1.48×–2.41× 采样加速且保持与稠密训练一致的收敛表现。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR）大幅推动了大语言模型在数学推理与代码生成上的能力边界，但其训练成本极高，主要瓶颈在于超长思维链（CoT）的采样（rollout）阶段——在 37K 甚至更长上下文下，自回归解码受限于 KV 缓存的二次方显存带宽开销，往往占去每步训练时间的 70% 至 90% 以上。现有的异步 RL 系统（如 AReaL、PipelineRL）虽然消除了训练空泡，却无法减少长上下文采样本身的计算量；模型量化主要压缩权重加载开销，难以缓解长序列下占主导的 KV 缓存读取瓶颈；推测解码在大批量 RL 采样中因验证计算过重且单轮训练难以复用历史草稿而加速有限。相比之下，块稀疏注意力（block-sparse attention）能直接将解码访存复杂度从 $\mathcal{O}(L_{\text{out}}^2)$ 降至 $\mathcal{O}(K L_{\text{out}})$，是用稀疏采样加速稠密策略训练的理想手段。

然而，直接将稀疏注意力用于稠密策略的 RL 采样面临尖锐的稳定性与效率矛盾：稀疏度稍高，策略就会在训练中发生严重坍缩（典型表现为回复长度骤降、奖励崩盘）；稀疏度过于保守，又几乎带不来实际加速。作者进一步排除了两类常见误区：其一，坍缩并非因为稀疏采样产出的奖励不够高——即使通过 16 选 8 的奖励过滤把稀疏采样平均奖励抬到高于稠密基线，训练依然无法恢复收敛；其二，面向传统离策略过时（staleness）场景设计的分布对齐算法（如截断重要性采样 TIS、拒绝采样 Jackpot）在此处同样失效，因为激进稀疏采样引入的 actor-policy KL 散度比 64 倍过时场景高出数个量级。

本文的切入角度是重新审视稀疏采样与稠密策略之间的逐 token 分布失配。作者观察到，即便在足以引发训练崩溃的激进稀疏预算下，绝大多数生成 token 的概率分布仍与稠密模型近乎完全一致，真正导致训练失稳的是尾部极少数严重偏离的 token；由于分布高度偏态，平均接受率几乎无法区分“稳定”与“崩溃”配置。**核心 idea：以逐 token 接受率的下尾统计量（5% 分位数）作为稀疏-稠密分布失配的稳定判据，通过动态稀疏度调度与 eFLOPs 成本模型在整条长轨迹上以最小代价将其维持在跨规模一致的临界阈值（约 0.86）之上，并结合仅在采样阶段生效的在线 LoRA 蒸馏（DistillSparse）进一步压低所需 KV 预算。**

## 方法详解

### 整体框架
Sparrow 面向“稀疏注意力采样 + 稠密注意力策略更新”的长上下文 RL 训练范式，将原本凭经验猜测的稀疏配置转化为可度量、可调度且可主动优化的系统流程。给定长上下文推理任务与待训练的稠密策略，Sparrow 首先在离散化的序列长度分桶中统计稀疏与稠密分布的尾部接受率；随后按长度动态调整块稀疏 KV 预算，使整条轨迹的尾部对齐度恒定高于稳定阈值；同时结合硬件感知的成本模型确定帕累托最优的页大小；最后可选地引入 DistillSparse，在 RL 迭代中复用稠密对数概率对采样专用 LoRA 进行在线蒸馏，在不污染稠密权重的前提下解锁更激进的稀疏加速。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长上下文提示词 + 稠密策略"] --> B["尾部接受率度量<br/>按 2K 长度分桶统计 5% 分位 α"]
    B --> C["动态稀疏度调度<br/>随序列增长扩充 KV 预算维持 α ≥ 0.86"]
    C --> D["成本模型与页大小优化<br/>eFLOPs 寻优锁定 page size = 16"]
    D --> E["稀疏采样生成长 CoT 轨迹"]
    E --> F["稠密策略更新<br/>FSDP 重算稠密 log-probs + TIS/PPO"]
    E -.->|复用轨迹与稠密 log-probs| G["在线 LoRA 蒸馏（DistillSparse）<br/>冻结基座并更新采样专用 LoRA"]
    G -.->|提升稀疏-稠密对齐、解锁更高稀疏度| E
    F --> H["稳定收敛的稠密长上下文策略"]
```

### 关键设计

**1. 尾部接受率度量：用 5% 分位数替代失真的平均接受率**

在衡量稀疏采样分布 $Q$ 与稠密策略分布 $P$ 的偏差时，常用指标是逐 token 接受率（等价于 $1 - \text{TVD}$，即 L1 重叠度）：

$$\alpha = \mathbb{E}_{x \sim Q}\!\left[\min\!\left(\frac{p(x)}{q(x)}, 1\right)\right] = \mathbb{E}_{x \in V}\!\left[\min(p(x), q(x))\right]$$

作者在 40K 长上下文采样中发现，即使将 KV 预算压低到 512，绝大多数 token 的 $\alpha$ 依然高于 0.999，导致整体分布极度右偏。在这种强偏态下，平均接受率几乎丧失判别力：例如 Qwen3-1.7B 在 37K 长度下，KV 预算为 4096 时训练稳定、2560 时训练崩溃，但两者的平均 $\alpha$ 分别高达 0.977 与 0.968，且平均 $\alpha$ 与序列长度的 Pearson 相关系数仅约 $-0.1$。剔除 $\alpha > 0.999$ 的完美对齐 token 后，剩余尾部可以被 $[0, 0.999]$ 上的缩放 Beta 分布高精度拟合（KS 统计量 $< 0.04$），且激进稀疏配置的尾部方差显著更大（预算 512 时方差 0.19，预算 16384 时仅 0.05）。

据此，Sparrow 改用逐 token 接受率的 5% 下分位数来刻画最差对齐 token 的偏离程度。该尾部指标展现出两项关键性质：一是与序列长度呈强负相关（Pearson $r = -0.55$），能灵敏反映长距离注意力退化；二是具备训练迭代不变性——在稠密基线训练的第 1 轮与第 550 轮之间，相同稀疏配置对应的 5% 分位 $\alpha$ 几乎保持不变，意味着离线标定的分布对齐阈值可在整个 RL 周期内持续生效。

**2. 动态稀疏度调度：在整条轨迹上恒定维持跨规模稳定的 0.86 阈值**

在固定 KV 预算下，随着生成长度拉长，尾部接受率会单调下降，这导致轨迹后半段成为触发崩溃的薄弱环节，也使得直接研究“何种失配阈值能保证稳定”变得困难。Sparrow 将 37K 生成长度按每 2K token 划分为 19 个位置分桶（40K 对应 20 个分桶），在 AIME 2024/2025/2026（每题重复 8 次）构成的标定集上，对 18 种不同页数的块稀疏配置（基于推理引擎返回的 Top-20 token 及其 log-probs 近似计算逐位置 $\alpha$）逐桶测绘 5% 分位接受率曲线。

在标定曲线基础上，动态稀疏度调度为每个长度分桶水平检索满足目标尾部接受率的最小 KV 预算，使稀疏预算随生成进度自适应放宽，从而让整条长轨迹保持恒定的尾部失配水平。作者在 Qwen3-1.7B、4B 和 8B 思考模型上系统对比了 0.75、0.80、0.86、0.92 四个目标档位，发现在默认开启 TIS 的长上下文 RL 中，低于阈值（0.75、0.80）会导致崩溃，而 **0.86（最优区间 0.86–0.90）** 是跨模型规模高度一致的稳定临界点。此外，实验还揭示了一个重要缩放规律：模型越大，在相同序列长度下维持 0.86 尾部接受率所需的 KV 预算越大（14B > 8B > 4B > 1.7B），这与大参数模型中注意力计算占比下降共同解释了稀疏采样加速比随模型增大而趋缓的现象。

**3. 成本模型与页大小优化：用 eFLOPs 锁定帕累托最优的块粒度**

确定 0.86 的稳定阈值后，不同块大小（page size）与页数（num_pages）的组合仍可能达到相同接受率但耗时迥异。Sparrow 沿用硬件算术强度建模思路，在给定参数量 $P$、采样数 $N$、输入输出长度 $L_{\text{in}}, L_{\text{out}}$、KV 维度 $D$、GQA 比例 $r$ 及 GPU 显存带宽倒数 $I$ 下，以等效浮点运算量（eFLOPs）统一刻画稠密与块稀疏解码的计算加访存成本 $C = C_{\text{comp}} + I \cdot C_{\text{mem}}$。其中块稀疏成本显式拆分为稀疏注意力执行开销与页级 landmark 评分开销两部分：

$$C_{\text{sparse}} = \underbrace{2 N P L_{\text{out}} + 2(r + I) N D B L_{\text{out}}}_{C_{\text{sparse, no scoring}}} + \underbrace{(2 + 2I) N L_{\text{in}} D L_{\text{out}} + \frac{(r + I) N D L_{\text{out}}^2}{2 \cdot \text{pagesize}}}_{C_{\text{scoring}}}$$

在 H200 与 B200 的算术强度下搜索 page size $\in \{16, 32, 64, 128\}$ 后，成本模型与实测均表明 **page size = 16 占据全部长度区间的帕累托前沿**（直到 30K 附近 page size = 32 才接近其效率-对齐权衡）。核心原因在于，当页大小 $\ge 16$ 且 Top-$k$ 算子（如 Vortex）实现得当时，页级打分与选块开销远小于实际注意力计算本身，细粒度页划分能用更少的总 KV 预算达到相同的 0.86 尾部接受率，从而获得最低解码成本。

**4. 在线 LoRA 蒸馏（DistillSparse）：用采样专用适配器突破原生稀疏效率上限**

动态调度找到的是“固定稀疏推理结构”下的最优效率，而 DistillSparse 进一步通过主动对齐稀疏与稠密分布来打破这一天花板。其巧妙之处在于充分利用 RL 迭代中本就存在的计算：稀疏采样已经生成了长轨迹，而稠密策略更新本来就需要用 FSDP 重算整条轨迹的稠密对数概率 $\log \pi_\theta^{\text{dense}}$，因此几乎零额外采样成本即可进行同策略蒸馏（on-policy distillation）。

为了防止稀疏蒸馏梯度污染稠密基座权重 $\theta$，DistillSparse 为稀疏采样引入一组独立的 LoRA 参数 $\phi$：在采样阶段激活 $\pi_{\theta,\phi}^{\text{sparse}}$（稀疏注意力 + LoRA），在稠密重算与基座更新阶段则完全丢弃 $\phi$，仅保留全注意力基座 $\pi_\theta^{\text{dense}}$。每轮迭代中，先用稠密对数概率更新基座 $\theta$，再冻结 $\theta$，用稀疏 PPO 损失叠加稀疏-稠密 KL 蒸馏损失更新 $\phi$，随后同步刷新推理引擎权重。在 Qwen3-1.7B 上先以 0.86 调度（2.2× 加速）运行 20K 样本后，LoRA 蒸馏全面抬升了各档稀疏配置的尾部对齐度，甚至让原本会崩溃的 0.80 配置（2.5× 加速）的尾部接受率跃升至 0.86 阈值附近；此后直接切换至 0.80 配置继续训练，既保持稳定收敛，又将采样加速比进一步推高至 2.5×。

### 损失函数 / 训练策略
所有长上下文 RL 训练均默认启用截断重要性采样（TIS），因为在 37K 长度下即便“稠密采样 + 稠密训练”也会因推理端解码算子与训练端 prefill 算子的数值差异而崩溃。基座策略参数 $\theta$ 采用带 TIS 修正的 PPO 目标更新；在 DistillSparse 模式下，冻结 $\theta$ 后独立优化采样侧 LoRA 参数 $\phi$：

$$\mathcal{L}_{\text{LoRA}}(\phi) = \mathcal{L}_{\text{PPO\_Sparse}}(\phi) + \lambda \, \mathcal{L}_{\text{KL}}\!\left(\pi_{\theta,\phi}^{\text{sparse}} \,\|\, \pi_{\theta}^{\text{dense}}\right)$$

系统实现上，动态稀疏度调度基于开源稀疏注意力引擎 Vortex，DistillSparse 评测基于 Verl + FSDP 训练引擎、SGLang 推理引擎、Vortex_torch 采样、Flash Sparse Attention 稀疏训练算子与 PEFT LoRA 实现。

## 实验关键数据

### 主实验
在数学推理任务上，作者使用 Qwen3 思考系列模型（1.7B、4B、8B、14B）在 Polaris 数据集上以 37K 最大生成长度训练 1 个 epoch（1.7B/4B/14B 为 53K 样本，8B 为 33K 样本），并在 AIME24/25/26（Mean@16 / Pass@16）与 AMC22/23、AMC12（Mean@4）上评测；同时在 4×H200 上以 AIME24（每题重复 8 次、32K 截断）测算采样吞吐与单步端到端 RL 加速比。

| 模型与配置 | AIME25 (Mean@16) | AIME26 (Mean@16) | AIME24 (Mean@16) | AMC22/23 | AMC12 | 采样加速比 | 单步 RL 加速比 |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B Dense | 0.4322 | 0.4833 | 0.5687 | 0.8072 | 0.7333 | 1.00× | 1.00× |
| Qwen3-1.7B Sparse (0.92) | 0.4625 | 0.4875 | 0.5770 | 0.8340 | 0.7222 | — | — |
| Qwen3-1.7B Sparse (0.86) | 0.4145 | 0.4645 | 0.5416 | 0.8192 | 0.7166 | **2.21×** | **1.97×** |
| Qwen3-1.7B DistillSparse | 0.4354 | 0.4562 | 0.5333 | 0.7333 | 0.8072 | **2.50×**（二阶段） | — |
| Qwen3-4B Dense | 0.7145 | 0.7229 | 0.7750 | 0.8000 | 0.9367 | 1.00× | 1.00× |
| Qwen3-4B Sparse (0.86) | 0.7416 | 0.7125 | 0.7560 | 0.7944 | 0.9397 | **2.41×** | **2.11×** |
| Qwen3-8B Dense | 0.7083 | 0.6979 | 0.7770 | 0.8111 | 0.9337 | 1.00× | 1.00× |
| Qwen3-8B Sparse (0.86) | 0.7145 | 0.6979 | 0.7791 | 0.8277 | 0.9216 | **2.06×** | **1.81×** |
| Qwen3-14B Dense | 0.7500 | 0.7770 | 0.8125 | 0.8055 | 0.9396 | 1.00× | 1.00× |
| Qwen3-14B Sparse (0.86) | 0.7500 | 0.7708 | 0.8028 | 0.8111 | 0.9367 | **1.48×** | **1.35×** |

### 消融实验
下表汇总了跨域泛化（代码生成 RL，Qwen3-1.7B 在 21K 过滤后 TACO 上以 24K 截断训练 1 epoch）以及块稀疏页大小对解码延迟的实测影响（单卡 H200、Vortex 引擎、总 KV 预算固定为 1024）：

| 实验维度与配置 | 关键指标 / 解码延迟 | 说明 |
|---|---|---|
| 代码 RL — Dense 基线 | LiveCodeBench 0.3970 / HumanEval+ 0.6219 / MBPP+ 0.5846 | 稠密采样基线 |
| 代码 RL — Sparse (0.86) | LiveCodeBench 0.3933 / HumanEval+ 0.6280 / MBPP+ 0.6084 | 直接迁移数学域 0.86 阈值，收敛与精度持平甚至略优 |
| 页大小延迟 — `16-64` (page=16) | 16K: 4.59ms / 24K: 5.13ms / 32K: 5.41ms | 帕累托最优，细粒度选块带来更高尾部接受率 |
| 页大小延迟 — `32-32` (page=32) | 16K: 4.47ms / 24K: 4.96ms / 32K: 5.30ms | 与 page=16 延迟接近，30K 附近效率权衡趋近 |
| 页大小延迟 — `64-16` (page=64) | 16K: 4.30ms / 24K: 4.87ms / 32K: 5.12ms | 延迟略降但同预算下尾部对齐度更差 |
| 页大小延迟 — `128-8` (page=128) | 16K: 4.13ms / 24K: 4.84ms / 32K: 5.07ms | 仅比 page=16 快约 6%–10%，证实打分开销不敏感 |

### 关键发现
- **0.86 尾部阈值具备强泛化性**：无需在大模型上穷举搜索（Qwen3-14B 单轮全量训练需 32 张 H200 跑 8 天），直接套用 1.7B–8B 标定出的 0.86 阈值即可在 14B 上实现与稠密训练差距始终小于 1% 的稳定奖励曲线，并无缝迁移至代码 RL。
- **模型规模增大导致加速比递减**：从 4B（2.41×）到 8B（2.06×）再到 14B（1.48×），稀疏加速收益递减，原因兼具两点——一方面更大模型中前馈层权重计算占比上升、注意力占比下降，另一方面更大模型需要更高的 KV 预算才能维持同样的 0.86 尾部接受率。
- **DistillSparse 端到端开销极低**：在 Qwen3-4B-Instruct（16K 上下文、2×H200）的系统实测中，稠密采样占总时间约 90%，稀疏采样带来约 1.9× 采样加速；虽然在线 LoRA 蒸馏让原本仅占 10% 的更新阶段增加了约 55% 耗时，但整体端到端训练仍取得 **1.72×** 实测加速。
- **高奖励过滤与传统离策略修正均无法替代尾部对齐**：在 Appendix A 与 E 的对照实验中，16 选 8 奖励过滤未能挽救稀疏采样崩溃，而单独使用 TIS 或拒绝采样（Jackpot）在激进稀疏预算（如 1024）下同样发生训练崩盘。

## 亮点与洞察
- **抓住“尾部 token”而非均值来诊断 RL 失稳**：论文通过缩放 Beta 拟合证明平均接受率在长上下文稀疏采样中高度偏态失真，将诊断视角切换到 5% 下分位数，一举把原本玄学的“稀疏度调参”变成了跨规模一致的定量规律（约 0.86）。
- **迭代不变性带来极低标定成本**：发现 5% 分位接受率在 RL 第 1 步与第 550 步间几乎不变，意味着只需在训练前基于基础模型离线标定一次分桶调度表即可覆盖整个长周期训练，工程落地价值极高。
- **采样专用 LoRA 实现无污染同策略蒸馏**：DistillSparse 复用 RL 流程中已算出的稠密 log-probs，并在稠密更新时剥离 LoRA，既避免了蒸馏信号干扰主策略优化，又能把原本会崩溃的激进稀疏配置“拉回”安全线以上；这一“推理适配器 + 同策略对齐”思路可迁移到量化采样（FP8/INT4 rollout）或投机采样草稿对齐等其他离策略加速场景。

## 局限与展望
- **模型家族与任务覆盖有限**：所有核心实验均集中在 Qwen3 思考/指令系列与纯文本可验证奖励任务（数学与代码），跨模型架构（如 MoE、MLA 或非 GQA 模型）、多模态 RL 及不同策略优化算法下 0.86 阈值是否保持不变仍需验证。
- **超小页大小与动态调度系统支持尚待完善**：受限于当前稀疏推理引擎，论文仅探索了 $\text{page size} \ge 16$；同时 DistillSparse 的端到端系统耗时基准（Appendix D）是在固定稀疏预算而非完整动态调度下测得的，两者全链路耦合的工程开销仍有优化空间。
- **未来改进方向**：可将尾部接受率监测从离线分桶升级为训练中的在线闭环控制器，在 DistillSparse 提升对齐度后自动、连续地收紧 KV 预算，而不必像当前案例研究中那样在 20K 样本处人工切换档位。

## 相关工作与启发
- **vs FlashRL / AReaL / Jackpot（离策略分布修正）**：这些方法通过截断重要性采样（TIS）或拒绝采样修正量化与异步过时带来的策略失配，但面对稀疏注意力高达数个量级的尾部 KL 尖峰时要么失稳、要么因过度裁剪损失训练信号；Sparrow 从源头约束采样分布尾部失配，与 TIS 互补协同。
- **vs Quest / ShadowKV / Native Sparse Attention（推理稀疏注意力）**：传统稀疏注意力关注下游推理精度或静态 KV 压缩，但高推理奖励并不等价于 RL 稳定；Sparrow 首次将块稀疏配置与逐 token 尾部策略对齐直接挂钩，并给出面向 RL 采样的动态分桶调度与成本模型。
- **vs SPEC-RL / RhymeRL / 异步 RL（采样系统加速）**：推测解码在大批量长 CoT 采样中受验证开销制约，异步系统不减少实际采样计算量；Sparrow 直接削减 KV 缓存访存量，且与异步调度框架正交可叠加。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从尾部接受率分布视角切入稀疏采样 RL 失稳问题，并提出跨规模一致阈值与采样专用 LoRA 蒸馏，洞察清晰且扎实。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 Qwen3 1.7B 到 14B、37K 超长上下文、数学与代码双领域以及 H200 实测吞吐，但在多模型家族验证与全自动化闭环调度上仍有扩展空间。
- 写作质量: ⭐⭐⭐⭐☆ 问题拆解层层递进，控制实验与成本模型逻辑清晰，个别附录实验配置（如 DistillSparse 固定预算测速）略显简化。
- 价值: ⭐⭐⭐⭐⭐ 直击长思维链 RLVR 超过 70%–90% 耗时的核心系统瓶颈，给出的 0.86 阈值、page size 16 准则与 DistillSparse 方案具备很强的工程复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] SPELL: Self-Play Reinforcement Learning for Evolving Long-Context Language Models](../../ICLR2026/reinforcement_learning/spell_self-play_reinforcement_learning_for_evolving_long-context_language_models.md)
- [\[NeurIPS 2026\] ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning](../../NeurIPS2026/reinforcement_learning/echo_2_a_large_scale_distributed_rollout_framework_for_cost_efficient_reinforcem.md)
- [\[ICLR 2026\] CDE: Curiosity-Driven Exploration for Efficient Reinforcement Learning in Large Language Models](../../ICLR2026/reinforcement_learning/cde_curiosity-driven_exploration_for_efficient_reinforcement_learning_in_large_l.md)
- [\[ICLR 2027\] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)
- [\[ICLR 2026\] Structured In-context Environment Scaling for Large Language Model Reasoning](../../ICLR2026/reinforcement_learning/structured_in-context_environment_scaling_for_large_language_model_reasoning.md)

</div>

<!-- RELATED:END -->
