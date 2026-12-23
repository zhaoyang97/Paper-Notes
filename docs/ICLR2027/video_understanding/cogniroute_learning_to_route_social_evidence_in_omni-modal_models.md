---
title: >-
  [论文解读] CogniRoute: Learning to Route Social Evidence in Omni-Modal Models
description: >-
  [ICLR 2027][视频理解][全模态推理] 本文提出面向全模态社交视频问答的图式引导混合专家框架 CogniRoute，通过训练期专用的三轴认知图式对齐 MoE 全局路由分布，并结合路由感知的双分支强化学习联合优化文本生成与专家分配，在自建诊断基准 OmniSocialBench 上达到 59.38% 平均准确率，分别领先最强闭源模型和开源全模态基线 15.33 与 26.77 个百分点。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "全模态推理"
  - "社交视频问答"
  - "混合专家路由"
  - "强化学习"
  - "时序定位"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CogniRoute: Learning to Route Social Evidence in Omni-Modal Models

**会议**: ICLR 2027  
**arXiv**: [2606.20970](https://arxiv.org/abs/2606.20970)  
**论文**: [Project Page](https://plan-lab.github.io/cogniroute)  
**领域**: 视频理解  
**关键词**: 全模态推理, 社交视频问答, 混合专家路由, 强化学习, 时序定位  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/](https://papernotes.org/ICLR2027/video_understanding/cogniroute_learning_to_route_social_evidence_in_omni-modal_models/)  

## 一句话总结
本文提出面向全模态社交视频问答的图式引导混合专家框架 CogniRoute，通过训练期专用的三轴认知图式对齐 MoE 全局路由分布，并结合路由感知的双分支强化学习联合优化文本生成与专家分配，在自建诊断基准 OmniSocialBench 上达到 59.38% 平均准确率，分别领先最强闭源模型和开源全模态基线 15.33 与 26.77 个百分点。

## 研究背景与动机

以 Qwen-Omni 和 Gemini 为代表的全模态大模型已经能够在单一自回归架构内同时接入视频、音频与文本，但「能输入多模态」并不意味着模型「会用对证据」。这一鸿沟在社交视频问答中尤为突出：社交语义往往隐藏在微小的手势、眼神、语气、停顿、笑声，或是说话内容与面部表情之间的反差里。然而，现有音视频与视频问答基准通常只监督最终答案，既不标注哪一模态更可靠、音视频是互补还是冲突，也不指明关键线索出现在哪一段时间内，导致模型很容易依赖错误模态、无关片段或数据集先验蒙对答案。

稀疏混合专家（MoE）架构天然支持条件计算，按理适合根据问题动态调配不同模态与推理能力，但标准多模态 MoE 的路由器仅依赖局部 token 表示，通过下一 token 预测和负载均衡损失间接更新，缺乏样本级的证据结构监督。这带来一个核心矛盾：同样答案对应的两个社交问题，一个可能只需局部表情，另一个却需要跨片段对齐对话轮次并消解音画冲突，而仅靠答案似然既无法教会路由器区分这些内部计算路径，也无法在后训练中把正确推理的功劳显式归因到专家选择上。

本文以社交视频问答作为全模态证据路由的试金石，将「看懂社交视频」转化为样本级的证据分配问题。**核心 idea：在训练期引入紧凑的三轴认知图式（证据来源、推理需求、时序范围）作为路由监督，先用图式对齐预测路由（SAPR）让 MoE 全局路由签名按证据结构聚类，再用路由感知强化学习（RMRL）结合答案正确性、模态一致推理与注意力时序定位奖励，联合优化生成 token 与专家门控分配，推理时则完全脱离图式标签端到端运行。**

## 方法详解

### 整体框架

CogniRoute 以全模态 MoE 模型（Qwen3-Omni-30B-A3B，128 专家每次激活 8 个）为底座，输入为视频、音频与文本问题三元组，输出为带推理过程的最终答案 `<Reasoning>...</Reasoning><Answer>...</Answer>`。整个框架分为「数据构建 + 两阶段训练」：先通过 OmniSocialBench 分阶段证据标注管线为训练样本补齐观测级证据、三轴认知图式标签与时序跨度；阶段一（SFT）通过图式对齐预测路由（SAPR）把输入 token 的层级路由统计映射到图式嵌入空间；阶段二（RL）通过路由感知 MoE 强化学习（RMRL），利用多维证据与认知时序定位奖励同时更新语言策略和路由器门控。推理阶段不输入任何图式标签，模型仅凭原始音视频与问题直接完成路由和作答。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    In["输入：视频 + 音频 + 问题"] --> Data["OmniSocialBench 分阶段证据标注<br/>观测级 JSON → 三轴图式与时序跨度（仅训练期）"]
    In --> SAPR["认知图式对齐预测路由 (SAPR)<br/>分模态池化路由分布 → 层级投影对齐图式嵌入"]
    Data -->|图式标签监督| SAPR
    subgraph RMRL ["路由感知 MoE 强化学习 (RMRL)"]
        direction TB
        Rollout["Top-12 采 8 组采样 Rollout<br/>生成推理轨迹与专家路由序列"]
        Reward["多维证据与认知时序定位奖励<br/>答案正确性 + 模态一致推理 + 注意力时序 KL"]
        Update["双分支 GRPO 联合优化<br/>Token 策略分支 + Gate 代理似然分支"]
        Rollout --> Reward --> Update
    end
    SAPR -->|初始化策略与路由器| Rollout
    Data -->|证据要求与时序真值| Reward
    Update --> Out["输出：推理过程 + 最终答案<br/>（推理时无需图式标签）"]
```

### 关键设计

**1. OmniSocialBench 分阶段证据标注：把观测与解释解耦，显式暴露样本证据结构**

如果用单一提示让大模型同时看视频、猜答案、标标签和写推理，模型很容易把主观脑补混进客观描述里，格式也极不稳定。为此，作者从 OmniMMSI-YouTube、SocialIQ、MTMEUR、VideoChat-Conversation、NeXTQA 和 LLaVA-Video 等 6 个来源汇集素材，用 Gemini-3.1-Pro 设计了三步串行管线：第一步强制模型只做观测级记录、不回答问题，输出包含场景、参与者、带时间戳视觉/音频事件、对话结构、跨模态关系与质量标记的 7 段式 JSON；第二步结合原问题、原答案与观测 JSON，为每条样本标注三轴认知图式——`evidence_source`（Visual / Audio / Joint / Conflict）、`reasoning_demand`（Direct Perception / Temporal / Causal / Mental State / Social Norm / Sarcasm）与 `temporal_scope`（Momentary / Local Window / Long Range / Multi Segment）；第三步仅允许引用 JSON 中已有事实生成带标签的推理与答案，并用归一化答案一致性过滤剔除幻觉样本。

这一流程构建出 11.8 万条带结构化证据与时序跨度的训练数据（其中 1 万条预训练轻量路由预测头、9 万条用于 SAPR-SFT、1 万条用于 RMRL），以及 800 条经全人工核验的评测集，额外标注了心理状态、语用含义、动作目标与社会规范四个社交维度，使模型是否用对模态和时段得以被诊断式评测。

**2. 认知图式对齐预测路由 (SAPR)：用训练期图式引导 MoE 全局路由按证据结构分化**

标准 MoE 路由只看当前 token 的局部隐状态，难以自发学会样本级的跨模态分工。SAPR 在 SFT 阶段增加一项辅助对齐目标：仅从输入端的视频、音频和问题 token 提取各 MoE 层在 top-$k$ 截断之前的稠密路由概率分布（保留全专家梯度，而非只更新被选中的少数专家），在每一层内先按三种模态各自做平均池化，防止冗长的音视频流淹没简短的问题 token，再将三路统计拼接后通过各层独立的线性投影 $P_l \in \mathbb{R}^{D \times 3N}$ 映射到共享空间并跨层平均，得到样本的全局路由签名 $\mathbf{g}$：

$$\mathbf{g}=\frac{1}{L}\sum_{l=1}^{L}P_{l}\,\operatorname{Concat}\left(\bar{\mathbf{p}}^{v}_{l},\bar{\mathbf{p}}^{a}_{l},\bar{\mathbf{p}}^{q}_{l}\right)$$

目标侧维护一张可学习的图式标签嵌入表，将当前样本三轴标签的嵌入求和得到目标向量 $\mathbf{s}$，再用轻量预测头将 $\mathbf{g}$ 映射为 $\hat{\mathbf{s}}$ 并最小化余弦距离损失 $\mathcal{L}_{\mathrm{SAPR}} = 1 - \frac{\hat{\mathbf{s}}^\top \mathbf{s}}{\|\hat{\mathbf{s}}\|_2 \|\mathbf{s}\|_2}$。由于不同 MoE 层的专家编号语义不同，保留层专属投影至关重要；实验也证实，可学习标签嵌入不会发生方向坍缩（归一化有效秩达 0.92），且推理阶段完全移除预测头与图式标签，零额外推理开销。

**3. 多维证据与认知时序定位奖励：用过程级信号封堵猜对答案的捷径**

仅用最终答案正确性做强化学习，仍无法区分模型是真正看到了关键社交线索，还是靠语言先验蒙对了选项。CogniRoute 将每条采样轨迹的复合奖励拆成三项互补信号：确定性的二值答案正确性奖励 $\mathcal{R}_{\mathrm{ans}}$；由冻结的 Gemini-3.1-Pro 按五档量表 $\{0, 0.25, 0.5, 0.75, 1.0\}$ 评估 `<Reasoning>` 是否给出具体模态观测并准确刻画音画关系的模态一致推理奖励 $\mathcal{R}_{\mathrm{mcr}}$（且用 $\mathcal{R}_{\mathrm{ans}}$ 门控，防止流畅胡说获得高分）；以及无需外部定位模型的认知时序定位奖励 $\mathcal{R}_{\mathrm{ctg}}$。

认知时序定位奖励直接复用全模态骨干自身的因果注意力：取推理段末尾若干 token（含闭合标签）在深层多头注意力中对音视频输入 token 的平均注意力权重，按时间网格池化归一化得到模型的时序关注分布 $\tilde{\alpha}(\tau)$；同时用高斯邻近核将标注证据时段平滑为目标分布 $P_{\mathrm{gt}}(\tau)$（对边界附近的小偏差给予部分分，比硬阈值更稳健），再以 KL 散度的负指数作为奖励：

$$\mathcal{R}_{\mathrm{ctg}}(x,o)=\exp\left(-\gamma D_{\mathrm{KL}}\left(P_{\mathrm{gt}}\,\|\,\tilde{\alpha}\right)\right)$$

只要推理末尾的隐状态把注意力集中在真实社交事件发生的时间窗口内，就能获得更高的过程奖励，从而把时序定位内化进推理过程。

**4. 路由感知 MoE 强化学习 (RMRL)：把轨迹级优势同时反传给文本策略与专家门控**

常规多模态 RL（如标准 GRPO）只更新语言模型生成 token 的概率，即便放开路由器参数，也缺少把轨迹回报直接归因给「选了哪些专家」的概率比目标。RMRL 对每个样本生成一组 $G$ 条轨迹并计算组内相对优势 $\hat{A}^{(i)}$，随后并行优化两个裁剪代理目标：Token 分支沿用标准 GRPO 裁剪损失更新生成策略；Gate 分支针对不可微的硬 top-$k$ 选专家操作，利用截断前的稠密路由器概率为每个生成 token 在第 $l$ 层选中的专家集合 $\mathcal{E}^{(i)}_{t,l}$ 构造可微代理似然：

$$\ell_{\theta}^{l}\left(\mathcal{E}^{(i)}_{t,l}\mid\mathbf{h}^{(i)}_{t,l}\right)=\prod_{e\in\mathcal{E}^{(i)}_{t,l}}\mathbf{p}^{(i)}_{t,l}(\theta)[e]$$

用当前路由器与旧策略路由器的代理似然比乘以同一组内优势 $\hat{A}^{(i)}$ 进行 PPO/GRPO 式裁剪优化，使高回报轨迹对应的专家路由路径同步得到强化。此外，为了在 RL 阶段探索更优专家组合而非死锁在 SFT 的固定路径上，模型在 128 个专家中先取路由器得分前 $M=12$ 的候选池，再从中采样 8 个专家执行前向计算，在探索性与稳定性之间取得最佳平衡。

### 损失函数 / 训练策略

阶段一（SFT）联合优化自回归负对数似然、标准 MoE 负载均衡损失与 SAPR 对齐损失：

$$\mathcal{L}_{\mathrm{SFT}}=\mathcal{L}_{\mathrm{gen}}+\lambda_{\mathrm{lb}}\mathcal{L}_{\mathrm{lb}}+\lambda_{\mathrm{SAPR}}\mathcal{L}_{\mathrm{SAPR}}$$

阶段二（RMRL）在 Token 与 Gate 双分支裁剪目标之外，同时对语言策略和路由器施加相对冻结参考模型的 KL 正则，并保留门控负载均衡损失以防路由坍缩：

$$\mathcal{J}_{\mathrm{RL}}=\mathcal{J}_{\mathrm{token}}+\eta\mathcal{J}_{\mathrm{gate}}+\beta_{\mathrm{tok}}\mathrm{KL}_{\mathrm{tok}}+\beta_{\mathrm{gate}}\mathrm{KL}_{\mathrm{gate}}+\lambda_{\mathrm{lb}}\mathcal{L}_{\mathrm{lb}}$$

实现上基于 Qwen3-Omni-30B-A3B 在 8 张 NVIDIA H200 上训练（SFT 耗时 1 天），采用 LoRA（rank=64）、bfloat16 混合精度、AdamW（$\beta_1=0.9, \beta_2=0.95$，权重衰减 0.1）、余弦退火与学习率 $1\times 10^{-4}$；RL 阶段三项奖励权重均设为 $\lambda_{\mathrm{ans}}=\lambda_{\mathrm{ctg}}=\lambda_{\mathrm{mcr}}=1$，候选专家池 $M=12$。

## 实验关键数据

### 主实验

在人工核验的 800 题 OmniSocialBench 上，CogniRoute 在全部四个社交推理维度均大幅领先闭源与开源基线：

| 模型 | 类型 | Social Norm | Action Goal | Mental State | Pragmatic Meaning | Avg. Acc. (%) |
|------|------|-------------|-------------|--------------|-------------------|---------------|
| GPT 5.4 | 闭源 VLM（非全模态） | 14.37 | 20.13 | 18.96 | 18.57 | 18.12 |
| Qwen 3.6 Plus | 闭源 VLM（非全模态） | 15.00 | 26.17 | 14.69 | 19.29 | 18.50 |
| Baichuan-Omni-1.5 | 开源全模态 | 14.37 | 12.75 | 12.80 | 12.86 | 13.12 |
| OmniVinci | 开源全模态 | 18.75 | 20.81 | 26.07 | 21.07 | 21.88 |
| Qwen3 Omni (30B) | 开源全模态（底座） | 26.11 | 33.02 | 38.97 | 31.44 | 32.61 |
| Qwen 3.5 Omni | 开源全模态 | 31.25 | 30.87 | 36.02 | 28.57 | 31.50 |
| Gemini 3.1 Flash | 闭源全模态 | 27.50 | 47.65 | 43.33 | 41.79 | 40.43 |
| Gemini 3.1 Pro | 闭源全模态 | 33.33 | 36.84 | 60.00 | 43.90 | 44.05 |
| **CogniRoute (Ours)** | **图式路由全模态 MoE** | **58.13** | **66.44** | **60.18** | **55.71** | **59.38** |

在 10 个公开音视频、纯视频与纯音频基准上，CogniRoute 相比底座 Qwen3-Omni-30B 在 8 项任务上取得一致提升（节选主要任务）：

| 基准 | 模态类型 | Qwen3-Omni-30B | CogniRoute (Ours) | 提升 |
|------|----------|----------------|-------------------|------|
| AV-SpeakerBench | 音视频 | 54.1 | **56.2** | +2.1 |
| AV-Odyssey | 音视频 | 34.7 | **36.8** | +2.1 |
| OmniBench | 音视频 | 55.5 | **56.7** | +1.2 |
| Daily-Omni | 音视频 | 73.6 | **74.3** | +0.7 |
| OmniVideoBench | 音视频 | 38.4 | **38.9** | +0.5 |
| WorldSense | 音视频 | **54.0** | 53.8 | -0.2 |
| MMVU | 纯视频 | 59.8 | **60.7** | +0.9 |
| MVBench | 纯视频 | 69.5 | **70.2** | +0.7 |
| Video-MME-v2 | 纯视频 | 36.5 | **36.8** | +0.3 |
| MMAU | 纯音频 | **75.4** | 73.2 | -2.2 |

### 消融实验

汇总 SAPR 设计、RMRL 双分支优化与三项奖励的核心消融结果（OmniSocialBench）：

| 配置 | Avg. Acc. (%) | Route mAP (%) | 关键指标 / 说明 |
|------|---------------|---------------|-----------------|
| Standard SFT (w/o SAPR) | 40.13 | 32.41 | 仅做常规指令微调 |
| SAPR + 随机/打乱标签 | 40.63 / 41.38 | 33.27 / 34.18 | 仅略高于 SFT，证明收益来自真实图式对齐而非额外参数 |
| SAPR + 跨层共享投影 | 44.50 | — | 丢失各层专家语义差异，比 Full SAPR 低 5.63 pts |
| **Full SAPR (SFT)** | **50.13** | **62.85** | 相比标准 SFT 提升 +10.00 pts，路由显著聚类 |
| RMRL (仅 Gate 分支) | 51.88 | 67.48 | 路由变准但未优化生成策略，提升有限 |
| RMRL (仅 Token 分支) | 56.13 | 64.07 | 常规 GRPO，比 SFT +6.00 pts |
| RMRL (Token + 可训练路由器无 Gate 目标) | 56.75 | 65.21 | 仅放开路由器参数不够，仍低于完整 RMRL 2.63 pts |
| SFT + RL w/o $\mathcal{R}_{\mathrm{ctg}}$ | 53.50 | — | 去掉时序定位奖励掉点最大（-5.88 pts），PeakErr 2.67s |
| SFT + RL w/o $\mathcal{R}_{\mathrm{mcr}}$ | 55.38 | — | 去掉模态一致推理奖励下降 -4.00 pts |
| SFT + RL w/o $\mathcal{R}_{\mathrm{ans}}$ | 57.13 | — | 去掉答案正确性奖励下降 -2.25 pts |
| **Full RMRL (Ours)** | **59.38** | **73.92** | Load CV 降至 0.22，活跃专家 124/128，PeakErr 1.56s |

### 关键发现

- **两个阶段各贡献约 10 个百分点，且门控显式优化不可替代**：SAPR 将 SFT 从 40.13% 推至 50.13%（+10.00 pts），RMRL 进一步推至 59.38%（+9.25 pts）。在 RMRL 中，即便允许路由器参数随 Token 损失更新，平均分也只到 56.75%；只有加入基于代理似然比的 Gate 目标后，Route mAP 才跃升至 73.92%，且移除关键模态时的路由偏移 $\Delta_{\mathrm{rel}}$ 升至 0.224、移除无关模态的偏移 $\Delta_{\mathrm{irrel}}$ 降至 0.082，同时活跃专家数达 124/128（未发生坍缩）。
- **认知时序定位奖励贡献最大，且因果证据删除证实模型真正在看关键时段**：三项奖励中去掉 $\mathcal{R}_{\mathrm{ctg}}$ 掉点最多（-5.88 pts），远大于去掉 $\mathcal{R}_{\mathrm{mcr}}$（-4.00 pts）或 $\mathcal{R}_{\mathrm{ans}}$（-2.25 pts）；点定位指标 Hit@1.0s 从 31.6% 提升至 51.0%，PeakErr 从 2.67s 降至 1.56s。此外，因果证据删除实验显示，遮蔽真实证据前后 0.5 秒窗口会让准确率暴跌 12.75 pts（59.38% → 46.63%），而遮蔽等长随机窗口仅降 3.25 pts（56.13%）。
- **跨任务泛化存在轻度模态容量权衡，且路线探索存在最优窗口**：CogniRoute 在音视频和纯视频任务上普遍受益（如 AV-SpeakerBench 与 AV-Odyssey 均 +2.1 pts），但在纯音频基准 MMAU 上微降 2.2 pts，反映出部分专家容量被重新分配给了音画协同。RL 候选专家池 $M$ 扫描显示，$M=12$ 达到峰值 59.38%，确定性 top-8（58.00%）缺乏探索，而 $M=16$（57.75%）引入过多低概率噪声专家。

## 亮点与洞察

- **「训练期图式引导、推理期零开销」的路由塑形范式**：许多多模态路由方法在推理时仍需额外分类器或硬编码路由规则，CogniRoute 则把三轴认知图式仅作为 SFT 辅助对齐目标，推理时完全丢弃预测头与标签，却让原生 MoE 路由器内化了样本级的证据分工意识。
- **用原生深层注意力做免额外模型的时序过程奖励（CTG）**：相比训练独立的时序定位模型或外挂 PRM，直接聚合推理末尾 token 对音视频时间网格的因果注意力，并与高斯平滑后的真值跨度计算 KL 散度，既轻量可微又能有效抑制「靠文本先验猜答案」的捷径行为。
- **针对不可微 top-$k$ 路由的代理似然比 Gate 分支**：将每层选中专家集合的截断前概率连乘作为行为似然，把 GRPO 的重要性采样裁剪直接推广到 MoE 门控层，这一做法可以直接迁移到代码、数学、长上下文 RAG 等任意需要「按问题类型动态路由专家」的 MoE 强化学习任务中。

## 局限与展望

- **离线片段设定与交互局限（作者承认）**：当前仅针对预切分的短视频片段和文本作答进行训练与评测，尚未覆盖流式在线交互、实时对话打断管理或语音生成质量，且三轴图式标签空间较为紧凑，面向细粒度社交领域仍需扩展。
- **纯音频能力轻微回退与外部裁判依赖**：在 MMAU 纯音频基准上出现 -2.2 pts 的性能下降，说明音画协同导向的路由重分配对单模态专精存在一定挤占；此外，训练期数据标注与 RL 阶段的 $\mathcal{R}_{\mathrm{mcr}}$ 均依赖冻结闭源大模型（Gemini-3.1-Pro），存在一定算力成本与教师偏好引入风险，后续可探索开源轻量裁判模型替代。
- **跨架构与公平对比验证不足**：方法目前仅在 Qwen3-Omni-30B-A3B 这一套 MoE 底座上完成全流程验证，附录中重训的 OmniVinci 基线也只做了 SFT（44.25%）而未配齐同等 RL 预算；未来若将 SAPR 与 RMRL 验证到更多 MoE 全模态骨干及稠密模型的 LoRA 专家适配器上，结论会更具普适性。

## 相关工作与启发

- **vs 标准多模态 MoE（如 Uni-MoE、MoE-LLaVA、SMAR）**：先前工作主要通过下一 token 预测、负载均衡或软模态先验来提升效率与模态特化，但路由器只感知局部 token；CogniRoute 首次把样本级的跨模态关系（含音画冲突）、推理类型与时序范围显式编码为全局路由监督，并在 RL 阶段直接优化门控选择。
- **vs 社交全模态推理工作（如 HumanOmniV2、R1-Omni、Omni-MMSI）**：这些工作侧重情绪/意图上下文奖励、身份归因或对话交互评测，把优化重心放在输出文本或整体策略上；CogniRoute 则将社交视频理解重新框定为内部证据路由与时序定位问题，提供了更细粒度的可解释路由诊断指标（Route mAP、$\Delta_{\mathrm{rel}}/\Delta_{\mathrm{irrel}}$、因果删除）。
- **vs 视觉定位强化学习（如 GRIT、DeepEyes、Ground-R1）**：视觉推理 RL 往往通过显式输出边界框或调用视觉工具实现空间定位，而 CogniRoute 的 CTG 奖励无需改动输出格式或引入工具调用，仅利用推理结尾段的原生因果注意力即可在时间轴上完成过程级对齐。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将三轴认知图式对齐与双分支门控 GRPO、原生注意力时序 KL 奖励有机结合，精准切中全模态 MoE 证据路由痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖自建人工核验基准、10 个公开跨模态基准，以及标签坍缩、路由偏移、因果删除、候选池扫描等详尽诊断消融。
- 写作质量: ⭐⭐⭐⭐☆ 问题抽象清晰、数学表述克制严谨，附录对标注提示词与定性案例交代完整。
- 价值: ⭐⭐⭐⭐☆ 不仅发布 11.8 万条结构化社交视频证据数据与诊断基准，其门控 RL 与注意力时序奖励范式对各类全模态 MoE 后训练均有较高复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams](live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia.md)
- [\[NeurIPS 2026\] StreamOV: Streaming Omni-Video Understanding via Evidence-Guided Memory and Response Triggering](../../NeurIPS2026/video_understanding/streamov_streaming_omni-video_understanding_via_evidence-guided_memory_and_respo.md)
- [\[ICML 2026\] OmniSIFT: Modality-Asymmetric Token Compression for Efficient Omni-modal Large Language Models](../../ICML2026/video_understanding/omnisift_modality-asymmetric_token_compression_for_efficient_omni-modal_large_la.md)
- [\[ICLR 2027\] SAM3RL: Memory Control via Reinforcement Learning for Visual Object Tracking](sam3rl_memory_control_via_reinforcement_learning_for_visual_object_tracking.md)
- [\[NeurIPS 2026\] VideoOdyssey: A Benchmark for Ultra-Long-Context and Omni-Modal Video Understanding](../../NeurIPS2026/video_understanding/videoodyssey_a_benchmark_for_ultra-long-context_and_omni-modal_video_understandi.md)

</div>

<!-- RELATED:END -->
