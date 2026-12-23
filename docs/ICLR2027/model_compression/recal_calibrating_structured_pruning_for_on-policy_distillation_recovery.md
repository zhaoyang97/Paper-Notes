---
title: >-
  [论文解读] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery
description: >-
  [ICLR 2027][模型压缩][结构化剪枝] 本文提出即插即用的恢复感知校准方法 ReCal，利用未剪枝教师模型与剪枝探针在教师轨迹上的 token 级前向 KL 散度对校准统计量重加权，在不改变基础剪枝准则和 SFT-OPD 恢复流程的前提下，显著提升结构化剪枝模型在数学推理与代码生成任务上的蒸馏恢复上限（AIME 最高提升 16.7 个百分点）。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "结构化剪枝"
  - "在线策略蒸馏"
  - "校准加权"
  - "前向 KL 散度"
  - "推理模型恢复"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery

**会议**: ICLR 2027  
**arXiv**: [2610.11332](https://arxiv.org/abs/2610.11332)  
**OpenReview**: [https://openreview.net/forum?id=zoxktKfA83](https://openreview.net/forum?id=zoxktKfA83)  
**代码**: [https://github.com/jianghoucheng/ReCal](https://github.com/jianghoucheng/ReCal)  
**领域**: 模型压缩  
**关键词**: 结构化剪枝, 在线策略蒸馏, 校准加权, 前向 KL 散度, 推理模型恢复  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/](https://papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/)  

## 一句话总结
本文提出即插即用的恢复感知校准方法 ReCal，利用未剪枝教师模型与剪枝探针在教师轨迹上的 token 级前向 KL 散度对校准统计量重加权，在不改变基础剪枝准则和 SFT-OPD 恢复流程的前提下，显著提升结构化剪枝模型在数学推理与代码生成任务上的蒸馏恢复上限（AIME 最高提升 16.7 个百分点）。

## 研究背景与动机
结构化剪枝通过移除整个前馈网络（FFN）通道、注意力头或层，能够直接压缩大语言模型的参数规模并在通用硬件上降低推理成本。然而，面对需要长链条思考的推理模型，剪枝往往会造成严重的数学与逻辑能力退化，必须依赖后续的能力恢复训练。当前主流的恢复范式采用两阶段蒸馏：先在未剪枝教师模型的固定输出上做离线监督微调（SFT），再以学生自身采样出的轨迹为前缀、由冻结教师提供在线策略蒸馏（OPD）监督。

这种两阶段恢复存在一个被忽视的瓶颈：剪枝后的学生在离线 SFT 之后仍常常生成重复、截断或推理跑偏的前缀，而 OPD 恰恰是在这些学生自生成前缀上向教师请求下一步预测监督。当学生前缀本身已经陷入错误或死循环时，教师在该错误前缀下给出的局部下一步预测甚至可能与学生一致（例如「教师确认的重复」），导致低反向 KL 并不代表推理恢复成功。作者对固定教师前缀的诊断进一步揭示了一个关键事实：剪枝造成的分布偏移高度集中在少数最脆弱的 token 上——损伤最高的 20% token（Q5）贡献了超过 80% 的响应内 KL 散度；即便经历完整的 SFT 与 OPD 恢复，这批最初受损最重的 token 依然占据恢复后近七成（69.3%）的残余误差。

既然常规剪枝在所有校准 token 上做均匀聚合，等于把大量预算花在了对剪枝不敏感的 token 上，而让最难被后续蒸馏修复的预测在剪枝阶段就被永久破坏，那么剪枝校准就应当显式偏向这些「易受损且难恢复」的预测。**核心 idea：先用基础准则构造一个未恢复的剪枝探针，在教师轨迹上计算教师与探针的 token 级前向 KL 作为损伤信号，再用按响应归一化的损伤权重重新加权原始模型的校准统计量并执行剪枝，从而在不改动剪枝准则和后续 SFT-OPD 流程的情况下保留更利于蒸馏恢复的通道结构。**

## 方法详解
ReCal 的整体定位是「剪枝前的校准重加权插件」：它不提出新的通道重要性公式，也不修改后续 SFT 与 OPD 的损失函数，而是把校准证据从「均匀聚合的提示词统计」替换为「按教师-探针分歧加权的教师轨迹统计」，以此改变最终保留下来的 FFN 通道集合。

### 整体框架
整个流程分为三个顺序阶段：首先对原始未剪枝模型按目标宽度跑一遍基础剪枝准则，得到仅用于探测损伤的临时探针模型，并在教师生成的响应前缀上计算每个 token 的近似前向 KL；接着将损伤值在每条响应内归一化为权重，回到原始未剪枝模型上重新计算加权通道重要性并生成最终剪枝掩码；最后把选出的学生模型送入与基线完全一致的 SFT + OPD 恢复管线。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始未剪枝教师模型 +<br/>平衡四领域教师响应"] --> B["前向 KL 损伤定位<br/>探针与教师共享前缀评估"]
    B --> C["响应内归一化加权<br/>消除响应长度主导偏差"]
    C --> D["原模型加权通道重打分<br/>复用基础准则生成最终掩码"]
    D --> E["两阶段 SFT-OPD 恢复<br/>离线 SFT 后接在线策略蒸馏"]
```

### 关键设计

**1. 前向 KL 损伤定位：在固定教师前缀上识别剪枝最易破坏的预测**

如果在剪枝探针自己生成的轨迹上测量误差，探针一旦提前跑偏或陷入重复，就无法把「结构本身对正确推理步骤的破坏」与「采样漂移」分离开来。为此，ReCal 先直接用基础剪枝准则按目标 FFN 宽度裁剪出一个未做任何恢复训练的探针模型，让原始教师与探针在同一批教师生成响应的相同前缀上做前向计算（排除提示词和填充 token）。

作者选择以教师分布为权重的前向 KL，因为它专门惩罚「教师赋予高概率、但剪枝模型几乎漏掉」的预测，这恰好对应恢复阶段最难找回的推理关键点（附录 C 通过 KL 链式法则与 Pinsker 不等式说明了教师前缀前向 KL 之和与整条序列概率保留下界的联系）。为了避免在完整大词表上存储和计算昂贵的分布，ReCal 在每个位置保留教师的 Top-16 token 原始概率，并将剩余所有词表概率合并进一个残差桶 `other`，在共享的粗化词表上计算前向 KL：

$$\widehat{d}_{r,t}=\sum_{v\in S_{r,t}}p_{T}(v)\log\frac{p_{T}(v)}{p_{P}(v)}+p_{T}(\mathrm{other})\log\frac{p_{T}(\mathrm{other})}{p_{P}(\mathrm{other})}$$

这里保留残差桶而非仅在 Top-16 上重新归一化，使得探针把概率漏到 Top-16 之外的失真也能被准确捕捉。

**2. 响应内归一化加权：防止长思考轨迹垄断校准统计**

在推理模型上，不同题目的教师响应长度差异极大。作者的轨迹级诊断发现，响应长度与未归一化的累计 KL 高度相关（Spearman 相关系数高达 0.783–0.886）。如果直接拿原始损伤值做全局加权，极长的数学推导轨迹会压倒较短的科学或指令样本，破坏四领域均衡校准。

因此，ReCal 在每条响应内部独立做归一化，把响应内每个有效 token 的损伤除以其所在响应的总损伤，使每条响应的总权重恒为 1（当总损伤不超过 $10^{-9}$ 时退化为该响应内的均匀权重）：

$$\widetilde{w}_{r,t}=\frac{\widehat{d}_{r,t}}{\sum_{u}\widehat{d}_{r,u}},\qquad \sum_{t=1}^{T_r}\widetilde{w}_{r,t}=1$$

这样既保证了高损伤 token 在单条轨迹内部获得更高话语权，又避免了长序列在跨样本聚合时稀释其他领域样本的贡献。

**3. 原模型加权通道重打分：即插即用兼容激活类与梯度类剪枝准则**

得到 token 权重后，ReCal 并不在探针上二次剪枝，而是回到**原始未剪枝模型**重新收集校准统计并选择通道，确保探针误删的通道依然有机会在最终学生中被挽回。所有层维持与基线完全相同的目标 FFN 宽度（按 128 对齐），仅将基础准则中的均匀 token 聚合替换为加权期望：

$$s_{j}^{\ell}=\frac{1}{R}\sum_{r=1}^{R}\sum_{t=1}^{T_{r}}\widetilde{w}_{r,t}c_{r,t,j}^{\ell},\qquad (m^{\star})_{j}^{\ell}=\mathbb{1}\bigl[j\in\operatorname{Top}_{k_{\ell}}(s^{\ell})\bigr]$$

这一机制对多种结构化剪枝准则保持即插即用：对于基于激活统计的 Wanda-SP、FLAP（WIFN）和 Minitron，直接把二阶矩或绝对激活均值替换为按 $\widetilde{w}_{r,t}$ 加权的激活期望（Minitron 仍在序列外做平方聚合）；对于一阶梯度准则 LLM-Pruner，则先用权重构造加权交叉熵损失再对 FFN 投影参数求梯度并按通道分组打分。

### 损失函数 / 训练策略
剪枝完成后，ReCal 与所有基线共用完全相同的两阶段恢复流程，以严格隔离结构选择的贡献：
- **离线 SFT 阶段**：在数学、代码、科学、指令跟随 1:1:1:1 初始配比的提示词池上，用未剪枝教师（temperature=0.6，top-p=0.95）生成目标响应并过滤截断样本。学生以 AdamW（学习率 $10^{-5}$、余弦退火、5% warmup、batch size 32）训练 2 个 epoch，仅对助手响应 token 计算交叉熵损失（响应上限 20,480 token）。
- **在线 OPD 阶段**：使用无重叠的新提示词池，每个更新步采样 64 个 prompt × 4 条学生 rollout（temperature=1.0、repetition penalty=1.05），以常数学习率 $10^{-6}$ 更新 200 步。实际实现的蒸馏信号并非全词表反向 KL，而是在学生 Top-16 token 支撑集上归一化学生概率 $\widetilde{p}_S$ 后，用 $-\widetilde{p}_S(v\mid h_t)[\log p_S(v\mid h_t)-\log p_T(v\mid h_t)]$ 直接作为裁剪策略更新（clip ratio=0.2）的优势信号，不引入 GAE 或外部任务奖励。

## 实验关键数据
实验在开启思考模式的 Qwen3-8B 与非思考模式的 Qwen3-4B-Instruct-2507 上进行，主实验移除约 25% 全模型参数（仅剪枝门控 FFN 宽度，8B 保留 7,680 / 12,288，4B 保留 6,144 / 9,728），评测覆盖数学（AIME 2024–2026，每题 8 次采样平均）、科学（GPQA-Diamond）、指令跟随（IFBench 严格指令级准确率 IFB-S）与代码生成（LiveCodeBench-v5 pass@1）。

### 主实验
下表汇总约 25% 参数压缩比下，默认配置（Wanda + ReCal）与四种代表性结构化剪枝基线在各恢复阶段的表现（单位：%）：

| 模型与方法 | 阶段 | AIME24 | AIME25 | AIME26 | GPQA | IFB-S | LCB-v5 | 平均 |
|------------|------|--------|--------|--------|------|-------|--------|------|
| Qwen3-8B Unpruned | — | 66.2 | 55.8 | 62.1 | 54.5 | 23.0 | 46.4 | 51.3 |
| 8B Minitron | OPD | 16.7 | 10.0 | 15.4 | 35.9 | 21.2 | 19.9 | 19.9 |
| 8B FLAP | OPD | 31.7 | 25.4 | 30.0 | 43.4 | 20.1 | 24.7 | 29.2 |
| 8B LLM-Pruner | OPD | 18.8 | 7.9 | 10.4 | 34.8 | 22.4 | 17.5 | 18.6 |
| 8B Wanda | Pruned | 2.5 | 2.1 | 2.1 | 26.8 | 20.6 | 4.2 | 9.7 |
| 8B Wanda | SFT | 41.7 | 34.6 | 34.2 | 45.5 | 21.5 | 25.3 | 33.8 |
| 8B Wanda | OPD | 46.7 | 36.7 | 41.7 | 42.4 | 19.5 | 25.9 | 35.5 |
| **8B ReCal (Wanda+ReCal)** | Pruned | 33.3 | 23.7 | 20.0 | 35.4 | 20.1 | 16.9 | 24.9 |
| **8B ReCal (Wanda+ReCal)** | SFT | 51.7 | 39.6 | 46.3 | 43.4 | 21.5 | 26.5 | 38.2 |
| **8B ReCal (Wanda+ReCal)** | OPD | **52.9** | **42.9** | **49.6** | 40.4 | 18.3 | **28.3** | **38.7** |
| Qwen3-4B Unpruned | — | 63.3 | 45.8 | 54.2 | 60.6 | 34.3 | 31.9 | 48.4 |
| 4B Minitron | OPD | 6.2 | 2.1 | 6.2 | 35.4 | 30.2 | 21.7 | 17.0 |
| 4B FLAP | OPD | 27.9 | 17.5 | 19.2 | 38.9 | 30.8 | 22.3 | 26.1 |
| 4B LLM-Pruner | OPD | 8.7 | 0.8 | 8.7 | 35.9 | 27.9 | 15.1 | 16.2 |
| 4B Wanda | Pruned | 13.3 | 5.4 | 6.7 | 40.4 | 29.7 | 5.4 | 16.8 |
| 4B Wanda | SFT | 29.6 | 23.7 | 20.4 | 47.0 | 27.3 | 20.5 | 28.1 |
| 4B Wanda | OPD | 35.8 | 32.5 | 28.7 | 44.4 | 29.7 | 24.7 | 32.6 |
| **4B ReCal (Wanda+ReCal)** | Pruned | 20.4 | 10.4 | 10.8 | 37.9 | 30.2 | 15.1 | 20.8 |
| **4B ReCal (Wanda+ReCal)** | SFT | 41.7 | 31.7 | 29.2 | 43.9 | 27.3 | 22.9 | 32.8 |
| **4B ReCal (Wanda+ReCal)** | OPD | **42.5** | **34.2** | **35.0** | **47.0** | 28.8 | **25.3** | **35.5** |

### 消融实验
论文未单独拆解「教师轨迹 vs 损伤加权」的独立贡献（作者在局限部分明确指出这一点），而是通过跨剪枝准则迁移、跨压缩比扫描与固定前缀损伤追踪验证机制有效性：

| 分析维度 | 配置 / 对比对象 | 关键指标变化 | 说明 |
|----------|-----------------|--------------|------|
| 跨准则即插即用（8 组配对） | Base vs Base+ReCal (OPD) | AIME 7/8 胜出（最高 +16.7 pts）；LCB-v5 7/8 胜出；GPQA 5/8 胜出；IFB-S 0/8 胜出 | 6 组激活类准则全部提升数学；唯一例外是 8B LLM-Pruner（AIME 12.4%→9.2%，但 GPQA +10.1、LCB-v5 +10.8） |
| 压缩比敏感性（15%/25%/35%） | Wanda vs Wanda+ReCal (SFT AIME) | 8B 分别提升 +3.6 / +9.0 / +14.6 pts；4B 分别提升 +1.8 / +9.6 / +7.6 pts | 全部 18 组模型-准则-压缩比 SFT 对比中 ReCal 均优于基线；35% 时 8B 保留 27.1% vs 基线 12.5% |
| 脆弱 token 残余误差（8B Wanda） | 固定 Q5 分组 post-OPD KL | 0.627 → 0.470（-25.1%，配对差 -0.157 nats） | 95% 置信区间 [-0.177, -0.140]；Q3–Q5 均有改善，Q1/Q2 变化不显著 |
| 优势跨阶段保持（8 组均值） | SFT 后 vs OPD 后 AIME 净优势 | +7.9 pts (SFT) → +7.7 pts (OPD) | 校准带来的结构优势在 SFT 阶段即已确立，并稳定延续至 OPD 结束 |

### 关键发现
- **剪枝即保留推理骨架**：在尚未进行任何恢复训练的 Pruned 阶段，8B Wanda+ReCal 的 AIME 三年均值即达到 25.7%，远高于普通 Wanda 的 2.2%（4B 为 13.9% vs 8.5%），说明高损伤 token 加权直接保护了关键推理通道。
- **结构替换集中在模型中深层**：激活类准则下 ReCal 保留了基线 75.8%–79.3% 的删减决策（通道排名 Spearman 相关 0.784–0.839），但对中后期层的通道替换更显著；4B LLM-Pruner 的删减集合替换率达到 37.6%。
- **任务权衡真实存在**：ReCal 在数学与代码上收益突出，但指令跟随（IFBench）在全部 8 组对比中均略有下降，且附录诊断发现指令样本本身平均损伤并不低——这说明「高 KL 散度」并不等同于所有下游任务的重要性。
- **生成完整性改善与截断减少**：在 7 组具备完整诊断的 post-OPD 对比中，ReCal 在 720 条配对 AIME 生成上带来 12 至 116 条净完成数提升，8B 模型进入 OPD 时与教师的 Top-16 重合度高出 1.9–3.6 个百分点。

## 亮点与洞察
- **用「恢复前可观测的信号」定位「恢复后难修复的误差」**：第 3 节的固定前缀追踪非常扎实，证明最初受损最重的 20% token 在经历 SFT+OPD 后仍占 69.3% 的残余 KL，把剪枝结构选择和在线蒸馏瓶颈直接连成了一条因果链。
- **零改动即插即用的工程优雅度**：ReCal 不修改目标宽度、不改写剪枝准则公式、也不动 SFT/OPD 训练代码，仅靠一次探针前向和响应内归一化重加权，就能在 7/8 配对上撬动显著的推理恢复收益，非常适合作为现有压缩流水线的低成本前置模块。
- **对 Top-k + 残差桶与响应级归一化的细节把控**：一方面用粗化词表前向 KL 避免丢弃尾部概率泄露，另一方面用响应内归一化抵消长思维链的长度偏置，两个小设计都直击推理模型校准的真实痛点，可直接迁移到量化校准或激活感知蒸馏初始化中。

## 局限与展望
- **尚未解耦「教师轨迹」与「KL 加权」的独立效应**：基线使用提示词校准，而 ReCal 同时引入了教师生成响应和前向 KL 权重，当前实验评估的是组合干预，缺少「均匀加权的教师响应校准」这一关键消融，无法精确量化两者的各自贡献。
- **适用范围限于均匀宽度的 FFN 剪枝与单一模型家族**：实验仅在 Qwen3-8B / 4B 的等宽 FFN 通道剪枝上验证，未覆盖注意力头剪枝、层剪枝、非均匀层间稀疏度分配以及跨模型家族（如 Llama、DeepSeek）的泛化表现。
- **指令跟随退化与梯度类准则的例外**：IFBench 在 8/8 组中全面微降，8B LLM-Pruner 在数学上反而掉点 3.2 个百分点，说明纯前向 KL 加权可能偏向高熵推理 token 而牺牲细粒度格式约束；未来可探索结合任务感知权重、按层差异化校准或使用跨准则通用探针（附录已观察到跨探针损伤排序相关性高达 0.963–0.975）。

## 相关工作与启发
- **vs NIRVANA / DarwinLM（恢复感知结构剪枝）**：DarwinLM 通过对候选子网做短程训练来演化搜索结构，NIRVANA 通过函数空间显著性建模微调动态并用 KL 筛选校准样本；相比之下，ReCal 固定每层宽度、无需候选子网训练，仅用单个未恢复探针在响应内部做 token 级重加权，计算开销远更轻，但放弃了跨层宽度分配的自由度。
- **vs ShortOPD / Entropy-Aware OPD（改进 OPD 恢复阶段）**：ShortOPD 通过由短到长的 rollout 调度减少教师确认的重复，Entropy-Aware OPD 利用教师熵动态调整在线蒸馏的前向 KL 目标；它们改动的是恢复阶段的采样或损失函数，而 ReCal 作用于剪枝初始化阶段，两者在流水线上完全正交、可以叠加使用。
- **vs RESP / RED（面向推理模型的压缩与初始化）**：RESP 利用自生成推理轨迹和仅解码阶段梯度打分保护推理，RED 通过激活感知初始化改善推理模型蒸馏起点；ReCal 则以教师-探针前向 KL 显式锁定易受损的教师支撑预测，为「面向下游在线蒸馏的结构选择」提供了更直接的诊断视角。

## 评分
- 新颖性: ⭐⭐⭐⭐ 问题切入精准，将剪枝校准与 OPD 残余误差联系起来，但核心组件（教师轨迹 + 前向 KL 加权）本身较为简洁直接
- 实验充分度: ⭐⭐⭐⭐ 覆盖双模型、四类剪枝准则、三档压缩比及详尽的固定前缀与生成诊断，唯缺「教师响应均匀权重」的独立消融
- 写作质量: ⭐⭐⭐⭐⭐ 叙事克制诚实，明确披露 IFBench 下降、8B LLM-Pruner 例外及理论边界，图表与附录细节完备
- 价值: ⭐⭐⭐⭐ 对推理模型的结构化剪枝+蒸馏恢复工程管线具有直接可复用的落地价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[ICLR 2027\] From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation](from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio.md)
- [\[ACL 2025\] STUN: Structured-Then-Unstructured Pruning for Scalable MoE Pruning](../../ACL2025/model_compression/stun_moe_pruning.md)
- [\[ICLR 2027\] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation](up-mopd_update_projection_in_multi-teacher_on-policy_distillation.md)
- [\[ACL 2026\] Two-Stage Regularization-Based Structured Pruning for LLMs](../../ACL2026/model_compression/two-stage_regularization-based_structured_pruning_for_llms.md)

</div>

<!-- RELATED:END -->
