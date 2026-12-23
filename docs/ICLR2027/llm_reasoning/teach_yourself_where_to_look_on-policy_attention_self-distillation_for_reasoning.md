---
title: >-
  [论文解读] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning
description: >-
  [ICLR 2027][Reasoning][在线自蒸馏] 本文提出在线注意力自蒸馏（OPASD），通过将特权教师的注意力投影并重归一化到学生可见位置，为在线自蒸馏补充“该看哪里”的上下文监督，在 Qwen3 三个尺寸的竞赛数学基准上较纯 token 蒸馏 OPSD 提升 4.98–8.40 个百分点，同时将训练 rollout token 数减少 73.9%、训练加速 1.53 倍。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "在线自蒸馏"
  - "注意力蒸馏"
  - "特权信息"
  - "数学推理"
  - "大语言模型后训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning

**会议**: ICLR 2027  
**arXiv**: [2609.33200](https://arxiv.org/abs/2609.33200)  
**OpenReview**: [https://openreview.net/forum?id=3GvThWswFd](https://openreview.net/forum?id=3GvThWswFd)  
**领域**: Reasoning  
**关键词**: 在线自蒸馏, 注意力蒸馏, 特权信息, 数学推理, 大语言模型后训练  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/](https://papernotes.org/ICLR2027/llm_reasoning/teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/)  

## 一句话总结
本文提出在线注意力自蒸馏（OPASD），通过将特权教师的注意力投影并重归一化到学生可见位置，为在线自蒸馏补充“该看哪里”的上下文监督，在 Qwen3 三个尺寸的竞赛数学基准上较纯 token 蒸馏 OPSD 提升 4.98–8.40 个百分点，同时将训练 rollout token 数减少 73.9%、训练加速 1.53 倍。

## 研究背景与动机
在推理型大语言模型的后训练中，基于可验证奖励的强化学习（RLVR）虽能直接从模型自生成的轨迹中学习，但通常只提供响应级稀疏奖励，难以对单步 token 决策给出细粒度指导。在线策略蒸馏（OPD）通过在学生自采样轨迹的每个前缀上查询教师的完整下一 token 分布，缓解了离线蒸馏的暴露偏差并提供了密集监督；在线自蒸馏（OPSD）进一步省去了单独训练教师的开销，用同一初始模型同时充当学生与特权教师——学生仅凭题目生成轨迹，冻结的特权教师则在额外看到标准验证解的条件下对同一轨迹打分。

然而，OPSD 仅通过下一 token 分布传递特权信息，只教学生“该预测什么”，却未直接指导学生在多步推理中“该关注前文哪里”。在长链条数学推理中，后续步骤往往强依赖早期建立的约束与中间结论；缺乏上下文聚焦约束时，纯 token 蒸馏容易在训练后期出现响应长度急剧膨胀、反复自我怀疑（如高频输出 `wait`、`maybe`）以及验证精度下滑。但要直接引入教师的注意力分布并非易事：token 分布共享同一词表、可直接对齐，而注意力分布定义在各自的上下文位置上。特权教师的上下文包含学生不可见的标准解位置，直接对齐会要求学生去匹配根本不存在的支撑位置，简单丢弃又会破坏概率归一化，形成典型的注意力支撑失配（support mismatch）。

本文的切入点是利用特权教师在“看到标准解”这一条件下对共享前文所形成的注意力偏好，在不泄露参考解位置的前提下将其转化为合法的学生监督目标。**核心 idea：在保持 OPSD token 级在线自蒸馏的同时，提取冻结特权教师末层多头平均注意力，将其限制并重归一化到学生可见的上下文支撑上，再以广义 Jensen-Shannon 散度与学生注意力联合对齐，从而在同一次 rollout 上同时教会学生“预测什么”与“关注哪里”。**

## 方法详解

### 整体框架
OPASD 在不引入额外教师模型、不改变推理时输入格式的条件下，为在线自蒸馏加入了注意力级监督分支。每轮训练中，学生仅根据题目 $x$ 自回归采样一条在线推理轨迹 $\hat{y}$；随后学生与冻结的初始特权教师（额外输入验证解 $y^\star$）共同前向评估该轨迹，分别产出每步的下一 token 分布与末层多头平均注意力。由于教师注意力覆盖了参考解位置，OPASD 先通过学生可见支撑投影将其规整为与学生同支撑的目标分布，再用广义 JSD 计算注意力蒸馏损失并与原始 token 级蒸馏损失加权求和，仅向学生参数反传梯度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["题目 x 与验证解 y*"] --> B["学生在线采样推理轨迹 y_hat<br/>仅以题目 x 为条件"]
    B --> C["双路评估同一轨迹<br/>学生(x, y_hat) vs 冻结教师(x, y*, y_hat)"]
    C --> D["学生可见支撑投影<br/>剔除参考解位置并重归一化教师注意力"]
    D --> E["广义 JSD 末层注意力对齐<br/>对齐末层头平均注意力分布"]
    C --> F["Token 级前向 KL 蒸馏<br/>带逐 token 裁剪"]
    E --> G["Token 与注意力联合在线自蒸馏<br/>加权汇总损失并仅更新学生 LoRA"]
    F --> G
```

### 关键设计

**1. 学生可见支撑投影：消除特权教师与学生的注意力支撑失配**

在特权自蒸馏设定下，学生在第 $t$ 步的可见位置集合 $V_t^S$ 仅包含题目和已生成前缀，而教师的可见集合 $V_t^T = V_t^S \cup \mathcal{P}$ 额外包含参考解位置 $\mathcal{P}$。如果把教师分配在 $\mathcal{P}$ 上的注意力质量强行重分配给共享提示词，会人为扭曲教师原本对题目与前文各位置的相对关注；直接忽略不归一化则无法构成合法概率分布。

OPASD 提取学生与教师末层 Transformer 所有注意力头的平均注意力矩阵，对每个生成步 $t$ 的教师注意力行向量 $A_t^T$，只保留学生可见位置 $i \in V_t^S$ 并除以该子集上的剩余总质量完成重归一化：

$$\widetilde{A}_t^T(i) = \frac{A_t^T(i)}{\sum_{j \in V_t^S} A_t^T(j)}, \quad i \in V_t^S$$

尽管参考解位置被显式剔除，但 $A_t^T$ 是在完整特权上下文 $(x, y^\star, \hat{y}_{<t})$ 下计算得到的，因此投影后的 $\widetilde{A}_t^T$ 依然携带“知道答案后回头看哪些前文条件最关键”的条件信息，且严格保持任意两个学生可见位置之间的注意力比值不变。作者在附录 O 的 Theorem O.2 中进一步证明，在所有定义于 $V_t^S$ 上的概率分布中，$\widetilde{A}_t^T$ 是使得到完整教师注意力 $A_t^T$ 的广义 JSD 最小的唯一最优目标，从理论上解释了它为何优于质量重分配等启发式方案。

**2. 广义 JSD 末层注意力对齐：以有界对称散度传递上下文聚焦信号**

得到与学生注意力 $A_t^S$ 同支撑的投影目标 $\widetilde{A}_t^T$ 后，如何度量两者差异以及对齐哪些网络层直接决定上下文监督的质量。如果采用前向 KL，学生倾向于过度覆盖教师的宽分布；如果采用反向 KL，又容易塌缩到少数尖峰位置。此外，若对多个中间层一视同仁地施加注意力对齐，会把监督分散到尚未充分提炼的底层特征模式上。

OPASD 仅对最终一层（final layer）的头平均注意力施加广义 Jensen-Shannon 散度（默认 $\beta = 0.5$）约束。记混合分布 $M_t^{(\beta)} = \beta \widetilde{A}_t^T + (1-\beta) A_t^S$，单步注意力损失定义为：

$$\ell_{\mathrm{attn}}(t) = \beta D_{\mathrm{KL}}\!\left(\widetilde{A}_t^T \,\|\, M_t^{(\beta)}\right) + (1-\beta) D_{\mathrm{KL}}\!\left(A_t^S \,\|\, M_t^{(\beta)}\right)$$

广义 JSD 兼具对称性与有界性，在保留教师强调的广义上下文范围与聚焦核心约束位置之间取得平衡；而仅对齐末层注意力则使上下文引导直接服务于紧随其后的下一 token 预测头，既效果最好又避免了多层注意力缓存带来的显存与计算开销。

**3. Token 与注意力联合在线自蒸馏：兼顾预测内容、训练稳定与生成效率**

纯 token 级 OPSD 缺乏显式结果奖励，只优化局部下一 token 拟合，无法区分“推进解题的续写”与“原地打转的冗长续写”，导致训练中响应长度失控膨胀并伴随验证精度退化。反之，若完全去掉 token 级监督仅做注意力蒸馏，虽已能超过纯 OPSD，但仍缺少对具体词表概率的精细塑形。

OPASD 将每条轨迹上平均的 token 级前向 KL 损失 $\mathcal{L}_{\mathrm{tok}}$ 与注意力级 JSD 损失 $\mathcal{L}_{\mathrm{attn}}$ 线性结合为 $\mathcal{L} = \mathcal{L}_{\mathrm{tok}} + \lambda_{\mathrm{attn}} \mathcal{L}_{\mathrm{attn}}$（默认 $\lambda_{\mathrm{attn}} = 0.5$），并将 token 损失裁剪从原版 OPSD 的逐词表点裁剪改为逐 token 裁剪（阈值 0.05），防止点裁剪削弱教师在关键位置上的强 token 偏好、进而破坏两种损失的平衡。尽管注意力项使单 token 更新耗时从 0.07 ms 略升至 0.12 ms，但因为持续的上下文聚焦有效遏制了冗余续写与长度爆炸，整体 rollout 生成 token 数骤降 73.9%，反而实现了端到端更低算力与更快训练。

### 损失函数 / 训练策略
- **总目标函数**：$\mathcal{L} = \mathcal{L}_{\mathrm{tok}} + \lambda_{\mathrm{attn}} \mathcal{L}_{\mathrm{attn}}$，其中 $\lambda_{\mathrm{tok}} = 1.0$，$\lambda_{\mathrm{attn}} = 0.5$；$\mathcal{L}_{\mathrm{tok}}$ 采用全词表前向 KL 散度（蒸馏温度 1.1，逐 token 裁剪阈值 0.05），$\mathcal{L}_{\mathrm{attn}}$ 采用末层头平均注意力上的对称 JSD（$\beta = 0.5$）。
- **师生设置与参数更新**：学生与教师均初始化自同一 instruction-tuned Qwen3 权重；教师参数全程冻结且开启 Thinking Mode，学生关闭 Thinking Mode 并在推理评测时重新开启 Thinking Mode。仅对学生做 LoRA 微调（$r = 64$，$\alpha = 128$，作用于 `q/k/v/o/gate/up/down_proj`）。
- **训练与评测配置**：使用 OpenThoughts-Math-30K（OPSD 划分），AdamW 优化器，学习率 $5\times 10^{-6}$，有效 batch size 64，共训练 200 步；训练采样最大提示 2,048、最大补全 8,192（$T=1.1, \text{top-}p=0.95, \text{top-}k=20$）。评测默认最大新生成 16,384 token，$T=0.6$，每题采样 12 次报告 Avg@12。

## 实验关键数据

### 主实验
在四个竞赛级数学推理基准（AIME 2024/2025/2026、HMMT 2025）上，OPASD 在全部三个 Qwen3 尺寸上均显著超越 Base 与纯 token 蒸馏基线 OPSD（Avg@12，%）：

| 模型规模 | 方法 | AIME24 | AIME25 | AIME26 | HMMT25 | Average | 较 OPSD 提升 |
|----------|------|--------|--------|--------|--------|---------|--------------|
| Qwen3-8B | Base | 60.83 | 48.89 | 51.39 | 29.17 | 47.57 | - |
| Qwen3-8B | OPSD | 59.16 | 51.97 | 53.33 | 33.33 | 49.45 | - |
| Qwen3-8B | **OPASD** | **67.50** | **57.22** | **61.11** | **35.83** | **55.42** | **+5.97** |
| Qwen3-4B | Base | 58.33 | 47.50 | 51.11 | 30.27 | 46.80 | - |
| Qwen3-4B | OPSD | 51.11 | 43.88 | 46.11 | 28.33 | 42.36 | - |
| Qwen3-4B | **OPASD** | **63.33** | **50.27** | **55.56** | **33.89** | **50.76** | **+8.40** |
| Qwen3-1.7B | Base | 33.61 | 30.28 | 31.94 | 19.17 | 28.75 | - |
| Qwen3-1.7B | OPSD | 36.70 | 28.33 | 32.78 | 18.33 | 29.04 | - |
| Qwen3-1.7B | **OPASD** | **43.05** | **35.27** | **34.44** | **23.33** | **34.02** | **+4.98** |

### 消融实验
在 Qwen3-1.7B 上围绕监督目标、注意力处理方式、散度类型、权重与层深展开的系统消融（Avg@12 均值，%）：

| 消融维度 | 配置 | AIME24 | AIME25 | AIME26 | HMMT25 | Average | 说明 |
|----------|------|--------|--------|--------|--------|---------|------|
| 蒸馏目标 | Token only (OPSD, 点裁剪) | 36.70 | 28.33 | 32.78 | 18.33 | 29.04 | 原版 OPSD 基线 |
| 蒸馏目标 | Token only (OPSD, 逐 token 裁剪) | 35.83 | 29.56 | 32.80 | 18.16 | 29.09 | 控制裁剪一致后仍无提升，证明收益来自注意力监督 |
| 蒸馏目标 | Attention only | 40.56 | 30.27 | 33.61 | 19.44 | 30.97 | 仅注意力监督即超纯 OPSD +1.93 |
| 蒸馏目标 | **Token + Attention (OPASD)** | **43.05** | **35.27** | **34.44** | **23.33** | **34.02** | 两者互补，较单目标提升 +3.05 至 +4.98 |
| 特权注意力处理 | Redistribution | 40.00 | 31.38 | 34.44 | 19.72 | 31.39 | 重分配质量扭曲相对权重 |
| 特权注意力处理 | Shuffled Redistribution | 42.22 | 31.67 | 33.89 | 20.83 | 32.15 | 随机重分配引入噪声 |
| 特权注意力处理 | **Student-Support Projection** | **43.05** | **35.27** | **34.44** | **23.33** | **34.02** | 保持可见位置相对比值且理论最优 |
| 注意力散度 ($\lambda_{\mathrm{attn}}=1.0$) | FKL / RKL / **JSD** | 39.72 / 40.83 / **41.94** | 33.05 / 32.22 / **32.50** | 33.05 / **35.83** / **35.83** | **21.11** / 20.56 / **21.11** | 31.73 / 32.36 / **32.85** | 对称有界 JSD 优于单向 KL |
| 注意力权重 $\lambda_{\mathrm{attn}}$ | 0.25 / **0.5** / 1.0 / 2.0 | **43.33** / 43.05 / 41.94 / 39.44 | 34.16 / **35.27** / 32.50 / 32.28 | 35.56 / 34.44 / **35.83** / 34.44 | 21.94 / **23.33** / 21.11 / 21.11 | 33.75 / **34.02** / 32.85 / 31.82 | 过大权重削弱 token 监督 |
| 蒸馏层数 | **1 层** / 2 层 / 3 层 | **43.05** / 41.13 / 39.44 | **35.27** / 34.57 / 30.83 | **34.44** / 33.36 / 33.88 | **23.33** / 21.11 / 20.00 | **34.02** / 32.54 / 31.04 | 仅末层最贴近预测头，多层反而掉点 |

在 Qwen3-4B（4×H100，200 步）上的训练效率与稳定性对比：

| 指标 | OPSD | OPASD | 变化 |
|------|------|-------|------|
| 平均 Avg@12 (%) | 42.36 | **50.76** | +8.40 |
| 平均 Pass@1 / Pass@12 (%) | 30.21 / 56.51 | **48.33** / **63.82** | +18.12 / +7.31 |
| 墙钟训练时间 (小时) | 8.04 | **5.27** | **1.53× 加速** |
| 总生成 rollout token 数 | 59.73M | **15.58M** | **-73.9%** |
| 估计模型算力 / 峰值显存 | 基线 | 显著降低 | **-72.6% / -11.9%** |
| 验证精度波动幅度 (点) | 10.76 | **2.22** | 训练曲线大幅稳定 |
| 认知犹豫词总量增幅 (较 Base) | +70.9% | **+4.4%** | 抑制无效反复自我怀疑 |

### 关键发现
- **注意力监督是性能跃升与防崩塌的真正来源**：在严格控制逐 token 裁剪一致的对照实验中，纯 token OPSD 仅得 29.09%，而仅靠注意力蒸馏就能达到 30.97%，两者结合跃升至 34.02%；尤其在 Qwen3-4B 上，OPSD 甚至低于 Base（42.36 vs 46.80），而 OPASD 将其拉升至 50.76。
- **遏制“长度膨胀 + 无效犹豫”带来反直觉的效率红利**：OPSD 训练中响应长度从 1.1K 暴涨至 6.1K，每千 token 的 `wait` 出现 7.42 次（OPASD 仅 3.58 次）；OPASD 将 rollout 稳定在 1.0K–1.6K，且保留甚至提高了显式核验词 `check` 的比例（1.21 vs 0.46 次/千 token）。即便加上注意力损失计算，总耗时与算力仍实现帕累托占优。
- **跨随机种子与测试时预算稳健**：Qwen3-4B 三组随机种子均值为 $50.88 \pm 0.14$（95% CI $[50.53, 51.24]$）；在 16K、28K、38K 三档推理长度预算下，OPASD 分别领先 OPSD 8.40、6.25 和 5.81 个百分点，且单次采样 Pass@1 提升高达 +18.12 点，说明收益源于单条推理更可靠而非依赖多次采样碰运气。

## 亮点与洞察
- **极简而有理论闭环的支撑投影**：面对特权上下文与学生上下文长度不等这一核心障碍，本文没有设计复杂的可学习对齐器，而是直接截断参考解位置并重归一化；不仅保持学生可见位置相对关注度不变，还通过 Theorem O.2 证明其正是广义 JSD 下的唯一最优可见支撑投影。
- **加监督反而省 72.6% 算力的系统级洞察**：直觉上引入额外的注意力蒸馏项会增加训练开销，但作者精准揭示了在线自蒸馏的瓶颈在于 rollout 长度膨胀——用注意力约束防止学生反复发散与自我怀疑后，生成 token 数锐减 73.9%，从而以更小的单步算力代价换回巨大的全局加速。
- **行为诊断视角清晰可迁移**：作者用 10 类认知语言标记（epistemic markers）区分“无效犹豫（`wait`/`maybe`）”与“有效核验（`check`）”，为诊断 RLVR 与自蒸馏训练后期的思维链退化提供了低成本、可复用的监控工具。该支撑投影思路同样可直接迁移到 RAG 蒸馏、工具调用轨迹蒸馏或带环境反馈的 Agent 自蒸馏中（教师可见检索文档或环境真值，学生仅见对话上下文）。

## 局限与展望
- **模型家族与任务领域覆盖有限**：实验仅在 Qwen3（1.7B/4B/8B）与四个竞赛数学基准上进行，尚未在 Llama/DeepSeek 等其他架构（尤其是不同注意力头设计或 MLA 架构）以及代码、科学推理、通用指令任务上验证泛化性。
- **特权教师全程冻结且默认固定配置**：本文始终使用初始模型作为冻结教师，未考察 EMA 更新、周期性同步或更强外部教师下的交互效应；此外注意力对齐依赖显式获取末层完整注意力矩阵，在超长上下文（如 32K–128K）或纯 FlashAttention 训练管线中如何低显存实现仍需工程优化。
- **改进方向**：可探索结合过程/结果奖励的混合在线蒸馏（在教师本身对长前缀出错时动态降权），以及将末层头平均替换为按任务相关性加权的“关键推理头”选择性蒸馏。

## 相关工作与启发
- **vs OPSD (Zhao et al., 2026)**: OPSD 提出用同一模型在有无验证解条件下做在线自蒸馏，但只对齐下一 token 分布，容易出现长度膨胀与后期掉点；本文在其基础上补齐了投影后的末层注意力监督，以同一套数据与预算实现了精度、稳定性与训练速度的三重提升。
- **vs OPRD (Yang et al., 2026b)**: OPRD 沿学生在线轨迹对齐教师与学生的中间隐状态表示，但隐状态监督并不显式指定上下文位置间的依赖关系；OPASD 直接对齐末层注意力分布并专门解决了特权参考解带来的支撑失配问题。
- **vs OISD (Liu et al., 2026)**: OISD 在同一推理上下文中用截断的末层注意力自监督中间层注意力，不存在上下文支撑差异，也不利用外部验证解；OPASD 面向的是特权信息驱动的师生自蒸馏，重点在于跨支撑的条件注意力迁移。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准抓住特权在线自蒸馏中的注意力支撑失配问题，投影方法简洁且具备严谨的广义 JSD 最优性证明。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖三个模型尺寸、四个高难度数学基准、详尽消融、多随机种子、多推理预算以及算力与认知词行为分析，若能补充跨模型家族与非数学任务会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机层层递进，公式克制清晰，机制分析与实验证据高度呼应。
- 价值: ⭐⭐⭐⭐⭐ 改动小、无推理额外开销，且在实际训练中同时提效提质，对推理模型后训练与特权自蒸馏方向有很强的直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation](waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat.md)
- [\[ICLR 2026\] Where Did This Sentence Come From? Tracing Provenance in LLM Reasoning Distillation](../../ICLR2026/llm_reasoning/where_did_this_sentence_come_from_tracing_provenance_in_llm_reasoning_distillati.md)
- [\[ICML 2026\] The Role of Feedback Alignment in Self-Distillation](../../ICML2026/llm_reasoning/the_role_of_feedback_alignment_in_self-distillation.md)
- [\[EMNLP 2026\] Where to Look and What to Use: Retrieve–Localize–Generate for Long-Term Conversational Memory Question Answering](../../EMNLP2026/llm_reasoning/where_to_look_and_what_to_use_retrieve_localize_generate_for_l.md)
- [\[CVPR 2026\] APPO: Attention-guided Perception Policy Optimization for Video Reasoning](../../CVPR2026/llm_reasoning/appo_attention-guided_perception_policy_optimization_for_video_reasoning.md)

</div>

<!-- RELATED:END -->
