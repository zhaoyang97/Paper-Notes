---
title: >-
  [论文解读] OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models
description: >-
  [ICLR 2027][LLM Agent][计算机操作智能体] 本文构建了首个从零采集、跨 Web/Windows/Ubuntu/Android 四平台的人工金标计算机操作智能体（CUA）裁判基准 OSReward（含 OSReward-Hard 与 OSReward-Multi），系统评测 27 个 VLM 裁判并揭示其普遍存在的「宽松偏差」，进而基于一致性过滤语料 OS-Shepherd-100K 训练出开源奖励模型 OS-Shepherd（9B/35B-A3B），以 30-60 倍更低成本在困难样本与未见基准上逼近前沿闭源裁判。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "计算机操作智能体"
  - "奖励模型"
  - "VLM 裁判"
  - "跨平台评测"
  - "宽松偏差"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models

**会议**: ICLR 2027  
**arXiv**: [2607.28609](https://arxiv.org/abs/2607.28609)  
**OpenReview**: [https://openreview.net/forum?id=eQAELNKt4a](https://openreview.net/forum?id=eQAELNKt4a)  
**领域**: LLM Agent  
**关键词**: 计算机操作智能体, 奖励模型, VLM 裁判, 跨平台评测, 宽松偏差  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/](https://papernotes.org/ICLR2027/llm_agent/osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew/)  

## 一句话总结
本文构建了首个从零采集、跨 Web/Windows/Ubuntu/Android 四平台的人工金标计算机操作智能体（CUA）裁判基准 OSReward（含 OSReward-Hard 与 OSReward-Multi），系统评测 27 个 VLM 裁判并揭示其普遍存在的「宽松偏差」，进而基于一致性过滤语料 OS-Shepherd-100K 训练出开源奖励模型 OS-Shepherd（9B/35B-A3B），以 30-60 倍更低成本在困难样本与未见基准上逼近前沿闭源裁判。

## 研究背景与动机
计算机操作智能体（Computer-Using Agents, CUAs）正快速覆盖网页、移动端与桌面端软件，而无论是能力评测、轨迹筛选还是强化学习（RL）后训练，核心前提都是准确判断一条交织着截图、思考与动作的长程轨迹是否真正完成了用户指令。手工编写的规则验证器只覆盖极少数封闭任务，也无法作用于缺少实时环境的离线轨迹库；人工标注则受限于高昂成本，难以匹配训练规模的调用需求。因此，直接用视觉语言模型（VLM）充当轨迹裁判或奖励模型（VLM-as-a-Judge）已成为事实标准，但一个根本问题长期悬而未决：这些裁判本身到底有多可靠？作者的先导实验显示，即便是最强 VLM 裁判，在桌面端也与现有基准自带的规则验证器在约四分之一的判定上产生分歧。

现有针对智能体裁判的评估工作（如 AgentRewardBench、CUARewardBench）大多局限在单一平台，且直接复用已有基准的旧轨迹与旧验证器标签。这种做法会把「裁判判断失误」与「原始轨迹质量缺陷、指令歧义或验证器噪声」混在一起，无法真实归因。另一方面，当作者在干净的跨平台人类金标数据上评测 27 个主流 VLM 裁判后，发现了更尖锐的现实困境：几乎所有裁判都存在系统性的宽松偏差（leniency bias），极易被智能体自我宣称成功的「虚假成功（false success）」欺骗，在困难子集上整体崩盘；少数足够均衡可靠的前沿闭源模型（如 Claude-Opus-4-8、GPT-5.5）单次评估成本高昂，面对 RL 训练动辄数万至数百万次调用完全不可承受，而低价开源模型则严重落后。

面对「评测无干净标尺、可靠裁判用不起」的双重缺口，本文的切入角度是先建基础设施与人类金标基准摸清裁判失效机理，再把评测洞察直接转化为可扩展的开源数据与奖励模型训练配方。**核心 idea：搭建跨四平台的真实环境与多阶段人工金标管线构建 OSReward 评测体系，定位「重文本轻画面导致宽松偏差」的核心病灶，再利用多裁判一致性过滤构建 10 万级带推理标注的开源语料 OS-Shepherd-100K，通过 SFT + 针对虚假成功的 GRPO 强化学习训练低成本、可自部署的均衡奖励模型 OS-Shepherd。**

## 方法详解

### 整体框架
本文方法由「标准化评测基准构建」与「开源奖励模型训练」两条主线紧密衔接而成：前半部分在自建的跨平台真实环境中采集多模型轨迹并经三方人工标注与元复审，产出 OSReward 全集及其困难/细粒度视图，在统一裁判协议下对 27 个 VLM 进行诊断分析；后半部分将诊断结论落地到数据工程与训练策略中，通过多裁判一致性筛选大规模轨迹并保留推理过程形成 OS-Shepherd-100K，随后以两阶段 SFT + GRPO 将开源基座模型从极端宽松区校准到均衡对角线附近。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["四平台真实环境初始化<br/>Web / Windows / Ubuntu / Android"] --> B["跨平台真实环境与人类标注管线<br/>多模型执行 + 三方标注 + 元复审"]
    B --> C["三视图评测体系与标准化裁判协议<br/>OSReward / Hard / Multi + 统一评估"]
    C -->|暴露宽松偏差与文本依赖| D["多裁判一致性过滤构建 OS-Shepherd-100K<br/>321K 裁判实例筛出 96.6K SFT + 3.1K RL"]
    D --> E["两阶段 SFT + GRPO 去偏训练<br/>SFT 建基础能力 + GRPO 专攻虚假成功"]
    E --> F["低成本均衡奖励模型<br/>OS-Shepherd-9B / 35B-A3B"]
```

### 关键设计

**1. 跨平台真实环境与人类标注管线：消除旧轨迹混杂，建立可信人类金标**

直接复用现有基准轨迹会引入不确定的环境故障与验证器噪声，因此作者从零搭建了统一的跨平台采集基础设施。Web 端通过隔离的无头 Chromium 池在真实互联网与自托管登录镜像站上并行采集，辅以反爬节流与回溯机制；Windows 与 Ubuntu 端远超常规基准镜像，分别预装约 20 个和 30 个日常与专业应用（含 IDE、音视频编辑、3D 建模、科学计算及命令行工具），并配齐 20 类真实文件池（每类 100-500 个真实文件）与 2K/4K 分辨率切换，其中 Ubuntu 同时覆盖纯 GUI 与 GUI+CLI 动作空间；Android 端基于 AndroidWorld 扩展日常应用并预置随机化数据库、历史记录与干扰文件。

在此基础上，标注员在探索真实环境后编写约 1,500 条接地指令，经同伴交叉审核筛出约 800 条无歧义任务，交由 Claude、Gemini、Kimi、Qwen 四个模型家族的智能体执行以覆盖不同动作习惯与成败分布，并自动过滤持续反爬封锁或环境卡死等非智能体故障，保留 1,128 条有效轨迹。每条轨迹由 3 名熟悉 CUA 的计算机研究生在定制回放平台上通读全部截图、思考与动作后独立判定并写明理由（严格执行「未通过环境实际获取或验证的答案即便碰巧正确也判失败」），三方一致率达 75%（两两一致率 83.3%，Krippendorff's $\alpha=0.797$）；其余 25% 分歧样本提交两名资深复审员合议仲裁，再剔除 109 条残余质量问题轨迹，累计耗时约 800 人工小时，最终形成 1,019 条金标轨迹（440 成功 / 579 失败）。

**2. 三视图评测体系与标准化裁判协议：分层诊断宽松偏差与细粒度打分短板**

同一套 1,019 条金标轨迹被组织为三个嵌套视图以服务不同评测维度：`OSReward` 全集（43% 成功 / 57% 失败，最长可达 100 步）衡量跨平台综合判断力，其中失败轨迹还带有多标签错误归因（推理与规划错误占比高达 86%，其次为动作、感知与记忆错误）；`OSReward-Hard` 从标注员自身产生分歧的样本中经资深复审员二次核验筛出 284 条高难轨迹（纠正了 18 条初标误差），并刻意设置 30% 成功 / 70% 失败的比例，集中暴露最易骗过裁判的「虚假成功」案例；`OSReward-Multi` 则对 440 条成功轨迹追加人类细粒度评分，包括 2 档意图对齐度（0.5 与 1.0，唯一 0 分安全违规样本已剔除）和 3 档执行效率（0、0.5、1.0），同时报告依赖阈值的宏召回率（macro-recall）与阈值无关的成对排序 AUC。

为公平比较不同 VLM 本身的裁判能力而非外围脚手架，所有模型均在统一协议下运行：输入任务指令、完整逐步思考与动作文本以及末尾 $N=5$ 张带红色点击标记的截图，采用贪婪解码且不提供任务专属工具或步级监督。除二分类准确率外，论文将其拆解为成功召回率（$\mathrm{sRec}$）与失败召回率（$\mathrm{fRec}$），并以二者的均值平衡准确率 $\mathrm{BalAcc} = (\mathrm{sRec} + \mathrm{fRec}) / 2$ 作为核心诊断指标，避免在类别不平衡（尤其是 30/70 的 Hard 子集）上被极端宽松或全猜失败的模型刷高分数。

**3. 多裁判一致性过滤构建 OS-Shepherd-100K：无人工标注扩展带推理的训练语料**

单靠人工标注扩展十万级训练数据在学术预算下不可行，而第 5 节的诊断实验发现：虽然多裁判多数投票在评测时提升微弱（强裁判之间成对 Cohen's $\kappa \approx 0.71$，容易在相同难例上集体犯错），但在语料构建阶段可以主动丢弃分歧样本。基于这一洞察，作者将自建管线大规模采集的轨迹（涵盖 Web 任务池、Windows 数据飞轮、Ubuntu 生成即验证管线且约 46% 含 GUI+CLI 交互，以及 OS-Genesis 重采）与筛选后的开源 CUA 数据（OpenCUA 含 macOS、OpenMobile、ScaleCUA）汇合，形成 321,631 条跨五平台裁判实例池。

每条轨迹由多个精度匹配的强 VLM 裁判在不同截图窗口配置下（末尾 5 帧占 45.1%、首 1 帧+末 2 帧占 26.0%、末 3 帧占 18.9%、末 10 帧占 8.9% 等）独立打分，仅保留高度一致（近乎全票且最强裁判无异议）的轨迹（保留率约 85%），彻底剔除模糊中间地带。为防止混杂多种风格导致训练震荡，保留的推理文本默认取与最终标签一致的 Gemini-3.1-Pro 响应（缺失或不一致时退而取其他一致强裁判的响应），使每条样本都同时携带与标签自洽的判断推理。每条轨迹最多贡献两条样本（单二分类格式占 38.7%，先评对齐与效率再判成败的量表格式占 61.3%），并经语义向量去重（余弦相似度阈值 0.8）确认与 OSReward 零指令重叠，最终产出 96.6K SFT 样本（覆盖 70K 唯一轨迹、超 335K 截图）与 3.1K RL 样本。

**4. 两阶段 SFT + GRPO 去偏训练：以小参数模型精准打击虚假成功**

开源小模型直接充当裁判时往往落入极端宽松区（如 Qwen3.5-9B 在 OSReward-Hard 上的失败召回率仅 14.1%）。为此，作者基于 Qwen3.5-9B 与 Qwen3.5-35B-A3B 设计了分工明确的两阶段训练配方：第一阶段在 96.6K 均衡推理样本上进行 SFT，快速建立跨平台轨迹理解与格式输出能力，并初步扭转基座模型的极端宽松倾向。

SFT 之后的残余瓶颈集中在对下游 RL 最具破坏性的「虚假成功」样本——这类样本在 SFT 阶段拟合较差，但作者发现 SFT 模型在多次温度采样下已能正确识别其中不少案例。于是第二阶段从语料中专门挖掘约 3.1K 条此类可恢复难例（以贪婪解码出错、采样可对的虚假成功为主，辅以常规成功样本维持平衡），采用 GRPO 进行短程强化学习优化。该阶段不改变模型整体的基础判别上限，而是将决策工作点从宽松角落显著推向平衡对角线，以极小成功召回代价换取失败召回率的大幅跃升。

### 损失函数 / 训练策略
两阶段训练均在 32 张 NVIDIA H200 GPU 上完成，基座统一选用比 Qwen3-VL 训练更稳的 Qwen3.5 系列。SFT 阶段训练 3 个 epoch 并保留第 1 个 epoch 的最优检查点（后续性能趋于平台期）。RL 阶段基于 `verl` 与 `SGLang` 推理后端，在 2.9K 训练 / 0.2K 验证集上执行约 150 步 GRPO（约 1 轮遍历）：批大小 16，每样本在 $T=1.0$、$\text{top-}p=1.0$ 下采样 8 条 rollout，学习率 $1\times 10^{-6}$，最大提示长度 24,576 token，最大响应 512 token；训练全程冻结视觉编码器，仅更新语言主干，并对 SFT 参考策略施加系数为 $0.001$ 的低方差 token 级 KL 惩罚项（作为损失项而非揉入奖励），无熵奖励。可验证结果奖励设计简洁：格式合规且判定正确给 $1.0$，格式合规但判定错误给 $0.1$，格式违规给 $0.0$。

## 实验关键数据

### 主实验
下表汇总了 27 个参考裁判中的代表性前沿闭源模型、强开源模型以及本文 OS-Shepherd 系列在 `OSReward` 全集（1,019 条）与 `OSReward-Hard`（284 条）上的表现及全集评测成本（表 1、表 4、表 14）：

| 模型 | 开放状态 | 全集成本 ($) | Full Acc | Full sRec | Full fRec | Full BalAcc | Hard Acc | Hard sRec | Hard fRec | Hard BalAcc |
|------|----------|-------------|----------|-----------|-----------|-------------|----------|-----------|-----------|-------------|
| Claude-Opus-4-8 | 闭源 | 86.04 | **89.7** | 91.1 | 88.9 | 90.0 | **69.7** | 69.8 | 69.7 | **69.7** |
| GPT-5.5 | 闭源 | 45.44 | 89.5 | 91.8 | 87.8 | 89.8 | 67.3 | 66.3 | 67.7 | 67.0 |
| Claude-Opus-4-6 | 闭源 | — | 89.5 | 92.7 | 87.7 | **90.2** | 67.3 | 72.1 | 65.2 | 68.6 |
| Gemini-3.1-Pro | 闭源 | — | 87.9 | 90.2 | 86.2 | 88.2 | 61.6 | 61.6 | 61.6 | 61.6 |
| Gemini-3-Flash | 闭源 | 2.02 | 87.0 | 96.6 | 79.8 | 88.2 | 57.0 | 86.0 | 44.4 | 65.2 |
| GPT-5-mini | 闭源 | 2.17 | 86.1 | 93.8 | 80.2 | 87.0 | 56.3 | 79.1 | 46.5 | 62.8 |
| Kimi-K2.5 | 开源权重 | 20.37 | 85.9 | 95.5 | 79.2 | 87.3 | 54.8 | 83.7 | 42.1 | 62.9 |
| Qwen3.5-397B-A17B | 开源权重 | 7.96 | 85.8 | 95.2 | 78.6 | 86.9 | 58.5 | 91.9 | 43.9 | 67.9 |
| Qwen3.5-9B (base) | 开源权重 | 1.36 | 76.7 | 98.9 | 59.9 | 79.4 | 39.4 | 97.7 | 14.1 | 55.9 |
| **OS-Shepherd-9B (本文)** | 开源权重+数据 | **1.36** | 86.1 | 86.6 | 86.0 | 86.3 | 60.2 | 66.3 | 57.6 | 61.9 |
| Qwen3.5-35B-A3B (base) | 开源权重 | — | 82.2 | 92.4 | 74.5 | 83.5 | 51.1 | 83.7 | 36.9 | 60.3 |
| **OS-Shepherd-35B-A3B (本文)** | 开源权重+数据 | — | 85.6 | 85.0 | 86.2 | 85.6 | 62.7 | 68.6 | 60.1 | 64.3 |

在 `OSReward-Multi` 细粒度质量打分上（表 2），所有模型均显著弱于二分类判定：最强的 GPT-5.5 与 Claude-Opus-4-8 的综合宏召回率仅 63.5% 与 60.8%（AUC 为 66.7% 与 65.6%），OS-Shepherd-35B-A3B 达 56.8%（AUC 60.7%），而 OS-Shepherd-9B 为 49.0%（AUC 58.5%）。

### 消融实验
下表综合了第 5 节的输入与推理机制消融结果（相对默认末尾 5 帧 + 完整文本历史 + 贪婪解码主设置的变化）及思维模式增益（表 15）：

| 实验维度 | 配置变更 | 对二分类准确率影响 | 单条判定翻转率 / 关键现象 |
|----------|----------|--------------------|---------------------------|
| 文本历史消融 | 移除全部逐步思考与动作文本 | **平均 -7.2 pp**（Web 降幅数倍） | **22.7% 翻转**，远超任何视觉改动 |
| 文本历史消融 | 仅移除思考链（保留动作文本） | -1.8 pp | 11.6% 翻转，动作文本信号强于思考文本 |
| 视觉输入消融 | 改末 3 帧 / 首 1+末 2 帧 / 去红点 | < 0.5 pp（N=1..16 无趋势，N=5-9 最稳） | 5-7% 翻转，处于或低于采样噪声底线 |
| 解码随机性基线 | 同一输入以 $T=0.7$ 重采样 | 整体准确率基本稳定 | 6-9% 翻转，单条奖励标签存在固有波动 |
| 深度思考模式 | 开启 Thinking / 提高 Reasoning Effort | Qwen3-VL-8B **+2.83 pp**；Claude-Opus-4-6 仅 **+0.39 pp** | 增益随模型变强单调递减，前沿模型收益甚微 |
| 多裁判集成 | Top-3 多数投票 vs 池内 Oracle | 多数投票仅约 +1 pp（成本增数倍） | 强裁判间 $\kappa \approx 0.71$ 易同错；Oracle 达 99% |

### 关键发现
- **宽松偏差的根源在于「重叙事、轻画面」**：跨 27 个模型统计，过度接受（over-accept）与过度拒绝（over-reject）之比高达 3:1，接受未完成任务占全部错误的约三分之二，且是每一个模型的头号错因（占比均 $\ge 48\%$）。文本消融证实裁判高度依赖智能体自己的文字记录而非截图核验，一旦智能体在结尾自信宣称任务完成，裁判便极易放行。
- **困难子集大幅拉大差距且平台结构清晰**：在 OSReward-Hard 上所有裁判骤降 20-43 pp，均分跌至 52%，最强模型也仅 69.7%；按平台看 Windows 最难、Mobile 最易，按错因看依赖画面细节的感知错误与动作错误远比文本可见的规划错误更难捕获。
- **训练级成本优势决定实用边界**：以一次中等规模在线 RL（200 次更新 × 批大小 16 × 16 rollout = 51,200 次裁判调用）测算，Claude-Opus-4-8 需约 \$4,000、GPT-5.5 需约 \$2,300，而 OS-Shepherd-9B 按 API 等价计价仅约 \$68（降低 30-60 倍），且开源可自部署。
- **去偏能力跨基准泛化，且关键在配方而非参数量**：在完全未参与训练的 OSWorld、AndroidWorld、WebArena 三个外部基准上，OS-Shepherd-9B 均为最佳开源裁判（在 WebArena 上校准度甚至位居含闭源前沿在内的最前列），全面超越参数量大 44 倍的 Qwen3.5-397B-A17B；而将参数量放大近 4 倍的 OS-Shepherd-35B-A3B 仅在 Hard 平衡准确率上多出 2.4 pp，全集基本持平。

## 亮点与洞察
- **把评测中的「负结论」反向转化为数据工程配方**：论文发现多裁判投票因同质化错判（$\kappa \approx 0.71$）对推理期提点有限，但并未止步于此，而是抓住「训练语料可以丢弃分歧样本」这一不对称性，用多裁判+多帧数一致性过滤取代昂贵人工标注，低成本沉淀出高信噪比且带推理过程的 10 万级语料。
- **SFT 与 RL 的精准职责解耦**：SFT 负责从 96.6K 均衡数据中学会跨平台判断，而 GRPO 只在约 3.1K 条「贪婪错、采样对」的虚假成功难例上跑 150 步并冻结视觉塔，不追求虚无缥缈的上限暴涨，而是精准把模型工作点从宽松角落拉回平衡对角线，思路干净且极易迁移到其他存在系统性偏差的评判任务（如代码验证、安全审核）。
- **揭穿「单看聚合准确率」的评测幻觉**：视觉帧数微调或 $T=0.7$ 采样对全局准确率几乎无影响，却会翻转 5-9% 的单条轨迹标签；论文明确区分了「评测指标均值稳定」与「RL 单条奖励信号稳定」的差异，为后续 CUA 奖励模型设计敲响警钟。

## 局限与展望
- **细粒度质量打分依然薄弱**：在 OSReward-Multi 上，即便最强闭源模型与 OS-Shepherd 在意图对齐和效率维度的宏召回率也仅 50-60% 区间，且存在显著的阈值校准偏差（AUC 明显高于宏召回率），尚不足以直接提供可靠的过程级或效率加权奖励。
- **长程任务仅看末尾 5 帧存在固有盲区**：外部基准 OSWorld 的深度分析显示，轨迹超过 16 步后裁判准确率从 0.76 跌至 0.57、假阳性率从 0.20 升至 0.37，因为末尾数帧无法确认早期中间状态与隐藏文件变更；未来需要探索关键帧自适应检索或带环境探针的混合验证。
- **缺少实际下游 RL 策略训练闭环验证**：论文全面验证了 OS-Shepherd 的裁判精度、成本优势与跨基准迁移能力，但尚未展示直接用 OS-Shepherd-9B 驱动端到端 CUA 在线 RL 后智能体任务成功率的实际提升幅度，这是最值得补齐的下一步工作。

## 相关工作与启发
- **vs Web-Shepherd (Chae et al., 2025) & GUI-Shepherd (Chen et al., 2025a)**：这两项工作分别面向 Web 或 Mobile 单一平台训练过程奖励模型（40K/52K 语料），动作空间局限于纯 GUI；本文覆盖 Web/Desktop/Mobile 跨平台及 GUI+CLI 混合动作，且同时开源 100K 推理标注语料与去偏结果奖励模型。
- **vs CUARewardBench (Lin et al., 2025) & AgentRewardBench (Lù et al., 2025)**：前两者主要复用既有单平台基准的旧指令与旧轨迹，难以剥离轨迹与验证器噪声；OSReward 从零搭建真实初始化环境并由多模型重采轨迹、三方人工标注加元复审，还新增 Hard 诊断子集与 Multi 细粒度维度。
- **vs OS-Themis (Li et al., 2026)**：OS-Themis 同样关注跨平台 GUI 裁判，但复用既有指令且无人类金标与开源奖励模型；本文通过统一无脚手架协议隔离模型自身判别力，并给出了可直接替代高价 API 的 9B/35B 开源模型。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从评测基准、误差归因到一致性数据构建与针对性 RL 去偏形成完整闭环，虽无全新底层算法但问题定义与方案契合度极高。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 4 大平台评测 27 个模型，涵盖输入/思考/采样/集成消融及 3 个外部基准泛化验证，数据扎实详尽。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事主线清晰克制，图表信息密度高，评测洞察与模型设计环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 对 CUA 社区极具实用价值，OSReward 提供了可信标尺，OS-Shepherd-100K 与 9B 模型则大幅降低了 CUA 强化学习的奖励门槛。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] ScaleCUA: Scaling Open-Source Computer Use Agents with Cross-Platform Data](../../ICLR2026/llm_agent/scalecua_scaling_open-source_computer_use_agents_with_cross-platform_data.md)
- [\[ICLR 2027\] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments](caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments.md)
- [\[CVPR 2026\] OS-Oracle: A Comprehensive Framework for Cross-Platform GUI Critic Models](../../CVPR2026/llm_agent/os-oracle_a_comprehensive_framework_for_cross-platform_gui_critic_models.md)
- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)

</div>

<!-- RELATED:END -->
