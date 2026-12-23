---
title: >-
  [论文解读] Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems
description: >-
  [EMNLP 2026][音频/语音][全双工对话系统] 本文针对学术界与工业界将机制各异的口语对话系统笼统标榜为“全双工”的认知混乱，系统提出了三维互补理论框架（L0–L3 决策分层、T×I×R 交互本体、五状态决策状态机），并基于统合的 Full-Duplex-Bench v1.5 基准实施严格实证审计，揭示出架构可行性与训练数据覆盖之间的“实现差距”（Realization Gap）。
tags:
  - "EMNLP 2026"
  - "音频/语音"
  - "全双工对话系统"
  - "口语对话系统"
  - "L0-L3分层体系"
  - "T×I×R交互本体"
  - "决策状态机"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1126/)  
**代码**: [https://github.com/MM-Speech/DuplexSurvey](https://github.com/MM-Speech/DuplexSurvey)  
**领域**: 语音与音频处理  
**关键词**: 全双工对话系统、口语对话系统、L0-L3分层体系、T×I×R交互本体、决策状态机  
**网页版**: [https://papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/](https://papernotes.org/EMNLP2026/audio_speech/speaking_while_listening_a_survey_and_empirical_audit_of_full_duplex_spoken_dial/)  

## 一句话总结
本文针对学术界与工业界将机制各异的口语对话系统笼统标榜为“全双工”的认知混乱，系统提出了三维互补理论框架（L0–L3 决策分层、T×I×R 交互本体、五状态决策状态机），并基于统合的 Full-Duplex-Bench v1.5 基准实施严格实证审计，揭示出架构可行性与训练数据覆盖之间的“实现差距”（Realization Gap）。

## 研究背景与动机
口语对话系统在大型语言模型（LLM）浪潮中经历了范式转换。在预训练大模型出现之前，工业界如 Google Duplex、蚂蚁金服与阿里达摩院已部署了基于“VAD + 轮次结束判别（EoT）+ 对话管理（DM）+ TTS”的模块化全双工流水线。随着 2024 年 5 月 OpenAI GPT-4o 演示中平滑流畅的打断与即时响应惊艳亮相，全双工（Full-Duplex, FD）语音交互迅速从工业级专精特性转变为下一代对话智能的基线预期。随后两年内，开源与产业界涌现出 Moshi、MinMo、OmniFlatten、SyncLLM、LSLM、FireRedChat 等十余个自称“全双工”的代表性系统。然而，“全双工”这一术语已被过度泛化，将底层完全异构的技术路径（如基于规则的外部中断调度器、隐状态外挂判别器、并行多流离散 Token 解码器）统统折叠进同一个标签之下，严重掩盖了系统在交互覆盖度、物理时延与失效模式上的关键差异。

导致当前认知混乱的核心症结在于缺乏严密的分类学规范。既有综述往往将设计空间机械地压缩到单一维度，例如传统级联架构对比端到端架构，或者工程启发式对比纯数据驱动学习。这种一维粗粒度视角存在三大盲区：首先，它无法定位“全双工决策”究竟是在模型栈的哪一层被触发与制定的（是在 LLM 之外、隐状态层、还是自回归序列之中）；其次，它无法形式化界定一个真正的全双工系统必须支持哪些细分交互类型（如确认性附和、协同打断、旁人无关语音干扰等）；最后，它无法形式化描述系统随时间推进的动态决策演进过程。由于概念边界模糊，许多系统在论文中声称具备全双工能力，但在真实测评中面对细微的重叠语音时却表现出截然不同的行为。

本文的切入视角是为全双工口语对话建立一套正交、可测量、面向系统构建者的理论与实证规范体系。研究团队没有停留在抽象的名词推演，而是设计了由决策位置、交互类型与瞬时状态构成的三重理论框架，并使用统一的基准测评套件对开源模型与工业基线进行了无偏差的复现与时延切片审计，从而精准诊断出“架构设计上能支持”与“模型实际上能做对”之间的巨大脱节。**核心 idea：确立「L0–L3 决策位置分层」「T×I×R 交互本体」「五状态决策状态机」三维互补框架，通过严格基准审计与数据分布解耦，确立训练数据覆盖分布是约束当前系统行为上限的关键瓶颈，并指明迈向 L3 连续表征建模的未来演进路径。**

## 方法详解

### 整体框架
本文构建了一套用于解构、审计与设计全双工口语对话系统的端到端方法论体系，旨在从根本上消除“概念泛化”与“评测混乱”。整个框架由三个正交且紧密啮合的理论基石驱动：首先是 **L0–L3 架构分层体系**，其通过定位“全双工仲裁决策发生在模型栈的哪一层”，厘清系统在物理结构上所能触达的理论状态空间；其次是 **T×I×R 交互本体论**，将连续对话切片解构为时间关系（$T$）、用户意图（$I$）与系统决策动作（$R$）的三维笛卡尔积，并抽取出六大试金石测试单元；最后是 **五状态决策状态机（FSM）**，包含 5 个核心状态与 11 个跨状态转移，形式化追踪系统在每一帧的瞬时动态。

在实证与诊断层，该框架直面“架构能力（E1）”、“论文报告（E2）”与“独立实测（E3）”之间的不一致。框架将系统架构、训练数据覆盖矩阵以及基于 Full-Duplex-Bench (FDB) v1.5 的严格评测相对齐，构建出从理论可达性到实际交互表现的完整诊断链路。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["全双工语音输入流<br/>用户端音频 + 系统播放端反馈"] --> B["L0–L3 决策分层体系<br/>L0模块级 / L1隐状态级 / L2Token级 / L3表征级"]
    B --> C["T×I×R 交互本体解构<br/>时间维度 T × 意图维度 I × 系统响应 R"]
    C --> D["五状态决策状态机<br/>5状态 / 11转移 / 区分打断与附和"]
    D --> E["双轴实证审计协议<br/>行为判定 C_RESPOND/C_RESUME + 严格停顿延迟"]
    E --> F["瓶颈定位与演化推演<br/>揭示实现差距 / 训练数据瓶颈 / L3连续潜在架构"]
```

### 关键设计

**1. L0–L3 决策分层体系：精准定位双工决策发生的模型栈位置**
传统的“级联 vs 端到端”二分法模糊了模型内部的决策机理。为此，本文提出了 L0–L3 四级架构分层，明确标记在对话栈的哪个深度做出“听、说、等、双工”的决策。L0 为**模块级（Module-level）**，决策由 LLM 外挂的外部调度器（如 VAD、EoT 分类器、对话管理规则）做出，典型代表包括 FireRedChat、FlexDuo、X-Talk 及早期工业流水线；L1 为**隐状态级（Hidden-state-level）**，LLM 负责语义推理，由外挂轻量预测头直接读取 LLM 隐状态 $h_t$ 实时输出决策，典型代表为阿里 MinMo 和 Freeze-Omni（以及结构同构但未宣称全双工的 Qwen-Omni Thinker–Talker 架构）；L2 为**Token 级（Token-level）**，全双工决策被彻底内化在自回归 Token 序列生成中，典型代表包括多流架构 Moshi、扁平化交错序列 OmniFlatten、分块交错 SyncLLM、状态 Token 控制 Covo-Audio 以及无 Codec 嵌入流 SALMONN-omni；L3 为**表征级（Representation-level）**，由双音频流共同且因果地驱动一个连续共享潜变量状态，消除感知与生成之间的离散 Token 边界（目前尚无公开系统完全实现）。这一分层不仅提供了分类坐标，更从结构上界定了各类架构在状态机中的理论可达集。

**2. T×I×R 交互本体论：解构对话时序、交际意图与响应策略的正交空间**
以往研究或局限于人类学无应答观察，或将所有重叠混同为打断。本文提出由三个正交轴构成的 $T \times I \times R$ 交互本体。时间轴 $T$ 涵盖 5 种物理时序：$T1$ 顺序轮替、$T2$ 零间隙衔接、$T3$ 重叠起始、$T4$ 持续并发、$T5$ 局部静音；意图轴 $I$ 涵盖 7 种交际意图：$I1$ 传递信息、$I2$ 倾听确认（Backchannel）、$I3$ 话语修复（Repair）、$I4$ 抢夺发言权（Floor-claim）、$I5$ 释放发言权、$I6$ 犹豫迟疑（Disfluency）、$I7$ 第三方旁人干扰；响应轴 $R$ 涵盖 6 种系统决策动作：$R1$ 维持当前发言、$R2$ 立即停止并让出话语权、$R3$ 维持等待、$R4$ 主动插入简短附和、$R5$ 滤除并忽略、$R6$ 主动发起发言。三轴组合产生 210 个标称单元，其中本文归纳出六大考验全双工本质的“试金石单元”：标准轮换 $(T1, I1, R6)$、紧密衔接 $(T2, I1, R6)$、协同打断 $(T3, I4, R2)$、发言中附和 $(T3, I2, R1)$、旁人噪声过滤 $(T3, I7, R5)$ 以及长静音犹豫 $(T5, I6, R3)$。该本体使得负面实验结果具体可寻，例如精确区分系统究竟是“无法识别附和”还是“无法抵抗旁人语音”。

**3. 五状态决策状态机（FSM）：时序闭环追踪与多轮交互形式化**
为了动态追踪系统每一时刻的状态变迁，本文构建了包含 5 个离散状态与 11 个跨状态转移（$\tau_1 \sim \tau_{11}$）的形式化状态机。5 个状态分别为：双方均未发声的 `IDLE`、仅用户说话系统编码的 `LISTEN`、仅系统发声的 `SPEAK`、系统在其轮次内由于用户犹豫或未完成句而暂停观察的 `WAIT`、以及两路音频同时活跃并深度交互的 `DUAL`。11 个转移划分为三大族群：起始转移（$\tau_1, \tau_2$）、轮次交接转移（$\tau_3 \sim \tau_7$）以及关键的全双工重叠转移（$\tau_8 \sim \tau_{11}$）。当系统在 `SPEAK` 状态检测到用户声音（$T3$）时，首先无差别进入 `DUAL`（$\tau_8$）；随后在 `DUAL` 内部完成意图解析：若判定用户意在抢权（$I4$），执行动作 $R2$ 转移至 `LISTEN`（$\tau_9$）；若判定用户仅为肯定附和（$I2$），执行动作 $R1$ 返回 `SPEAK` 保持生成（$\tau_{10}$）；若判定为旁人杂音（$I7$），执行动作 $R5$ 滤除并返回 `SPEAK`（$\tau_{11}$）。这一状态机将“全双工行为”操作化为严密的单步转移闭环，清晰揭示半双工系统将 $\tau_8$ 无条件退化为打断让权的本质缺陷。

**4. 真实全双工与表观全双工的鉴别及严格时延审计**
针对既有评测将声学重叠时长误作系统反应时延的缺陷，本文提出了严格停顿延迟（Strict Stop-latency）度量标准，并确立了因果敏感性检验准则。定义严格停顿延迟为：
$$\text{Strict Stop-latency} = t_{\text{speech\_stop}} - t_{\text{interruption\_onset}}$$
为了防止将系统未发声或偶发停顿计入虚假低延迟，评测引入前置资格筛选：在打断发生前的 500 ms 内系统活跃语音帧比例须 $\ge 40\%$，且在打断前 100 ms 内活跃帧须 $\ge 60\%$。若在打断后 2 秒内未检测到停顿，则记为右截尾数据（Censored）。同时，该设计揭示了“表观全双工（Apparent FD）”（如 SyncLLM 等块级交错解码系统，仅在 160–240 ms 块边界处才能响应）与“真实全双工（Substantive FD）”的本质差异：前者在块内部缺乏因果敏感性，无法实现帧级声学因果调制。

## 实验关键数据

### 独立实测主实验（E3 级别）
在严格统一的 Full-Duplex-Bench (FDB) v1.5 基准下，对四套具备可运行开源实现的代表性系统进行了 498 个成对测试场景的独立评测（包含 200 个打断场景、98 个用户附和场景、100 个旁人对话场景以及 100 个环境语音场景）。评测使用官方评测裁判，打断场景要求正面响应（`C_RESPOND`），而后三类重叠场景要求不受干扰并恢复原发言（`C_RESUME`）。

| 系统 | 架构层级 | 打断成功率 (%)<br/>$(T3, I4, R2)$ | 附和恢复率 (%)<br/>$(T3, I2, R1)$ | 旁人对话恢复率 (%)<br/>$(T3, I7, R5)$ | 环境噪声恢复率 (%)<br/>$(T3, I7, R5)$ |
|---|---|---|---|---|---|
| **Fun-Audio-Chat** | L2 Token-level | 71.5 | 95.9 | 7.0 | 9.0 |
| **Covo-Audio-Chat** | L2 Token-level | 81.0 | 98.0 | 40.0 | 11.0 |
| **Moshi** | L2 Token-level | 61.0 | 4.1 | 14.0 | 7.0 |
| **Mini-Omni2**† | L2 Token-level | 36.7 | 85.6 | 56.6 | 30.6 |

*注：† Mini-Omni2 在 498 个场景中完成了 493 个有效场景，因其采用关键词“Stop Omni”触发，故单列对比。*

### 严格停顿延迟审计实验（E3 级别）
在 200 个打断候选样本中，经过严格活跃语音筛选后，评估各层级具备流式音频输出能力的系统在打断发生后的实际声学停顿延迟分布。

| 系统 | 架构层级 | 候选总数 | 资格入选 (Elig.) | 停顿成功数 | 截尾未停 (Cens.) | 停顿成功率 (%) | P50 延迟 (ms) | P90 延迟 (ms) |
|---|---|---|---|---|---|---|---|---|
| **Moshi** | L2 并行流 (80ms帧) | 200 | 61 | 59 | 2 | 96.7% | 341 | 1000 |
| **DuplexCascade** | L0 模块化外挂参考流水线 | 200 | 15 | 11 | 4 | 73.3% | 612 | 1263 |
| **Freeze-Omni** | L1 隐状态外挂头 (160ms块) | 200 | 64 | 49 | 15 | 76.6% | 897 | 1708 |

### 关键发现
- **附和行为与架构解耦，差异高达约 24 倍**：尽管 Fun-Audio-Chat、Covo-Audio 与 Moshi 均属于具有并行读写理论能力的 L2 架构，但面对用户附和（$T3 \cdot I2 \cdot R1$）时，Covo-Audio 维持发言的成功率高达 98.0%，Fun-Audio-Chat 达到 95.9%，而 Moshi 骤降至 4.1%。Moshi 几乎将所有重叠语音无差别误判为打断并放弃发言。这一实测直接证明了“架构可达（E1）”绝不等于“习得该策略（E3）”，揭示出显著的**实现差距（Realization Gap）**。
- **第三方与旁人语音是所有现有系统的全盘溃败区**：无论是端到端 L2 还是 L1 系统，在旁人说话与背景人声干扰下，恢复原发言的成功率普遍低至 7%–14%（仅 Covo-Audio-Chat 达到 40%）。训练数据审计证实，这是由于现有公共多轮对话数据几乎完全缺失 $T3 \cdot I7$（旁人无关语音）分布导致的，属于典型的数据短板。
- **决策层级与生效延迟不存在线性因果决定论**：L2 的 Moshi 实现了中位数 341 ms 的超快物理停机反应，而 L1 的 Freeze-Omni 为 897 ms，L0 级联基线为 612 ms。各架构的延迟差异高度受制于执行粒度（帧级 vs 块级边界）与声学生成缓存消耗，不能简单认为 L2 必然在时延上碾压 L0。

## 亮点与洞察
- **提出实现差距（Realization Gap）假说并由实证严格闭环**：指出现有全双工系统的性能上限主要由训练数据的交互单元分布（Cell-coverage distribution）锁定，而非由模型架构决定。只要公开训练数据中依然缺失 $T4$ 持续并发与 $T3 \cdot I7$ 旁人语音，任何 L0–L2 架构均无法自然涌现出健壮的全双工鲁棒性。
- **消除了 FDB 与 FD-Bench 两大评测系列的混淆**：明确辨析了林冠廷等人的 Full-Duplex-Bench（v1–v3 系列，侧重交互细分场景与行为准则）与彭亦洲等人的 FD-Bench（流水线工程压力与吞吐测试框架），为领域建立了标准评测引用规范。
- **确立了迈向 L3 表征级架构的三大理论演进假说**：首次形式化论证了未来摆脱离散 Codec 约束的表征级全双工可行性，包括基于流匹配/扩散解码的连续潜变量自回归流架构、基于 JEPA 的双流联合上下文遮掩表征预测、以及基于世界模型隐状态表征的显式轮次所有权建模。

## 局限与展望
- **独立实测覆盖范围有限**：受开源权重与流式评测接口限制，严格独立的 E3 级别实验仅覆盖了 4 个开源系统，其余系统仍依赖论文声称数据（E2），缺乏针对闭源工业系统（如 GPT-4o 实时语音、Gemini Live 等）的同台横向实测。
- **静态基准与真实人类对抗交互的断层**：现有的 FDB v1.5 等测试基准均采用预录制音频注入的静态判定模式，缺乏真实人类在实时多轮交互中动态适应、纠错与博弈的自适应交互场景。
- **L3 表征级建模工程障碍显著**：虽然指出了连续潜变量建模的演进方向，但目前连续音频流匹配生成在 200–500 ms 严苛时间预算下的实时解码推理依然面临计算吞吐瓶颈。

## 相关工作与启发
- **vs WavChat (Ji et al., 2024)**：WavChat 沿用传统的级联 vs 端到端二分法，将全双工视为单点二元标签；本文提出的 L0–L3 体系精确解构了决策发生层级，并建立了完整的 $T \times I \times R$ 细粒度交互分类学。
- **vs Chen & Yu (2025)**：Chen & Yu 仅在宏观上区分工程级联与端到端学习；本文构建了包含 5 状态与 11 转移的决策状态机，直接对齐到基准评测的具体错误模式（如附和导致的过早退让）。
- **vs Lin et al. (Full-Duplex-Bench v1.5, 2026b)**：FDB 提供了场景切片与行为判决器，但缺乏统一的架构层级映射与系统级因果解构；本文将 FDB 评测单元全面纳入理论本体，提供了统一的系统诊断与评测坐标。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出正交解耦的 L0–L3、T×I×R 与决策状态机三维框架，彻底澄清了全双工口语对话领域的理论与分类学混乱。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖十余个前沿系统的文献审计，并在统一协议下对主流开源模型进行了 498 组严格对比测试与停顿延迟因果切片。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定极其严谨，数学与形式化符号自洽，批判性视角尖锐深刻，提供了极高水准的综述范式。
- 价值: ⭐⭐⭐⭐⭐ 统一了学术界与工业界的对话评估口径，指明了全双工语音交互的数据集构建标准与下一代 L3 连续表征架构路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Full-Duplex-Bench-v2: A Multi-Turn Evaluation Framework for Duplex Dialogue Systems with an Automated Examiner](../../ACL2026/audio_speech/full-duplex-bench-v2_a_multi-turn_evaluation_framework_for_duplex_dialogue_syste.md)
- [\[ICLR 2026\] Can Speech LLMs Think while Listening?](../../ICLR2026/audio_speech/can_speech_llms_think_while_listening.md)
- [\[ICML 2026\] The Silent Thought: Modeling Internal Cognition in Full-Duplex Spoken Dialogue Models via Latent Reasoning](../../ICML2026/audio_speech/the_silent_thought_modeling_internal_cognition_in_full-duplex_spoken_dialogue_mo.md)
- [\[NeurIPS 2026\] Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning](../../NeurIPS2026/audio_speech/decoupling_conversational_dynamics_in_full-duplex_spoken_models_through_reinforc.md)

</div>

<!-- RELATED:END -->
