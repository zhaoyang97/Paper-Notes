---
title: >-
  [论文解读] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary
description: >-
  [ICLR 2027][机器人][人形机器人全身控制] 本文提出大语言动作模型 Humanoid-LLA，通过构建统一的人-人形机器人离散运动词表、蒸馏词表引导的底层控制器并结合视觉增强运动思维链 SFT 与仿真物理反馈 GRPO 微调，将自由形式自然语言直接映射为物理可执行的人形机器人全身动作，在文本到人形运动基准与真机跨本体部署上均显著优于现有方法。
tags:
  - "ICLR 2027"
  - "机器人"
  - "人形机器人全身控制"
  - "大语言动作模型"
  - "统一运动词表"
  - "运动思维链"
  - "物理反馈强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary

**会议**: ICLR 2027  
**arXiv**: [2511.22963](https://arxiv.org/abs/2511.22963)  
**OpenReview**: [https://openreview.net/forum?id=MAiXYYMfGy](https://openreview.net/forum?id=MAiXYYMfGy)  
**论文**: [Project Page](https://humanoidlla.github.io/)  
**领域**: 机器人/具身智能  
**关键词**: 人形机器人全身控制, 大语言动作模型, 统一运动词表, 运动思维链, 物理反馈强化学习  
**网页版**: [https://papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/](https://papernotes.org/ICLR2027/robotics/commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni/)  

## 一句话总结
本文提出大语言动作模型 Humanoid-LLA，通过构建统一的人-人形机器人离散运动词表、蒸馏词表引导的底层控制器并结合视觉增强运动思维链 SFT 与仿真物理反馈 GRPO 微调，将自由形式自然语言直接映射为物理可执行的人形机器人全身动作，在文本到人形运动基准与真机跨本体部署上均显著优于现有方法。

## 研究背景与动机
让人形机器人直接听懂自由形式的自然语言并稳定执行全身动作，是迈向通用具身智能的关键一步。尽管大语言模型和视觉-语言-动作模型（VLA）在桌面操作任务上进展迅速，但人形机器人自由度极高且接触动力学极其敏感，微小运动学误差就会在足地接触中被放大并导致摔倒。现有文本到人形控制路线主要分为两派：一派以 OmniH2O、MDM+Retarget 为代表，先用人体文本到运动模型生成人体动作，再做运动学重定向和跟踪模仿，但人体生成器不了解机器人动力学约束，往往需要大量人工筛选；另一派以 LangWBC 为代表，将特权跟踪教师策略蒸馏到单一文本条件变分控制器中，虽然底层执行更稳，却把语义理解和运动控制硬压进同一个小容量潜空间，削弱了语言泛化能力。此外，像 RLPF 这样引入物理反馈的方法仍在人体运动空间内优化且使用保守的二值跟踪奖励，容易牺牲动作多样性。

更深层的瓶颈在于数据与物理可行性的结构性矛盾：人形机器人并不是缺少人类文本-运动语料，而是缺少在特定人形本体上物理可执行的配对轨迹。传统管线通常直接丢弃无法在目标机器人上跟踪成功的人体数据（例如 AMASS 中约 30% 的轨迹无法在 Unitree G1 上稳定执行），结果虽然保住了物理安全，却大幅萎缩了语言-动作覆盖面，让模型难以理解复杂、抽象或组合式指令。与此同时，已有方法普遍缺少大语言模型的语义拆解与推理能力，难以把高层意图自然分解为连贯的全身行为序列。

本文的切入点是把「语义对齐」与「物理落地」通过一个跨本体共享的离散接口解耦开来：利用全部人类运动语料学习丰富的语言理解与动作语义，再利用机器人可执行子集和物理仿真器把生成分布拉回真实的动力学可行流形。**核心 idea：构建统一的人-人形机器人离散运动词表，在其上蒸馏免在线重定向的词表引导底层控制器，并通过「视觉增强运动思维链 SFT + 物理反馈 GRPO」两阶段微调训练大语言动作模型 Humanoid-LLA，实现自由语言指令到高保真全身控制的端到端打通。**

## 方法详解

### 整体框架
Humanoid-LLA 将自由语言到人形全身控制的流程拆解为三个紧密衔接的阶段：第一阶段利用成对的人体与重定向人形运动数据，训练跨本体共享的离散运动词表；第二阶段基于该词表，从特权跟踪教师策略蒸馏出一个能直接吃运动 token 并输出关节目标的底层学生控制器；第三阶段以大语言模型为基座，先在全量人类文本-运动数据上做运动思维链监督微调以建立语义规划能力，再把底层控制器接入物理仿真器，在机器人可执行子集上通过 GRPO 直接接收仿真物理反馈，无需解码与在线重定向即可完成闭环物理对齐。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["成对人体与重定向<br/>人形运动数据"] --> B["统一的人-人形运动词表<br/>隐式分块 VQ-VAE + 双向跨本体重建"]
    B --> C["词表引导的动作蒸馏<br/>PPO 特权教师 -> CVAE 学生控制器"]
    B --> D["视觉增强运动思维链 SFT<br/>Qwen2.5-VL 合成 CoT + 全量人体语料训练"]
    C --> E["物理反馈 GRPO 微调<br/>仿真 rollout + 格式/分布/跟踪连续奖励"]
    D --> E
    E --> F["自由语言指令 -> 运动 token<br/>-> 真机全身执行"]
```

### 关键设计

**1. 统一的人-人形运动词表：用双向跨本体量化打通人类语料与机器人控制**

为了既能吃下大规模人类文本-运动语料、又不让离散化接口丢失全身平衡所需的精细运动学信息，作者首先将人形机器人运动规范化为以根节点为中心的统一表示，使其与常用的人体运动参数化格式对齐。随后采用带隐式分块（implicit partitioning）的双分支 VQ-VAE：人体分支与机器人分支各自编码得到潜向量后，并不靠手工按身体部位切分，而是将潜向量隐式拆分为多个子块，分别由多个子码本量化为离散 token。相比单一超大码本，这种分块量化在不爆炸词表规模的前提下显著提高了运动表征带宽。

仅仅让两条分支各自做自重建，无法保证同一个离散 token 在人体与机器人之间代表相同的运动基元。因此，作者在训练中显式加入了双向跨模态重建约束——将人体编码得到的 token 送入机器人解码器重建机器人动作，同时也将机器人编码得到的 token 送入人体解码器重建人体动作。整体目标将自重建损失、承诺损失与跨本体重建损失联合优化：

$$\mathcal{L}=\mathcal{L}_{\text{intra}}+\alpha\mathcal{L}_{\text{commit}}+\beta\mathcal{L}_{\text{cross}}$$

这一设计使相同 token 在两个本体上锁定同一运动语义，让后续的大语言模型得以在全量人类语料上学习语言对齐，而不会被人形本体的可执行过滤率卡住脖子。

**2. 词表引导的动作蒸馏：以 CVAE 学生策略消除推理期在线重定向**

有了统一运动词表后，如果推理时还要先把 token 解码为运动学轨迹再做重定向和跟踪，依然会引入延迟和运动学误差。为此，作者采用教师-学生蒸馏范式构建词表引导的底层控制器。第一步先用 PPO 训练一个全约束特权教师策略，它观测机器人本体感知（根节点线速度、角速度、关节位置、关节速度与上一帧动作）以及相对姿态形式的稠密参考目标，输出 PD 控制器的残差关节目标，实现对重定向轨迹的高保真物理跟踪。

第二步通过 DAgger 将教师策略蒸馏为基于条件变分自编码器（CVAE）的学生策略，使其仅依赖运动词表指令就能驱动全身动作。具体而言，学生策略包含词表先验网络、残差编码器与动作解码器：其目标输入由随机掩码后的教师参考状态与当前离散运动词表拼接而成，编码器以先验均值为基准预测残差潜分布。训练目标同时拉近学生动作与教师参考动作的 L2 误差，并通过 KL 散度约束残差编码器与词表先验分布保持一致：

$$\mathcal{L}_{\pi^{\text{vocab}}}=\|a^{\text{track}}_{t}-a_{t}^{\text{vocab}}\|_{2}^{2}+\lambda_{\text{KL}}\Big(p_{\mathcal{E}}(z_{t}\mid\mathbf{s}_{t},\mathbf{g}_{t}^{\text{track}})\,\big\|\,q_{\rho}(z_{t}\mid\mathbf{s}_{t},\mathbf{g}_{t}^{\text{vocab}})\Big)$$

这种设计把原本稠密的参考轨迹压缩为紧凑的 token 条件控制接口，既能在推理时直接端到端执行 LLM 生成的 token 序列，又能在强化学习微调阶段直接把 token 丢进仿真器获取真实的物理执行反馈。

**3. 视觉增强运动思维链 SFT：借助 VLM 渲染上下文实现语义与动作的准确拆解**

现有运动数据集（如 AMASS、BABEL）的原始文本标注普遍简短笼统，直接用纯文本 LLM 去把抽象指令拆成子步骤容易出现语义漂移——因为同一句宽泛描述往往对应多种合理动作。作者借鉴视觉信号对运动理解的辅助作用，将运动序列渲染为视觉画面输入 Qwen2.5-VL，让视觉-语言模型结合真实动作画面生成准确连贯的运动思维链（Motion CoT）。需要注意的是，CoT 仅用于抽象或组合式指令，原子级简单指令直接透传，避免无谓冗长。

在扩充后的大规模人类数据上，作者将运动生成建模为标准的自回归下一 token 预测任务：词表扩展纳入统一子码本中的离散符号，监督目标由 `<think>...</think>` 思维链与 `<motion>...</motion>` 真实运动 token 拼接而成。关键在于，SFT 阶段完全在全量人类文本-运动语料（约 27K 条 AMASS 序列）上进行，不要求每条训练样本都在特定人形机器人上物理可执行，从而最大化保留语言泛化与语义拆解能力。

**4. 物理反馈 GRPO 微调：以连续分布与跟踪奖励兼顾稳定性与多样性**

仅靠 SFT 学到的模型虽懂语言，但生成的 token 序列仍可能落入人形机器人的动力学不可行区域；而若采用 RLPF 式的二值跟踪成功奖励，策略又会倾向于生成保守、单调的「安全动作」以换取高通过率。为此，作者在机器人可执行子集（约占 AMASS 的 70%）上引入无独立价值网络的 GRPO 进行强化学习微调：对每条指令采样一组候选序列，直接交由词表引导控制器在物理仿真器中 rollout，利用组内归一化相对优势和带 KL 正则的裁剪代理目标更新策略。

奖励函数由格式奖励、分布奖励与跟踪奖励三部分相加构成 $r=r_{\text{format}}+r_{\text{dist}}+r_{\text{track}}$。其中格式奖励 $r_{\text{format}}$ 为二值前置门槛，要求输出严格遵循 `<think>...</think>` 接 `<motion>...</motion>` 的模板，且运动段内 token 严格按子码本循环顺序排列（`cb0 -> cb1 -> ... -> cb(N-1)` 重复出现）。分布奖励借助在物理可行人形数据集上预训练的对比运动编码器 $\phi_{\text{m}}$ 与文本编码器 $\phi_{\text{t}}$，同时约束仿真 rollout 动作 $\mathbf{m}_{\text{gen}}$ 与真实动作 $\mathbf{m}_{\text{ref}}$ 及参考文本 $\mathbf{w}_{\text{ref}}$ 的特征距离：

$$r_{\text{dist}}=\exp\!\big(-\lambda_{m}\|\phi_{\text{m}}(\mathbf{m}_{\text{gen}})-\phi_{\text{m}}(\mathbf{m}_{\text{ref}})\|_{2}\big)+\exp\!\big(-\lambda_{t}\|\phi_{\text{m}}(\mathbf{m}_{\text{gen}})-\phi_{\text{t}}(\mathbf{w}_{\text{ref}})\|_{2}\big)$$

跟踪奖励 $r_{\text{track}}=r_{\text{pos}}+r_{\text{acc}}$ 则基于仿真 rollout 给出连续的位置与加速度保真度信号。两者分工明确：分布奖励守住语义对齐与动作多样性，跟踪奖励把输出推向物理可稳态执行的流形。

### 损失函数 / 训练策略
整个系统按三阶段序贯训练：首先以联合重建损失训练隐式分块双分支 VQ-VAE，冻结后为全量数据提取统一运动 token；其次用 PPO 训练全约束教师跟踪策略（最大化折扣累积任务奖励、正则项与惩罚项），再通过 DAgger 与 CVAE 蒸馏损失训练词表引导学生策略；最后在 SFT 阶段用标准交叉熵损失在全量人类文本-运动数据上学习 CoT 与运动 token 预测，进入 GRPO 阶段后引入参考策略 KL 约束，直接以仿真 rollout 的复合奖励微调语言动作模型。

## 实验关键数据

### 主实验
实验基于带文本标注的 AMASS 数据集（约 27K 条动作捕获序列），经 `mink` 重定向与特权教师过滤后得到约 70% 的 Unitree G1 可执行子集。作者设计了兼顾生成质量与物理跟踪的统一评估协议：生成侧在物理可行人形运动空间计算 FID、Top-3 R-Precision、MM-Dist 和 Diversity；物理侧评估仿真成功率（Succ.）、平均关节位置误差 MPJPE（mm）、速度误差 $E_{\text{vel}}$（mm/frame）与加速度误差 $E_{\text{acc}}$（mm/frame$^2$）。

| 方法 | FID $\downarrow$ | R-Prec.@3 $\uparrow$ | MM-Dist $\downarrow$ | Div. $\rightarrow$ | Succ. $\uparrow$ | MPJPE $\downarrow$ | $E_{\text{vel}}$ $\downarrow$ | $E_{\text{acc}}$ $\downarrow$ |
|------|------|------|------|------|------|------|------|------|
| MDM+Retarget | 11.759 | 0.262 | 6.599 | 6.419 | - | - | - | - |
| OmniH2O | 17.159 | 0.222 | 8.021 | 5.868 | 72.2% | 73.43 | 11.78 | 10.48 |
| UH-1 | 8.682 | 0.295 | 5.896 | 6.749 | 68.8% | 121.51 | 16.59 | 14.80 |
| LangWBC* | 6.171 | 0.320 | 5.587 | 6.031 | 76.0% | - | - | - |
| RLPF | - | - | - | - | 80.0% | 140.00 | - | - |
| UniAct-T2M | 8.513 | 0.284 | 6.031 | 6.514 | 82.5% | 60.33 | 9.15 | 8.93 |
| **Humanoid-LLA (本文)** | **2.626** | **0.447** | **4.911** | **7.122** | **87.6%** | **56.43** | **8.92** | **8.74** |

### 消融实验
在相同评估协议下，作者分别移除运动思维链（w/o CoT）、移除强化学习微调仅保留 SFT（w/o RLFT），以及在 GRPO 奖励中分别去掉分布奖励（w/o $r_{\text{dist}}$）和跟踪奖励（w/o $r_{\text{track}}$）：

| 配置 | FID $\downarrow$ | R-Prec.@3 $\uparrow$ | MM-Dist $\downarrow$ | Div. $\rightarrow$ | Succ. $\uparrow$ | MPJPE $\downarrow$ | $E_{\text{vel}}$ $\downarrow$ | $E_{\text{acc}}$ $\downarrow$ | 说明 |
|------|------|------|------|------|------|------|------|------|------|
| Humanoid-LLA w/o CoT | 10.423 | 0.270 | 6.222 | 6.405 | 64.90% | 90.43 | 14.11 | 11.23 | 语义对齐与执行成功率双双崩塌 |
| Humanoid-LLA w/o RLFT | 5.132 | 0.331 | 5.443 | 6.668 | 68.64% | 78.31 | 12.12 | 10.01 | 仅 SFT 缺乏物理落地，成功率低近 19 个点 |
| Humanoid-LLA w/o $r_{\text{dist}}$ | 4.597 | 0.342 | 5.401 | 6.892 | 85.33% | 61.27 | 9.31 | 9.02 | 成功率较高但语义对齐与分布质量明显退化 |
| Humanoid-LLA w/o $r_{\text{track}}$ | **2.578** | 0.439 | 5.013 | 7.007 | 76.72% | 66.42 | 10.89 | 9.77 | FID 略优但执行成功率暴跌近 11 个点 |
| **Humanoid-LLA (完整模型)** | 2.626 | **0.447** | **4.911** | **7.122** | **87.6%** | **56.43** | **8.92** | **8.74** | 语义表达与物理稳定性达到最优平衡 |

### 关键发现
- **运动思维链对语义规划贡献最大**：去掉 CoT 后，FID 从 2.626 急剧恶化至 10.423，R-Precision 从 0.447 跌至 0.270，执行成功率也掉到 64.90%，说明面对抽象或组合指令时，显式的中间步骤拆解不仅提升语义匹配，也直接减少了不一致 token 序列导致的跌倒。
- **物理反馈 GRPO 弥补了纯监督学习的分布失配**：相比仅 SFT（w/o RLFT），加入 GRPO 后成功率从 68.64% 跃升至 87.6%，MPJPE 从 78.31 mm 降至 56.43 mm，同时 FID 从 5.132 改善至 2.626，证明仿真反馈在提升可执行性的同时改善了物理空间内的动作分布质量。
- **分布奖励与跟踪奖励呈现干净的功能解耦**：去掉 $r_{\text{dist}}$ 后成功率仍维持在 85.33%，但 FID 退化到 4.597、R-Precision 降至 0.342；反之去掉 $r_{\text{track}}$ 后 FID 甚至略降到 2.578，但成功率大跌至 76.72%。两者互补，合用才能避免「稳但呆板」或「像但易摔」的极端。
- **跨本体真机迁移有效**：作者在 Unitree G1 和 Booster T1 两款真实人形机器人上验证了简单指令与需要拆解的抽象指令，均表现出一致的语义理解与全身平衡鲁棒性。

## 亮点与洞察
- **解耦「全量人类语义学习」与「机器人子集物理对齐」的数据策略**：以往工作为了物理安全在训练伊始就过滤掉不可执行的人体数据，白白损失了语言多样性；本文用统一离散词表让 SFT 吃满 100% 人类语料，只在 RLFT 阶段用 70% 机器人可执行子集和仿真反馈塑形，是一种极具迁移价值的数据利用范式。
- **词表引导控制器打通了 LLM 与物理仿真器的闭环**：直接把离散 token 喂给蒸馏后的 CVAE 控制器进行仿真 rollout，省去了推理期和 RL 采样期的运动学解码与在线重定向开销，让基于物理反馈的策略优化变得流畅且贴近真实执行动力学。
- **用 VLM 看渲染画面来写 Motion CoT**：相比纯文本 LLM 凭空拆解动作描述，把真实动作渲染出来给 Qwen2.5-VL 当视觉上下文，能有效抑制「一文多动」带来的 CoT 幻觉，这一思路可直接迁移到具身操作或视频动作规划的推理数据合成中。
- **连续复合奖励克服二值物理反馈的多样性坍缩**：把对比嵌入空间的分布奖励和连续位置/加速度跟踪奖励结合，使 GRPO 既能把策略推向可执行流形，又不会像 RLPF 那样退化为只会做保守小动作。

## 局限与展望
- **缺乏视觉与环境交互感知**：当前 Humanoid-LLA 属于开环语言到全身运动控制，未接入外部视觉感知或场景几何约束（作者在结论中也指出需拓展至更丰富的多模态接地与长时程规划），难以直接完成避障、抓取搬运等环境交互型 loco-manipulation 任务。
- **依赖高质量动捕数据与预训练教师过滤**：词表与 SFT 仍主要建立在低噪声的 AMASS 动捕语料上，面向互联网海量无标注视频动作时的噪声鲁棒性以及跨形态差异更大机器人（如四足或异构双臂）的泛化尚未在主文中充分量化。
- **抽象指令与真机实验缺少系统定量评测**：主文正文主要给出了 AMASS 基准上的自动指标与真机定性展示，针对自由形式/未见抽象指令的人工评估、推理延迟以及真机成功率统计未在正文详细披露（部分实现与组件消融位于附录）。
- **改进方向**：未来可将视觉观测（如第一人称深度/RGB 特征）融入 LLA 上下文实现闭环重规划，并结合在线地形自适应控制器支持更长时程、带环境接触的复杂人形任务。

## 相关工作与启发
- **vs OmniH2O / MDM+Retarget**：二者依赖人体空间文本生成叠加事后重定向与跟踪，跨本体动力学失配导致跟踪失败率高且丢弃失败样本会扭曲动作分布；Humanoid-LLA 通过统一词表与词表引导控制器省去在线重定向，FID 从 17.159/11.759 降至 2.626。
- **vs LangWBC**：LangWBC 将语言语义与底层控制压缩进单一 CVAE 策略，物理执行较稳但语言泛化受限；Humanoid-LLA 保留大语言模型的推理与 CoT 拆解能力，在 R-Precision（0.447 vs 0.320）与成功率（87.6% vs 76.0%）上全面领先。
- **vs RLPF**：RLPF 同样利用物理反馈微调大语言运动模型，但其仍在人体空间优化且采用二值跟踪奖励，易导致动作保守与重定向误差；本文在统一词表下直接通过词表控制器获取连续分布与跟踪反馈，MPJPE（56.43 vs 140.00）与成功率（87.6% vs 80.0%）均大幅提升。
- **vs UniAct-T2M**：UniAct 也使用共享离散量化做多模态运动生成，但生成与物理执行相对解耦且缺乏复杂指令的 CoT 拆解与仿真闭环优化；Humanoid-LLA 在全部生成和物理指标上均优于 UniAct-T2M。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将统一跨本体运动词表、词表引导 CVAE 控制器与 VLM-CoT + 物理反馈 GRPO 有机串联，直击人形语言控制的数据与物理双重瓶颈。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖生成与物理双维度基准对比、完整模块消融及 Unitree G1 / Booster T1 跨本体真机验证，但正文对抽象指令与真机成功率缺乏定量表格。
- 写作质量: ⭐⭐⭐⭐☆ 动机阐述清晰、三阶段框架逻辑紧凑、消融分析直指要点，部分超参数与底层细节放在附录。
- 价值: ⭐⭐⭐⭐⭐ 为通用人形机器人接收自由形式自然语言指令提供了可扩展、免在线重定向且兼顾多样性与物理稳定性的清晰范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)
- [\[ICLR 2026\] From Language to Locomotion: Retargeting-free Humanoid Control via Motion Latent Guidance](../../ICLR2026/robotics/from_language_to_locomotion_retargeting-free_humanoid_control_via_motion_latent_.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2026\] UniVLA: Unified Vision-Language-Action Model](../../ICLR2026/robotics/unified_vision-language-action_model.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)

</div>

<!-- RELATED:END -->
