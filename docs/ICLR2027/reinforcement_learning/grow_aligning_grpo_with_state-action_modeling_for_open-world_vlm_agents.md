---
title: >-
  [论文解读] GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents
description: >-
  [ICLR 2027][强化学习][视觉语言模型智能体] 本文提出面向开放世界 VLM 智能体的强化学习框架 GROW，通过将多轮交互轨迹分解为带折扣回报的状态-动作样本并在同组 rollout 内计算相对优势，克服标准 GRPO 上下文过长与噪声累积的瓶颈，在 800 余个 Minecraft 任务及 Language Table 连续控制任务上取得 SOTA 表现。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "视觉语言模型智能体"
  - "开放世界强化学习"
  - "GRPO"
  - "状态-动作分解"
  - "Minecraft"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GROW: Aligning GRPO with State-Action Modeling for Open-World VLM Agents

**会议**: ICLR 2027  
**arXiv**: [2605.20246](https://arxiv.org/abs/2605.20246)  
**OpenReview**: [https://openreview.net/forum?id=UTxsBmHmKL](https://openreview.net/forum?id=UTxsBmHmKL)  
**领域**: 强化学习  
**关键词**: 视觉语言模型智能体, 开放世界强化学习, GRPO, 状态-动作分解, Minecraft  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/](https://papernotes.org/ICLR2027/reinforcement_learning/grow_aligning_grpo_with_state-action_modeling_for_open-world_vlm_agents/)  

## 一句话总结
本文提出面向开放世界 VLM 智能体的强化学习框架 GROW，通过将多轮交互轨迹分解为带折扣回报的状态-动作样本并在同组 rollout 内计算相对优势，克服标准 GRPO 上下文过长与噪声累积的瓶颈，在 800 余个 Minecraft 任务及 Language Table 连续控制任务上取得 SOTA 表现。

## 研究背景与动机
开放世界环境（如 Minecraft）要求视觉语言模型（VLM）智能体在长视野、多轮交互中持续解析原始视觉画面并输出底层键鼠动作。当前主流方案（如 JARVIS-VLA、Game-TARS 等）仍高度依赖基于专家轨迹的监督微调（SFT），不仅数据采集成本高昂、难以规模化，而且纯模仿学习在动态环境中的泛化与鲁棒性明显落后于强化学习（RL）方法。与此同时，群组相对策略优化（GRPO）因无需额外训练高方差的价值网络，已成为大模型后训练的重要范式。

然而，将标准 GRPO 直接迁移到开放世界多轮交互任务存在根本障碍。标准 GRPO 以「同一 prompt 下的完整轨迹」为优化单元，通过比较同组多条完整轨迹的终局奖励来计算相对优势。但在开放世界中，完成单个任务往往需要数百步交互，每步都伴随高分辨率视觉输入；若将整条轨迹拼成长上下文，token 长度会迅速突破上限，同时早期冗余或无关画面会引入大量噪声，严重破坏策略梯度估计。另一方面，开放世界智能体在实际推理时通常是按短视野状态逐步决策的（state-action modeling），这与全轨迹级的 GRPO 优化范式之间存在结构性错位。

针对这一错位，本文提出将采集到的多条 rollout 轨迹按时间步拆解为独立的「状态-动作」训练样本，并把稀疏终局奖励沿轨迹反向折扣传播，再在同一 rollout 组的所有状态-动作样本上计算相对优势。**核心 idea：用「轨迹分解 + 组内状态-动作级 GRPO 优势归一化」替代全轨迹优化，在严格控制上下文长度的同时，通过理论代理分析证明该目标等价于保留轨迹级相对偏好并叠加步级时间信用分配。**

## 方法详解

### 整体框架
GROW 采用「冷启动 SFT 初始化 → 多轮交互轨迹采集与分解 → 状态-动作级 GRPO 策略优化」的端到端训练流程。针对每个任务指令，系统并行启动 $G$ 个环境实例收集多轮交互轨迹及稀疏二值终局奖励；随后将这组轨迹拆解为短视野状态-动作样本并赋予时间折扣回报，最后在同一 rollout 组的所有样本间做均值-标准差归一化得到相对优势，使用 PPO 风格的截断代理目标更新 VLM 策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["冷启动策略初始化<br/>世界知识 + 平衡状态-动作 SFT"] --> B["并行环境 Rollout<br/>每任务启动 G 个环境采样轨迹"]
    B --> C["轨迹分解与时间折扣回报<br/>拆为单步状态-动作并反向传播奖励"]
    C --> D["状态-动作级组内优势归一化<br/>同组样本统一计算相对优势与截断更新"]
    D -->|验证与目标分解| E["代理分析保证有效性<br/>等价于轨迹偏好 + 成功轨迹步级信用分配"]
    E -->|迭代更新策略| B
```

### 关键设计

**1. 轨迹分解与时间折扣回报：将长视野多轮轨迹转化为短视野状态-动作单元**

为解决开放世界多轮交互导致的上下文爆炸与历史噪声累积问题，GROW 不再把整条轨迹当作一条长序列样本，而是对同一任务下 $G$ 个并行环境采集到的轨迹 $\{\tau_i\}_{i=1}^G$ 进行逐时间步拆解。每个状态仅保留当前观测（或极短历史帧）与任务指令，动作对应原生底层键鼠原语（推理时预测包含 4 步交互的 action chunk），使训练输入形态与开放世界实际部署时的短视野状态-动作建模完全对齐。

由于环境仅在任务结束时由内置验证器给出稀疏的二值终局奖励 $\mathcal{R}(\tau_i) \in \{0, 1\}$，直接拆解会丢失步骤与结果之间的因果关联。GROW 引入折扣因子 $\gamma \in (0, 1)$ 将终局奖励沿轨迹反向传播到每个时间步：

$$r_{i,t} = \gamma^{H_i - t} \mathcal{R}(\tau_i)$$

其中 $H_i$ 为第 $i$ 条轨迹的长度。这种分配方式让距离任务成功更近的关键决策获得更高回报，同时保持了样本的短上下文特性，使原本的轨迹组转化为状态-动作样本集合 $G_s = \{(s_{i,t}, a_{i,t}, r_{i,t})\}$。

**2. 状态-动作级组内优势归一化：在异质局部状态上保留无价值网络优化**

完成轨迹分解后，GROW 放弃了标准 GRPO 在轨迹维度求均值和标准差的做法，改为在同一个 rollout 组所生成的全部状态-动作样本集合 $G_s$ 上统一统计奖励均值 $\mu$ 与标准差 $\sigma$，计算每个状态-动作样本的相对优势：

$$A_{i,t} = \frac{r_{i,t} - \mu}{\sigma}$$

随后，策略更新采用带截断的概率比率目标（与 PPO/GRPO 形式一致，设截断参数 $\epsilon = 0.2$），对所有轨迹及其内部时间步取平均进行优化。整个过程完全沿用了 GRPO 无需额外 critic 网络的低开销优势，同时把梯度更新粒度从整条长轨迹细化到了单步视觉-动作映射，显著提升了多步控制任务中的样本利用率与训练稳定性。

**3. 代理分析保证有效性：解释异质状态分组为何仍具相对策略优化信号**

将轨迹拆解为状态-动作样本后，同组样本不再共享同一个 prompt 上下文，而是条件于各自不同的局部视觉状态 $s_{i,t}$，这在理论上偏离了标准 GRPO 的同 prompt 分组假设。为此，作者在温和假设下（同一任务的并行 rollout 长度近似为常数 $H_i \approx H$，附录 B 的步数直方图对此提供了经验支持）给出了简洁的代理分析。

令 $C_\gamma = \frac{1 - \gamma^H}{H(1 - \gamma)}$ 为轨迹内的平均时间折扣系数，$S = \frac{1}{G}\sum_{i=1}^G \mathcal{R}(\tau_i)$ 为组内平均轨迹回报，则组内样本均值可近似写成 $\mu \approx C_\gamma S$。忽略仅作正尺度缩放的标准差 $\sigma$ 与截断操作后，GROW 的优化目标可精确分解为两项之和：

$$\mathcal{J} = C_\gamma \mathcal{J}_{\mathrm{traj}} + \mathcal{J}_{\mathrm{step}}$$

其中轨迹级项 $\mathcal{J}_{\mathrm{traj}}$ 的优势因子为 $\mathcal{R}(\tau_i) - S$，完整保留了标准 GRPO 鼓励高回报轨迹、抑制失败轨迹的相对偏好；而步级项 $\mathcal{J}_{\mathrm{step}}$ 的权重为 $(\gamma^{H_i - t} - C_\gamma)\mathcal{R}(\tau_i)$，仅在成功轨迹上生效，对临近成功的后期关键步骤赋予正权重、对早期冗余步骤降低权重。这一分解从理论上说明，GROW 不仅没有破坏相对策略优化信号，反而在轨迹偏好之外自然引入了细粒度的步级信用分配。

### 损失函数 / 训练策略
GROW 的完整训练分为三个渐进阶段（以 Minecraft 为主线，基座模型为 `Qwen2-VL-7B-Instruct`）：
- **阶段一（世界知识学习）**：复用 JARVIS-VLA 的世界知识数据集（25k VQA、225k grounding、9k captioning），全参数微调，学习率 $1\times 10^{-5}$，cosine 调度，warm-up 0.1，全局 batch size 32。
- **阶段二（模仿学习冷启动）**：基于 VPT 人类轨迹构造指令标注的状态-动作数据集，过滤连续 3 帧以上的空闲帧并按 4 步组成 action chunk；由于挖石头任务占比高达 39.45%，通过下采样做分布均衡，最终形成约 3M–4M（正文 4.2 节说明使用 3M 样本，附录 C 总结处理后总计约 4M）状态-动作样本，仅更新语言模型部分，8 张 H200 训练约 3 天。
- **阶段三（多轮 RL 优化）**：基于 `verl` 框架在 8 个覆盖三类技能的训练任务（2 个具身、4 个 GUI、2 个战斗）上开展多轮 GRPO 训练，世界种子与评测集完全隔离。全参数更新，AdamW 优化器，学习率 $1\times 10^{-6}$，全局 batch size 8，组大小 $G=8$，折扣因子 $\gamma=0.995$，截断参数 $\epsilon=0.2$，共迭代 240 轮（8 张 H200 约 5 天）。
- **跨环境扩展（Language Table）**：在附录 E 中，作者用 `Qwen2.5-VL-7B-Instruct` 在 1M 真实机器人状态-动作样本上冷启动，再通过 $\mu$-law 将二维连续位移各离散为 21 个 bin（共 42 个动作 token），用相同 GROW 流程（$G=8, \gamma=0.995, \epsilon=0.2$，全局 batch size 16）训练 200 步。

## 实验关键数据

### 主实验
在 Minecraft MCU 基准的 800 余个任务上，GROW 仅使用原始 $640 \times 360$ 第一人称 RGB 像素输入，在具身、GUI 与战斗三类任务中同时刷新平均成功率（ASR）与执行步数（Steps）的 SOTA（见表 1）：

| 模型 | 参数量 | 具身 Steps ↓ | 具身 ASR (%) ↑ | GUI Steps ↓ | GUI ASR (%) ↑ | 战斗 Steps ↓ | 战斗 ASR (%) ↑ |
|------|--------|--------------|----------------|-------------|---------------|--------------|----------------|
| VPT | 248M | 377 | 6.0 ± 11.4 | 398 | 0.8 ± 3.3 | 396 | 3.6 ± 7.7 |
| STEVE-1 | 248M | 384 | 8.0 ± 17.0 | 391 | 3.2 ± 8.4 | 395 | 3.9 ± 12.0 |
| ROCKET-1 | 72B | 392 | 18.9 ± 24.3 | N/A | 0.0 | 320 | 27.9 ± 29.3 |
| JARVIS-VLA | 7B | 305 | 30.0 ± 35.4 | 339 | 25.1 ± 23.9 | 352 | 18.5 ± 22.7 |
| UI-TARS-1.5 | 7B | 290 | 42.1 ± 20.4 | 320 | 36.7 ± 17.2 | 346 | 31.0 ± 16.4 |
| OpenHA | 7B | 287 | 30.1 ± 13.9 | 314 | 32.5 ± 9.2 | 316 | 31.9 ± 13.7 |
| Game-TARS | 7B | 373 | 50.4 ± 20.7 | 406 | 39.1 ± 27.5 | 372 | 38.1 ± 4.6 |
| MAIN-VLA | 7B | 263 | 32.8 ± 15.4 | 291 | 34.4 ± 14.4 | 248 | 39.2 ± 16.2 |
| **GROW (Ours)** | **7B** | **128** | **59.6 ± 37.2** | **248** | **68.4 ± 29.0** | **172** | **49.0 ± 35.7** |

此外，在未参与 RL 训练的任务（RL-Unseen）上，GROW 相比冷启动策略同样取得大幅泛化提升：具身 ASR 由 41.9% 升至 59.2%，GUI ASR 由 21.3% 升至 68.2%，战斗 ASR 由 19.8% 升至 47.5%（RL-Trained 任务分别从 35.0%/10.0%/45.0% 提升至 90.0%/92.5%/85.0%）。在附录 E 的 Simulated Language Table 连续控制任务中，GROW 的五类任务平均成功率达 79.41%（PPO 为 65.02%，冷启动仅 0.02%–18.8%），在 `separate` 上达到 100.00%。

### 消融实验
作者在相同训练任务与相同步数预算下，对比了 PPO 基线以及不同折扣因子 $\gamma$ 对 GROW 的影响（见表 3）：

| 配置 | $\gamma$ | 具身 Steps ↓ | 具身 ASR (%) ↑ | GUI Steps ↓ | GUI ASR (%) ↑ | 战斗 Steps ↓ | 战斗 ASR (%) ↑ | 说明 |
|------|----------|--------------|----------------|-------------|---------------|--------------|----------------|------|
| PPO | 0.995 | 177 | 58.2 ± 30.3 | 580 | 43.9 ± 24.3 | 181 | 45.4 ± 32.2 | GUI 任务收敛慢且步数极长 |
| GROW | 0.90 | 142 | 42.0 ± 35.2 | 292 | 34.9 ± 34.4 | 170 | 45.1 ± 37.8 | 折扣过强导致长视野任务短视 |
| GROW | 0.95 | 122 | 59.0 ± 25.9 | 309 | 62.0 ± 20.6 | 167 | 46.6 ± 34.5 | 具身步数略短，但 GUI 掉点 6.4% |
| **GROW (Full)** | **0.995** | **128** | **59.6 ± 37.2** | **248** | **68.4 ± 29.0** | **172** | **49.0 ± 35.7** | 综合成功率与效率最优 |

### 关键发现
- **显著优于 PPO 且收敛更快**：在同等预算下，GROW 在全部三类任务上都超越 PPO，尤其在需要延迟程序性奖励的 GUI 任务中，ASR 高出 24.5 个百分点（68.4% vs 43.9%），且平均步数从 580 骤降至 248；训练曲线显示 PPO 容易长期停留在低成功率平台，而 GROW 上升更平稳迅速。
- **折扣因子 $\gamma$ 决定视野与效率权衡**：$\gamma = 0.9$ 时，长步数任务（如 GUI 合成与熔炼）早期必要步骤的信号被过度衰减，导致 GUI ASR 跌至 34.9%；适当调高至 $\gamma = 0.995$ 后，既能保留长程信用分配，又维持了高效的步数表现。
- **仅用 8 个任务即可泛化至 800+ 未见任务**：在 3 类诊断任务中，GROW 展现出基线完全不具备的涌现行为技能——例如「铁镐挖黑曜石」体现持续稳定瞄准（63.3% vs 基线 0%），「击杀视野外女巫」体现主动搜寻与目标重捕获（50.0% vs 基线 0%），「干扰项下合成蛋糕」体现抗视觉干扰的精准 GUI 操作（50.0% vs JARVIS-VLA 40.0% / 冷启动 2.0%）。

## 亮点与洞察
- **极简而切中要害的范式对齐**：论文没有在 GRPO 上堆砌复杂模块，而是直接指出「全轨迹上下文」与「短视野状态-动作控制」之间的根本冲突，通过轨迹分解与组内状态-动作归一化一步化解，工程实现可直接复用 `verl` 生态。
- **自洽的代理目标分解**：针对「拆解后样本不再共享同一 prompt」这一最容易被质疑的理论漏洞，作者用几行代数推导证明目标自然裂解为 $C_\gamma \mathcal{J}_{\mathrm{traj}} + \mathcal{J}_{\mathrm{step}}$，既保住了 GRPO 的轨迹相对偏好，又解释了为何比普通轨迹级奖励更能强化临近成功的局部动作。
- **可迁移至其他具身与 GUI 长视野场景**：这套「冷启动均衡状态-动作 SFT + 稀疏验证器反向折扣 + 组内状态-动作 GRPO」的方法不依赖 Minecraft 专属接口，作者在 Language Table 桌面机器人上通过 $\mu$-law 动作离散化即验证了跨领域有效性，同样适合桌面 OS 操作与机器人 VLA 后训练。

## 局限与展望
- **缺乏显式记忆模块**：作者明确指出当前智能体仍以短视野原子任务为主，缺少历史记忆机制；面对需要跨阶段记住先前状态的长视野复合任务（如先探索定位再回程合成），未来需引入周期性历史摘要或压缩记忆。
- **代理分析依赖等长近似与二值奖励假设**：理论推导假设同一任务的轨迹长度近似常数 $H_i \approx H$，且实验均建立在干净的内置二值环境验证器之上；在步长方差极大或缺乏自动验证器的开放场景中，优势估计的偏差与奖励获取仍是挑战。
- **未与轨迹级 GRPO / 步级基线做直接对照**：消融实验主要对比了 PPO 与不同 $\gamma$，未能给出与截断上下文版轨迹级 GRPO 或带显式状态基线（state-dependent baseline）的定量对比，也缺乏在更复杂长程任务（如 Minecraft 钻石科技树）上的评估。

## 相关工作与启发
- **vs AgentGym-RL / AGENTRL / ColorAgent**：这些多轮 GRPO 工作仍以完整轨迹或长对话作为优化样本，适合文本/短交互场景；GROW 将优化单元下沉到单步状态-动作对，避免了视觉开放世界中多轮高分辨率帧堆积导致的上下文溢出。
- **vs JARVIS-VLA / Game-TARS / MAIN-VLA**：现有 Minecraft VLM 智能体多以大规模专家轨迹 SFT 为主，容易受数据分布偏差限制且缺乏在线试错能力；GROW 在冷启动 SFT 基础上引入极少任务（仅 8 个）的在线 RL，便在 800+ 任务上将 GUI 与具身成功率推升至新高度。
- **vs 经典 PPO**：PPO 需要同步维护并拟合高方差的价值函数网络，在多模态大模型与稀疏延迟奖励下极易停滞；GROW 借助组内状态-动作相对优势省去 critic，在相同算力预算下取得了更快的收敛速度与更高的未见任务泛化率。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 GRPO 下沉到状态-动作级并给出清晰的轨迹/步级代理分解，思路简洁且直击多模态多轮 RL 痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 800+ Minecraft 任务、未见任务泛化、行为诊断以及 Language Table 跨环境验证，若能补充与截断轨迹级 GRPO 的直接对比会更完整。
- 写作质量: ⭐⭐⭐⭐☆ 动机阐述清晰，数学推导直观易懂，图表与案例分析直观展示了策略行为变化。
- 价值: ⭐⭐⭐⭐⭐ 为开放世界 VLM/VLA 智能体的低成本在线 RL 后训练提供了可直接落地的简洁范式，工程复用价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] The State of Reinforcement Finetuning for Transformer-based Agents](../../ICLR2026/reinforcement_learning/the_state_of_reinforcement_finetuning_for_transformer-based_agents.md)
- [\[ICLR 2027\] Scaling Empowered Agents](scaling_empowered_agents.md)
- [\[ICLR 2026\] R4: Nested Reasoning-Retrieval for Reward Modeling in Role-Playing Agents](../../ICLR2026/reinforcement_learning/r4_nested_reasoning-retrieval_for_reward_modeling_in_role-playing_agents.md)
- [\[CVPR 2026\] Specificity-aware Reinforcement Learning for Fine-grained Open-world Classification](../../CVPR2026/reinforcement_learning/specificity-aware_reinforcement_learning_for_fine-grained_open-world_classificat.md)
- [\[AAAI 2026\] Aligning Machiavellian Agents: Behavior Steering via Test-Time Policy Shaping](../../AAAI2026/reinforcement_learning/aligning_machiavellian_agents_behavior_steering_via_test-tim.md)

</div>

<!-- RELATED:END -->
