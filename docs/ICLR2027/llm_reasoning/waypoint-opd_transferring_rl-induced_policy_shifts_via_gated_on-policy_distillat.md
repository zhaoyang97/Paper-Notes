---
title: >-
  [论文解读] Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation
description: >-
  [ICLR 2027][Reasoning][在线策略蒸馏] 本文提出 Waypoint-OPD，利用同一教师强化学习训练过程中的中间检查点（Waypoint）衡量前后两段策略偏移在学生生成前缀上的方向一致性，以此门控端点策略偏移信号，仅增加一次冻结教师前向打分即在 Qwen3-8B/14B/30B-A3B 的数学与代码推理六个评测场景中全面超越现有在线策略蒸馏基线。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "在线策略蒸馏"
  - "策略偏移迁移"
  - "强化学习推理"
  - "时序一致性门控"
  - "弱到强泛化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation

**会议**: ICLR 2027  
**arXiv**: [2610.21601](https://arxiv.org/abs/2610.21601)  
**OpenReview**: [https://openreview.net/forum?id=ndjcK7Ozn2](https://openreview.net/forum?id=ndjcK7Ozn2)  
**代码**: [https://github.com/hhhbxloveai/WaypointOPD](https://github.com/hhhbxloveai/WaypointOPD)  
**领域**: Reasoning  
**关键词**: 在线策略蒸馏, 策略偏移迁移, 强化学习推理, 时序一致性门控, 弱到强泛化  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/](https://papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/)  

## 一句话总结
本文提出 Waypoint-OPD，利用同一教师强化学习训练过程中的中间检查点（Waypoint）衡量前后两段策略偏移在学生生成前缀上的方向一致性，以此门控端点策略偏移信号，仅增加一次冻结教师前向打分即在 Qwen3-8B/14B/30B-A3B 的数学与代码推理六个评测场景中全面超越现有在线策略蒸馏基线。

## 研究背景与动机
利用可验证奖励的强化学习（RLVR）能够显著提升大语言模型的数学与代码推理能力，但完整的在线采样、验证与优化成本高昂。如果能把一个小模型在 RL 中学到的策略改进直接迁移给其他更大或不同架构的目标模型，就能大幅复用训练开销。标准在线策略蒸馏（OPD）在学生自生成前缀上直接对齐最终教师的绝对词元分布，监督质量受限于教师自身的能力上限；为突破这一限制，Direct-OPD 与 OPD2 等近期工作转而提取 RL 前后一对教师模型的对数概率差（即端点策略偏移）作为隐式奖励，在无需模仿弱教师绝对分布的情况下完成弱到强迁移。

然而，仅靠 RL 起点（Initial）与终点（Final）两个检查点构造的端点策略偏移存在一个根本盲区：它只能看到净变化量，无法判断教师在训练过程中对局部动作的偏好究竟是持续演进还是反复摇摆。同一个非零的端点偏移，既可能来自前期与后期同向叠加的稳定改进，也可能来自前期大幅偏置后又在后期部分回撤的震荡过程。端点对方法把这两种截然不同的局部信号一视同仁地喂给学生，导致学生在自生成前缀上吸收了大量噪声或短暂过拟合产生的反向偏移。

本文的切入点在于从同一条教师 RL 训练轨迹中额外保留一个中间检查点（Waypoint），将总偏移拆分为前后两段连续偏移，并在学生当前最可能采样的局部候选词元上检验两段偏移的方向一致性。**核心 idea：不改变被迁移的中心化端点策略偏移目标，而是利用 Initial→Waypoint 与 Waypoint→Final 两段偏移在学生局部候选分布上的加权余弦一致性生成前缀级正向门控，保留持续强化的策略偏移并抑制发生反转的局部信号。**

## 方法详解

### 整体框架
Waypoint-OPD 沿用无验证器的在线策略蒸馏范式：训练期间仅更新学生策略 $\pi_\theta$，同时固定学生初始权重 $\pi_S$ 作为 KL 正则锚点，并冻结来自同一教师 RL 训练轨迹的三个检查点——RL 前的 Initial（$\pi_0$）、中间步数的 Waypoint（$\pi_m$）以及 RL 结束时的 Final（$\pi_1$）。在每个更新步，学生对训练提示词采样在线回复，在每个有效前缀处取学生概率最高的 top-$k$ 候选词元并交由三个冻结教师并行打分；随后在学生局部权重下对前后两段偏移做中心化并计算方向一致性门控，再经批次均值归一化得到稳定的候选优势系数，最后通过候选级双裁剪 PPO 代理目标与学生初始化 KL 惩罚共同更新学生。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示词输入<br/>学生策略在线采样回复"] --> B["学生局部候选提取<br/>每前缀取 Top-k 词元与归一化权重"]
    B --> C["三冻结教师打分<br/>Initial / Waypoint / Final"]
    C --> D["学生局部轨迹一致性<br/>两段偏移中心化与加权余弦计算"]
    D --> E["一致性门控与批次尺度归一化<br/>正向余弦门控与均值缩放"]
    E --> F["稠密候选目标与双裁剪 PPO<br/>候选级优势更新 + KL 锚定"]
```

### 关键设计

**1. 学生局部轨迹一致性：在学生关注的高概率候选上分辨持续演进与中途反转**

端点对数概率差 $\delta_t = \log \pi_1 - \log \pi_0$ 把整段 RL 压缩成单一向量，无法区分“两段同向推进”与“先过冲后回调”。Waypoint-OPD 在每个学生访问的前缀 $s_t$ 上，首先取学生概率最高的 $k$ 个候选词元 $\mathcal{K}_t = \operatorname{TopK}(\pi_\theta(\cdot \mid s_t), k)$（默认 $k=16$），并将学生概率在其上归一化为局部权重 $q_t(a)$。这样做一方面把计算和监督聚焦在真正会接受梯度更新的高概率动作支集上，另一方面避免低概率长尾噪声主导方向估计。

随后，三个冻结教师分别对 $\mathcal{K}_t$ 打分，构造前后两段连续偏移 $\delta_t^{(1)} = \log \pi_m - \log \pi_0$ 与 $\delta_t^{(2)} = \log \pi_1 - \log \pi_m$，二者严格满足叠加关系 $\delta_t^{(1)} + \delta_t^{(2)} = \delta_t$。由于所有候选加上同一个常数偏移不会改变相对动作偏好，却会扭曲原始向量的夹角，方法先用 $q_t$-中心化算子 $C_{q_t}[z](a) = z(a) - \mathbb{E}_{b \sim q_t}[z(b)]$ 消除动作无关的平移项，得到中心化偏移 $u_t = C_{q_t}[\delta_t^{(1)}]$、$v_t = C_{q_t}[\delta_t^{(2)}]$ 以及中心化端点偏移 $d_t = u_t + v_t$。在此基础上，以学生局部概率为权重计算两段中心化偏移的加权余弦相似度：

$$
c_t = \frac{\langle u_t, v_t \rangle_{q_t}}{\|u_t\|_{q_t} \|v_t\|_{q_t}}, \quad \langle u_t, v_t \rangle_{q_t} = \sum_{a \in \mathcal{K}_t} q_t(a)\, u_t(a)\, v_t(a)
$$

这里 Waypoint 只提供方向一致性的证据，并不作为模仿目标或课程阶段；无论中间检查点怎么变化，真正传递的中心化端点偏移 $d_t$ 始终保持不变。

**2. 一致性门控与批次尺度归一化：屏蔽反向偏移同时维持蒸馏与 KL 正则的尺度平衡**

得到加权余弦 $c_t$ 后，Waypoint-OPD 对每个前缀生成共享标量门控 $g_t = \max(0, c_t) \in [0, 1]$。当两段偏移同向（如 $u = v = d/2$）时，$c_t = 1$、$g_t = 1$，端点信号被完整保留；当后期反转了前期偏好（如 $u = 2d, v = -d$）时，虽然净偏移仍为 $d$，但 $c_t = -1$、$g_t = 0$，该前缀的端点信号被直接清零。为防止某一段偏移近乎为零导致方向估计不可靠，当 $\|u_t\|_{q_t}$ 或 $\|v_t\|_{q_t}$ 不超过阈值 $\varepsilon = 10^{-8}$ 时触发低范数回退，设 $g_t = 1$ 保留原端点信号。

单纯引入 $g_t \in [0, 1]$ 会使整批样本的平均监督幅度整体缩小，且随着训练推进学生分布漂移，平均门控值会逐渐下降（附录 G 显示前 20 步均值 0.810 降至后 20 步的 0.683），从而打破蒸馏奖励与固定 KL 惩罚系数 $\beta$ 之间的相对平衡。为此，方法在全局采样批次 $B$ 的所有有效前缀 $B_{\text{pref}}$ 上计算统一的正数缩放因子 $\kappa_B$：

$$
\kappa_B = \operatorname{clip}\!\left(\frac{\tau}{\max\!\left(|B_{\text{pref}}|^{-1}\sum_{t \in B_{\text{pref}}} g_t,\, \varepsilon_{\text{num}}\right)},\; \kappa_{\min},\; \kappa_{\max}\right)
$$

其中目标门控均值 $\tau = 0.8$，裁剪区间 $[\kappa_{\min}, \kappa_{\max}] = [0.75, 1.5]$。所有前缀共用同一个正标量 $\kappa_B$，因此严格保持了前缀间的相对权重比例和零门控位置，也不会翻转任何候选的偏好符号，同时避免批次平均信号在训练后期被过度衰减。

**3. 稠密候选目标与双裁剪 PPO：将零和候选优势安全转化为稳定策略更新**

不同于只在单条采样词元上给信号的稀疏更新，Waypoint-OPD 对每个前缀的 top-$k$ 候选集构造稠密、脱离计算图的优势系数 $A_t(a) = \operatorname{sg}[\kappa_B\, q_t(a)\, g_t\, d_t(a)]$。由于 $d_t$ 经过 $q_t$ 中心化，所有候选的系数天然满足零和性质 $\sum_{a \in \mathcal{K}_t} A_t(a) = 0$。这一性质在反向传播时会直接消去 Softmax 分母带来的公共梯度项，使词表上的局部对数几率梯度精确落在候选支集 $\mathcal{K}_t$ 内（非候选词元梯度为 0），既减少方差又防止无意中抬升或压低候选外的词元。

### 损失函数 / 训练策略
在固定采样轨迹与候选支集后，局部在线代理目标最大化稠密候选对数概率加权和，并减去学生策略相对于自身初始化 $\pi_S$ 的采样词元级 KL 散度估计：

$$
\mathcal{J}_{\text{WP}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\!\left[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[\sum_{t=1}^{T}\sum_{a \in \mathcal{K}_t} A_t(a)\log \pi_\theta(a \mid s_t)\right] - \beta\,\widehat{D}_{\text{KL}}(\pi_\theta(\cdot \mid x)\,\|\,\pi_S(\cdot \mid x))\right]
$$

实际实现采用候选级双裁剪 PPO（dual-clipped PPO）替代裸策略梯度，以限制单步策略更新幅度；在采样策略处其梯度与上述代理目标完全等价。教师端由 Qwen3-4B 在 DeepMath（约 57K 难度 $\ge 6$ 题目）和 Eurus-RL-Code（约 25K 题目）上分别用 GRPO 训练 1,200 步得到，默认取第 600 步作为 Waypoint。迁移阶段基于 verl 框架与 8 张 NVIDIA H20 训练 100 步：数学使用 DAPO-Math-17K，代码使用 Codeforces 衍生提示集，batch size 256、mini-batch 64、每题 rollout $n=1$、学习率 $10^{-6}$、$\beta = 2.5$、$k = 16$、最大回复长度 16,384；学生检查点均按 AIME 2024 验证集准确率选取。

## 实验关键数据

### 主实验
所有实验均使用同一 Qwen3-4B 教师（数学 Final 均值 56.13%，代码 Final 均值 55.37%），向三个不同规模及架构的学生模型（稠密 8B/14B 与 MoE 30B-A3B）迁移。数学报告 7 个竞赛基准的 `mean@32` 均值，代码报告 MBPP、MBPP+ 与 LiveCodeBench v4/v5/v6 共 5 项评测的 `mean@8` 均值。

| 学生模型 | 方法 | 数学 AIME24 | 数学 AIME25 | 数学 AIME26 | 数学 7 基准均值 | 代码 LCB v6 | 代码 5 基准均值 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (参考教师) | Final (Step 1200) | 65.83 | 60.00 | 60.83 | 56.13 | 37.00 | 55.37 |
| Qwen3-8B | Base | 29.17 | 20.83 | 18.33 | 26.04 | 25.21 | 41.03 |
| Qwen3-8B | OPD | 63.65 | 49.69 | 54.90 | 51.04 | 29.71 | 43.91 |
| Qwen3-8B | OPD2 | 64.48 | 48.33 | 53.96 | 51.46 | 34.00 | 51.21 |
| Qwen3-8B | Direct-OPD | 67.29 | 55.31 | 57.40 | 53.96 | 34.43 | 50.59 |
| Qwen3-8B | **Waypoint-OPD** | **68.85** | **57.92** | **60.21** | **56.14** | **35.86** | **53.25** |
| Qwen3-14B | Base | 30.00 | 27.50 | 20.00 | 27.32 | 25.14 | 47.72 |
| Qwen3-14B | OPD | 69.17 | 55.52 | 58.44 | 56.17 | 32.00 | 51.66 |
| Qwen3-14B | OPD2 | 69.48 | 46.98 | 54.38 | 52.83 | 36.93 | 55.60 |
| Qwen3-14B | Direct-OPD | 70.10 | 56.46 | 61.98 | 57.61 | 36.21 | 56.30 |
| Qwen3-14B | **Waypoint-OPD** | **70.21** | **60.52** | **63.75** | **59.20** | **38.29** | **57.82** |
| Qwen3-30B-A3B | Base | 31.67 | 22.50 | 22.50 | 28.03 | 30.93 | 50.33 |
| Qwen3-30B-A3B | OPD | 63.54 | 49.06 | 57.50 | 51.22 | 33.07 | 51.91 |
| Qwen3-30B-A3B | OPD2 | 64.90 | 51.77 | 60.42 | 52.68 | 35.43 | 55.96 |
| Qwen3-30B-A3B | Direct-OPD | 69.17 | 54.69 | 61.98 | 55.96 | 36.86 | 56.35 |
| Qwen3-30B-A3B | **Waypoint-OPD** | **70.94** | **58.44** | **63.65** | **57.85** | **38.64** | **57.54** |

在全部 6 组领域—学生组合中，Waypoint-OPD 均取得最高领域均值：数学上较最强基线 Direct-OPD 分别提升 +2.18、+1.59、+1.89 个百分点（21 项单基准对比中胜出 19 项），代码上分别提升 +2.66、+1.52、+1.19 个百分点（15 项与 Direct-OPD 对比全胜）。更值得注意的是弱到强泛化效果：14B 和 30B-A3B 学生在数学上分别反超 4B Final 教师 +3.07 和 +1.72 个百分点（14B 在全部 7 个数学基准上均高于教师），在代码上分别反超教师 +2.45 和 +2.17 个百分点。

### 消融实验
在 Qwen3-8B 数学推理上对门控机制、前缀绑定关系、批次均值归一化及 Waypoint 步数位置进行系统消融（均报告 7 基准 `mean@32` 均值）：

| 配置 | AIME24 | AIME25 | AIME26 | 7 基准均值 | 说明 |
|---|---|---|---|---|---|
| **Waypoint-OPD (Step 600)** | 68.85 | 57.92 | **60.21** | 56.14 | 完整模型（默认中间检查点） |
| No gate ($g_t = 1$) | 66.25 | 54.27 | 56.67 | 53.50 | 去掉一致性门控，均值降 2.64 点，7 基准全降 |
| Shuffled gate (批次内随机打乱) | 63.33 | 52.92 | 54.58 | 51.20 | 破坏门控与前缀对应关系，降 4.94 点，比无门控还低 2.30 点 |
| No normalization ($\kappa_B = 1$) | 68.13 | 56.46 | 58.33 | 55.22 | 去掉批次缩放降 0.92 点，但仍领先 Direct-OPD 1.26 点 |
| Direct-OPD (端点基线) | 67.29 | 55.31 | 57.40 | 53.96 | 仅用 Initial 与 Final 的端点对数概率差 |
| Waypoint @ Step 500 | 69.06 | **58.13** | 59.79 | **56.18** | 较默认仅差 +0.04 点，极不敏感 |
| Waypoint @ Step 700 | **69.27** | 57.60 | 59.79 | 56.13 | 较默认仅差 -0.01 点，极不敏感 |

### 关键发现
- **前缀精确对齐是门控有效的核心**：去掉门控掉点 2.64，而在保持门控分布与 $\kappa_B$ 完全不变的前提下仅在批次内随机重排门控（Shuffled gate），均值暴跌 4.94 点甚至显著差于无门控基线。这直接排除了“门控只是某种随机 dropout 或整体降幅正则”的解释，证明把门控精确绑定到对应前缀的时序一致性才是增益来源。
- **对 Waypoint 位置高度鲁棒且不拖慢训练**：将 Waypoint 从第 600 步移至 500 或 700 步，7 基准均值波动仅 0.05 个百分点（56.13–56.18），无需精细搜索中间检查点。此外，尽管增加了一次冻结教师前向打分，Qwen3-8B 数学 100 步总训练耗时反而从 Direct-OPD 的 8 小时 21 分缩短至 8 小时 2 分（快 3.73%），原因是 Waypoint-OPD 在 87/100 步里生成了更短的回复，且 16,384 长度截断率从 14.83% 降至 11.97%，节省的 rollout 生成时间抵消了额外打分开销。
- **训练后期门控过滤更积极且优势持续稳定**：诊断曲线显示，随着学生策略演进，平均门控 $g_t$ 从前 20 步的 0.810 降至后 20 步的 0.683，零门控前缀比例从 7.26% 升至 16.59%，说明后期更多前缀出现教师偏移反转并被自动抑制；匹配训练步数的评测曲线也表明从第 60 步起 Waypoint-OPD 在 AIME25/26 和 HMMT25N 上持续领先 Direct-OPD。

## 亮点与洞察
- **把“中间检查点”从模仿目标重新定义为一致性探测器**：以往渐进式蒸馏把中间检查点当成更易学的课程目标，而本文指出在端点偏移迁移中，中间检查点可以用来给同一端点信号做方向验真。这种“只门控、不改目标”的解耦设计既保留了完整 RL 改进幅度，又避免了弱中间教师拖累上限。
- **$q_t$-中心化一举两得的数学优雅性**：在学生局部 top-$k$ 概率下做中心化，一方面消除了与动作无关的全局对数概率漂移对余弦夹角的污染，另一方面使最终优势系数严格零和，直接消去 Softmax 公共梯度项，让更新精准聚焦于高概率候选支集。
- **可迁移的训练轨迹审计范式**：只要教师经过多步迭代优化（如 DPO/RLHF/SFT 后训练或多阶段偏好对齐），都会自然产生中间检查点；用轨迹分段余弦一致性来过滤震荡更新的思路，可以直接迁移到跨模型偏好迁移、模型合并权重选择或过程奖励去噪中。

## 局限与展望
- **方向一致不等于逻辑正确**：作者明确指出，教师前后两段偏移方向一致只是启发式筛选证据，并不能保证该局部偏好一定正确；如果教师在整条 RL 轨迹中持续强化某种系统性捷径或奖励黑客行为，时序一致性门控无法将其识别并剔除。
- **验证集与实验范围仍偏窄**：所有实验均局限在 Qwen3 单一家族（共享词表）与非思考模式（non-thinking）的 4B 教师上，且数学与代码两个领域的学生检查点都统一依据 AIME 2024 挑选（代码任务用数学验证集选点存在一定域错配风险）。
- **单中间点与扩展方向**：目前仅使用单个中间检查点（2 段拆分），且未在更广步数范围（如早期 200 步或晚期 1000 步）测试极端退化情况；未来可探索多 Waypoint 轨迹方差估计、跨词表语义级对齐，以及结合稀疏外部验证器做混合门控。

## 相关工作与启发
- **vs Direct-OPD (Feng et al., 2026)**：Direct-OPD 直接把 $\log \pi_1 - \log \pi_0$ 作为隐式奖励在学生轨迹上做策略偏移迁移；Waypoint-OPD 在其基础上引入中间检查点门控与 $q_t$-中心化批次缩放，以极低代价（甚至因回复更短而略微加速）在数学与代码 6 个设置中平均再提 1.19–2.66 个百分点。
- **vs OPD2 (Heo et al., 2026)**：OPD2 通过比较中心化教师增量与标准教师—学生优势的符号一致性来筛选单条采样词元；Waypoint-OPD 改用教师自身 RL 轨迹的内部时序一致性，并在 top-$k$ 候选集上给出连续的稠密门控，不依赖教师绝对分布与学生分布的接近程度。
- **vs RG-OPD (Akhondzadeh et al., 2026)**：RG-OPD 利用外部验证器提供的奖励优势与师生对数似然差的一致性做轨迹级门控；Waypoint-OPD 在迁移阶段完全不需要验证器调用，仅靠冻结检查点打分即可完成前缀级细粒度筛选。
- **vs Pro-KD / Progressive Distillation**：渐进式蒸馏将中间教师检查点作为分阶段模仿目标或课程；Waypoint-OPD 不模仿中间教师，始终只迁移中心化的 Initial→Final 端点偏移，中间检查点仅用于判断局部偏移是否发生反转。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 利用同一 RL 轨迹的中间检查点做局部方向一致性门控，切入点精准且数学构造干净。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖数学与代码两域、8B/14B/30B-A3B 三规模（含 MoE），消融（含随机打乱对照、步数敏感性与耗时诊断）扎实，但局限于单一模型家族。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰、公式推导克制自洽、声明边界诚实（如明确一致性不保证正确性），可读性极佳。
- 价值: ⭐⭐⭐⭐☆ 工程接入成本极低、无需额外训练或验证器，在弱到强推理迁移场景具有很强的直接复现与实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning](teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning.md)
- [\[EMNLP 2026\] Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following](../../EMNLP2026/llm_reasoning/counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constrain.md)
- [\[ICLR 2027\] Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability](nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent.md)
- [\[NeurIPS 2026\] SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning](../../NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning.md)
- [\[ACL 2026\] Think Outside the Policy: In-Context Steered Policy Optimization](../../ACL2026/llm_reasoning/think_outside_the_policy_in-context_steered_policy_optimization.md)

</div>

<!-- RELATED:END -->
