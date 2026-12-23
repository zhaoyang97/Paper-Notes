---
title: >-
  [论文解读] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment
description: >-
  [ICLR 2027][机器人][视觉语言动作模型] 针对异步执行视觉语言动作模型（VLA）时因非马尔可夫人类演示导致的动作分布坍缩与反应性丧失问题，本文提出递归流场蒸馏（RFD）与提议-裁决（Propose–Resolve）两阶段分布对齐框架，在 LIBERO 上追平同步 VLA 成功率，并在 RoboMimic 上保留约 80% 的原始性能（较现有异步方法高约 30 个百分点）。
tags:
  - "ICLR 2027"
  - "机器人"
  - "视觉语言动作模型"
  - "异步实时控制"
  - "流匹配蒸馏"
  - "动作分块"
  - "分布对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment

**会议**: ICLR 2027  
**arXiv**: [2609.36540](https://arxiv.org/abs/2609.36540)  
**OpenReview**: [https://openreview.net/forum?id=yfkWCScRbj](https://openreview.net/forum?id=yfkWCScRbj)  
**领域**: 机器人/具身智能  
**关键词**: 视觉语言动作模型, 异步实时控制, 流匹配蒸馏, 动作分块, 分布对齐  
**网页版**: [https://papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/](https://papernotes.org/ICLR2027/robotics/reactive_real-time_flow_policies_via_asynchronous_distribution_alignment/)  

## 一句话总结
针对异步执行视觉语言动作模型（VLA）时因非马尔可夫人类演示导致的动作分布坍缩与反应性丧失问题，本文提出递归流场蒸馏（RFD）与提议-裁决（Propose–Resolve）两阶段分布对齐框架，在 LIBERO 上追平同步 VLA 成功率，并在 RoboMimic 上保留约 80% 的原始性能（较现有异步方法高约 30 个百分点）。

## 研究背景与动机
通用机器人策略——尤其是基于流匹配的视觉语言动作模型（VLA）——在跨任务泛化上取得了显著进展，但大模型的推理延迟与机器人高频实时控制需求之间存在尖锐冲突。动作分块（action chunking）通过一次预测多步动作缓解了频率失配，但在同步执行下，机器人在相邻动作块切换时仍必须停顿等待下一次推理完成。为了消除停顿，Real-Time Chunking（RTC）、TT-RTC 和 PAINT 等异步执行方法在当前动作块尚未执行完毕时，就提前基于旧观测和已承诺的动作前缀开始生成下一段动作续段，使推理与执行重叠。

然而，这种提前生成引入了一个此前未被从分布层面揭示的根本失配。作者在理论上证明，即使环境动力学完全确定且状态完全可观测，只要人类演示数据具有非马尔可夫性（即后续动作不仅取决于交接时刻的状态，还隐含依赖此前如何到达该状态的历史信息），以旧观测和已承诺前缀为条件的传统异步续段学习（如 TT-RTC）所逼近的条件分布，就会与在交接时刻直接查询 VLA 所得的动作分布产生本质偏差，其期望 KL 散度恰好等于给定交接观测下续段与历史上下文的条件互信息。在实践中，这会导致 RTC、TT-RTC 等方法只覆盖原始 VLA 动作支撑集的一小部分，从而丧失应对环境变化所需的反应性。

本文的目标是在不引入交接时刻同步流生成延迟的前提下，将异步产出的动作分布重新对齐到交接时刻的原始 VLA 分布。切入角度在于利用「生成昂贵、评估廉价」的计算不对称性，把耗时的多模态动作生成前移到执行前缀的异步窗口内，而把针对最新观测的反应性决策压缩成一次毫秒级筛选。**核心 idea：先通过递归流场蒸馏（RFD）用冻结 VLA 在交接时刻的流速度场监督异步策略，使其在交接前生成覆盖未来 VLA 支撑集的宽广候选动作分布；再通过提议-裁决（Propose–Resolve）在最新观测到达后，用轻量级对角高斯裁决器对预先生成的候选续段做似然排序并即时选出最优执行方案。**

## 方法详解

### 整体框架
在异步控制协议中，系统提前 $d$ 个控制步在历史观测 $o^-$ 处启动推理，此时接下来的 $d$ 步动作已由上一轮计划固定为已承诺前缀 $P$，需要生成交接时刻观测 $o^+$ 之后的 $s$ 步执行续段 $U$。本文以冻结的流匹配 VLA 策略 $\pi_{\mathrm{VLA}}$ 为参考分布，将异步控制拆分为「训练期分布拓宽」与「推理期实时筛选」两个互补环节：先用 RFD 训练异步提议策略 $\pi_{\mathrm{RFD}}$，再在运行期借助 Propose–Resolve 与轻量级对角高斯裁决器完成实时交接。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["历史观测 o⁻ + 已承诺前缀 P"] --> B["递归流场蒸馏（RFD）<br/>用冻结 VLA 在 o⁺ 的速度场监督训练"]
    B --> C["提议-裁决机制（Propose–Resolve）<br/>前缀执行期内异步生成 K 个候选续段"]
    D["交接时刻实时观测 o⁺"] --> E["轻量级对角高斯裁决器<br/>估计 VLA 条件均值方差并打分"]
    C --> E
    E -->|选取最高对数似然候选| F["立即执行最优续段 U*"]
```

### 关键设计

**1. 递归流场蒸馏（RFD）：消除非马尔可夫演示导致的异步分布坍缩**

传统训练期异步方法（如 TT-RTC）直接用演示轨迹中记录的续段监督 $(o^-, P) \to U_{\mathcal{D}}$。根据本文命题 1，在完全可观测的确定性动力学 $O^+ = f(O^-, P)$ 下，传统续段目标与同步 VLA 目标的期望 KL 散度满足：

$$\mathbb{E}_{O^-, P}\!\left[D_{\mathrm{KL}}\!\left(p_{\mathcal{D}}(U \mid O^-, P) \,\|\, p_{\mathcal{D}}(U \mid O^+)\right)\right] = I_{\mathcal{D}}(U; O^-, P \mid O^+)$$

由于人类机器人演示普遍存在历史依赖（非马尔可夫），$I_{\mathcal{D}}(U; O^-, P \mid O^+) > 0$，直接拟合演示续段会让异步策略锁定在历史对应的狭窄模态里。RFD 改变学习目标：保留异步输入 $(o^-, P)$，但放弃演示续段标签，转而让冻结的原始 VLA 在交接观测 $o^+$ 处提供流场监督。具体而言，从冻结 VLA 采样完整 $H$ 步教师动作块 $B_V \sim \pi_{\mathrm{VLA}}(\cdot \mid o^+)$，与高斯噪声 $\epsilon$ 在随机流时间 $\tau$ 线性插值构造中间状态 $z_\tau = \tau \epsilon + (1-\tau) B_V$，再将其前 $H-d$ 步拼接到已承诺前缀后得到异步状态 $\bar{z}_\tau = [P; z_{\tau, 0:H-d}]$，并对齐学生与教师的速度场：

$$\mathcal{L}_{\mathrm{RFD}} = \mathbb{E}_{B_V, \epsilon, \tau}\!\left[\operatorname{MSE}\!\left(v_{\mathrm{RFD}}(\bar{z}_\tau, \tau \mid o^-)_{d:H},\, v_{\mathrm{VLA}}(z_\tau, \tau \mid o^+)_{0:H-d}\right)\right]$$

作者在命题 2 中证明，该目标的总体最优分布恰好是未来 VLA 分布关于可能交接观测的边缘化期望 $\pi_{\mathrm{RFD}}^\star(\cdot \mid o^-, P) = \mathbb{E}_{O^+ \sim p_{\mathcal{D}}(\cdot \mid o^-, P)}[\pi_{\mathrm{VLA}}(\cdot \mid O^+)]$。当动力学确定时，它能无损恢复交接时刻的完整 VLA 分布；当交接观测存在不确定性时，它会主动覆盖所有可能到达的 $O^+$ 对应的 VLA 动作，形成高召回率的宽广提议分布。相较于仅用教师采样端点监督（Teacher-Sample Supervision），直接蒸馏条件均值速度场大幅降低了目标方差，在有限样本和步数下能更完整地恢复教师支撑集。

**2. 提议-裁决机制（Propose–Resolve）：利用生成与评估的计算不对称性实现实时反应**

当 $(o^-, P)$ 无法唯一确定交接时刻的 $o^+$ 时，RFD 学到的边缘化提议分布虽然召回率高，但必然包含一部分不适配实际到达观测 $o^+$ 的动作（表现为精度低于召回率）。如果在交接时刻重新调用 VLA 生成动作，又会退回同步等待。Propose–Resolve 将两件事解耦：在执行已承诺前缀 $P$ 的 $d$ 步异步窗口内，调用 $\pi_{\mathrm{RFD}}(\cdot \mid o^-, P)$ 共享同一份观测编码上下文，并行生成 $K$ 条候选续段 $U^{1:K}$；一旦交接时刻的真实观测 $o^+$ 抵达，只需从中挑出在交接时刻 VLA 分布下似然最高的候选：

$$k^\star = \arg\max_{k \in \{1, \ldots, K\}} \pi_{\mathrm{VLA}}(U^k \mid o^+)$$

这样昂贵的迭代流积分完全隐藏在后台异步窗口中，而控制关键路径上仅保留一次极快的候选打分，既消除了停顿，又恢复了对最新观测 $o^+$ 的闭环反应性。

**3. 轻量级对角高斯裁决器：低延迟近似 VLA 似然且不破坏多模态结构**

由于流策略的精确对数似然无法在单控制步内实时计算，本文训练了一个轻量级条件密度近似器 $\hat{\pi}_\phi(U \mid o^+) = \mathcal{N}(U; \mu_\phi(o^+), \operatorname{diag}\sigma_\phi^2(o^+))$ 来替代上式中的 $\pi_{\mathrm{VLA}}$。训练时对每个观测 $o^+$ 从冻结 VLA 抽取 $M=32$ 条续段，统计逐坐标经验均值与标准差作为回归目标，用三层 MLP 从冻结的 VLA 动作专家特征中直接预测均值与对数标准差。

用单峰对角高斯去近似多模态 VLA 看似有风险，但在「裁决而非生成」的分工下并不会继承传统单峰策略平均化动作的致命缺陷：裁决器只对 RFD 已经生成好的结构化候选做排序，绝不合成均值动作。附录 C 的理论分析进一步表明，最大化该对角高斯似然等价于最小化候选与随机教师样本之间的方差归一化期望平方误差——对于各模态共同遵守的低方差关键坐标，任何偏离都会受到重罚，从而有效筛掉与当前 $o^+$ 冲突的候选。在 RTX 4090 上，对 $K=32$ 条候选完成特征提取与批量打分平均仅需 12.0 ms（p99 为 12.3 ms），远低于 20 Hz 控制的 50 ms 单步周期。

### 损失函数 / 训练策略
- **基础 VLA 与数据准备**：在 RoboMimic（Square、Transport、ToolHang）上基于 `lerobot/smolvla_base` 冻结视觉语言主干、微调动作专家与投影层 60k 步；在 LIBERO 上直接使用官方发布的 `HuggingFaceVLA/smolvla_libero` 检查点。为每个记录观测预先从冻结 VLA 采样 8 条续段用于 RFD 训练，并采样 $M=32$ 条续段计算裁决器回归目标。
- **RFD 优化**：使用 AdamW（$\beta_1=0.9, \beta_2=0.95$，权重衰减 $10^{-10}$，梯度裁剪 10，余弦退火加 1,000 步 warmup，终值学习率 $2.5 \times 10^{-6}$），通过公式 $\mathcal{L}_{\mathrm{RFD}}$ 微调异步策略，动作块长度 $H=50$，推理使用 10 步欧拉积分。
- **裁决器架构与优化**：3 层 MLP（隐藏维度 754、512、256，每层接 LayerNorm 与 GELU，无 dropout），双线性头分别输出执行续段的均值与对数标准差；使用 Smooth-L1 损失与 AdamW（权重衰减 $10^{-4}$，梯度裁剪 5，500 步 warmup）训练，按验证集逐坐标负对数似然最小原则挑选检查点（RoboMimic 上 Square/Transport/ToolHang 分别选 225k/140k/70k 步，LIBERO 选 4.5k 步）。

## 实验关键数据

### 主实验
实验在 SmolVLA 上覆盖 RoboMimic（3 项任务共 400 轮评测，$s=10, d \in \{5,\dots,10\}$）与 LIBERO（40 项任务共 2,000 轮评测，$s=25, d \in \{5,10,15,20\}$）。在分布对齐评估（表 1，基于 5-NN 球支撑集估计，ToolHang $d=10$ 单交接点）中，RFD 的原始召回率达到 86.1%，基本追平 VLA 自身 85.6% 的自覆盖率，而 RTC 与 TT-RTC 分别仅为 0.0% 与 14.1%。在闭环执行成功率方面，完整方法 RFD+PR（$K=32$）在 LIBERO 上平均成功率追平同步 VLA，在 RoboMimic 上保留了原始同步 VLA 约 80% 的成功率，比现有异步基线（RTC、TT-RTC、PAINT）高出约 30 个百分点。

| 方法 | ToolHang 单点原始精度 (%) | ToolHang 单点原始召回 (%) | 闭环实时执行表现（论文汇总） |
|------|---------------------------|---------------------------|------------------------------|
| RTC | 99.9 | 0.0 | 随延迟增加迅速退化，RoboMimic 上显著落后 |
| TT-RTC | 87.1 | 14.1 | 支撑覆盖狭窄，RoboMimic 明显低于 RFD+PR |
| PAINT | — | — | 需 30 次流评估/候选，闭环性能同样随延迟下降 |
| **RFD + PR ($K=32$, 本文)** | **60.6**（仅 RFD） | **86.1**（仅 RFD） | LIBERO 追平同步 VLA；RoboMimic 保留约 80%（较基线 +30 pp） |
| VLA（同步参考 / 自覆盖） | 85.6 | 85.6 | 同步上界（需在交接点停顿等待推理） |

### 消融实验
在 $d=10$ 下的组件消融验证了「宽提议（RFD）」与「实时裁决（PR）」的协同作用：在 RoboMimic 上，加入 PR（$K=1 \to 32$）仅给 RTC 带来 +3.0 个百分点的提升，却给 RFD 带来 **+17.2 个百分点**的跃升；而在 LIBERO 上，PR 甚至能让 RTC 提升 +13.1 个百分点，且四种提议器在加 PR 后表现趋于接近。下表同时给出 RTX 4090 上 SmolVLA（BF16，双 $512 \times 512$ 相机，$H=50$，10 步流积分）的耗时拆解，表明提议与裁决满足实时预算。

| 候选数 $K$ | 异步提议耗时 mean / p99 (ms) | 交接裁决耗时 mean / p99 (ms) | 合计均值 (ms) | 说明 |
|------------|------------------------------|------------------------------|---------------|------|
| $K=1$ | 27.0 / 27.6 | 0.0 / 0.0 | 27.0 | 无裁决；RFD 在 RoboMimic 最强，LIBERO 与 TT-RTC 相近 |
| $K=8$ | 39.8 / 40.4 | 12.0 / 12.4 | 51.8 | 提议共享观测编码，增幅平缓 |
| $K=16$ | 56.5 / 57.1 | 12.0 / 12.5 | 68.6 | 裁决耗时与 $K$ 基本无关 |
| **$K=32$** | **90.8 / 91.4** | **12.0 / 12.3** | **102.8** | 提议重叠于前缀执行，裁决 p99 远低于 50 ms 控制周期 |

### 关键发现
- **提议广度决定裁决上限，但收益依赖任务特性**：在需要强闭环纠偏的 RoboMimic 上，RTC 候选过于集中，即便加 PR 也只涨 3.0 个百分点，必须依靠 RFD 提供宽广候选池才能获得 17.2 个百分点的提升；而在动作连贯性更占优的 LIBERO 上，不同提议分布经 PR 筛选后表现相近，说明「保持先前计划连贯性」与「依据当前观测更新行为」之间存在任务相关的权衡。
- **流场蒸馏显著优于教师样本监督**：尽管命题 2 附录证明 RFD 与教师样本监督（TSS）在总体极限下共享同一最优解，但实测在 $K \in \{1,8,16\}$ 采样预算下 TSS 均无法像 RFD 那样近乎完全恢复 VLA 支撑集，证明直接对齐速度场的方差缩减效应至关重要。
- **分布外 rollout 状态下的泛化瓶颈**：在 RoboMimic 的在线 rollout 状态上，RFD 的平均召回率降至 0.48，逐任务分析表明掉点主要集中在 Square 任务——随着延迟 $d$ 增大，进入训练未见的 rollout 状态后预测未来 VLA 分布的难度急剧上升，而 ToolHang 和 Transport 保持得相对稳健。

## 亮点与洞察
- **用条件互信息一针见血地刻画异步失配**：作者没有停留在「延迟导致观测过期」的直觉，而是证明即便动力学完全确定，非马尔可夫演示本身就会造成 $I_{\mathcal{D}}(U; O^-, P \mid O^+)$ 的不可消除分布偏移，精准解释了为什么 TT-RTC 和 RTC 在离线支撑集上召回率极低。
- **生成与筛选分离的计算不对称设计**：将多模态流积分放在执行窗口内异步批量完成，而把交接时刻的反应性转化为对角高斯似然排序，既规避了单峰模型直接回归动作时的模态平均坍缩，又把控制关键路径延迟压到 12 ms。
- **思路可迁移至更广泛的延迟受限生成控制**：这种「后台蒸馏边缘化提议分布 + 实时轻量级似然裁决」框架不局限于 SmolVLA，可直接迁移到自动驾驶轨迹规划、灵巧手高频操作乃至存在网络通信延迟的云边协同具身控制中。

## 局限与展望
- **裁决器仍耦合于冻结 VLA 主干特征**：虽然裁决避开了迭代流去噪，但在 $o^+$ 到达后仍需运行一次冻结 VLA 的特征前向，其延迟下限受限于底层大模型架构；未来用独立轻量级状态编码器替代 VLA 特征提取，有望支撑更高控制频率与更大规模 VLA。
- **对角高斯近似存在中间模态误选风险**：附录 C 指出，对角高斯忽略动作维度与时间步之间的相关性；虽然它不会凭空合成均值动作，但如果候选池本身恰好包含落在两模态之间的低密度不良候选，单峰高斯可能会给该中间候选打出高于真实模态中心的高分。引入更富表达力的轻量条件密度模型（如混合高斯或能量头）是直接的改进方向。
- **分布外 rollout 泛化与离线实验局限**：当前实验仅在仿真基准（RoboMimic、LIBERO）和单一小规模流策略（SmolVLA）上验证，尚未给出真机高频控制评测，且 Square 任务在大延迟 OOD 状态下的召回率骤降暴露出仅靠离线演示轨迹做 RFD 蒸馏的覆盖局限，后续可结合在线 DAgger 式交互数据补齐 rollout 分布。

## 相关工作与启发
- **vs RTC / TT-RTC / PAINT**：RTC 通过推理期梯度引导约束前缀一致性，PAINT 通过反演重绘生成兼容续段，TT-RTC 在训练期条件于前缀拟合演示续段，三者本质上都受限于历史演示分布或单次窄采样；本文通过 RFD 显式对齐未来交接时刻的 VLA 分布，并用 PR 接入实时观测做筛选，在强反应性任务上优势显著，代价是需额外训练 RFD 与裁决器并付出约 12 ms 的交接开销。
- **vs 一步蒸馏策略（Consistency Policy / One-Step Diffusion / SnapFlow）**：传统策略蒸馏在同一观测时刻将多步去噪压缩为少步或一步以降低单次延迟；RFD 则是跨时间步蒸馏，把未来交接时刻 $o^+$ 的教师流场迁移到更早时刻 $(o^-, P)$ 的异步学生策略中，二者在工程上可正交叠加。
- **vs 未来状态预测 / 在线修正类异步方法（VLASH / FutureRTC / $\pi R^2$ / DREAM-Chunk）**：这类工作侧重显式预测未来视觉状态、在去噪中途注入新状态或事后修正动作块；本文从分布对齐的视角切入，将「提前准备哪些未来」与「观测到达后如何择优」解耦，提供了互补且理论清晰的框架。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从非马尔可夫演示的条件互信息视角揭示异步分布失配，并提出跨时间步流场蒸馏与提议-裁决框架，切入点清晰且有理论支撑。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖分布支撑精度/召回、闭环多延迟成功率、组件消融与精确延迟拆解，若补充真机与更大 VLA 验证会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 问题形式化、命题证明与直觉解释层层递进，附录对单峰裁决器在多模态下的成败边界分析尤为坦诚透彻。
- 价值: ⭐⭐⭐⭐☆ 为大模型 VLA 的实时异步部署提供了一套可插拔、低延迟且兼顾反应性的通用范式，对具身控制工程落地具有较高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Revisiting Open-Loop Execution in Robotics: Toward Reactive, Higher-Performing Policies](revisiting_open-loop_execution_in_robotics_toward_reactive_higher-performing_pol.md)
- [\[ICLR 2027\] Uncertainty Quantification for Flow-Based Generalist Robot Policies](uncertainty_quantification_for_flow-based_generalist_robot_policies.md)
- [\[ICLR 2027\] OpenViTac: Learning and Benchmarking Visuo-Tactile Policies in a Unified Sim-and-Real Framework](openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-.md)
- [\[ICLR 2027\] Manifold-Stable Flow Matching](manifold-stable_flow_matching.md)
- [\[ICLR 2026\] Real-Time Robot Execution with Masked Action Chunking](../../ICLR2026/robotics/real-time_robot_execution_with_masked_action_chunking.md)

</div>

<!-- RELATED:END -->
