---
title: >-
  [论文解读] Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds
description: >-
  [ICLR 2027][机器人][具身导航] 本文提出面向动态演化环境的具身导航智能体 EvolvingNav 与评测基准 EvoWorld-Bench，将基于 4D 历史观测的持久性-迁移概率信念与事件驱动的到达时刻滤波重规划相结合，在 EvoWorld-Bench 上将首次检查成功率从 45.33% 提升至 61.32%，搜索成功率提升至 86.18%，并在四足/轮足真机实验中显著缩短搜索路径与检查次数。
tags:
  - "ICLR 2027"
  - "机器人"
  - "具身导航"
  - "4D 时空记忆"
  - "预测性信念"
  - "演化世界"
  - "贝叶斯滤波"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds

**会议**: ICLR 2027  
**arXiv**: [2609.39166](https://arxiv.org/abs/2609.39166)  
**OpenReview**: [https://openreview.net/forum?id=6P6jv40NjZ](https://openreview.net/forum?id=6P6jv40NjZ)  
**代码**: [https://github.com/ZJU4EmbodiedAI/EvolvingNav](https://github.com/ZJU4EmbodiedAI/EvolvingNav)  
**领域**: 机器人  
**关键词**: 具身导航, 4D 时空记忆, 预测性信念, 演化世界, 贝叶斯滤波  
**网页版**: [https://papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/](https://papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/)  

## 一句话总结
本文提出面向动态演化环境的具身导航智能体 EvolvingNav 与评测基准 EvoWorld-Bench，将基于 4D 历史观测的持久性-迁移概率信念与事件驱动的到达时刻滤波重规划相结合，在 EvoWorld-Bench 上将首次检查成功率从 45.33% 提升至 61.32%，搜索成功率提升至 86.18%，并在四足/轮足真机实验中显著缩短搜索路径与检查次数。

## 研究背景与动机
长期在熟悉环境中工作的具身智能体可以借助持久空间记忆（如 ConceptGraphs、DynaMem 等 3D 场景图与动态记忆）复用历史观测来加速导航。然而，真实家庭与办公环境中存在大量不可观测的人类活动：药盒可能几小时前还在床头柜，查询时已经被放回储物柜，甚至在机器人赶往目标的途中再次被移动。在这种部分可观测的动态世界里，直接迷信“上次看到的位置”会把机器人引向过时地点，而完全丢弃记忆重新探索又会造成巨大的路径开销。

这一问题的核心矛盾在于，历史观测只是过去状态的稀疏且不规则采样，而导航决策必须针对“机器人真正抵达各候选地点时的未来状态”做出判断。现有预测性导航方法（如 PredictiveGraphs、SGM+NEP、FlowMaps）虽然开始建模物体转移或排序候选点，但通常难以在同一闭环中同时处理三个现实挑战：一是不同候选点路程不同，到达时刻的目标分布本就不同；二是当机器人扑空时，视野遮挡导致的漏检与空无一物的清晰确认意义截然不同，粗暴剔除候选点会带来不可逆的误杀；三是若环境在执行期间持续演化，先前查过的空位置在一段时间后可能重新变得合理，且目标还可能落在已知候选集合之外。

本文针对“演化世界导航（Evolving-World Navigation）”设定，提出将记忆从静态查表升级为可随时间演进、可被视觉证据软更新的概率状态估计。**核心 idea：利用带时间戳的 4D 历史构建区分“原地停留、已知候选迁移与未知区域”的结构化概率信念，并在导航过程中通过事件驱动的“预测-观测-重规划”滤波器，按各候选点的预计到达时间推进信念、用可见性校准的负证据软更新后验并支持候选点动态重开。**

## 方法详解

### 整体框架
EvolvingNav 接收目标描述、带时间戳的历史 RGB-D 观测序列 $\mathcal{H}_{\leq t_q}$ 与候选位置集合 $\mathcal{C}_o$，输出一系列高层导航、检查与探索动作，直至在有效视角下视觉确认目标。整个系统由底层因果 4D 记忆、预测性信念模型 P4D-Nav、事件驱动滤波器以及一个冻结的零样本 VLM 控制器协同组成：查询发起时先从历史中构造初始概率信念，随后在每个决策周期中分别预测各候选点到达时刻的目标概率并选择效用最高的动作，在执行短动作片段后推进当前时刻信念、融入新覆盖表面的 RGB-D 观测证据并动态重规划。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["输入：目标 + 历史 RGB-D<br/>+ 候选位置集合"] --> M1["因果 4D 记忆与连续时间编码<br/>版本化增量 + CTTransformer"]
    M1 --> M2["持久性-迁移结构化信念<br/>停留概率 + 迁移指针 + unknown"]
    M2 --> M3["事件驱动的到达时刻预测与重规划<br/>按 ETA 前推信念并选动作"]
    M3 -->|执行短动作片段获取新 RGB-D| M4["可见性校准的负证据更新与动态重开<br/>增量表面覆盖 + 软贝叶斯更新"]
    M4 -->|未确认目标：推进时间并重规划| M3
    M4 -->|视觉验证命中| OUT["输出：停止并确认目标"]
```

### 关键设计

**1. 因果 4D 记忆与连续时间编码：从不规则历史中无泄漏地提取时序线索**

常规动态地图在物体移动后往往直接覆写旧状态，丢失了判断人类作息规律所需的长期轨迹；同时真实巡检间隔极不均匀，简单的离散步长编码无法区分“五分钟前看过”与“两天前看过”。EvolvingNav 将持久实体身份与可变状态解耦，每次通过 Grounding DINO 与 SAM 2 提取的 RGB-D 观测都以带有效时间区间和来源索引的版本增量追加到 4D 记忆中，且查询时严格只物化不晚于当前时刻的因果历史，杜绝未来信息泄漏。

针对目标物体，系统检索最近的 $K=64$ 条因果事件（包含实体、候选状态、正面 `seen` 或负面 `notseen` 证据、置信度与可见性），将语义特征与对数流逝时间编码 $\phi_\Delta(t_q - t_k)$、日历周期编码 $\phi_{\mathrm{cal}}(t_k)$（小时与星期）相加，送入一个 3 层连续时间 Transformer（`CTTransformer`）与查询词元交互。这种设计使模型能同时捕捉长短不一的观测间隔、周期性家庭规律以及历史上“曾看过但不在”的负向线索。

**2. 持久性-迁移结构化信念（P4D-Nav）：显式拆分停留、转移与未知假设**

直接用 Transformer 对所有候选位置做扁平分类，容易在跨场景迁移时过度依赖特定房间的静态先验，且无法处理目标被移出已知候选集的情况。P4D-Nav 将当前状态预测显式分解为两个分支：先由查询表征通过一个二分类头预测目标仍停留在上次阳性观测位置 $s_{\mathrm{last}}$ 的持久性概率 $\rho_q$，再用共享指针头对所有其余已知候选位置以及显式的 `unknown` 状态打分得到条件迁移分布 $\pi_q(i)$，两者合并构成归一化先验信念：

$$b_q^-(i) = \begin{cases} \rho_q, & i = s_{\mathrm{last}}, \\ (1 - \rho_q)\,\pi_q(i), & i \neq s_{\mathrm{last}}. \end{cases}$$

这一分解不需要人工标注“是否发生移动”的监督标签，仅用当前真实位置的负对数似然即可端到端训练。它既把“物体是否可能动了”与“动了会去哪”解耦以增强跨场景泛化，又为已知地图之外的未见位置保留了概率质量，使后续探索动作有据可依。

**3. 事件驱动的到达时刻预测与重规划：解耦当前状态滤波与到达时刻决策**

在持续演化的环境（如 N4 协议）中，远近候选点的行程时间差异显著，按“此时此刻”的分布选目标往往会导致机器人赶到时目标早已再次转移；但如果直接把未来预测覆写进滤波器状态，又会破坏时间一致性。EvolvingNav 引入一个共享编码器的行归一化状态转移核 $K_\theta^{(j)}(\Delta t)$，明确区分两条状态流：每执行完一个短动作片段，系统按实际流逝时间推进当前时刻信念 $b_{j+1}^- = b_j^+ K_\theta^{(j)}(t_{j+1}-t_j)$；而在选择下一目的地时，则从当前后验 $b_j^+$ 分别前推至各候选点的预计到达时间（ETA）$\widehat{\tau}_{j,i}$，得到各自的反事实到达信念 $b_{j,i}^{\mathrm{arr}} = b_j^+ K_\theta^{(j)}(\widehat{\tau}_{j,i})$，并按单位代价期望发现率决策：

$$i_j^* = \arg\max_{i \in \mathcal{C}_o} \frac{p_{j,i}^{\mathrm{arr}}\,\widehat{q}_{j,i}^{\,\mathrm{new}}}{d_{j,i} + \lambda_t \widehat{\tau}_{j,i} + \lambda_{\mathrm{inspect}}}$$

其中 $p_{j,i}^{\mathrm{arr}} = b_{j,i}^{\mathrm{arr}}(i)$ 是到达该点时目标在场的概率，$\widehat{q}_{j,i}^{\,\mathrm{new}}$ 是新覆盖表面带来的预期检出概率，分母综合了测地距离 $d_{j,i}$、到达耗时与检查代价。当 `unknown` 状态对应的 `EXPLORE` 效用高于所有已知候选点时，冻结的 VLM 控制器会调度前沿探索与开放词汇扫描，将新发现的候选位置纳入 $\mathcal{C}_o$ 并重新分配概率。

**4. 可见性校准的负证据更新与动态重开：防误杀、防重复计分与允许重访**

导航途中连续视频帧高度重叠，若每帧扑空都重复乘以负似然，会把尚存希望的假设迅速压零；反之若采用硬删除（一没看到就永久拉黑），一次遮挡或远距离漏检就会导致任务彻底失败。EvolvingNav 为每个候选点维护带轮次索引的证据账本，仅当新视角带来的增量表面覆盖 $\Delta C_j^{(m)}(i) > \delta_C = 0.05$ 时才触发一次更新，且仅对新增表面射线计算校准检出概率 $\widehat{r}_{j,i}$（由验证集拟合的冻结逻辑回归校准器根据在线覆盖率、距离、视角、投影尺寸与检测器召回率预测，不接触任何真值掩码或仿真器可见性标志）。未检测到目标时，似然取 $\ell_j(i) = 1 - \widehat{r}_{j,i}$（`unknown` 取 1）并执行软贝叶斯更新：

$$b_j^+(i) = \frac{b_j^-(i)\,\ell_j(i)}{\sum_{u \in \widetilde{\mathcal{C}}_o} b_j^-(u)\,\ell_j(u)}$$

此外，系统不设永久排除集：若新视角提供了超过 $0.05$ 的新增覆盖，则在当前证据轮次内补充检查；而当时间推移后，某已查位置的传播信念超过 $\tau_b = 0.10$ 或预测回流概率 $P_{\mathrm{return}}(i) > \tau_{\mathrm{return}} = 0.05$ 时，系统开启新证据轮次 $m(i)+1$ 并重置覆盖门控，使机器人能够合法重访先前为空但可能已被重新放置目标的地点。

### 一个完整示例
以附录 C.5.2 中的一次室内检查为例：初始因果记忆对三个候选点（茶几、厨房岛台、其余区域）给出的先验分布为 $(0.62, 0.25, 0.13)$，控制器据此首先前往上次看到目标的茶几。机器人抵达并观测后未检测到目标，冻结校准器根据在线视图特征算出本次观察的检出概率 $\widehat{r}_{j,i} = 0.931$，因此未检出似然为 $0.069$。软贝叶斯更新后，后验分布立刻从 $(0.62, 0.25, 0.13)$ 重排为 $(0.10, 0.59, 0.31)$，系统随即重规划转向厨房岛台，同时为茶几保留 $0.10$ 的非零概率以容忍残留感知误差并在未来演化时支持重开。

### 损失函数 / 训练策略
预测模型采用 3 层 Transformer（隐藏维 128、4 头注意力、最大历史长度 $K=64$、dropout 0.1）以及两层宽 128 的 GELU MLP 转移打分器 $f_\theta$，使用跨场景共享的候选编码器。联合损失为查询时刻状态负对数似然与行条件转移交叉熵之和：

$$\mathcal{L} = \mathcal{L}_{\mathrm{state}} + \lambda_K \mathcal{L}_{\mathrm{trans}}, \qquad \lambda_K = 1$$

模型在训练世界历史（90 天切分中第 0–79 天训练、80–84 天验证、85–89 天测试）上用 AdamW 优化（学习率 $3\times 10^{-4}$、权重衰减 $10^{-2}$、batch size 64、最多 100 epoch、按验证集 NLL 早停）。感知前端（Grounding DINO + SAM 2）、可见性校准器与高层 VLM 控制器（主实验为 GPT-5.6-Luna）在测试时均完全冻结，不做导航策略微调。

## 实验关键数据

### 主实验
作者同时构建了基于人类活动轨迹统计（CASAS、ARAS、OPPORTUNITY、HD-EPIC、ParaHome 及仿真辅助 HOMER+）的 **EvoWorld-Bench**（54 个 HSSD 场景、803,680 个任务实例，覆盖 N1–N5 导航与 EQA，含配对的 Static / Routine / Random 世界）。下表汇总跨基准主实验（Table 1）与 N4 执行期动态演化专项对比（Table 2）：

| 方法 | FindingDory HL-SR (%) | FindingDory HL-SPL (%) | GOAT-Bench SR (%) | GOAT-Bench SPL (%) | EvoWorld First-Insp. SR (%) | EvoWorld Search SR (%) | EvoWorld SPL (%) |
|------|-----------------------|------------------------|-------------------|--------------------|-----------------------------|------------------------|------------------|
| VLFM | 13.42 | 10.86 | 15.79 | 5.45 | 20.65 | 28.36 | 24.67 |
| FindingDory Agent (PR) | 52.44 | 40.92 | - | - | - | - | - |
| HOV-SG | 21.47 | 15.20 | 28.37 | 2.23 | 36.46 | 52.32 | 40.61 |
| DynaMem | 30.30 | 22.78 | 14.54 | 1.71 | 45.33 | 71.94 | 56.83 |
| SGM+NEP | 34.20 | 19.48 | 10.67 | 1.64 | 27.26 | 41.82 | 37.00 |
| PredictiveGraphs | 24.24 | 13.50 | 10.27 | 1.80 | 36.18 | 43.67 | 40.36 |
| **EvolvingNav (本文)** | **53.22** ±3.87 | 38.83 ±2.43 | **35.43** ±2.16 | **12.98** ±0.92 | **61.32** ±3.24 | **86.18** ±2.07 | **70.15** ±1.74 |

在目标会在导航执行期间继续移动的 N4 协议（Table 2）及真机 LYNX M20 64 次配对测试（Table 3）中，EvolvingNav 均取得大幅领先：

| 场景 / 协议 | 方法 | Dynamic / Search SR (%) | Online Recovery / Recovery SR (%) | 路径代价 (Excess / Total Dist.) | Revisit SR (%) / 耗时 (s) |
|------------|------|-------------------------|-----------------------------------|---------------------------------|---------------------------|
| EvoWorld N4 (执行期移动) | PredictiveGraphs | 46.8 | 36.7 | 13.2 m (Excess) | 18.9% (Revisit) |
| EvoWorld N4 (执行期移动) | **EvolvingNav (本文)** | **65.2** (+18.4) | **58.7** (+22.0) | **8.4 m** (-4.8 m) | **32.6%** (+13.7) |
| 真机 LYNX M20 (64 轮) | Last Seen + Search | 26.6 | 12.8 | 56.2 m | 284 s (2.19 次检查) |
| 真机 LYNX M20 (64 轮) | Retrieval + Reasoning | 37.5 | 17.1 | 50.3 m | 281 s (2.03 次检查) |
| 真机 LYNX M20 (64 轮) | **EvolvingNav (本文)** | **48.4** | **24.3** | **43.8 m** | **248 s** (1.84 次检查) |

### 消融实验
结合核心组件消融（Fig. 6）、负证据更新策略消融（Table 4）与配对世界控制实验（Table 15）：

| 实验组 | 配置 | 关键指标 1 | 关键指标 2 | 说明 |
|--------|------|-----------|-----------|------|
| 核心组件 (Fig. 6) | Full EvolvingNav | First-Insp. SR 62.17% | Search SR 85.33% | 完整模型（SPL 70.87%，检查 3.95 次） |
| 核心组件 (Fig. 6) | w/o Predictive Belief | First-Insp. SR 12.51% | - | 失去预测性先验后首次命中率暴跌 |
| 核心组件 (Fig. 6) | Direct Candidate Prediction | First-Insp. SR -13.84 | Search SR -15.75 | 取消持久性-迁移分解后明显退化 |
| 核心组件 (Fig. 6) | Top-1-Only Search | - | Search SR -22.41 | 丢弃备选分布导致难以恢复 |
| 核心组件 (Fig. 6) | No Evidence Update | - | Search SR -42.02 | 去掉在线证据更新掉点最大，检查升至 6.48 次 |
| 负证据更新 (Table 4) | Hard Removal | Top-1 42.69% | NLL 11.514 / ECE 0.204 | 硬删除使所有 4 项指标全面崩坏（Rank 10.09） |
| 负证据更新 (Table 4) | Bayesian Update | Top-1 64.71% | NLL 1.497 / ECE 0.151 | 软贝叶斯更新显著优于硬删除（Rank 5.25） |
| 负证据更新 (Table 4) | **Bayesian + Calibration** | **Top-1 66.93%** | NLL 1.530 / **ECE 0.130** | 可见性校准取得最优 Rank (4.96)、Top-1 与 ECE |
| 配对世界 (Table 15) | Last Seen (Static / Routine / Random) | 84.38% / 38.49% / 23.19% | - | 静态世界很强，但一旦演化立即失效 |
| 配对世界 (Table 15) | **EvolvingNav (Static / Routine / Random)** | 82.19% / **60.85%** / 30.12% | Routine +22.36 | 增益集中在可学习的作息规律（随机仅 +6.93） |

### 关键发现
- **在线证据更新与备选信念保留贡献最大**：在核心组件消融中，去掉在线证据更新导致 Search SR 暴跌 42.02 个百分点、平均检查次数增至 6.48 次；只搜 Top-1 也会掉 22.41 个百分点。这说明预测模型负责选好第一站，而保留完整分布并结合视觉证据在线修正才是高搜索成功率的关键。
- **硬删除在部分可观测下极具破坏性**：Table 4 显示，将未检出地点直接置零（Hard Removal）会让 NLL 从 2.838 恶化到 11.514、Top-1 跌至 42.69%；而加入可见性校准的软贝叶斯更新将 Top-1 推高到 66.93%，ECE 降至 0.130。
- **增益严格来自可学习的时序规律而非场景快捷方式**：配对世界实验（Table 15）表明，在静态世界中 EvolvingNav（82.19%）略低于 Last Seen（84.38%），在随机移动世界中也略低于 Direct Transformer（30.12% vs 31.39%），但在遵循生活规律的 Routine 世界中比 Last Seen 高出 22.36 个百分点。跨五种冻结 VLM（GPT-4o、GPT-5.5、GPT-5.6-Luna、Qwen2.5-VL-3B/32B）均获得 +14.91 至 +25.93 的 Search SR 稳定增益（均值 +20.90）。
- **长历史与负向历史同样重要**：Table 13 表明历史容量从 $K=8$ 增至 $K=64$ 可将 Search SR 提高 20.86 个百分点；去掉历史中的 `notseen` 负证据也会让 First-Inspection SR 下降 14.37 个百分点。

## 亮点与洞察
- **“当前态滤波”与“到达态预测”显式分离**：以往动态预测常把未来预测直接当作当前状态，导致多步规划时时间基准混乱。本文把一步动作后的时间推进 $b_j^+ \to b_{j+1}^-$ 与面向不同候选点 ETA 的反事实预测 $b_{j,i}^{\mathrm{arr}}$ 分开维护，在数学上干净且直接支持持续演化下的动态重规划。
- **基于增量表面覆盖的防重复计分机制**：视频流导航极易因相邻帧高度相关而反复惩罚同一候选点。通过投影 4D 记忆表面采样并设置 $\Delta C > 0.05$ 门控与轮次账本，既避免重复乘似然，又能在世界演化后通过开启新轮次合法重访，是一个可直接迁移到所有主动视觉搜索与移动操作系统的实用 trick。
- **配对 Static / Routine / Random 世界与严格防泄漏审计**：EvoWorld-Bench 保持场景、查询和边际位置分布一致而仅改变隐藏转移机制，精准剥离了“真学会时间规律”与“靠高频地点蒙对”的混淆因素，为后续具身时序记忆评测树立了清晰范式。
- **跨控制器与跨本体零样本解耦**：预测信念模块独立于 VLM 与底层机器人，仅通过固定工具接口暴露给冻结 VLM，因此同一套信念机制可无缝迁移到不同规模 VLM 及轮足（LYNX M20）与四足（X30、Lite3）真机平台。

## 局限与展望
- **暂未建模多物体交互与持续变化的目标指令**：作者在结论中明确指出，当前模型按单目标独立建模状态演化，尚未处理物体间的强联动关系（如拿走容器连带移动内部物品）以及执行过程中用户目标本身动态变更的场景。
- **对无规律随机移动与完全静态场景存在轻微开销**：配对世界结果显示，在完全静止环境中 EvolvingNav 略逊于直接查上次位置（82.19% vs 84.38%），在纯随机转移中也未超过 Direct Transformer，说明在缺乏可学习时序结构的环境下，结构化预测会引入轻微过度平滑。
- **仿真数据生成依赖规则化合成且真机样本规模有限**：尽管 EvoWorld-Bench 使用真实人类活动数据集的统计量做约束，其 90 天长程轨迹仍由状态机与规则生成器合成；此外真机跨平台测试在 X30 与 Lite3 上各为 32 轮，长程操作仍依赖人工放取物品（LYNX M20 无机械臂）。
- **改进方向**：引入多物体图转移模型以捕捉关联搬运事件；结合在线元检测自动识别环境的静态/随机/规律程度以自适应调整持久性先验；与带机械臂的移动操作平台结合，将信念更新扩展到主动开柜与交互式感知。

## 相关工作与启发
- **vs DynaMem / HOV-SG**：这类方法构建开放词汇 3D 场景图或动态时空记忆，能在观察到变化后更新地图，但缺乏对未观测期间物体演化的概率预测与到达时刻前推；EvolvingNav 在其之上补齐了时序预测信念与软贝叶斯重规划闭环，在 EvoWorld-Bench 上 Search SR 超出 DynaMem 14.24 个百分点。
- **vs PredictiveGraphs / SGM+NEP / FlowMaps**：这类预测性导航工作同样预测物体未来状态，但多聚焦查询时刻的单次预测或 Top-k 静态排序，缺少针对执行期持续移动的到达时刻滤波、防重复计分的可见性校准更新以及动态重开机制；在 N4 执行期移动测试中，EvolvingNav 的 Online Recovery SR 高出 PredictiveGraphs 22.0 个百分点。
- **vs FindingDory / GOAT-Bench**：它们主要评测长程 episodic 记忆检索与静态/半静态多目标复用，不系统控制“不可观测的持续演化”；EvoWorld-Bench 通过配对世界与 N1–N5 协议补齐了演化世界下的决策评测，且 EvolvingNav 在 FindingDory 和 GOAT-Bench 上同样保持强竞争力。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将持久性-迁移分解、ETA 反事实预测、增量覆盖软贝叶斯更新与动态重开统一进一个具身导航闭环，系统设计扎实且切中痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 80 万级新基准、跨基准测试、五种 VLM 鲁棒性、配对世界因果控制以及三款真机平台的室内外实测，消融详尽且审计透明。
- 写作质量: ⭐⭐⭐⭐☆ 问题定义清晰、符号体系自洽、附录对防泄漏与实验口径交代非常严谨，唯正文信息密度极高、部分细节需结合附录阅读。
- 价值: ⭐⭐⭐⭐⭐ 提出了极具现实意义的“演化世界导航”问题框架与高标准基准，对长期部署的家庭/办公服务机器人具有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] ForagerSim: Evaluating Embodied Map-Based Reasoning in Large-Scale Dynamic Worlds](foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds.md)
- [\[AAAI 2027\] Beyond Joint Generation: Learning Visual--Action Consistency in World Action Models for Cross-Embodiment Navigation](../../AAAI2027/robotics/beyond_joint_generation_learning_visual--action_consistency_in_world_action_mode.md)
- [\[NeurIPS 2025\] C-NAV: Towards Self-Evolving Continual Object Navigation in Open World](../../NeurIPS2025/robotics/c-nav_towards_self-evolving_continual_object_navigation_in_open_world.md)
- [\[ICCV 2025\] TesserAct: Learning 4D Embodied World Models](../../ICCV2025/robotics/learning_4d_embodied_world_models.md)
- [\[ICCV 2025\] NavMorph: A Self-Evolving World Model for Vision-and-Language Navigation in Continuous Environments](../../ICCV2025/robotics/navmorph_a_self-evolving_world_model_for_vision-and-language_navigation_in_conti.md)

</div>

<!-- RELATED:END -->
