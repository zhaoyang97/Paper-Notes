---
title: >-
  [论文解读] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence
description: >-
  [ICLR 2027][机器人][具身智能] 本文提出以执行为中心的具身视觉语言模型 Capek 0.5，围绕空间推理、时序理解、动作引导与状态验证四类能力，先从同一基座通过可验证奖励的 GRPO 独立训练四个专家模型，再经 TIES 权重合并与路由式多教师在线蒸馏（MOPD）整合为单一推理模型，在 35B-A3B 和 2B 两个规模上分别于 28/34 和 30/34 项评测指标上超越基座并在 EmbodiedBench 与 VIGIL 闭环仿真中显著提升任务成功率。
tags:
  - "ICLR 2027"
  - "机器人"
  - "具身智能"
  - "视觉语言模型"
  - "执行中心能力分类"
  - "强化学习"
  - "模型合并与蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence

**会议**: ICLR 2027  
**arXiv**: [2608.06756](https://arxiv.org/abs/2608.06756)  
**OpenReview**: [https://openreview.net/forum?id=D2YgKYmfm4](https://openreview.net/forum?id=D2YgKYmfm4)  
**领域**: 机器人  
**关键词**: 具身智能, 视觉语言模型, 执行中心能力分类, 强化学习, 模型合并与蒸馏  
**网页版**: [https://papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/](https://papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/)  

## 一句话总结
本文提出以执行为中心的具身视觉语言模型 Capek 0.5，围绕空间推理、时序理解、动作引导与状态验证四类能力，先从同一基座通过可验证奖励的 GRPO 独立训练四个专家模型，再经 TIES 权重合并与路由式多教师在线蒸馏（MOPD）整合为单一推理模型，在 35B-A3B 和 2B 两个规模上分别于 28/34 和 30/34 项评测指标上超越基座并在 EmbodiedBench 与 VIGIL 闭环仿真中显著提升任务成功率。

## 研究背景与动机
视觉语言模型（VLM）正越来越多地承担具身智能体「大脑」的角色，负责语义规划、视觉推理以及向底层机器人控制提供语言和空间接口。近期具身 VLM（如 RoboPoint、RoboBrain、RynnBrain、Embodied-R1.5、HY-Embodied-VLM-1.0 等）相继拓展了可供性定位、轨迹预测与时序理解等能力。但机器人的物理执行本质上是迭代闭环的：每执行一步动作都会改变场景几何与物理状态，不断刷新下一步决策所需感知、推理和验证的证据。

现有后训练管线大多按单个数据集、孤立任务或特定基准来组织训练，面临双重瓶颈。一方面，即便把异构数据混在一起训练，由于不同任务在监督信号、输出格式（离散选项、时间区间、归一化点/框/有序轨迹、物理谓词与进度 JSON）以及奖励几何上差异极大，单一混合后训练很容易产生跨能力的优化干扰，且难以审计每种执行能力到底是否学会、合并后保留了多少；另一方面，现有公开基准广泛覆盖了空间、时序和动作定位，却很少检验模型能否验证动作执行后的真实物理状态及任务完成进度。

为此，作者提出将「能力获取」与「能力整合」解耦，并以机器人执行闭环中的功能角色来组织全部数据、奖励与评测。**核心 idea：建立覆盖空间推理、时序理解、动作引导与状态验证四大家族的执行中心能力分类体系，从同一 Qwen 基座用可验证奖励的 GRPO 独立训练四个同源专家，再通过 TIES 权重空间合并初始化并结合路由式多教师在线蒸馏（MOPD）合成为单一推理模型。**

## 方法详解

### 整体框架
Capek 0.5 基于 Qwen 视觉语言基座构建了两个规模的统一自回归模型：主模型 Capek 0.5-35B-A3B（基于 MoE 架构的 Qwen3.6-35B-A3B，单 token 仅激活约 3B 参数）与轻量模型 Capek 0.5-2B（基于稠密架构的 Qwen3.5-2B）。所有任务均统一表示为纯文本生成，不引入任务专用解码头——坐标点、边界框和有序轨迹统一映射到 $[0,1000]^2$ 图像坐标系，时间区间以起止时间戳输出，状态验证以规范标签或结构化 JSON 输出。

整个后训练流程分为两阶段：首先按执行中心能力分类构建四类监督语料，从同一基座并行做 GRPO 强化学习，得到参数同源的四个能力专家；随后通过 TIES 合并四个专家的任务向量作为统一学生的初始化，再由冻结的四个专家作为教师，经路由式多教师在线蒸馏（MOPD）在学生自身采样前缀上对齐策略，最终部署时仅保留单个自回归检查点。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["共享 Qwen 基座<br/>35B-A3B / 2B"] --> B["执行中心能力分类与数据构建<br/>空间 / 时序 / 动作引导 / 状态验证"]
    B --> C["同源专家 GRPO 后训练<br/>四类可验证奖励 + 难度采样过滤"]
    C --> D["TIES 权重空间初始化<br/>裁剪 80% 低幅值任务向量 + 符号共识"]
    C -->|冻结四专家教师| E["路由式多教师在线蒸馏 MOPD<br/>按样本路由至对应专家计算逆 KL 优势"]
    D --> E
    E --> F["单一统一推理模型 Capek 0.5<br/>无专用解码头 / 支持闭环具身执行"]
```

### 关键设计

**1. 执行中心能力分类与数据构建：按闭环角色组织异构具身监督**

现有具身 VLM 常按来源数据集拼盘训练，导致不同任务对执行闭环的贡献模糊。Capek 0.5 将机器人「感知—推理—行动—验证」循环中反复调用的能力划分为四大族，每族对应一个独立专家，但族内兼容多种互补输出格式而不额外拆分支：空间推理（Spatial Reasoning）整合 SenseNova-SI-8M、VSI-590K、MindCube 与 EmbSpatial-SFT，覆盖相对方向、深度尺度估计、跨视角对应与场景推理；时序理解（Temporal Understanding）结合闭式视频问答（CLEVRER、NExT-QA、LongVideoReason 等）、时间与时空定位（Charades、DiDeMo、LLaVA-ST 等）及通用机器人/第一人称视频理解（VideoEspresso、Cosmos-Reason1 变体等）；动作引导（Action Guidance）将指代检测、点定位、可供性定位与有序轨迹预测统一到 $[0,1000]^2$ 坐标系（汇总 PixMo、RoboPoint、DROID、AgiBot World、RoboMIND 2.0、ShareRobot 等），保留无目标拒答样本与有序路径点结构。

针对此前基准与数据严重缺失的「执行后检查」环节，作者重点基于 BEHAVIOR-1K 家庭操作轨迹构建了状态验证（State Verification）语料，并拆为两个执行对齐的层级：物理状态验证（PSV）仅提供关键帧或局部过渡窗口，检验开关、抓取、包含、支撑等物理谓词是否成立；进度值估计（PVE）仅提供截至当前检查点的因果视觉前缀（严格隐藏未来观测），同时监督任务完成百分比与下一步动作。其中进度值区分「已满足的 BDDL 目标条件占比」与「已完成的底层原子技能占比」两套独立标签空间，在不暴露符号执行轨迹的前提下将进度估计锚定到任务结构上。所有数据在逻辑样本级别去重并继承原始划分，防止视图序列化造成的数据泄漏。

**2. 同源专家 GRPO 后训练：用统一格式+精度奖励框架解耦异构优化**

四类能力在监督形态与误差度量上差异显著，直接混训易引发梯度冲突。Capek 0.5 让四个专家从完全相同的基座检查点出发，共享架构与分词器，各自通过 Group Relative Policy Optimization（GRPO）在独立的数据和验证器下强化学习。每条样本采样 $G=8$ 条回复，按组内奖励均值与标准差归一化计算响应级优势，再以 token 级裁剪目标更新策略，免去了额外训练价值网络。训练中还会做基于采样的难度过滤：组内奖励方差为零（全对或全错）的样本无法产生有效优势，因此下采样全高分样本，并对全低分样本审计是否存在标注歧义、视觉证据不足或解析失败。

所有专家共用「格式奖励 + 任务精度奖励」的加权结构 $R(\hat{y}, y^\star) = \lambda_{\mathrm{fmt}} R_{\mathrm{fmt}}(\hat{y}) + \lambda_{\mathrm{acc}} R_{\mathrm{acc}}(\hat{y}, y^\star)$，同时为每类几何或结构化输出定制可验证打分器：时序定位采用时间交并比 $R_{\mathrm{tIoU}}$，时空定位取时间 IoU 与帧均框 IoU 的均值；有序轨迹先归一化到 $[0,1]^2$ 并按等弧长重采样为 5 个点，利用保留路径顺序的离散 Fréchet 距离（DFD）转为指数衰减奖励：

$$R_{\mathrm{traj}}(\bar{P}, \bar{Q}) = \exp\!\left(-10 \cdot D_{\mathrm{DFD}}(\bar{P}, \bar{Q})\right)$$

状态验证中，物理级 PSV 用规范化精确匹配打分；任务级 PVE 将预测进度 $\hat{p} \in [0,100]$ 与真实进度 $p$ 的误差按 25 个百分点截断，得到 $r_{\mathrm{value}} = \max(0, 1 - |\hat{p} - p|/25)$，并在存在下一步动作标注时组合成 $R_{\mathrm{prog+act}} = 0.5 r_{\mathrm{value}} + 0.4 r_{\mathrm{action}} + 0.1 r_{\mathrm{fmt}}$。由于四个专家同源且各自专注单一奖励几何，每个专家都能充分学透本领域能力，并为后续合并提供可审计的能力上限参考。

**3. TIES 权重空间初始化：在参数空间无痛融合互补任务向量**

虽然直接对四个专家做在线蒸馏也能整合能力，但从原始基座冷启动蒸馏在时序与部分空间任务上容易出现能力保留不均。因为四个专家来自同一基座 $\theta_0$，它们的参数增量 $\Delta_e = \theta_e - \theta_0$ 天然对齐。作者先用 TIES 合并构造统一学生模型的初始化权重：对每个专家的任务向量裁剪掉幅值最小的 $\tau=80\%$ 参数，逐坐标投票选出共识符号，仅对符号一致的分量求平均并以 $\lambda=1.0$ 叠加回 $\theta_0$，得到 $\theta_{\mathrm{TIES}}$。这一步几乎零额外训练成本，就把空间与时序等在权重空间互补的更新提前注入学生模型，为后续策略蒸馏提供了显著更优的起点。

**4. 路由式多教师在线蒸馏（MOPD）：在学生自采样前缀上精准对齐各专家策略**

单纯的权重合并仍会导致部分细粒度能力（如 MindCube 多视角推理、StateBench-T 进度预测）回退。为此，Capek 0.5 以 $\theta_{\mathrm{TIES}}$ 为起点运行路由式 MOPD：对每个训练样本 $x$，先由当前统一学生策略 $\pi_\theta$ 在线采样回复 $y$，再按该样本所属的能力类别 $r$ 路由到对应的冻结专家教师 $q_r$，在学生自己生成的每个前缀 $h_t=(x, y_{<t})$ 上最小化学生到该教师的 token 级逆 KL 散度。实际实现无需遍历整个词表，而是取教师与学生在学生采样 token 上的对数概率差并截断，构成逐 token 蒸馏优势：

$$\hat{A}_t^{\mathrm{MOPD}} = \operatorname{clip}\!\left(\operatorname{sg}\!\left[\log \frac{q_r(y_t \mid h_t)}{\pi_\theta(y_t \mid h_t)}\right], -\epsilon_{\max}, \epsilon_{\max}\right)$$

由于 rollout 完全是 on-policy 的，学生直接用 token-mean 策略梯度优化该优势即可修正自身分布偏移，同时每条样本只查询一个对应教师，避免了多教师盲目平均造成的输出格式混杂。训练结束后丢弃所有专家与路由逻辑，线上仅部署单个标准自回归模型。

### 损失函数 / 训练策略
全部训练基于 verl + Megatron-LM 框架与 vLLM rollout（bfloat16 精度）完成。35B-A3B 专家 GRPO 阶段统一采用学习率 $1\times 10^{-6}$、每提示采样 8 条 rollout、TP2/EP8 并行；空间与动作可供性分支全局 batch size 为 128、KL 系数 0.01，时序与轨迹分支全局 batch size 为 64（轨迹分支关闭 KL 系数，最大回复长度放宽至 8,192，其余为 5,120）。MOPD 整合阶段从 TIES 检查点出发，全局 batch size 为 240、学习率 $1\times 10^{-6}$、每提示采样 2 条学生 rollout、最大提示/回复长度为 10,240/5,120，仅训练 1 个 epoch（12 张 actor GPU，TP2/EP4）。推理评估统一使用 DeepInsight 评测框架，支持 128K 上下文、最多 64 帧视频、温度 0.7、top-p 0.95、top-k 20，并开启 thinking 模式。

## 实验关键数据

### 主实验
所有公开基准与新提出的 Capek-StateBench 均在 DeepInsight 统一协议下重跑（不直接引用原论文分数）。35B-A3B 轨道与同等激活计算量的 A3B MoE 及 7–9B 稠密模型对比，在 34 项指标中有 28 项优于同协议 Qwen3.6-35B-A3B 基座（动作引导 10/10、时序理解 5/5、状态验证 2/2、空间推理 6/9、通用保持 5/8）；2B 轨道在 34 项中有 30 项优于 Qwen3.5-2B 基座。下表摘录 35B-A3B 主轨道在各能力家族的核心代表基准结果：

| 能力家族 | 基准（指标） | Qwen3.6-35B-A3B | Capek 0.5-35B-A3B | RynnBrain-30B-A3B | Embodied-R1.5-8B | RynnBrain1.1-9B | HY-Embodied1.0-30B-A3B |
|---|---|---|---|---|---|---|---|
| 空间推理 | VSI-Bench (%) | 60.83 | 70.69 (+9.86) | 75.30 | 64.78 | **75.73** | 59.47 |
| 空间推理 | MindCube (%) | 58.67 | 69.90 (+11.23) | 61.62 | 32.76 | **79.24** | 64.67 |
| 空间推理 | RoboSpatial-Home (%) | 63.46 | **72.80** (+9.34) | 63.95 | 63.75 | 59.67 | 65.98 |
| 动作引导 | PointBench (%) | 76.66 | **81.22** (+4.56) | 53.91 | 61.72 | 53.63 | 69.33 |
| 动作引导 | PixMoPointsEval (F1 %) | 62.42 | **74.06** (+11.64) | 63.29 | 65.96 | 61.25 | 57.94 |
| 动作引导 | Where2Place (%) | 57.61 | 73.52 (+15.91) | 66.51 | 73.15 | **74.63** | 60.74 |
| 动作引导 | NaviTrace (归一化分) | 30.87 | **42.80** (+11.93) | -25.27 | -25.77 | -12.39 | -36.42 |
| 动作引导 | VABench-trace (RMSE ↓) | 139.28 | 108.15 (-31.13) | 173.44 | **85.57** | 177.42 | 132.40 |
| 动作引导 | ShareRobot-Traj. (DFD ↓) | 0.3518 | 0.2390 (-0.1128) | 0.3061 | 0.3052 | 0.2757 | **0.2317** |
| 时序理解 | EgoTempo (%) | 38.20 | **44.60** (+6.40) | 30.00 | 32.60 | 32.40 | 19.20 |
| 时序理解 | Video-MME (%) | 71.33 | **74.19** (+2.86) | 66.67 | 65.44 | 68.30 | 62.81 |
| 时序理解 | QVHighlights-TimeLens (mIoU) | 54.82 | **58.26** (+3.44) | 39.37 | 47.53 | 31.22 | 35.07 |
| 状态验证 | Capek-StateBench-P (%) | 65.80 | **76.80** (+11.00) | 73.40 | 60.60 | 61.20 | 55.80 |
| 状态验证 | Capek-StateBench-T (联合分) | 43.76 | **46.21** (+2.45) | 33.39 | 32.06 | 37.52 | 37.38 |
| 通用保持 | MMMU / MMLU-Pro (%) | 74.86 / 84.39 | **76.19** / **84.77** | 57.62 / 60.06 | 54.95 / 59.98 | 58.86 / 79.23 | 69.14 / 77.19 |

在完全留出（不参与训练）的闭环具身仿真基准 EmbodiedBench（EB-HAB 与 EB-ALF 各 300 轮）和 VIGIL（1,000 轮，区分世界状态完成率 $W$ 与含正确终止上报的基准成功率 $B$）上，Capek 0.5-35B-A3B 同样显著领先基座：

| 仿真基准 | 指标 | Qwen3.6-35B-A3B | Capek 0.5-35B-A3B | RynnBrain1.1-9B | RoboBrain2.0-32B | Embodied-R1.5 |
|---|---|---|---|---|---|---|
| EmbodiedBench EB-HAB | Avg / Long SR (%) | 46.0 / 28.0 | **63.0** / **54.0** | 44.7 / 22.0 | 38.3 / 22.0 | 21.7 / 16.0 |
| EmbodiedBench EB-ALF | Avg / Long SR (%) | 50.7 / 56.0 | **55.3** / **62.0** | 35.3 / 38.0 | 25.0 / 12.0 | 14.7 / 6.0 |
| VIGIL (1,000 轮) | Score / $W$ / $B$ (%) | 30.2 / 37.4 / 28.8 | 36.4 / **38.6** / 32.2 | 29.1 / 34.3 / 23.4 | **38.1** / 36.2 / **34.3** | 31.7 / 33.4 / 31.7 |

### 消融实验
下表展示 35B-A3B 轨道在四大能力代表基准上的受控整合消融：同一 Qwen3.6 基座、同一评测协议下，对比「对应专家上限」「混合数据 RL（Mix-RL）」「仅 TIES 合并」「仅 MOPD 蒸馏」与最终的「TIES+MOPD」策略。

| 能力域 | 代表基准 | 共享基座 | 对应专家 | Mix-RL | TIES | MOPD | TIES+MOPD |
|---|---|---|---|---|---|---|---|
| 空间推理 | MindCube (%) | 58.67 | 71.52 | 60.38 | 58.38 | 68.48 | **69.90** |
| 空间推理 | VSI-Bench (%) | 60.83 | 70.99 | 65.05 | **71.02** | 69.54 | 70.69 |
| 时序理解 | EgoTempo (%) | 38.20 | 50.80 | 42.80 | **49.40** | 43.20 | 44.60 |
| 时序理解 | LongVideoBench (%) | 60.48 | 65.31 | 63.31 | **65.14** | 64.48 | 64.89 |
| 动作引导 | VABench-point (%) | 54.71 | 59.00 | 58.33 | 57.67 | **59.78** | 59.33 |
| 动作引导 | VABench-trace (RMSE ↓) | 139.28 | 100.43 | 121.80 | 117.49 | 108.83 | **108.15** |
| 状态验证 | StateBench-P (%) | 65.80 | 80.00 | 70.40 | 68.00 | 75.80 | **76.80** |
| 状态验证 | StateBench-T (联合分) | 43.76 | 47.88 | **48.23** | 43.55 | 45.52 | 46.21 |

### 关键发现
- **分阶段整合显著优于直接混合 RL**：Mix-RL 虽然在 8 项代表基准上都高于基座，但除了 StateBench-T 外对专家增益的保留非常有限（例如 MindCube 仅从 58.67 升至 60.38，而专家可达 71.52），印证了异构奖励直接混训存在明显干扰。
- **TIES 与 MOPD 存在清晰的互补偏好**：仅用 TIES 合并能极好地保留空间与时序专家能力（VSI-Bench 71.02、EgoTempo 49.40 均居整合方案第一），但会导致 MindCube 和 StateBench-T 略低于基座；仅用 MOPD 在动作引导和物理状态验证上更稳健，却在 EgoTempo 上掉点较多。二者结合后，TIES+MOPD 在 8 项中取得 3 项第一和 5 项第二，相比纯 MOPD 提升了 7/8 项指标，实现了最均衡的能力保留。
- **小模型收益幅度更大且闭环可组合**：2B 稠密轨道在动作定位与轨迹上的提升尤为剧烈（VABench-point +28.87、NaviTrace +54.67、VABench-trace RMSE 降低 94.84 像素）；在留出的闭环仿真中，35B-A3B 在 EB-HAB 长时程任务上大涨 26.0 个百分点，在 VIGIL 的像素定位（PG $B$ 从 52.8% 升至 72.8%）与组合交互（AI $B$ 从 18.4% 升至 28.8%）上均有效迁移，但通用代码基准 LiveCodeBench v6 在 35B-A3B 上从 77.31% 小幅回落至 72.91%。

## 亮点与洞察
- **可审计的「专家上限 → 整合留存」工程范式**：把同一基座训出的四个专家既当作合并/蒸馏源，又当作受控消融的参照上限，使团队能够精确量化每项具身能力在整合过程中的折损，而不是在黑盒混训里盲目调配数据比例。
- **状态验证的因果前缀与双口径进度设计**：将物理谓词（局部过渡窗口）与任务进度/下一步动作（因果前缀，严格遮蔽未来帧）统一在 BEHAVIOR-1K 上构造，并推出 Capek-StateBench，补齐了具身 VLM「会做不会验、不知何时停」的关键短板。
- **面向异构多任务后训练的可迁移整合配方**：「同源 GRPO 专精 → TIES 权重初始化 → 路由式 on-policy 逆 KL 蒸馏」的流水线不依赖具身特定模块，可直接迁移到代码、数学、多模态工具调用等奖励形式高度异构的统一大模型后训练中。

## 局限与展望
- **尚未验证真机部署与工具编排**：所有交互实验均在 Habitat、ALFRED、AI2-THOR/ProcTHOR 等仿真环境中完成，作者也在展望中指出，下一步需扩展到真实物理机器人，并将感知工具、可执行代码编排与底层技能调用纳入同一专家—整合框架。
- **状态验证数据来源单一且存在整合损耗**：State Verification 训练语料全部来自 BEHAVIOR-1K 家庭仿真轨迹，向室外或工业场景泛化能力尚未检验；同时，整合后在 EgoTempo（50.80 → 44.60）和 VABench-trace（100.43 → 108.15）等项上相比单专家仍有可见折损，且 35B-A3B 在 OmniSpatial、All-Angles-Bench、ERQA 和 LiveCodeBench v6 上较基座出现小幅回退。
- **闭环长程组合与距离感知仍有瓶颈**：在 VIGIL 评测中，Capek 0.5-35B-A3B 的总分（36.4）与基准成功率 $B$（32.2%）仍略低于 RoboBrain2.0-32B（38.1 / 34.3%），且在距离接近（DA，19.2%）和复杂组合任务（SI、SM、CR 均低于 8%）上绝对成功率偏低，引入闭环环境反馈或在线多步纠错训练是值得探索的方向。

## 相关工作与启发
- **vs RynnBrain / RoboBrain 2.0 & 2.5**：这些具身基础模型同样覆盖空间、可供性与轨迹推理，但在通用多模态与语言基准上常出现明显退化（如 MMMU 与 MMLU-Pro 大幅落后于基座），且对执行后状态验证覆盖不足；Capek 0.5 通过同源专家 + TIES+MOPD 在显著提升具身能力的同时基本守住了通用能力，但在 VIGIL 总分和部分空间基准（如 MindCube、VSI-Bench）上仍与 RynnBrain1.1-9B 或 RoboBrain2.0-32B 各有胜负。
- **vs Mix-RL 与纯模型合并（TIES / Task Arithmetic）**：Mix-RL 直接混合异构奖励训练，虽流程简单却难以充分吸收各领域专家收益；纯 TIES 合并无需二次训练，却会在部分细粒度推理任务上退化。Capek 0.5 证明用 TIES 充当 MOPD 的热启动，能在单 epoch 内兼得权重空间与策略空间整合的优势。

## 评分
- 新颖性: ⭐⭐⭐⭐ 提出以执行闭环为中心的能力分类与状态验证基准，并将同源 GRPO 专家、TIES 合并与路由式 MOPD 系统结合，工程配方清晰实用。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 35B-A3B 与 2B 双规模、34 项统一协议离线基准、8 项受控整合消融以及 EmbodiedBench/VIGIL 两大留出闭环仿真，验证极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰，从动机、数据构建、奖励公式到评测协议与定性失败案例均有详尽交代，图表与消融结论自洽。
- 价值: ⭐⭐⭐⭐⭐ 为构建不损通用能力的统一具身 VLM 提供了可复现、可审计的后训练范式，且 Capek-StateBench 填补了具身状态验证评测空白。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] ROMA: LLM System for Real-World Object-Centric Multi-Sensory Active Perception](roma_llm_system_for_real-world_object-centric_multi-sensory_active_perception.md)
- [\[NeurIPS 2026\] Embodied-R1.5: Evolving Physical Intelligence via Embodied Foundation Models](../../NeurIPS2026/robotics/embodied_r15_evolving_physical_intelligence_via_embodied_foundation_models.md)
- [\[CVPR 2026\] SocialNav: Training Human-Inspired Foundation Model for Socially-Aware Embodied Navigation](../../CVPR2026/robotics/socialnav_training_human-inspired_foundation_model_for_socially-aware_embodied_n.md)
- [\[CVPR 2026\] Dejavu: Towards Experience Feedback Learning for Embodied Intelligence](../../CVPR2026/robotics/dejavu_towards_experience_feedback_learning_for_embodied_intelligence.md)
- [\[ICLR 2027\] SimpleVLN: Towards Simple and Frontier Vision-Language Navigation](simplevln_towards_simple_and_frontier_vision-language_navigation.md)

</div>

<!-- RELATED:END -->
