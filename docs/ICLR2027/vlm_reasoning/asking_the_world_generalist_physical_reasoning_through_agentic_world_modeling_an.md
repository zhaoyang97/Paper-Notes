---
title: >-
  [论文解读] Asking the World: Generalist Physical Reasoning through Agentic World Modeling and Probing
description: >-
  [ICLR 2027][VLM Reasoning][物理推理] 本文提出免训练的通用物理推理智能体 Asking the World（ATW），通过「世界建模」与「世界探测」两阶段自适应机制，基于 Warp 构建的 PolyWorld Engine 多物理场仿真器与 CEM 系统辨识动态重建并盘问可执行物理世界，在 CLEVRER（80.82%）、ContPhy（70.56%）及真实场景（71.67%）上全面大幅超越主流 VLM 与物理推理基线。
tags:
  - "ICLR 2027"
  - "VLM Reasoning"
  - "物理推理"
  - "智能体世界建模"
  - "多物理场仿真"
  - "系统辨识"
  - "反事实推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Asking the World: Generalist Physical Reasoning through Agentic World Modeling and Probing

**会议**: ICLR 2027  
**arXiv**: [2609.39135](https://arxiv.org/abs/2609.39135)  
**OpenReview**: [https://openreview.net/forum?id=68GxE5Vrso](https://openreview.net/forum?id=68GxE5Vrso)  
**论文**: [Project Page](https://asking-the-world.github.io/)  
**领域**: VLM Reasoning  
**关键词**: 物理推理, 智能体世界建模, 多物理场仿真, 系统辨识, 反事实推理  
**网页版**: [https://papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/](https://papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/)  

## 一句话总结
本文提出免训练的通用物理推理智能体 Asking the World（ATW），通过「世界建模」与「世界探测」两阶段自适应机制，基于 Warp 构建的 PolyWorld Engine 多物理场仿真器与 CEM 系统辨识动态重建并盘问可执行物理世界，在 CLEVRER（80.82%）、ContPhy（70.56%）及真实场景（71.67%）上全面大幅超越主流 VLM 与物理推理基线。

## 研究背景与动机
从视频中回答关于隐含物理属性、未来演化与反事实干预的问题，需要系统越过直接可见的像素表象，推断背后的力学参数与因果动力学。然而，当前视频物理推理的两条主流路线各有明显短板：一类是以多模态大模型直接推理或强化微调为代表的 VLM 路线（如 GPT-5.5、Video-R1、Chain-of-Frames），它们拥有广泛的视觉语义先验，却缺乏显式的物理建模与仿真验证，面对长程碰撞、形变演化与反事实施加时极易出现物理自相矛盾；另一类是以可微物理、视频转仿真或预设工具链为代表的物理接地路线（如 PAC-NeRF、PhysGaussian、PhysMind、LLMPhy），虽然能产出显式物理证据，但通常在设计之初就锁死了特定的材质假设、几何表征或固定推理流水线，难以在刚体、软体、布料、绳索、流体等异构系统与不同问题类型间通用。

这两条路线背后折射出的核心矛盾在于：通用物理问答既需要针对具体场景与问题灵活决定「建什么模、测什么实验」，又没有一个完全可观测的真值三维目标场景可供每一步重建机械对照——问题往往追问的是尚未发生的未来或从未出现的反事实分支。如果沿用一成不变的重构与仿真流水线，不仅会在无关细节上浪费算力，还无法在感知出错或物理假设失配时及时掉头；而仅靠 VLM 凭空想象，又无法精准推演多体接触与连续介质的复杂动力学。

为此，本文把物理仿真从被动的末端工具改造成智能体可随时构建、修正和做实验的主动工作空间。**核心 idea：将通用物理推理拆分为单向衔接的「世界建模（World Modeling）」与「世界探测（World Probing）」两个自适应智能体阶段——前者按需调用视觉感知与 CEM 系统辨识在多物理场引擎 PolyWorld Engine 中校准任务充分的可执行世界，后者在不破坏基准世界的前提下分支执行查询、续演与反事实干预，以执行证据驱动最终作答。**

## 方法详解

### 整体框架
给定输入视频与关联的一组物理问题，ATW 并不试图盲目重建画面中的所有细节，而是先由建模智能体构建并校准一个对当前问题「任务充分」的可执行物理世界，再由探测智能体在该世界上设计并运行面向具体问题的物理实验，最后依据收集到的结构化执行证据生成答案。整个流程由建模到探测单向推进，但每个阶段内部都保留完整的观察—执行—反馈闭环，允许智能体在发现掩码遗漏、物理模型选错或干预目标偏差时自主纠错。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入视频 + 物理问题集"] --> B["两阶段单向智能体架构<br/>World Modeling 启动"]
    subgraph M["按需视觉接地与 CEM 系统辨识"]
        direction TB
        B --> C["视觉感知与表征路由<br/>SAM 3 / Track4World / SAM 3D"]
        C --> D["PolyWorld Engine 语义化多物理场接口<br/>实例化刚体/软体/布料/绳索/流体"]
        D --> E["CEM 系统辨识<br/>渐进时间窗拟合动力学参数"]
        E -->|拟合偏差大/假设失配| C
    end
    E -->|提交不可变基准世界| F["面向问题的分支探测与证据化作答<br/>属性读取 / 续演 / 反事实分支对比"]
    F -->|证据不足或目标偏差| F
    F --> G["基于保留证据输出最终答案"]
```

### 关键设计

**1. 两阶段单向智能体架构：解耦世界校准与问题实验并保留阶段内纠错**

如果把场景重建与问答试错混在同一个循环里，模型很容易在推理受阻时随意篡改物理参数来「迎合」某个选项，破坏物理一致性。ATW 将推理策略明确拆分为建模智能体与探测智能体，用单向提交机制隔离两者的职责：

$$\mathcal{W}^{\star} = \mathcal{A}_{\mathrm{M}}(\mathcal{V}, \mathcal{Q}), \qquad \mathcal{E}_{i} = \mathcal{A}_{\mathrm{P}}(\mathcal{W}^{\star}, q_{i}), \qquad \hat{a}_{i} = \operatorname{Answer}(q_{i}, \mathcal{E}_{i})$$

在世界建模阶段，智能体首先结合视频与所有问题做表征路由（例如判断接触遮挡与离面形变是否必须采用三维表征，抑或平面几何已足够），随后逐一筛选任务相关实体、赋予材质类型并校准动力学。一旦中间检查发现掩码缺漏、物体绑定错位或仿真轨迹与观测明显背离（例如把发生形变的软球误判为刚体），建模智能体会留在当前阶段内重新分割、更换物理模型或重做参数拟合，直到确认无误才提交基准世界 $\mathcal{W}^{\star}$。进入世界探测阶段后，$\mathcal{W}^{\star}$ 被锁定为只读基准，探测智能体只能在其上读取属性、向后续演或分叉出新的干预分支；若执行反馈暴露了干预对象选错或时间窗覆盖不全，智能体只在探测阶段调整实验方案，绝不回退篡改基准世界，从而既保留了自适应纠错能力，又让多道问题得以复用同一份可靠的物理底座。

**2. PolyWorld Engine 语义化多物理场接口：用可复用的高层原语屏蔽底层仿真代码**

现有物理推理系统往往绑定在单一求解器或硬编码脚本上，面对同时包含刚体碰撞、软体形变、布料折叠、绳索滑轮约束与流体流动的场景时束手无策。作者基于 NVIDIA Warp 构建了轻量且高度可编程的多物理场仿真器 PolyWorld Engine，在统一场景与 GPU 加速缓存中同时支持刚体、软体、布料、绳索、流体及其耦合交互，使反复参数拟合与多分支仿真都能在智能体交互预算内高效完成。

更重要的是，PolyWorld 没有要求 VLM 直接手写脆弱的底层仿真代码，而是将能力封装为四类语义接口：世界构建（绑定实体、分配物理模型、初始化状态与拟合参数）、世界检查（查看渲染帧、读取拟合属性与查询轨迹事件）、世界实验（续演动力学、施加干预、创建分支与跨世界对比）以及执行控制（查询工具约束、回溯历史证据与错误恢复）。每一次调用结果都会显式记录来源世界 ID、涉及物体、时间范围与执行状态，且所有干预操作都以非破坏性分叉方式继承基准世界的已拟合参数，避免不同反事实分支的观测互相污染。

**3. 按需视觉接地与 CEM 系统辨识：以观测误差驱动异构材质动力学校准**

为了不让所有视频都背负沉重的全场景三维重建开销，ATW 采取按需感知策略：先由 VLM 驱动的 SAM 3 Agent 枚举交互区内的前景实体并挑选轮廓最完整的种子帧，通过多轮候选掩码审查与双向视频传播建立稳定的物体身份绑定；再视表征需求调用集成 Depth Anything 3 的 Track4World 获取世界坐标系下的稠密三维跟踪、相机内外参与几何点云，以及在需要规范刚体几何时结合 SAM 3D Objects 与 FoundationPose 完成参考帧六自由度位姿对齐。

拿到视觉观测后，系统辨识模块将仿真器前向输出经模型专属读出算子映射为可与观测对齐的物理量（刚体对齐位姿轨迹，软体兼顾质心与定向形变，布料对齐表面点轨迹，绳索对齐中心线与相连物体运动，流体对齐空间分布与发射源条件），并最小化轨迹/形状误差与可选正则项之和：

$$\theta^{\star} = \arg\min_{\theta \in \Theta_h} \Big( D_h\!\left(\widehat{Y}_{1:T}(\theta), Y_{1:T}\right) + \lambda_h R_h(\theta) \Big)$$

求解过程采用带边界投影与渐进时间窗的交叉熵方法（CEM）：每轮从对角高斯分布中采样候选参数并选出损失最低的精英集合，按平滑系数 $\alpha$ 更新均值与方差，同时设置方差下限 $\bm{\sigma}_{\min}$ 以维持探索：

$$\bm{\mu}_{k+1} = \alpha \bm{\mu}_k + (1-\alpha)\widehat{\bm{\mu}}_k, \qquad \bm{\sigma}_{k+1} = \max\!\left(\bm{\sigma}_{\min},\, \alpha \bm{\sigma}_k + (1-\alpha)\widehat{\bm{\sigma}}_k\right)$$

随着拟合时间窗逐步拉长，后期碰撞或接触交互会不断收紧动力学参数；如果最优参数仍留下持续的运动或形变残差，这种误差本身就会成为信号，提示建模智能体问题出在物理假设或物体绑定而非数值搜索，进而触发模型层面的修正。

**4. 面向问题的分支探测与证据化作答：把四类物理问答统一为可追溯实验**

在基准世界提交后，探测智能体根据问题类型动态编排工具调用（每轮可并行发出 1 至 6 个独立请求）：属性类问题可直接调用 `ReadProperty` 读取已拟合的物理量而无需重复仿真；预测类问题在未修改的基准世界上调用 `Rollout` 延伸观测截止点之后的轨迹；反事实与目标驱动问题则创建干预分支（如移除指定物体或修改物理条件），并通过 `CompareWorlds` 对齐基准世界与干预世界的轨迹最大位移及时间线事件序列。

除仿真读出外，智能体还可调用 `InspectObservedMotion` 回查原始视频掩码的质心、面积与边界接触，以及用 `InspectRollout` 视觉核对形变过程。最终作答阶段遵循严格的证据契约：模型只能依据保留下来的结构化证据逐项独立评估每个选项，明确区分「未观测/未知」与「事件未发生」，并引用对应证据 ID 给出简短事实依据，若覆盖不足则显式返回未决而非凭空猜测。

### 一个完整示例
以论文中真实台球场景的反事实问题为例（如图 2 所示）：视频中多个台球在桌面碰撞运动，问题询问「如果移除棕色球，哪些后续碰撞会发生改变」。进入 World Modeling 阶段后，建模智能体先用 SAM 3 Agent 分割桌面上的台球，检查中间结果时发现漏掉了一颗球的掩码，于是立刻重新发起分割补全对象绑定；接着结合三维几何与位姿跟踪提取各球运动轨迹，在 PolyWorld Engine 的刚体后端中用 CEM 拟合初速度、摩擦与碰撞恢复参数，确认仿真轨迹与视频一致后提交基准世界 $\mathcal{W}^{\star}$。随后控制权单向移交至 World Probing：探测智能体在 $\mathcal{W}^{\star}$ 上分叉出一个移除棕色球的干预世界，运行 `Rollout` 并通过 `ReadTimeline` / `CompareWorlds` 比对基准分支与干预分支的碰撞事件序列，依据新出现或消失的碰撞记录直接给出高置信度的反事实答案。同样地，在另一个连续介质案例中（图 3），当建模阶段发现刚体假设无法解释球体撞击时的明显压缩形变，智能体自动切换为软体模型重拟合；而在探测阶段误选了错误的墙体干预目标时，执行反馈也促使它改测正确的青色墙体。

## 实验关键数据

### 主实验
作者在 CLEVRER（1,000 个验证视频、4,280 题、14,228 个选项）、ContPhy（600 个视频、1,950 题，覆盖布料、绳索、软球、流体四类连续介质）以及自采的 3 类真实桌面场景（台球反事实、弹跳球预测、玩具车预测，共 60 个视频与 60 题）上评估了免训练的 ATW（默认骨干为 Gemini-3-Flash）。

**表 1：CLEVRER 验证子集准确率（%，按题 / 按选项）**

| 方法 | Explanatory (Q / O) | Predictive (Q / O) | Counterfactual (Q / O) | Overall (Q / O) |
|------|---------------------|--------------------|------------------------|-----------------|
| Random | 7.19 / 49.33 | 25.40 / 49.71 | 9.75 / 50.02 | 11.26 / 49.69 |
| Gemini-3-Flash（直推） | 50.32 / 74.66 | 42.71 / 53.46 | 16.63 / 58.38 | 34.32 / 64.97 |
| Qwen3-VL-235B-A22B | 53.19 / 75.84 | 40.40 / 62.12 | 22.17 / 61.79 | 37.52 / 67.92 |
| Gemini-3.1-Pro | 60.90 / 79.17 | 61.76 / 71.28 | 25.37 / 63.50 | 45.47 / 71.06 |
| Chain-of-Frames（微调） | 44.71 / 77.26 | 84.42 / 87.88 | 33.48 / 70.84 | 46.21 / 75.29 |
| GPT-5.5 | 77.21 / 89.55 | 85.71 / 90.69 | 51.33 / 76.74 | 67.24 / 83.66 |
| PhysMind（免训练） | 76.97 / 87.38 | 66.96 / 82.32 | 70.58 / 88.08 | 72.55 / 87.22 |
| **ATW（Ours）** | **83.87 / 92.31** | **88.60 / 91.41** | **75.16 / 90.29** | **80.82 / 91.28** |

**表 2：ContPhy 连续介质基准准确率（%）**

| 方法 | Property | Predictive | Counterfactual | Goal-driven | Overall |
|------|----------|------------|----------------|-------------|---------|
| Random | 40.53 | 31.50 | 12.92 | 13.90 | 28.36 |
| Video-R1-7B（微调） | 43.47 | 34.15 | 11.14 | 15.44 | 29.95 |
| Chain-of-Frames-8B（微调） | 50.27 | 48.17 | 10.24 | 20.85 | 36.62 |
| Gemini-3-Flash（直推） | 60.00 | 43.90 | 23.16 | 22.39 | 42.46 |
| Qwen3-VL-235B-A22B | 58.80 | 46.54 | 30.51 | 27.41 | 45.03 |
| GPT-5.5 | 75.47 | 50.81 | **69.49** | **69.11** | 67.03 |
| **ATW（Ours）** | **81.73** | **62.20** | 63.03 | 67.18 | **70.56** |

**表 3：真实场景评估准确率（%，60 题 / 160 项判定）**

| 模型 | 台球 CF (Q / O) | 弹跳球 Pred (Q) | 玩具车 Pred (Q / O) | Overall (Q / J) |
|------|-----------------|-----------------|---------------------|-----------------|
| Gemini-3-Flash | 20.00 / 60.00 | 60.00 | 20.00 / 26.67 | 33.33 / 47.50 |
| GPT-5.5 | 35.00 / 61.25 | 45.00 | 50.00 / 65.00 | 43.33 / 60.63 |
| **ATW（Ours）** | **85.00 / 91.25** | **70.00** | **60.00 / 71.67** | **71.67 / 81.25** |

### 消融实验
消融实验在 CLEVRER（100 场景、435 题）与 ContPhy（100 场景、325 题）子集上进行，分别拆解智能体推理结构、系统辨识与物理引擎后端，以及身份绑定与骨干泛化性。

**表 4：智能体世界推理组件消融（Gemini-3-Flash，按题准确率 %）**

| 配置 | CLEVRER Overall | ContPhy Overall | 说明 |
|------|-----------------|-----------------|------|
| Video-only VLM | 35.40 | 47.08 | 仅输入视频与问题 |
| Perception-only（w/o Executable World） | 42.07 | 51.38 | 提供检测/掩码/轨迹/几何，不建可执行世界 |
| Single-pass World Model | 75.40 | 59.08 | 单次建模与仿真，无反馈修正与多轮探测 |
| **Full ATW（完整模型）** | **82.30** | **68.00** | 加入反馈驱动的建模修正与自适应探测 |

**表 5：系统辨识与物理后端消融（CLEVRER 100 场景子集，独立运行）**

| 配置 | Overall Q (%) | Overall O (%) | 中位轨迹 RMSE (m) | 说明 |
|------|---------------|---------------|-------------------|------|
| Default parameters（Warp） | 26.67 | 55.11 | 0.292053 | 不做参数辨识，反事实准确率仅 1.08% |
| Random Search（Warp） | 43.45 | 69.49 | 0.034992 | 等仿真预算下的随机搜索 |
| PhysMind model + CEM | 53.56 | 76.58 | 0.059138 | 固定 CEM，替换简化物理模型 |
| MuJoCo + CEM | 73.79 | 86.31 | 0.016017 | 固定 CEM，替换为 MuJoCo 后端 |
| **Warp + CEM（Ours）** | **82.76** | **93.19** | **0.007655** | 拟合误差最低、下游推理准确率最高 |

### 关键发现
- **可执行世界带来最大跃升，反馈闭环继续显著增效**：在 CLEVRER 上，仅给 VLM 提供结构化感知结果只提升了 6.67 个百分点（35.40% → 42.07%），而引入单次可执行仿真便把总准确率推至 75.40%，其中反事实准确率从 9.73% 暴涨 61.08 个百分点至 70.81%；完整 ATW 的反馈驱动修正进一步在 CLEVRER 和 ContPhy 上分别带来 +6.90 与 +8.92 个百分点的增益。
- **拟合精度与物理后端保真度共同决定推理上限**：在等仿真预算下，CEM 相比随机搜索将 CLEVRER 中位轨迹 RMSE 压低近 5 倍（0.035 m → 0.0077 m），准确率从 43.45% 跃升至 82.76%，在 ContPhy 上也从 60.62% 提升至 67.69%；固定 CEM 时，Warp 后端同样显著优于 MuJoCo 与 PhysMind 简化模型，说明系统辨识与仿真器精度缺一不可。
- **跨骨干模型与身份绑定高度关键**：将默认骨干换为 Qwen3-VL-235B-A22B 后，ATW 依然在 CLEVRER 上将纯视频推理从 38.85% 提升至 76.32%（+37.47 pts），在 ContPhy 上从 45.23% 提升至 62.46%（+17.23 pts）；若去掉外观卡与实体身份绑定，CLEVRER 与 ContPhy 准确率会分别骤降 12.19 与 5.54 个百分点（82.30% → 70.11%、68.00% → 62.46%）。
- **在刚体、属性推断与真实反事实场景表现尤为突出，但在复杂连续介质反事实上仍有差距**：CLEVRER 上 ATW 全面领先 GPT-5.5（+13.58 pts）和 PhysMind（+8.27 pts），真实台球反事实高达 85.00%（领先 GPT-5.5 达 50 个百分点）；但在 ContPhy 的反事实子集上（63.03%）仍落后 GPT-5.5（69.49%）6.46 个百分点，说明软体/布料/流体在干预后的精细建模仍是难点。

## 亮点与洞察
- **用单向提交隔离「建模」与「探测」**：World Modeling 允许反复推翻感知与材质假设，而一旦提交基准世界就进入只读锁定状态，World Probing 只能在其上做非破坏性分支实验。这种设计既释放了智能体纠错的灵活性，又从机制上杜绝了「为了凑出某个选项而倒改物理世界」的数据泄漏式作弊，同时让多题共享一次校准开销。
- **把多物理场引擎封装成带溯源的语义工作空间**：PolyWorld Engine 不让 VLM 直接写易错的仿真代码，而是提供按材质条件暴露的高层语义工具，并在每次返回中附带世界 ID、时间区间与来源标记。这种「语义原语 + 显式溯源」的接口范式，完全可以迁移到机器人操作规划、科学实验仿真或三维空间推理智能体中，大幅降低长程工具调用的幻觉与串台风险。
- **以拟合残差作为高层模型纠错的触发信号**：ATW 不把系统辨识仅仅视为数值拟合，而是让持续不降的轨迹或形变误差反馈给建模智能体，促使其意识到物理表征本身选错了（例如刚体误判替代软体）。这种「底层数值优化失败 → 触发高层符号假设切换」的联动机制，是神经符号物理推理非常值得借鉴的通用范式。

## 局限与展望
- **单向阶段划分无法修复滞后暴露的建模缺陷**：一旦提交基准世界进入探测阶段，即便探测过程中发现基准世界漏建了某个隐蔽约束或初始条件存在偏差，探测智能体也无法重新打开建模阶段进行修正；未来可引入受控的、带一致性审计的回退重建模机制。
- **复杂连续介质的反事实建模与真实世界长程预测仍有短板**：在 ContPhy 反事实问题上 ATW 落后 GPT-5.5 达 6.46 个百分点，在真实弹跳球与玩具车预测上准确率为 70.00% 和 60.00%，反映出单目视觉下的三维几何噪声、遮挡以及连续介质高维接触参数仍会放大长程推演误差；结合更强的多视角/生成式先验或可微物理梯度来加速高维连续介质辨识是值得探索的方向。
- **推理延迟、仿真预算与工具栈依赖未做系统定量分析**：论文依赖 SAM 3、Track4World、Depth Anything 3、SAM 3D Objects、FoundationPose 与 GPU 上的 Warp 仿真器，但正文未报告单视频平均推理耗时、VLM token 消耗及 CEM 仿真步数开销，限制了对实际部署成本与实时性的评估。

## 相关工作与启发
- **vs PhysMind (Yang et al., 2026)**：两者同属免训练的「视频转可执行世界」物理推理路线，但 PhysMind 依赖更固定、简化的物理模型与预设流程；ATW 将其扩展为覆盖刚体与四类连续介质的通用 Warp 引擎 PolyWorld Engine，并引入阶段内反馈驱动的自适应建模与分支探测，在 CLEVRER 上领先 PhysMind 8.27 个百分点（80.82% vs 72.55%），且能直接推广至 ContPhy。
- **vs LLMPhy (Cherian et al., 2026) & VDAWorld (O'Mahony et al., 2025)**：LLMPhy 用黑盒参数搜索结合固定物理引擎，VDAWorld 从静态图文做场景抽象；ATW 则从动态视频中按需构建并校准异构多物理场世界，通过 CEM 渐进时间窗拟合与多分支反事实实验应对隐含动力学问题。
- **vs Video-R1 / Chain-of-Frames 等微调视频推理 VLM**：后者试图通过强化微调或帧级思维链让 VLM 内化物理规律，在跨材质与反事实任务上依然容易失效（Chain-of-Frames 在 ContPhy 反事实仅 10.24%）；ATW 免训练地用外部可执行物理仿真补齐因果推演短板，且在 Gemini-3-Flash 与 Qwen3-VL-235B-A22B 上均能带来大幅正增益。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将多物理场仿真从固定末端工具重塑为两阶段自适应智能体工作空间，并结合语义化接口与反馈式假设修正，思路清晰且具启发性。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖刚体、四类连续介质与三类真实场景，消融细粒度拆解了感知、仿真、反馈、优化器、物理后端与跨骨干泛化，唯缺计算开销与延迟统计。
- 写作质量: ⭐⭐⭐⭐⭐ 结构紧凑、图示直观，方法与附录细节交代完整，实验对比口径透明。
- 价值: ⭐⭐⭐⭐⭐ 为通用视觉物理推理提供了强有力的免训练执行接地范式，对具身智能与世界模型工具化设计有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators](../../NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators.md)
- [\[ICLR 2026\] Reasoning in Space via Grounding in the World](../../ICLR2026/vlm_reasoning/reasoning_in_space_via_grounding_in_the_world.md)
- [\[CVPR 2026\] Thinking in Dynamics: How Multimodal Large Language Models Perceive, Track, and Reason Dynamics in Physical 4D World](../../CVPR2026/vlm_reasoning/thinking_in_dynamics_how_multimodal_large_language_models_perceive_track_and_rea.md)
- [\[ICLR 2027\] Reason Through the Latent! Making Latent Visual Reasoning Necessary](reason_through_the_latent_making_latent_visual_reasoning_necessary.md)
- [\[ICLR 2026\] SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning](../../ICLR2026/vlm_reasoning/space-eval_a_benchmark_for_real-world_multi-modal_reasoning.md)

</div>

<!-- RELATED:END -->
