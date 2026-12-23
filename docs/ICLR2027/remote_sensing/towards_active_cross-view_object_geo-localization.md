---
title: >-
  [论文解读] Towards Active Cross-View Object Geo-Localization
description: >-
  [ICLR 2027][遥感][跨视角目标地理定位] 本文提出主动跨视角目标地理定位任务（ActiveGeo）及三阶段训练框架 ActiveMoPT，使无人机智能体能够复用初始提示、按需选择新的未观测视角并自适应决定停止时机，在 MoP-UAV 上仅用平均 1.45 个视角即达到 SOTA 并在零样本测试集 ActiveGeo-858 上大幅领先基线。
tags:
  - "ICLR 2027"
  - "遥感"
  - "跨视角目标地理定位"
  - "主动感知"
  - "无人机视觉"
  - "强化学习"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Towards Active Cross-View Object Geo-Localization

**会议**: ICLR 2027  
**arXiv**: [2609.19662](https://arxiv.org/abs/2609.19662)  
**OpenReview**: [https://openreview.net/forum?id=AMxZBBqCXB](https://openreview.net/forum?id=AMxZBBqCXB)  
**领域**: 遥感  
**关键词**: 跨视角目标地理定位, 主动感知, 无人机视觉, 强化学习, GRPO  
**网页版**: [https://papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/](https://papernotes.org/ICLR2027/remote_sensing/towards_active_cross-view_object_geo-localization/)  

## 一句话总结
本文提出主动跨视角目标地理定位任务（ActiveGeo）及三阶段训练框架 ActiveMoPT，使无人机智能体能够复用初始提示、按需选择新的未观测视角并自适应决定停止时机，在 MoP-UAV 上仅用平均 1.45 个视角即达到 SOTA 并在零样本测试集 ActiveGeo-858 上大幅领先基线。

## 研究背景与动机
跨视角目标地理定位（CVOGL）旨在根据查询图像（如无人机、手机或车载视角）中指定的目标提示，在卫星参考图像上精确定位同一地理目标。从最早形式化该任务的 DetGeo，到近期的 GeoFormer、OCGNet、TROGeo、ReCOT，再到支持点、框、语言多模态提示的 MoPT，现有方法在跨视角特征对齐与提示编码上已经相当成熟。然而，这些方法无一例外都停留在「被动定位」范式——输入查询图像在推理前就被完全固定，模型只能硬着头皮从这一张可能被遮挡、尺度失真或视角极端的画面里预测卫星图上的边界框。

这一局限的根本矛盾在于：真实场景中的无人机等具身智能体天生具备高机动性，完全可以在当前观测不利时主动飞往新视角获取更清晰的空间上下文；但将其引入 CVOGL 并非简单地「多拍几张图」就能解决。首先，目标提示（点/框/文字）只会在初始视角给出一次，智能体移动后要求用户反复重新标注是不现实的，模型必须在新视角中持续追踪初始指定的目标；其次，未飞往的候选视角在决策前不可见，智能体只能依据当前定位状态与历史观测去猜测「飞去哪里更有信息量」；最后，每次移动和观测都伴随时间、能耗与计算开销，盲目采集冗余视角不仅低效，还可能引入噪声拉低原本正确的预测。

本文的切入角度是将具身决策引入 CVOGL，正式提出主动跨视角目标地理定位任务（ActiveGeo），并以支持多模态提示的 MoPT 为底座构建 ActiveMoPT 智能体。**核心 idea：将多视角目标定位与主动视角决策解耦为「多视角保提示适配 → 轨迹引导策略初始化（SFT）→ 成本感知策略精炼（GRPO）」三阶段训练，让定位器在不重复提示下稳步融合新视角，再通过带视角开销惩罚的闭环强化学习学会「该看哪、何时停」。**

## 方法详解

### 整体框架
ActiveMoPT 由**多视角定位器（Multi-View Localizer）**和**动作策略（Action Policy）**两大模块组成，在 $t=1$ 仅观测初始无人机视角时，其定位器与预训练的 MoPT 完全等价。每轮交互中，定位器接收新采集的无人机图像并更新携带初始目标信息的查询状态，进而在卫星参考图上输出当前的目标边界框预测；随后，动作策略结合当前查询状态与「已观测/未观测视角历史嵌入」，决定立即输出 `Stop` 结束任务，或输出 `Continue` 并从未观测的 54 个离散预设无人机视角 ID 中选出下一个观测视角。整个系统通过三阶段逐步训练：第一阶段训练多视角定位器，第二、三阶段冻结定位器并先后用 SFT 和 GRPO 训练动作策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["输入：卫星图 + 初始无人机视角<br/>与多模态提示 (P/B/L)"] --> B["初始提示-无人机交互<br/>冻结编码器与 Attn_init 得 Q_1"]
    subgraph S1["多视角保提示适配"]
        direction TB
        C["共享多视角交叉注意力 Attn_mv<br/>逐步将新视角特征融合至 Q_t"] --> D["卫星图解码与保优提质损失 L_PI<br/>输出当前框预测 b_t"]
    end
    B --> S1
    S1 --> E["动作策略网络 (770K 参数)<br/>融合当前状态与观测历史嵌入"]
    E -->|Stop 终止| F["输出最终卫星图定位框 b_t"]
    E -->|Continue 选未观测视角 ID| G["轨迹引导策略初始化 (SFT)<br/>离线贪心 Oracle 轨迹冷启动"]
    G --> H["成本感知策略精炼 (GRPO)<br/>增益-成本奖励闭环优化"]
    H -->|采集新无人机视角| C
```

### 关键设计

**1. 多视角保提示适配：无重复提示下稳步融合多视角证据**

现有单视角定位器 MoPT 只会在第一张无人机图上用提示 token 做一次交叉注意力交互；若直接把同一个初始注意力模块 `Attn_init` 复用到后续没有提示的新视角上，会破坏原本的提示-视觉对齐，导致双视角 mIoU 从 0.392 暴跌至 0.155。为此，ActiveMoPT 冻结视觉编码器（DINOv2-Base）、语言编码器（CLIP ViT-L/14）以及 `Attn_init`，将第一帧生成的初始查询 token 作为携带目标身份的「锚点」，并引入一个独立且跨步共享的多视角交叉注意力模块 `Attn_mv`，把上一步的查询 token 作为 query、新视角无人机特征作为 key/value 递归更新：

$$\mathbf{Q}_t = \operatorname{Attn}_{\mathrm{mv}}\left(\mathbf{Q}_{t-1}, \mathbf{F}_{\mathrm{UAV}_t}\right), \quad t = 2, \ldots, T$$

仅靠标准检测损失还不足以防止低质量新视角把原本定位正确的样本「越改越差」。为此作者设计了**保优提质损失（Preserve-Improve Loss, $\mathcal{L}_{\mathrm{PI}}$）**：以定位成功阈值 $\tau=0.5$ 区分初始预测的成败——若首步已成功（$u_1^i \ge \tau$），只要融合后的最终 IoU $u_T^i$ 不掉出阈值就不加惩罚，防止好样本退化；若首步失败（$u_1^i < \tau$），则同时惩罚「比首步更差」以及「仍未达到 $\tau$」两项，驱动模型借新视角翻盘：

$$\mathcal{L}_{\mathrm{PI}}^{i}=\begin{cases}\max\left(0,\tau-u_{T}^{i}\right), & u_{1}^{i}\geq\tau,\\[4pt] \max\left(0,u_{1}^{i}-u_{T}^{i}\right)+\max\left(0,\tau-u_{T}^{i}\right), & u_{1}^{i}<\tau.\end{cases}$$

训练时总损失 $\mathcal{L}_{\mathrm{MV}}=\mathcal{L}_{\mathrm{Det}}^{(1)}+\mathcal{L}_{\mathrm{Det}}^{(T)}+\mathcal{L}_{\mathrm{PI}}$ 只监督首步和末步的检测框，而不在每个中间步都加检测损失。因为中间查询状态既要服务当前定位、又要为后续视角融合保留表征空间，强行在每步贪心压低单步检测损失反而会限制共享更新模块整合长序列的能力。

**2. 轨迹引导策略初始化（SFT）：用离线贪心 Oracle 为主动决策冷启动**

由于候选视角图像在真正飞过去之前完全不可见，如果直接从随机策略做强化学习，智能体会在 54 个离散视角与停止动作的庞大空间里低效乱撞。因此在冻结多视角定位器后，作者先利用训练集中全部视角与真值框均已知的条件，离线构造贪心 Oracle 轨迹数据来对仅 770K 参数的轻量策略网络（包含 `Stop Head` 与 54 分类 `View Head`）做监督微调。

具体地，在每一步评估冻结定位器在当前观测历史下的 IoU $u_t$，若已超过 0.70 则直接标记 `Stop`；否则遍历所有尚未观测的候选视角，计算加入该视角后的 IoU 增益 $\Delta u_t^{(v)} = u_{t+1}^{(v)} - u_t$。只有当最大增益超过经验阈值 0.015 时，才标记 `Continue` 并将该最优视角加入历史继续推演（单条轨迹最多 7 个视角），否则标记 `Stop`。策略网络输入当前状态与表示「各视角是否已观测」的二值观测历史嵌入，用停止二分类交叉熵与已观测掩码后的视角多分类交叉熵之和 $\mathcal{L}_{\mathrm{SFT}}=\mathcal{L}_{\mathrm{stop}}+\mathcal{L}_{\mathrm{view}}$ 进行训练，使智能体快速掌握基本视角偏好与初步停止意识。

**3. 成本感知策略精炼（GRPO）：用增益-成本奖励与中心距离塑形平衡精度与开销**

SFT 模仿的贪心 Oracle 依赖固定的 0.015 增益阈值，且没有显式衡量采集新视角的代价，导致策略偏激进（平均采集 1.886 个视角）。第三阶段保持定位器冻结，在闭环交互中用 GRPO 进一步优化策略网络。作者设计了逐 step 的**增益-成本奖励（Gain-Cost Reward）**：记截至第 $t$ 步为止的历史最高 IoU 为 $u_t^{\max}$，若选择 `Stop` 则当步奖励为 0；若选择 `Continue`，则以新视角带来的最高 IoU 净增量减去单视角采集成本 $\lambda$ 作为奖励。

一个很实用的细节是稀疏奖励处理：当初始预测完全偏移、导致 $u_t^{\max}=0$ 且新视角下 $u_{t+1}=0$ 时，IoU 无法区分预测框究竟是在靠近还是远离目标，纯扣成本 $\lambda$ 会诱导策略过早放弃。因此此时切换为归一化中心距离的改善量 $\Delta \rho_t = \rho_t^{\min} - \rho_{t+1}$（预测框越靠近真值中心越大）来提供稠密梯度：

$$r_{t}=\begin{cases}0, & d_{t}=\textsc{Stop},\\[4pt] \Delta\rho_{t}-\lambda, & d_{t}=\textsc{Continue},\; u_{t}^{\max}=0,\; u_{t+1}=0,\\[4pt] (u_{t+1}-u_{t}^{\max})-\lambda, & \text{otherwise}.\end{cases}$$

从当前步累加到轨迹结束的回报 $R=\sum_{k=t}^{T-1} r_k$ 会在同一起点采样的 32 条轨迹组内做标准化得到组相对优势 $A$，再配合裁剪代理目标与对冻结 SFT 策略的 KL 正则（$\epsilon_c=0.2, \beta=0.02$）更新策略。这样智能体便能摆脱人工阈值束缚，在定位增益与观测成本之间找到更优折中。

### 一个完整示例
以附录 Fig. 5 中的困难样本为例：任务从 1 张初始无人机视角与多模态目标提示出发，冻结的 `Attn_init` 提取出初始查询状态，此时首步在卫星图上的预测完全偏移（IoU = 0.000）。动作策略读取当前状态与历史观测掩码，判断置信度不足且存在高价值未观测视角，选择 `Continue` 并挑出朝向与卫星图更一致的第 2 个无人机视角（例如数据集中高频被选中的 54 号视角）；`Attn_mv` 融合新视角后，预测框开始向目标靠拢（IoU 升至 0.033，中心距离明显缩小）。策略继续请求第 3 个视角补充空间上下文，融合后定位框准确锁定目标（IoU 跃升至 0.608），随后策略输出 `Stop` 结束交互并返回最终结果，全程仅消耗 3 个视角便完成翻盘。

### 损失函数 / 训练策略
- **阶段 1（多视角保提示适配）**：从 MoPT 权重初始化（DINOv2-Base + CLIP ViT-L/14，输入尺寸 $512\times 512$，256 维状态，100 个 object queries），冻结编码器与 `Attn_init`。使用 $\mathcal{L}_{\mathrm{MV}}$ 训练 24 epochs，学习率 $5\times 10^{-5}$，每条训练轨迹随机采样 2-4 个无人机视角及 P/B/L 的非空提示子集；$\mathcal{L}_{\mathrm{PI}}$ 中 $\tau=0.5$，三项权重 $(w_s, w_m, w_r)=(3, 1, 0.5)$。
- **阶段 2（轨迹引导策略初始化）**：冻结定位器，仅训练 770K 参数的动作策略 24 epochs，学习率 $10^{-4}$；Oracle 构造采用停止阈值 IoU > 0.70、最小增益阈值 0.015、最大视角数 7。
- **阶段 3（成本感知策略精炼）**：从闭环表现最佳的 SFT 检查点出发，继续冻结定位器，用 GRPO 训练 2 epochs，学习率 $10^{-5}$，每组采样 32 条轨迹，$\epsilon_c=0.2$，$\beta=0.02$，视角采集成本 $\lambda=0.01$。推理阶段同样设最大 7 视角上限，评估时策略完全不可见真值 IoU。

## 实验关键数据

### 主实验
在 MoP-UAV（100 个测试场景，17,447 个目标测试回合）与本文新建的零样本基准 ActiveGeo-858（源自 GeoText-1652 测试集，与 MoP-UAV 严格无重叠，858 个场景、1,716 个目标）上，ActiveMoPT 在所有空间与多模态提示协议下均取得最佳性能：

| 提示协议 | 方法 | MoP-UAV mIoU | MoP-UAV Acc@.50 | MoP-UAV 平均视角 | ActiveGeo-858 mIoU | ActiveGeo-858 Acc@.50 | ActiveGeo-858 平均视角 |
|---------|------|--------------|-----------------|------------------|--------------------|-----------------------|------------------------|
| Point (P) | DetGeo | 0.327 | 0.321 | 1.000 | 0.287 | 0.270 | 1.000 |
| Point (P) | OCGNet | 0.335 | 0.337 | 1.000 | 0.255 | 0.210 | 1.000 |
| Point (P) | ReCOT | 0.318 | 0.280 | 1.000 | 0.367 | 0.346 | 1.000 |
| Point (P) | TROGeo | 0.314 | 0.265 | 1.000 | 0.293 | 0.213 | 1.000 |
| Point (P) | MoPT | 0.368 | 0.405 | 1.000 | 0.381 | 0.379 | 1.000 |
| Point (P) | **ActiveMoPT (Ours)** | **0.384** | **0.420** | 1.291 | **0.391** | **0.409** | 1.195 |
| Box (B) | MoPT | 0.373 | 0.407 | 1.000 | 0.386 | 0.405 | 1.000 |
| Box (B) | **ActiveMoPT (Ours)** | **0.389** | **0.432** | 1.384 | **0.414** | **0.451** | 1.429 |
| P+B | MoPT | 0.375 | 0.405 | 1.000 | 0.394 | 0.421 | 1.000 |
| P+B | **ActiveMoPT (Ours)** | **0.395** | **0.434** | 1.403 | **0.422** | **0.476** | 1.371 |
| P+B+L | MoPT | 0.390 | 0.436 | 1.000 | - | - | - |
| P+B+L | **ActiveMoPT (Ours)** | **0.414** | **0.478** | 1.450 | - | - | - |

### 消融实验
在 MoP-UAV（P+B+L 提示）上对多视角适配组件、策略训练阶段、采集成本 $\lambda$ 以及策略设计细节的系统消融如下：

| 配置 | 视角模式 | mIoU | Acc@.25 | Acc@.50 | 平均视角 | 说明 |
|------|----------|------|---------|---------|----------|------|
| 仅复用 `Attn_init` + $\mathcal{L}_{\mathrm{PI}}$ | 固定 2 视角 | 0.155 | 0.255 | 0.051 | 2.000 | 无独立 `Attn_mv` 导致严重崩塌（单视角 0.392） |
| `Attn_init` + `Attn_mv`（无 $\mathcal{L}_{\mathrm{PI}}$） | 随机 1-4 视角 | 0.393 | 0.637 | 0.446 | 2.500 | 避免崩塌，但随机加视角增益有限 |
| 完整定位器（+ $\mathcal{L}_{\mathrm{PI}}, \tau=0.5$） | 随机 1-4 视角 | 0.396 | 0.636 | 0.454 | 2.500 | $\mathcal{L}_{\mathrm{PI}}$ 提升多视角稳定性；固定 4 视角达 0.400 |
| 被动基线（MoPT） | 固定 1 视角 | 0.390 | 0.639 | 0.436 | 1.000 | 单视角参考基线 |
| ActiveMoPT（仅 SFT） | 自适应 | 0.411 | 0.657 | 0.474 | 1.886 | 主动选视角显著超越随机 4 视角，但视角偏多 |
| ActiveMoPT（SFT+GRPO, $\lambda=0$） | 自适应 | 0.417 | - | 0.479 | 1.933 | 零成本下精度最高，但采集最激进 |
| **ActiveMoPT（SFT+GRPO, $\lambda=0.01$）** | **自适应** | **0.414** | **0.659** | **0.478** | **1.450** | 默认配置：比 SFT 少 23% 视角且精度更高 |
| ActiveMoPT（SFT+GRPO, $\lambda=0.1$） | 自适应 | 0.405 | - | 0.463 | 1.000 | 成本过高导致策略退化为始终首步停止 |
| 去掉观测历史嵌入 | 自适应 | 0.411 | 0.657 | 0.470 | 1.304 | 无法感知覆盖进度，倾向过早停止 |
| 去掉零 IoU 时的 $\Delta \rho_t$ 奖励项 | 自适应 | 0.411 | 0.654 | 0.473 | 1.235 | 困难样本缺乏稠密信号，策略提早放弃 |

### 关键发现
- **独立多视角模块与主动选视角缺一不可**：直接复用 `Attn_init` 处理后续无提示视角会导致定位崩塌（mIoU 跌至 0.155）；引入 `Attn_mv` 和 $\mathcal{L}_{\mathrm{PI}}$ 后，即使随机加到 4 个视角也只能达到 0.400 mIoU，且在 2-3 个视角后趋于饱和；而学习到的主动策略仅用 1.450 个视角就做到 0.414 mIoU，说明「选对视角」远比「盲目多看」重要。
- **GRPO 在不掉点的前提下显著砍掉冗余观测**：相比仅用 SFT 的策略（1.886 视角，0.411 mIoU），加入成本感知 GRPO（$\lambda=0.01$）将平均视角数压缩至 1.450，同时 mIoU 与 Acc@.50 反而分别提升至 0.414 和 0.478。而当 $\lambda$ 调大到 0.1 时，策略会直接退化回 1.000 视角的被动模式。
- **纯语言提示（L）提升有限，空间提示受益最大**：在 MoP-UAV 上，纯语言提示 L 的 mIoU 停留在 0.365（Acc@.25 甚至略低于 MoPT 的 0.611，为 0.600），说明仅靠语义描述跨多视角锚定同一小目标仍存在歧义；一旦结合点或框（如 P+B、B+L、P+B+L），mIoU 提升高达 +0.020 至 +0.024，在零样本 ActiveGeo-858 的 P+B 协议下 Acc@.50 更是从 0.421 跃升至 0.476（+5.5%）。
- **策略自发学会偏好「易与卫星图对齐」的视角且不会坍缩**：统计显示第二步最常选 54 号视角（30.44%），其俯视朝向与空间布局更接近卫星图，但策略并未坍缩到单一 ID，第三步主导视角会动态切换至 45、37、53 号等互补视角。

## 亮点与洞察
- **精准切中「被动 CVOGL → 主动具身感知」的范式空白**：论文不仅提出 ActiveGeo 问题定义与零样本测试集 ActiveGeo-858，还明确抽象出「单次提示复用、不可见视角决策、精度-成本权衡」三个核心约束，使整个问题建模紧凑且贴近无人机真实作业场景。
- **零 IoU 场景的中心距离奖励塑形（$\Delta \rho_t$）非常务实**：定位任务在初期完全跑偏时 IoU 恒为 0，直接做 RL 极易被视角成本项劝退而退化成被动单视角模型；仅在 $u_t^{\max}=u_{t+1}=0$ 时平滑切换到中心距离改善量，既不干扰高 IoU 阶段的精准优化，又为困难样本保留了持续探索的梯度。
- **轻量外挂策略 + 冻结定位器的解耦思路易于迁移**：动作策略仅有 770K 参数，全程冻结重型多模态定位器进行 SFT 与 GRPO，大幅降低了闭环强化学习的训练成本；这套「首步冻结保原能力 + 轻量共享适配层 + 成本感知 GRPO 停机策略」的范式可直接迁移到主动视觉问答、多视角 3D 目标检测及主动医学影像采样等任务。

## 局限与展望
- **离散视角空间假设尚未建模连续运动控制**：作者在附录 C.5 坦承，当前动作空间沿用 University-1652 的 54 个预设离散视角 ID，将其建模为分类问题，未考虑无人机在三维空间中的连续飞行轨迹、真实飞行能耗差异（飞向相邻视角与飞向对侧视角的实际代价被等价为同一常数 $\lambda$）以及避障约束。
- **纯语言提示（L）下的跨视角目标漂移仍未解决**：Table 1(c) 显示在仅提供文本提示 L 时，ActiveMoPT 多看了 0.478 个视角却未能提升 mIoU（仍为 0.365，Acc@.25 略降），说明没有空间先验锚定时，`Attn_mv` 在新视角中容易出现目标身份漂移。
- **未来改进方向**：一是将离散视角 ID 升级为基于相对位姿增量的连续视角规划，并将成本项 $\lambda$ 替换为与三维飞行距离挂钩的路径代价；二是引入视角几何先验（如相对航向角/俯仰角编码）辅助策略泛化到视角布局不同于 University-1652 的新无人机平台。

## 相关工作与启发
- **vs MoPT（AAAI 2026）**：MoPT 提出了支持点、框、语言多模态提示的被动单视角 CVOGL 框架与 MoP-UAV 基准；ActiveMoPT 直接以 MoPT 为首步定位底座，新增共享多视角交叉注意力、保优提质损失与 SFT+GRPO 动作策略，使其升级为主动多视角智能体，在单视角下与 MoPT 保持一致，多视角下全面超越。
- **vs ReCOT（ECCV 2026）**：ReCOT 通过在单张固定查询图像上进行多轮循环推理来细化卫星图定位（如 6 步循环），属于「计算维度」的迭代优化；而 ActiveMoPT 通过主动采集新的物理观测视角在「信息维度」消除遮挡与视角歧义，两者在思路上正交，未来甚至可以结合。
- **vs DetGeo / OCGNet / TROGeo**：这些经典与近期 CVOGL 方法均聚焦于单视角点提示下的跨视角特征交互与分割/回归解码，无法处理多模态提示也不具备主动视角获取能力；在 ActiveGeo-858 零样本评测中，ActiveMoPT 相比这些方法在 mIoU 和 Acc@.50 上均有大幅领先。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将主动感知与成本感知决策系统引入跨视角目标地理定位，提出清晰的任务定义、三阶段训练框架与零样本评测集。
- 实验充分度: ⭐⭐⭐⭐☆ 在 MoP-UAV 与新建零样本集 ActiveGeo-858 上覆盖多模态提示与细致消融，但视角动作仍局限于离散预设 ID，缺少真实飞行距离成本建模。
- 写作质量: ⭐⭐⭐⭐⭐ 问题动机、三阶段方法逻辑与附录消融讨论（包括损失权重、监督步数、视角分布）条理非常清晰，易于复现与理解。
- 价值: ⭐⭐⭐⭐☆ 为无人机具身定位与主动跨视角感知提供了扎实的基线、评测集和可复用的轻量 RL 停机/选视角范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] MOGeo: Beyond One-to-One Cross-View Object Geo-localization](../../CVPR2026/remote_sensing/mogeo_beyond_one-to-one_cross-view_object_geo-localization.md)
- [\[ICCV 2025\] GeoExplorer: Active Geo-Localization with Curiosity-Driven Exploration](../../ICCV2025/remote_sensing/geoexplorer_active_geo-localization_with_curiosity-driven_exploration.md)
- [\[ECCV 2024\] ConGeo: Robust Cross-View Geo-Localization Across Ground View Variations](../../ECCV2024/remote_sensing/congeo_robust_cross-view_geo-localization_across_ground_view_variations.md)
- [\[CVPR 2026\] RHO: Robust Holistic OSM-Based Metric Cross-View Geo-Localization](../../CVPR2026/remote_sensing/rho_robust_holistic_osm-based_metric_cross-view_geo-localization.md)
- [\[CVPR 2026\] Geo2: Geometry-Guided Cross-view Geo-Localization and Image Synthesis](../../CVPR2026/remote_sensing/geo2_geometry-guided_cross-view_geo-localization_and_image_synthesis.md)

</div>

<!-- RELATED:END -->
