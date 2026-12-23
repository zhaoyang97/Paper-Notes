---
title: >-
  [论文解读] Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving
description: >-
  [ICLR 2027][自动驾驶][接地规划] 本文提出面向物理智能自动驾驶的接地规划框架 GroundAct，通过 Token-as-Reference 接口将离散推理中提及的关键交通参与者直接绑定到模型内部可寻址的连续实体状态，并在流匹配规划阶段仅依据被引用实体的预测物理交互对轨迹速度场做选择性残差修正，使 3.9B 模型在开环与闭环基准上整体可匹敌并在多项指标上超越 34B 规模的 Alpamayo 2 Super。
tags:
  - "ICLR 2027"
  - "自动驾驶"
  - "接地规划"
  - "实体引用"
  - "视觉语言动作模型"
  - "流匹配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving

**会议**: ICLR 2027  
**arXiv**: [2610.07521](https://arxiv.org/abs/2610.07521)  
**OpenReview**: [https://openreview.net/forum?id=nYiGxv1qqJ](https://openreview.net/forum?id=nYiGxv1qqJ)  
**领域**: 自动驾驶  
**关键词**: 自动驾驶, 接地规划, 实体引用, 视觉语言动作模型, 流匹配  
**网页版**: [https://papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/](https://papernotes.org/ICLR2027/autonomous_driving/grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/)  

## 一句话总结
本文提出面向物理智能自动驾驶的接地规划框架 GroundAct，通过 Token-as-Reference 接口将离散推理中提及的关键交通参与者直接绑定到模型内部可寻址的连续实体状态，并在流匹配规划阶段仅依据被引用实体的预测物理交互对轨迹速度场做选择性残差修正，使 3.9B 模型在开环与闭环基准上整体可匹敌并在多项指标上超越 34B 规模的 Alpamayo 2 Super。

## 研究背景与动机
近年来，自动驾驶视觉-语言-动作（VLA）模型越来越多地引入结构化推理，并尝试把推理接地（grounding）到因果链（如 Alpamayo-R1）、空间坐标或边界框（如 SpanVLA、AutoVLA）、以及预测的未来图像或潜变量动力学状态（如 FSDrive、LCDrive、DynVLA）上。这些方法显著提升了模型解释场景与说明意图的能力，但它们几乎都共享同一种接口范式——作者将其概括为 Token-as-Content：凡是需要接地的信息，都被序列化并写进生成的文本或视觉/潜变量 token 中，再由后续推理或动作头以普通上下文的方式消费。

这种做法暴露出一个被忽视的鸿沟：在自动驾驶里，推理本身不是终点，最终输出的是控制车辆行驶的物理轨迹。作者在 PAI-AV* 安全关键样本上的审计表明，即便模型在因果、语义或时空层面给出了完全正确的接地推理，最终规划出的轨迹依然可能发生碰撞（即 Grounding-to-Plan Transfer Gap）。其根本原因在于，同一段正确的推理文本（例如“前方汇入车辆较近，需要减速让行”）在不同物理距离与相对速度下对应的安全速度曲线截然不同；一旦把物理实体的连续状态压扁成离散内容 token，推理阶段识别出的关键对象就失去了与下游连续动作生成之间的显式物理约束，无法保证“推理选中的对象”真正主导“轨迹怎么改”。

从物理智能视角出发，自车行驶在一个由具体物理实体及其交互构成的世界中，任何机动动作的可行性都取决于关键实体的精确几何与运动状态。因此，本文提出将“物理实体”作为推理与规划共享的接地单元，不再把几何信息序列化为文本，而是让推理通过轻量级符号引用指向模型内部保留的连续实体状态，并把这条引用链一路延续到动作专家的迭代求精中。**核心 idea：提出接地规划（grounded planning）范式与 GroundAct 框架，用 Token-as-Reference 在推理与规划间保持被选中实体的连续状态可寻址，并在流匹配规划中仅基于被引用实体与当前候选轨迹的预测物理交互执行选择性残差修正。**

## 方法详解

### 整体框架
GroundAct 由 Qwen3-VL-2B 多模态推理主干（2.1B）与基于流匹配（flow matching）的连续动作专家（1.8B）组成，总参数量 3.9B。模型接收 4 帧按时间排列的前向广角相机图像及驾驶上下文，首先在预填充阶段通过可学习实体查询聚合出场景内可寻址的连续实体状态池；接着在自回归推理阶段通过 Token-as-Reference 机制交替生成普通文本和实体引用 token，将推理选中的关键对象动态绑定到对应的连续状态；最后在连续规划阶段，动作专家在保留完整场景上下文的同时，仅取出被引用实体的状态，与每一步迭代演化中的自车候选轨迹做物理交互评估，并通过门控残差适配器选择性地修正基础速度场，输出 6.4 s（64 步，10 Hz）规划轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["4 帧前视图像 + 驾驶上下文"] --> B["预填充期实体表征<br/>64 个实体查询聚合连续状态池"]
    B --> C["Token-as-Reference 推理接口<br/>门控指针生成实体引用并解析回读状态"]
    C -->|输出被引用实体集合 + 推理上下文| D["交互驱动的选择性残差修正<br/>流匹配基础场 + 交互预测 + 风险门控残差"]
    D --> E["6.4 s 精细化驾驶轨迹"]
```

### 关键设计

**1. 预填充期实体表征：将场景物理实体编码为可寻址的连续状态**

要让离散推理和连续规划始终指向同一个物理对象，模型内部必须先存在一套与场景对象对齐、且在后续阶段可直接索引的连续表示。GroundAct 在多模态预填充输入末尾追加 $K=64$ 个可学习实体查询 token，使其通过自注意力聚合多帧时序视觉特征与驾驶上下文，并将 Transformer 在各查询位置输出的最终隐状态组成当前场景的实体状态池 $\mathcal{M}=\{M_i\}_{i=1}^K$。

每个槽位索引 $i$ 都是场景局部的——不同场景中同一槽位会对应不同的真实物体。为了保证状态池具备真实的物理几何含义，训练时从每个 $M_i$ 解码物体类别（含空类）与朝向 BEV 边界框，通过匈牙利匹配与 3D 标注一一对齐。这样一来，所有后续模块只需要记住索引 $i$，就能无损访问该实体的连续感知表征，而无需把坐标和尺寸写进自然语言。

**2. Token-as-Reference 推理接口：在离散推理与连续实体状态之间建立双向引用**

传统 Token-as-Content 方法在推理中提及关键车辆时，只能输出文字描述或文本坐标，既容易丢失几何精度，又无法在结构上标记“该对象需要在规划时重点约束”。GroundAct 将每个场景槽位绑定为一个轻量级离散引用 token $e_i = \langle|\text{entity } i|\rangle$，借鉴门控指针生成网络（pointer-generator）的思想，在每个解码步 $t$ 用标量门 $\pi_t = \sigma(g(h_t))$ 把概率质量拆分给普通词表与实体引用，再按推理隐状态 $h_t$ 与状态池中各 $M_i$ 的余弦相似度分配具体指向哪个实体（排除检测为空类的槽位）：

$$
p(y_{t+1}=e_i \mid h_t, \mathcal{M}) = \pi_t \,\operatorname{softmax}_i\!\left[\tau \cos(W_q h_t, W_k M_i)\right]
$$

这把“何时需要引用”和“引用哪一个物理实体”在单一的下一 token 分布中清晰解耦。更重要的是，当模型生成 $e_i$ 后，下一步解码并非只读一个抽象 ID，而是直接从状态池解析回读原始预填充状态 $M_i$，将其经投影 $P(M_i)$ 与槽位基础嵌入 $b_i$ 融合，再与共享引用嵌入 $b_{\mathrm{ref}}$ 插值送入解码器，确保后续推理和下游规划读取的是完全一致的物理实体状态。

**3. 交互驱动的选择性残差修正：仅用被引用实体的物理交互微调演化中的规划**

即便推理正确指出了关键车辆，它本身并不直接规定唯一动作——自车该减速还是微调横向位置，取决于当前候选轨迹将开向哪里。GroundAct 的基础动作专家是一个以完整 VLM 上下文为条件的流匹配轨迹生成器，在 10 步迭代积分中逐步将高斯噪声演化为动作序列。在每个求解步 $k$，模型由当前流状态 $x^{(k)}$ 和基础速度场 $v_{\mathrm{base}}^{(k)}$ 外推出当前自车候选轨迹 $\hat{P}^{(k)}$（经车辆动力学解码），然后只把推理中被引用的实体集合 $\mathcal{R}(r)$ 送入显式物理交互评估：计算这些实体与 $\hat{P}^{(k)}$ 在规划时域内的预测运动与相对交互特征 $C_i^{(k)}$（实际实现中由 4 帧观测、当前候选轨迹和有效被引用实体状态直接预测相对安全间隙 clearance）。

随后，一个置换不变的集合编码器汇总所有被引用实体的状态与交互特征得到 $z_{\mathcal{R}}^{(k)}$，轻量残差适配器 $R_\phi$ 据此预测速度场修正量，并通过门控系数 $\gamma^{(k)}$ 叠加到基础速度场上：

$$
v_{\mathrm{GroundAct}}^{(k)} = v_{\mathrm{base}}^{(k)} + \gamma^{(k)}\, R_\phi\!\left(x^{(k)}, v_{\mathrm{base}}^{(k)}, z_{\mathcal{R}}^{(k)}\right)
$$

其中 $\gamma^{(k)}$ 结合了风险锁存器（一旦预测到潜在重叠即在剩余求解步保持激活）与随流时间递增的调度函数。当推理未引用有效实体或未触发风险时，修正支路被直接旁路，完整保留基础规划器的驾驶行为；而在高风险交互中，修正量随候选轨迹的迭代演化实时更新，实现“只改该改的、不破坏原本安全的规划”。

### 损失函数 / 训练策略
GroundAct 采用分阶段解耦优化，防止下游适配破坏上游已建立的物理对应关系（共 8 个优化区间，在 32 张 A100-80GB 上用 140.5K PAI-AV 样本训练）：

- **实体状态学习**：先冻结主干预热实体查询与 3D 检测头，再联合解冻主干进行联合适配，优化 Focal 分类损失、6 维朝向 BEV 框 $L_1$ 回归损失与语言建模损失 $\mathcal{L}_{\mathrm{entity}} = \lambda_{\mathrm{cls}}\mathcal{L}_{\mathrm{cls}} + \lambda_{\mathrm{box}}\mathcal{L}_{\mathrm{box}} + \lambda_{\mathrm{LM}}\mathcal{L}_{\mathrm{LM}}$。
- **物理引用学习**：离线标注将推理文本中的指代表达与真实物体关联，每次训练迭代按 BEV 中心距离（阈值 2 m）及类别一致性动态重匹配到当前实体状态池，避免模型死记槽位编号。先对齐指针投影并初始化回读投影（保证解析出的嵌入能指回自身实体），再在冻结视觉与检测头下联合优化掩码文本/离散动作预测损失、实体指针交叉熵 $\mathcal{L}_{\mathrm{assoc}}$ 与正负样本均衡的门控损失 $\mathcal{L}_{\mathrm{gate}}$。
- **动作专家与残差蒸馏**：先用条件流匹配训练基础动作专家并冻结（流时间采样采用变换 Beta 分布 $s = 0.999(1-B)$）；接着训练物理预测模块监督未来运动或相对间隙（贴近接触区域加权更高）。最后，从冻结基础规划器的候选轨迹中筛选满足“目标间隙提升 $\ge 0.5$ m、前进进度保留 $\ge 95\%$、消除重叠且不引入新重叠”的离线教师轨迹，以 $(\lambda_{\mathrm{field}}, \lambda_{\mathrm{raw}}, \lambda_{\mathrm{step}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{smooth}}, \lambda_{\mathrm{norm}})=(1, 0.25, 2, 0.1, 0.01, 0.001)$ 蒸馏残差适配器；其中 $\mathcal{L}_{\mathrm{off}}$ 专门惩罚风险未激活时的原始残差输出，从训练期强化对安全原轨迹的保持。

## 实验关键数据

### 主实验
开环评估覆盖 PAI-AV Normal（4K）、OOD（290）以及高风险子集 PAI-AV* Safety-Critical（512），均输出 6 条 6.4 s 候选轨迹并取均值；其中 FSDrive†、AutoVLA†、SpanVLA† 为在相同 Qwen3-VL-2B 主干与 140.5K 训练数据上复现的严格对照基线。

| 模型 | 参数量 | 模式 | Normal ADE 6.4s (m)↓ | Normal Coll 5.0s (%)↓ | OOD ADE 6.4s (m)↓ | OOD Coll 5.0s (%)↓ | Safety ADE 6.4s (m)↓ | Safety Coll 5.0s (%)↓ | Safety Off-road 5.0s (%)↓ |
|------|--------|------|----------------------|-----------------------|-------------------|--------------------|----------------------|-----------------------|---------------------------|
| FSDrive† | 2.1B | 离散 | 3.112 | 10.721 | 3.404 | 20.469 | 3.823 | 20.161 | 28.394 |
| AutoVLA† | 2.1B | 离散 | 2.848 | 9.014 | 3.096 | 14.170 | 3.027 | 14.290 | 17.383 |
| LCDrive | 0.6B | 离散 | 2.615 | 9.100 | 3.268 | 17.353 | 2.633 | 12.370 | 9.668 |
| SpanVLA† | 3.8B | 离散 | 2.844 | 8.339 | 3.167 | 14.232 | 3.182 | 15.625 | 17.643 |
| Alpamayo 1.5 | 10B | 连续 | 3.647 | 12.806 | 3.528 | 21.848 | 5.396 | 29.460 | 37.402 |
| Alpamayo 2 Super | 34B | 连续 | 2.214 | **5.473** | 2.601 | **8.864** | **2.491** | 7.420 | 7.585 |
| **GroundAct (Ours)** | 3.9B | 离散 | **2.091** | 5.967 | **2.540** | 11.923 | 2.506 | **7.096** | **6.868** |
| **GroundAct (Ours)** | 3.9B | 连续 | 2.210 | 6.873 | 2.680 | 10.861 | 2.501 | 9.668 | 8.496 |

闭环评估在 AlpaSim `public_2601` 基准的 913 个仿真场景中单次 rollout 进行，各模型采用其代表性生成模式：

| 模型 | 参数量 | Progress ↑ | At-fault Coll ↓ | Off-road ↓ | Wrong lane ↓ | 距 GT 轨迹距离 (m) | 最小障碍物距离 (m) |
|------|--------|------------|-----------------|------------|--------------|--------------------|--------------------|
| FSDrive† | 2.1B | 0.604 | 0.193 | 0.271 | 0.210 | 2.577 | 4.447 |
| Alpamayo-R1 | 10B | 0.682 | 0.156 | 0.189 | 0.295 | 2.781 | 4.649 |
| AutoVLA† | 2.1B | 0.706 | 0.118 | 0.185 | 0.211 | 2.544 | 3.989 |
| LCDrive | 0.6B | 0.639 | 0.259 | 0.263 | **0.189** | 2.825 | 3.871 |
| Alpamayo 1.5 | 10B | 0.682 | 0.166 | 0.155 | 0.297 | 2.843 | 4.407 |
| SpanVLA† | 3.8B | 0.696 | 0.156 | 0.184 | 0.207 | 2.896 | 3.794 |
| Alpamayo 2 Super | 34B | 0.713 | **0.084** | **0.147** | 0.220 | 2.799 | 3.721 |
| **GroundAct (Ours)** | 3.9B | **0.752** | 0.105 | 0.153 | 0.207 | 2.511 | 3.641 |

### 消融实验
在 PAI-AV* Safety-Critical（连续模式）上逐步开启实体接地（Ground）、实体引用推理（Reference）和交互残差修正（Act）：

| 配置 | ADE 2.5s (m)↓ | ADE 6.4s (m)↓ | Coll 2.5s (%)↓ | Coll 5.0s (%)↓ | Off-road 2.5s (%)↓ | Off-road 5.0s (%)↓ |
|------|---------------|---------------|----------------|----------------|--------------------|--------------------|
| VLM backbone | 0.551 | 3.498 | 1.465 | 17.741 | 2.637 | 19.857 |
| + Spatial grounding (Ground) | 0.479 | 2.985 | 1.237 | 13.639 | 1.855 | 17.415 |
| + Grounded reasoning (Ground + Ref) | 0.463 | 2.581 | 0.716 | 11.979 | 1.302 | 12.988 |
| **GroundAct (Ground + Ref + Act)** | **0.431** | **2.501** | **0.488** | **9.668** | **1.042** | **8.496** |

引用依赖性干预实验（以 GroundAct 完整策略为基准，报告移除或替换被引用实体后碰撞率的绝对增幅）：

| 引用干预方式 | PAI-AV* Safety 碰撞率增幅 | PAI-AV OOD 碰撞率增幅 | 说明 |
|--------------|---------------------------|-----------------------|------|
| 无引用（No reference） | +4.54 pp | +7.03 pp | 旁路残差修正，退回基础规划器 |
| 同类干扰物（Matched distractor） | +3.15 pp | +7.67 pp | 替换为相近距离、与基础轨迹间隙 $\ge 1$ m 的同类实体 |
| 最近实体（Nearest entity） | +1.43 pp | +2.61 pp | 启发式选择距离最近的实体 |
| 最高预测风险实体（Highest predicted risk） | +1.26 pp | +1.51 pp | 启发式选择预测风险最高的实体 |

### 关键发现
- **三个阶段呈递进增益，且交互修正对安全性的拉动最显著**：从表 3 看，在已有空间接地和引用推理基础上加入交互残差修正（Act），5.0 s 碰撞率再降 2.311 个百分点（11.979% → 9.668%），5.0 s 冲出道路率再降 4.492 个百分点（12.988% → 8.496%），证明显式物理交互通路是把接地转化为安全动作的关键一环。
- **闭环安全性并非靠“保守龟速”换来**：在 AlpaSim 上，GroundAct 是唯一在 Progress 与三项安全指标上全部位列前二的模型（Progress 0.752 居首，高于 34B 且经 RL 后训练的 Alpamayo 2 Super 的 0.713），同时偏离 GT 轨迹距离最小（2.511 m）、最小障碍物距离最紧凑（3.641 m），说明其通过精准的选择性修正实现了高效且贴近人类驾驶的通行。
- **选择性修正的保真度与边际风险并存**：对原本安全的基础规划，GroundAct 有 53.9% 完全零改动（0 m）、70.4% 最大偏差不超过 3 m，但仍有 2.2% 的安全样本被修成了不安全（碰撞或冲出道路）。
- **推理-动作一致性与 3D 感知能力同步跃升**：在推理元动作（如减速、停车）与预测/真实轨迹元动作的一致性评测（表 5）中，GroundAct 的 F1 分别达到 68.44% 和 73.79%，大幅领先 Alpamayo 1.5（51.61%–55.98% 与 58.48%–58.52%）；在 BEV 3D 检测与引用评测（表 6）中，GroundAct 取得 35.96% mAP 与 75.20% Critical mIoU，超越微调后的专用检测器 PETRv2（31.27% mAP、70.29% Critical mIoU）。
- **延迟开销可控**：单张 A100-80GB 上，GroundAct 端到端推理延迟为 1.10 ± 0.19 s，仅比纯 VLM 主干（0.88 ± 0.14 s）增加 0.22 s。

## 亮点与洞察
- **精准定义并实证了“接地-规划迁移鸿沟”**：作者没有停留在让 VLM “说得更像懂物理”，而是直接审计了“推理完全接地正确时仍然撞车”的比例，并用同一推理文本对应不同安全速度曲线的案例，把问题本质钉死在 Token-as-Content 的表示瓶颈上。
- **Token-as-Reference 是极干净的神经符号桥接接口**：用轻量级槽位指针把离散自回归推理与连续预填充特征池解耦，既避免了把 3D 几何笨重地序列化进文本，又通过“回读原始预填充状态”让推理与规划共享严格一致的物理指代，且仅对被引用子集启动物理交互计算，天然实现了推理引导的计算分配。
- **在流匹配速度场而非最终轨迹上做风险门控残差修正**：相比用全局意图做 CFG 引导或事后轨迹重排，直接以个体实体交互特征修正冻结基础规划器的向量场，并叠加风险锁存器与 $\mathcal{L}_{\mathrm{off}}$ 约束，使模型既能修补高风险交互，又能在安全场景下几乎零扰动地保留原规划器风格。这一“符号引用 → 连续状态寻址 → 门控向量场残差”的思路可直接迁移到机械臂操作、多智能体导航等具身 VLA 任务中，将语言指令中的目标物体或障碍物直接锚定到 3D 物体表征并驱动扩散/流匹配策略微调。

## 局限与展望
- **陈旧引用（Stale References）问题**：作者明确指出，残差修正只作用于规划时刻在推理中被引用到的实体；若原本被遮挡的行人或车辆在执行期间突然出现，或周边实体高速机动，既有引用集合就会过时，导致修正支路缺少有效作用对象。未来需要引入前瞻性推理（anticipatory reasoning），预测哪些潜在实体会在执行期变为关键约束。
- **离线教师筛选与训练-推理分布偏移**：残差蒸馏阶段依赖真实轨迹衍生的交互特征与离线筛选的教师轨迹，而推理阶段使用的是预测的物理间隙，这种分布差异可能是造成 2.2% 安全轨迹被误修成不安全的原因之一；后续可通过在线强化学习或闭环对抗微调进一步弥合。
- **推理延迟与启发式对照边界**：当前单帧 1.10 s 延迟尚未达到高频实时控制要求（作者建议通过 TensorRT 编译或 1 Hz 高层接地规划 + 高频底层控制解耦来部署）；此外，作者也坦诚表 4(a) 虽证明了引用对规划有显著因果影响，但尚未在统计学上严格证明推理选实体一定全面优于所有启发式选实体策略，且闭环评测仅在单视角前视 4 帧与单次 rollout 下完成。

## 相关工作与启发
- **vs Alpamayo-R1 / Alpamayo 2 Super（因果链 Token-as-Content 路线）**：Alpamayo 系列通过大规模数据与 RL 后训练把因果推理写进文本并驱动动作生成，但推理与轨迹之间缺乏个体实体级的连续物理通道；GroundAct 在 3.9B 参数且无 RL 后训练下就在闭环 Progress 上超过 34B 的 Alpamayo 2 Super，但在部分开环连续指标和闭环碰撞率（0.105 vs 0.084）上仍略逊于 34B 大模型。
- **vs FSDrive / LCDrive / AutoVLA / SpanVLA（时空与语义 Token-as-Content 路线）**：这些方法把未来帧、潜变量动力学或语义边界框塞进生成 token 流中作为上下文；GroundAct 在完全对齐主干与 140.5K 数据的严格对照下，在开环和闭环的所有核心指标上全面超越或持平这些方法，验证了保留连续实体指针的价值。
- **vs UniAD / GameFormer（传统交互感知规划）与 Streaming Intent（意图引导生成规划）**：前者对场景对象做全量或固定结构的交互建模但缺乏开放推理选择，后者仅用全局离散意图通过 CFG 引导流匹配轨迹；GroundAct 把推理作为“计算选择器”，只对被点名的物理实体执行显式交互残差修正，在表达精度和计算聚焦度上取得了更好的统一。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 明确指出自动驾驶 VLA 的“接地-规划迁移鸿沟”，提出 Token-as-Reference 与实体级交互残差修正，视角犀利且架构设计干净自洽。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 Normal/OOD/Safety-Critical 三套开环基准与 913 场景 AlpaSim 闭环仿真，包含同主干同数据对照、引用干预审计、对齐度、3D 感知与延迟分析，且对失败案例和结论边界表述诚实克制。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入直观，图 1–3 与公式、附录训练细节高度对齐，结构清晰易读。
- 价值: ⭐⭐⭐⭐⭐ 不仅为自动驾驶 VLA 提供了超越纯语言/图像 CoT 的物理接地范式，对整个具身智能与机器人 VLA 的“推理到动作”接口设计都有很强的启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model](../../ICCV2025/autonomous_driving/world4drive_end-to-end_autonomous_driving_via_intention-aware_physical_latent_wo.md)
- [\[NeurIPS 2025\] Towards Physics-Informed Spatial Intelligence with Human Priors: An Autonomous Driving Perspective](../../NeurIPS2025/autonomous_driving/towards_physics-informed_spatial_intelligence_with_human_priors_an_autonomous_dr.md)
- [\[CVPR 2026\] VGGDrive: Empowering Vision-Language Models with Cross-View Geometric Grounding for Autonomous Driving](../../CVPR2026/autonomous_driving/vggdrive_empowering_vision-language_models_with_cross-view_geometric_grounding_f.md)
- [\[CVPR 2026\] EventDrive: Event Cameras for Vision-Language Driving Intelligence](../../CVPR2026/autonomous_driving/eventdrive_event_cameras_for_vision-language_driving_intelligence.md)
- [\[ICLR 2027\] GeoWAM: Visual Geometry World Action Models for Autonomous Driving](geowam_visual_geometry_world_action_models_for_autonomous_driving.md)

</div>

<!-- RELATED:END -->
