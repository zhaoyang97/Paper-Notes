---
title: >-
  [论文解读] Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models
description: >-
  [NeurIPS 2026][机器人/具身智能][机理可解释性] 针对微调 VLA 策略在目标物体微小位移下性能雪崩的顽疾，本文构建了首个跨架构因果干预与可解释性分析体系。跨任务激活注入实验证实：微调 VLA 在动作专家层编码的是严格绑定于绝对工作空间坐标的“坐标绑定动作程序”而非可泛化的语义目标（在 π0.5 上跨场景注入导致 99.6% 执行源任务轨迹并在真实 UR10e 机械臂 50/50 次精确复现），且视觉通路占绝对主导；提出了基于稀疏自编码器（SAE）的解耦协议，揭示目标选择与动作生成的通路分工及架构特定的 token 池化法则。
tags:
  - "NeurIPS 2026"
  - "机器人/具身智能"
  - "视觉-语言-动作模型"
  - "机理可解释性"
  - "稀疏自编码器"
  - "动作生成"
  - "坐标绑定"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models

**会议**: NeurIPS 2026  
**arXiv**: [2603.19233](https://arxiv.org/abs/2603.19233)  
**代码**: [https://github.com/CWRU-AISM/action-atlas](https://github.com/CWRU-AISM/action-atlas)  
**项目页**: [https://action-atlas.com](https://action-atlas.com)  
**领域**: 机器人  
**关键词**: 视觉-语言-动作模型、机理可解释性、稀疏自编码器、动作程序、坐标绑定  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/](https://papernotes.org/NeurIPS2026/robotics/not_all_features_are_created_equal_a_mechanistic_study_of_vision_language_action/)  

## 一句话总结
本文通过闭环因果干预与稀疏自编码器（SAE）字典学习，跨 6 种 VLA 架构及物理机械臂完成 42 万余次动作展开，从机理上首次揭示微调策略脆弱性的根源：模型并非在遵循语言指令操纵物体，而是在动作专家层执行绑定于绝对工作空间坐标的运动程序，且目标选择（VLM 通路）与动作生成（专家通路）呈现清晰的通路解耦。

## 研究背景与动机
微调视觉-语言-动作（Vision-Language-Action, VLA）模型在诸如 LIBERO 等标准化机器人基准测试中展现出令人瞩目的优异表现，单任务操作成功率通常可突破 90%。然而，近期一系列鲁棒性评估却暴露出令人困惑的脆弱性：只要将目标物体在桌面上平移数厘米，或者在测试环境中施加细微的非语义干扰，即便任务指令完全不变且目标物体清晰可见，策略的成功率往往会发生雪崩式骤降（暴跌至接近 0%）。这种扰动敏感性引发了一个根本性的机理追问：VLA 策略到底是在遵循语言指令识别视野中的目标物体并据此规划动作，还是仅仅退化为了回放一段在训练分布中恰好对准固定空间坐标的机械运动程序？

面对这种失效，机器人操作人员在传统的行为学黑盒观察之外，缺乏任何原理性的诊断工具，这与运动学与控制模型天然透明可审验的经典机器人学形成了鲜明反差。尽管稀疏自编码器（SAE）与激活补丁（Activation Patching）等机理可解释性工具在语言模型与基础视觉模型中已取得了显著进展，但在具身控制领域，现有的探索均局限于单一模型内部对标量运动学特征（如速度或高度）或孤立特征方向的微调编辑。在保持任务不变的条件下单独编辑某个特征方向，根本无法解耦“目标物体语义”与“训练位置空间坐标”，因为在微调模型所学习到的表征中，目标概念与物体在环境中的静态绝对坐标往往是深度共变的。

为了打破这种表征混淆，必须采用更具破坏力与判别度的因果干预手段。**核心 idea：通过整段跨任务激活注入（Cross-Task Injection）将模型的前向推理整体替换，结合双通路架构解耦与稀疏自编码器（SAE）特征字典分解，从因果层面严密证明微调 VLA 生成的是绝对坐标绑定的动作程序，并在真实实体机械臂与跨 6 种主流架构的数十万次评测中确立了 VLM 目标选择与动作专家执行的职能分工。**

## 方法详解

### 整体框架
本文构建了一个将闭环环境 Rollout 行为作为真值基准的机理可解释性分析流水线。该系统涵盖四个协同阶段：首先，在源任务 A 的成功轨迹中记录残差流的各层隐状态激活；其次，通过因果干预算子——特别是跨任务激活注入（Cross-Task Injection）与反事实语言提示（Counterfactual Prompting）——在目标任务 B 的前向推理过程中强行改写内部表征，依据机器人闭环轨迹的偏转定量判定因果驱动力；接着，利用专门针对动作序列设计的 Top-K 稀疏自编码器（SAE），将密集的动作表征分解为单语义（monosemantic）稀疏特征并构建特征地图谱；最后，在真实物理 Universal Robots UR10e 机械臂上进行位移与重放验证，形成从理论诊断到物理验证的闭环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["基准任务展开与残差流激活采集<br/>捕获各层 action-token 隐状态 H_t"] --> B["跨任务因果干预与反事实分析<br/>跨场景残差注入 + 语言提示替换"]
    B --> C["分立通路因果解耦<br/>VLM 通路目标选择 vs 动作专家坐标绑定"]
    C --> D["动作序列 Top-K 稀疏自编码器<br/>520+ SAE 字典学习 + 79 个操纵概念映射"]
    D --> E["真实物理机械臂验证<br/>UR10e 注入换轨与 10-15cm 物体位移测试"]
    E --> F["Action Atlas 可视化交互诊断平台<br/>特征检索、消融控制与闭环轨迹审验"]
```

### 关键设计

**1. 跨任务激活注入：解耦任务概念与坐标绑定动作程序**
传统的单特征消融或方向引导无法将“识别物体”与“移动到固定坐标”区分开来。为彻底打破这一混淆，本文提出了跨任务激活注入协议（Cross-Task Activation Injection）。在策略执行任务 B（目标场景、目标物体及指令）的前向推理中，将其动作残差流强行替换为事先在任务 A 成功轨迹中所捕获的各层激活值：
$$\mathbf{H}^{B,(\ell)}_{t} \leftarrow \mathbf{H}^{A,(\ell)}_{t}, \quad \ell \in \mathcal{L}_{\text{inject}}$$
在序列长度不一致时，严格锁定并覆盖固定的 50 个 action-token 位置，保留视觉与指令 token 不变。如果网络内部表征的是抽象的“任务概念”，模型理应在当前场景 B 中重新定位对应的物体；反之，若网络执行的是“绝对空间坐标绑定的运动程序”，机械臂将无视眼前的场景 B，完全复现任务 A 在绝对三维空间中的轨迹形状。为了量化注入对行为的控制强度，本文定义了排除余弦平局带（$|\Delta_t| \le \tau, \tau=0.05$）的超驰率（Override Rate, OR）：
$$\text{OR} = \Pr\left[\Delta_t > \tau \;\middle|\; |\Delta_t| > \tau\right], \quad \Delta_t = \cos(\mathbf{a}^{B|A\text{-inj}}_t, \mathbf{a}^A_t) - \cos(\mathbf{a}^{B|A\text{-inj}}_t, \mathbf{a}^B_t)$$
该指标直接证明了运动轨迹由源任务主导的概率，排除了模长匹配随机方向噪声的干扰。

**2. 双通路分工与视觉主导性验证：目标选择与运动生成的架构解离**
在具备分立结构的现代 VLA（如 $\pi_{0.5}$、SmolVLA、GR00T N1.5）中，系统内部天然存在着负责多模态理解的 VLM 通路与负责动作去噪/回归的动作专家（Action Expert）通路。本文通过非对称通路干预揭示了明确的功能割裂：视觉上下文在动作生成中占据绝对支配地位，反事实语言提示实验表明，仅在视觉场景存在多歧义目标（如 libero_goal）时语言指令才具有行为权重，而在视觉自洽的任务（如 libero_object）中即便输入空指令或虚假指令模型成功率仍保持在高位。更为关键的是通路功能的完全正交：向动作专家通路注入激活会导致机械臂发生积极的方向偏转（主动抓向错误位置），而向 VLM 通路施加干扰仅会导致策略迟疑超时（Passive Stalling）。通过反事实补丁（Gap Steering），仅在 VLM 通路早期层施加指令均值差分向量，即可在完全无语言输入的环境中无缝唤醒指定的目标选择行为。

**3. 面向动作表征的 Top-K 稀疏自编码器与架构特定池化准则**
标准语言模型的 SAE 无法直接移植到具身控制动作流中，因为动作 token 携带严格的时间相位与精细的运动阶段特征。本文采用基于硬稀疏约束的 Top-K 稀疏自编码器架构，隐层扩展倍数设为 $4d$ 或 $8d$，保留前 $k=64$ 个最大预激活值并结合 AuxK 损失回收死神经元：
$$\mathcal{L}(\mathbf{h}) = \|\mathbf{h} - \hat{\mathbf{h}}\|_2^2 + \alpha_{\text{aux}}\|\mathbf{r} - \mathbf{W}_e^\top \mathrm{TopK}_{k_{\text{aux}}}(\mathbf{z}_{\text{dead}})\|_2^2$$
在动作 token 的聚合方式上，本文系统比对了解耦逐 token 重构（per-token）、跨 token 平均池化（mean-pool）以及时序对比学习（Temporal-SAE, T-SAE）三种范式。研究给出了极具实践价值的机理结论：SAE 的池化偏好完全取决于底层动作生成机制，流匹配模型（$\pi_{0.5}$）与连续回归模型（OpenVLA-OFT）对动作 phase 极其敏感，强行平均池化会导致成功率从 80%+ 归零，必须采用 per-token 重构；而软提示流模型（X-VLA）与扩散模型（GR00T）则对均值池化具有极高容忍度。此外，引入时序对比损失虽然在形式上追求时序平滑，但会因强行最优化 InfoNCE 导致相邻潜在编码发生几何坍缩（$\cos_{\text{adj}}$ 从 0.86 飙升至 0.997 极限），彻底抹除下游策略所必需的阶段特征，导致在所有架构上全面恶化。

**4. 真实物理实体机械臂因果复现与位移检验**
为了消除仿真模拟器物理渲染与接触动力学的假象，本文在 Universal Robots UR10e 实体机械臂平台上进行了端到端的物理闭环干预。针对 flow matching 架构的去噪特性，研究明确了物理激活重放必须锁定并重用源任务的高斯初始采样噪声 $\epsilon_{\text{source}}$，防止初始随机场与注入速度场抵消引入残余偏移：
$$x_{\text{final}} = a_{\text{source}} + (\epsilon_{\text{dest}} - \epsilon_{\text{source}})$$
在桌面上完成抓娃娃与积木堆叠双向任务的注入评测，并在源物体平移 10–15 cm 的关键场景下测试：当真实物理环境中的物体被移走后，被注入的机械臂在 50/50 次试验中毫厘不差地抓向已空无一物的原始坐标点，彻底排除了策略在跟踪物体特征的假说，坐实了坐标绑定动作程序的物理客观存在。

### 损失函数 / 训练策略
SAE 训练在 50 万个激活样本（约 10,000 次前向展开 $\times$ 50 个 action token）上进行，采用 Adam 优化器，学习率设为 $3 \times 10^{-4}$ 并配合余弦退火，batch size 为 4096，迭代 100 个 epoch。对于时序对比消融实验（T-SAE），总损失结合了重构 MSE 与跨时间相邻 token 的对称 InfoNCE 对比损失：
$$\mathcal{L} = \mathcal{L}_{\text{recon}} + \alpha \mathcal{L}_{\text{contr}}, \quad \mathcal{L}_{\text{contr}} = -\frac{1}{N}\sum_{i}\log\frac{\exp\left(s(z_t^i, z_{t-1}^i)/\tau\right)}{\sum_j \exp\left(s(z_t^i, z_{t-1}^j)/\tau\right)} + \text{(对称项)}$$
其中温度系数 $\tau=1.0$，对比权重 $\alpha=1.0$。

## 实验关键数据

### 主实验
论文在覆盖 80M 至 7B 参数量的 6 种主流模型（$\pi_{0.5}$、OpenVLA-OFT、X-VLA、SmolVLA、GR00T N1.5 及无语言基线 ACT）与 4 大基准（LIBERO、MetaWorld、SimplerEnv、ALOHA）上开展了超过 42 万次闭环 Rollout。

下表展示了各模型在跨任务残差注入（Cross-Task Injection）下的目标任务成功率（Dst. SR）与动作超驰率（Override Rate）：

| 模型 | 参数量与架构 | 评测对数 ($n$) | 目标任务成功率 (Dst. SR) | 超驰率 (Override Rate) | 现象说明 |
|---|---|---|---|---|---|
| $\pi_{0.5}$ | 3B (Flow-Matching, Dual) | 1,968 | 2.6% | **99.6%** [99.2, 99.8] | 强源任务轨迹主导，动作完全锁定源坐标 |
| OpenVLA-OFT | 7B (Cont. L1 Regression) | 1,079 | 5.0% | **96.4%** [94.8, 97.5] | 各 suite 超驰率在 90.8%–100.0% 之间 |
| X-VLA | 1B (Soft-Prompt Flow) | 3,150 | 0.0% | **99.8%** | 目标任务完全失效，强行转入源轨迹 |
| SmolVLA | 450M (Interleaved Dual) | 720 | 0.0% | **52.1%** | 交织融合产生衰减；专家层注入超驰达 78.6% |
| GR00T N1.5 | 3B (DiT-Eagle-VL-SA) | 270 | 0.0% | **57.0%** | DiT 动作层呈现明显源支配倾向 |
| ACT (对照组) | 80M (CVAE, 无语言) | 10 | 70.0% | **0.0%** | 相同场景无操作指令差异，动作为恒等位移 |

在真实 Universal Robots UR10e 实体机械臂上的定向激活注入（Directed Injection）与物体平移验证结果如下表：

| 实验条件 | 抓娃娃指令下注入积木程序 | 积木堆叠指令下注入抓娃娃程序 | 结论判定 |
|---|---|---|---|
| 定向激活重放 (Directed Injection) | **26/26 (100.0%)** | **18/26 (69.2%)** | 强行将执行动作改写为非提示任务 |
| 无注入基线 (No injection floor) | 0/24 (0.0%) | 0/25 (0.0%) | 正常执行当前场景被提示任务 |
| 模长匹配随机高斯噪声注入 | 0/25 (0.0%) | 1/23 (4.3%) | 运动崩溃或原地抖动，无任务超驰 |
| 源目标物体平移 10–15 cm 测试 | **25/25 抓向空白原位** | **25/25 释放于空白原位** | **50/50** 严格对准历史绝对空间坐标 |

### 消融与机制分析实验
下表对比了 5 种具身模型在三种不同 SAE 动作表征池化策略下的闭环 Rollout 恢复成功率（Baseline vs. Per-Token vs. Temporal vs. Mean-Pool）：

| 模型 (通路) | 层数 ($L$) | 原始基线 (Baseline) | Per-Token SAE | Temporal SAE (T-SAE) | Mean-Pool SAE | 核心池化归属 |
|---|---|---|---|---|---|---|
| $\pi_{0.5}$ (Expert) | 18 | 89.9% | **81.3%** | 71.5% | 3.3% | **严格锁定 Per-Token** (均值池化崩溃) |
| OpenVLA-OFT | 32 | 95.4% | **80.1%** | 46.2% | 7.3% | **严格锁定 Per-Token** (均值池化崩溃) |
| X-VLA (Transformer) | 24 | 95.2% | 50.6% | 23.5% | **80.4%** | **偏好 Mean-Pool** |
| GR00T N1.5 (DiT) | 16 | 83.9% | 80.0% | 76.2% | **82.6%** | **偏好 Mean-Pool / 兼容** |
| SmolVLA (Expert) | 32 | 67.3% | **67.2%** | 35.1% | 66.4% | **池化无关** (差异仅 0.8 pp) |

### 关键发现
- **绝对坐标绑定的物理铁证**：微调策略在空间中生成的不是对准物体的相对操纵场，而是绝对坐标程序。在实体机械臂上，一旦把积木移开 10 厘米，注入策略依然 100% 精确抓向原来空无一物的桌面位置，甚至当把红蓝积木互换后，机械臂会流畅地以完全错误的颜色组合完成堆叠。
- **语言提示的惰性计算**：尽管线性探针能以超过 99% 的精度从各模型深层残差流解码出当前指令类别，但在视觉线索充足的场景中（如 libero_object），将指令完全置空或替换为无关甚至对抗性语句，策略依然保持了极高甚至完全不掉点的成功率；只有在视野中存在多个候选目标的歧义场景下，语言才被实质性调用。
- **时序平滑目标的几何塌缩反噬**：试图通过时序对比损失（T-SAE）促进动作连续性的做法，在所有测试架构上均导致策略性能急剧退化。几何诊断证明其将相邻动作 token 的编码余弦相似度强行拉升至 0.997，牺牲了表征动作相位关键转折的细粒度结构。

## 亮点与洞察
- **闭环可解释性范式突破**：跳出了传统可解释性仅靠离线特征注意力图或静态相似度“看图说话”的局限，坚持以闭环仿真与物理 Rollout 行为作为判定因果机制的唯一金标准。
- **揭开鲁棒性基准雪崩的机理面纱**：为近期业界广泛报告的 VLA 对小扰动极度脆弱（如 LIBERO-Plus、LIBERO-PRO 等基准上的崩溃）提供了清晰底层的机理阐释——模型本质上记住了坐标，缺乏闭环重锚定机制。
- **开源工具生态贡献**：发布了包含 520 多个训练完成的 SAE 检查点、79 个已标定操纵概念及 10,000 余段标注视频的 Action Atlas 交互式探索平台，为机器人领域的可解释性研究奠定了公共基础设施。

## 局限与展望
- **基准主要依存于桌面固定台面环境**：虽然跨越了 4 大仿真基准并部署到了 UR10e 机械臂，但大多属于桌面静态操作场景，对于移动底盘复合导航（Mobile Manipulation）及高动态交互环境下的坐标系绑定机理尚未完全覆盖。
- **坐标系解耦对照尚未完全彻底**：当前的位移分析确认了轨迹在世界绝对坐标系中的锚定，但对于若对整个场景进行刚体空间旋转变换（Rigid Transformation）是否能诱导相对局部坐标系的对齐，文中指出尚待进一步的大规模三维扰动实验验证。

## 相关工作与启发
- **vs Häon et al. / Swann et al. / Buurmeijer et al. 等单模型机理研究**：以往工作大多仅在固定任务场景下对速度、高度等标量运动学或孤立特征做单向引导，无法将“物体概念”与“训练坐标”剥离；本文通过“跨任务整段激活注入”开辟了全新的因果干预维度，彻底证实了坐标绑定的本质。
- **vs OpenVLA / $\pi_0$ 系列原生架构**：揭示了离散 token 化动作头对 SAE 介入具有天然不可微与微小误差累积崩塌的弊端，为未来开发原生支持可解释、可干预表征的连续流匹配具身控制架构指明了方向。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次在具身 VLA 中通过跨任务激活注入严密证明了坐标绑定运动程序假说]
- 实验充分度: ⭐⭐⭐⭐⭐ [涵盖 6 种主流架构、42 万次 Rollout、520+ SAE 训练及实体机械臂物理复现]
- 写作质量: ⭐⭐⭐⭐⭐ [逻辑层层递进，从行为假设到闭环因果干预再到机理归因，论据扎实详尽]
- 价值: ⭐⭐⭐⭐⭐ [为解决机器人策略的分布外脆弱性提供了决定性的底层诊断依据与开源工具支撑]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] Mechanistic Finetuning of Vision-Language-Action Models via Few-Shot Demonstrations](https://papernotes.org/ECCV2026/robotics/mechanistic_finetuning_of_vision-language-action_models_via_few-shot_demonstrati/)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)
- [\[ECCV 2026\] Gripper-aware Vision Language Action Models](https://papernotes.org/ECCV2026/robotics/gripper-aware_vision_language_action_models/)
- [\[NeurIPS 2026\] NestedVLA: Learning to Consolidate and Generate Skills for Vision-Language-Action Models](https://papernotes.org/NeurIPS2026/robotics/nestedvla_learning_to_consolidate_and_generate_skills_for_vision-language-action/)
- [\[NeurIPS 2026\] METIS: Multi-Source Egocentric Training for Integrated Dexterous Vision-Language-Action Model](metis_multi-source_egocentric_training_for_integrated_dexterous_vision-language-.md)

</div>

<!-- RELATED:END -->
