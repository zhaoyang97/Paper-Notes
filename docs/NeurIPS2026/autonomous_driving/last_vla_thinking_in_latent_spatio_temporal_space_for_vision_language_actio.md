---
title: >-
  [论文解读] LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving
description: >-
  [NeurIPS 2026][自动驾驶][视觉语言动作模型] 本文提出 LaST-VLA 框架，将端到端自动驾驶推理从显式离散文本转向连续潜在时空空间，利用 3D 几何与世界模型表征实施监督对齐，结合两阶段渐进式微调与 GRPO 强化学习，在 NAVSIM 等规划基准上刷新 SOTA。 自动驾驶范式正经历从传统模块化流水线向…
tags:
  - "NeurIPS 2026"
  - "自动驾驶"
  - "视觉语言动作模型"
  - "潜在思维链"
  - "时空表征"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving

**会议**: NeurIPS 2026  
**arXiv**: [2603.01928](https://arxiv.org/abs/2603.01928)  
**代码**: [https://github.com/xxxx/LaST-VLA](https://github.com/xxxx/LaST-VLA)  
**领域**: 自动驾驶  
**关键词**: 自动驾驶, 视觉语言动作模型, 潜在思维链, 时空表征, 强化学习  
**网页版**: [https://papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/](https://papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/)  

## 一句话总结
本文提出 LaST-VLA 框架，将端到端自动驾驶推理从显式离散文本转向连续潜在时空空间，利用 3D 几何与世界模型表征实施监督对齐，结合两阶段渐进式微调与 GRPO 强化学习，在 NAVSIM 等规划基准上刷新 SOTA。

## 研究背景与动机
自动驾驶范式正经历从传统模块化流水线向统一视觉-语言-动作（VLA）模型的演进。传统模块化系统虽然具备较好的可解释性，但由于刚性规则与级联误差传递，在处理长尾复杂驾驶场景时鲁棒性不足；而新兴的 VLA 模型将感知与策略统一在端到端大模型中，展现了卓越的场景泛化与指令遵循能力。然而，早期的直接预测型 VLA 缺乏中间推理过程，规划的可解释性较差；近期引入显式文本思维链（Textual CoT）的方法虽试图通过离散语言进行逐步推演，却在将高维连续密集视觉投影到离散符号文本时不可避免地产生语义鸿沟，容易发生视觉幻觉，诱使下游规划器忽视真实视觉线索而顺从错误的语言幻觉，导致安全决策失效，同时带来沉重的序列推理延迟与过度思考。

为了摆脱离散语言的束缚，部分前沿工作开始探索连续隐空间中的潜在推理（Latent CoT），绕过冗长的文字生成以换取更高的推理效率。然而，现有隐式推理方法几乎完全依赖最终动作奖励或最终轨迹目标的反向传播，在中间潜变量推理阶段缺乏显式的物理状态约束。由于缺少结构化中间引导，这种无监督的连续隐空间极易沦为与物理规律脱节的黑盒表征，导致策略在训练过程中频繁震荡甚至面临表征坍塌。

本文的核心切入点在于：既然离散文本存在语义与感知冲突，而无监督隐式推理又缺乏物理先验，那么应当将连续思维链锚定在真实物理时空结构中。**核心 idea：将 VLA 的推理过程解耦并锚定在连续潜在时空空间中，通过双重特征适配器蒸馏 3D 几何基座模型与视频世界模型的时空先验，配合两阶段渐进式 SFT 与 GRPO 强化学习，实现兼具物理接地性、高稳定性与低延迟的端到端轨迹规划。**

## 方法详解
LaST-VLA 将端到端轨迹规划构建为一个包含“隐空间思考”与“显式轨迹规划”的条件生成过程。整体系统以统一的自回归多模态模型为骨干，首先生成具备物理接地性的时空潜变量序列，随后条件化生成未来的时序航路点。

### 整体框架
在时间步 $t$，系统接收多模态输入元组 $\mathbf{Q}_t = (I_t, L)$，其中 $I_t$ 为前视相机图像，文本输入 $L$ 包含导航指令、自车运动状态向量 $s_{\text{ego}}$ 以及自车历史轨迹 $h_{\text{his}}$。视觉编码器 $\mathcal{V}$ 提取图像嵌入并与文本嵌入拼接输入多模态骨干网络。模型生成的最后一层隐状态被严格划分为动态潜在流 $H^{\text{dyn}}$ 与几何潜在流 $H^{\text{geo}}$。通过双重适配器，这些潜在 token 分别对齐视频世界模型（Cosmos）与 3D 几何基础模型（VGGT）的特征空间，从而将时空物理先验无缝注入隐空间；随后规划器依据接地后的潜在表征与输入视觉特征自回归解码未来轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多模态输入<br/>前视图像 + 导航指令 + 自车状态"] --> B["潜在时空思维链生成<br/>解耦生成几何流与动态流"]
    B --> C["物理特征双重对齐<br/>蒸馏 3D 几何先验与世界模型先验"]
    C --> D["两阶段渐进式 SFT<br/>因果遮蔽隔离与规划表征融合"]
    D --> E["GRPO 强化学习精调<br/>PDMS + 格式 + 终点目标复合奖励"]
    E --> F["输出轨迹航路点"]
```

### 关键设计

**1. 潜在时空思维链生成：解耦物理表征以替代离散符号推演**
传统显式文本 CoT 强迫模型用离散词汇描述密集空间场景，容易丢失高精度的度量几何关系，而简单的隐空间推理又缺乏语义分工。本文将自回归骨干生成的潜在思维序列 $H = \{h_k\}_{k=1}^K$ 显式解耦为动态潜在流 $H^{\text{dyn}}$ 与几何潜在流 $H^{\text{geo}}$ 两组专用连续变量。在数学概率建模上，整个生成过程分解为思考阶段与规划阶段：
$$P_\theta(\mathbf{a}_t \mid \mathbf{Q}_t) = P(H^{\text{dyn}}, H^{\text{geo}} \mid \mathbf{Q}_t) \cdot P(\mathbf{a}_t \mid H^{\text{dyn}}, H^{\text{geo}}, \mathbf{Q}_t)$$
这种设计将原本杂乱的连续隐状态赋予明确的物理职责划分，既免除了生成冗长离散文本的计算开销与语义错配，又为后续分流注入不同模态的基础模型先验奠定了结构基础。

**2. 物理特征双重对齐：从预训练基座模型蒸馏几何与动态先验**
为了让潜在思维具备明确的物理接地性而无需承担高昂的像素级重建或视频生成负担，模型引入冻结的 3D 几何模型 VGGT 与视频世界模型 Cosmos 作为特征级监督教师。动态适配器 $\Phi_{\text{dyn}}$ 将 $H^{\text{dyn}}$ 投影到世界模型的动态流形上，捕获交通参与者的未来多尺度运动趋势与环境演变；几何适配器 $\Phi_{\text{geo}}$ 则将 $H^{\text{geo}}$ 与经随机二值掩码遮蔽的原始视觉特征 $\tilde{E}_{\text{img}}$ 融合，对齐 VGGT 顶层聚合特征，恢复精确的场景深度与可行驶区域几何拓扑结构。两路特征通过均方误差损失进行联合监督：
$$\mathcal{L}_{\text{WM}} = \|\mathbf{p}^{\text{dyn}} - F_{\text{Cosmos}}\|_2^2, \quad \mathcal{L}_{\text{3D}} = \|\mathbf{p}^{\text{geo}} - F_{\text{VGGT}}\|_2^2$$
其中动态流分配三组 token 分别建模短期、中期与长期动态演化，几何流分配一组 token 建模静态度量约束，从而以轻量级特征对齐替代高开销的稠密反卷积或视频扩散。

**3. 两阶段渐进式 SFT：结构化因果遮蔽与规划表征解耦学习**
如果在初始阶段直接同时学习物理对齐与动作轨迹规划，规划器容易走捷径直接从图像浅层模式拟合轨迹，导致潜在思考退化。为此，设计了两阶段微调策略配合结构化因果遮蔽机制。在第一阶段（物理对齐阶段），设置高对齐权重 $\lambda_{\text{WM}} = \lambda_{\text{3D}} = 1.0 \gg \lambda_{\text{action}} = 0.01$，并施加两处严苛掩码：一是潜在相互遮蔽，阻断几何 token 与动态 token 之间的信息交互使其独立拟合；二是视觉瓶颈遮蔽，阻断动作预测 token 对原始图像特征的直接注意力，迫使所有关键驾驶视觉信息压缩进潜在思维链 $H$。进入第二阶段（潜在落地规划阶段）后，反转损失权重为 $\lambda_{\text{action}} = 1.0 \gg \lambda_{\text{WM}} = \lambda_{\text{3D}} = 0.01$，解除视觉瓶颈遮蔽，使动作 token 同时整合 $H$ 中的高层物理理解与原始图像的细粒度细节，平滑过渡到精准轨迹生成。

**4. GRPO 强化学习精调：基于闭环指标与规则驱动的轨迹优化**
在完成监督微调后，冻结动态与几何适配器，利用群相对策略优化（GRPO）直接在闭环模拟指标上精调策略网络。每个输入采样一组输出候选，通过组内奖励标准化评估相对优势，免去 Critic 网络的内存开销。奖励函数采用三维复合结构：
$$R = \lambda_{\text{traj}} R_{\text{traj}} + \lambda_{\text{fmt}} R_{\text{fmt}} + \lambda_{\text{goal}} R_{\text{goal}}$$
其中 $R_{\text{traj}}$ 直接取自 NAVSIM 闭环模拟器的归一化 PDMS 得分（无碰撞、可行驶区域依从性、碰撞时间裕度与舒适度综合考量），$R_{\text{fmt}}$ 严格奖惩结构化潜在标记语法合规性，而 $R_{\text{goal}}$ 依据预测轨迹终点与真实终点的 L1 距离提供分段阶梯激励。借助 GRPO 的裁剪目标与 KL 惩罚，策略在保障安全与驾驶舒适性的同时，全面激发潜在时空先验对复杂驾驶边界的决策指导作用。

### 损失函数 / 训练策略
SFT 阶段的总损失函数为 $\mathcal{L}_{\text{total}} = \lambda_{\text{action}} \mathcal{L}_{\text{CE}} + \lambda_{\text{WM}} \mathcal{L}_{\text{WM}} + \lambda_{\text{3D}} \mathcal{L}_{\text{3D}}$。第一阶段在挑战性难例集 navtrain-hard-24k 上训练 2 个 epoch，第二阶段在全量 85k navtrain 数据上训练 2 个 epoch。RL 阶段采用 GRPO 算法在难例集上训练 2 个 epoch，采样候选数 $G=8$，采样温度 2.0，KL 散度惩罚系数 $\beta=0.1$。实验使用 8 张 NVIDIA H20 GPU，三阶段耗时分别约为 1 小时、3.5 小时和 48 小时。

## 实验关键数据

### 主实验
在 NAVSIM v1 闭环规划基准上，LaST-VLA 刷新了全场最高纪录，并在关键的安全与可行驶区域依从性上大幅超越此前 SOTA。

| 数据集 | 核心指标 | LaST-VLA-8B (RL) | 之前 SOTA (Recogdrive-2B) | AdaThinkDrive-8B* (Text CoT) | 提升幅度 |
|---|---|---|---|---|---|
| NAVSIM v1 | PDMS ↑ | **91.3** | 90.8 | 90.3 | +0.5 / +1.0 |
| NAVSIM v1 | NC (无责任碰撞率) ↑ | **98.7%** | 97.9% | 98.4% | +0.8% |
| NAVSIM v1 | DAC (可行驶区域依从性) ↑ | **97.9%** | 97.3% | 97.8% | +0.6% |
| NAVSIM v1 | TTC (碰撞时间达标率) ↑ | **95.6%** | 94.9% | 95.2% | +0.7% |
| NAVSIM v1 | EP (自车行进效率) ↑ | **86.8%** | 87.3% | 84.4% | 保持高效率 |
| NAVSIM v2 | EPDMS ↑ | **87.1** | 86.1 (DriveVLA-W0-7B) | - | +1.0 |

在开环 nuScenes 评测中，LaST-VLA-8B 取得 0.38m 的平均 L2 轨迹误差与 0.18% 的碰撞率，大幅优于 AutoVLA (0.70m / 0.31%) 与 OpenDriveVLA (0.67m / 0.30%)。在空间与动态推理基准 SURDS 与 NuDynamics 上，LaST-VLA-8B 在仅 SFT 设定下取得 84.29% 平均空间得分与 81.19% 动态运动估计准确率，远超 Qwen2.5-VL-72B (33.47% / 54.79%) 与 InternVL3-8B 基线 (76.61% / 73.97%)。

### 消融实验
消融实验系统性评估了时空潜在先验分支、推理模式与结构化因果遮蔽机制的作用。

| 配置 | NC ↑ | DAC ↑ | TTC ↑ | EP ↑ | PDMS ↑ | 说明 |
|---|---|---|---|---|---|---|
| 完整模型 (LaST-VLA-8B SFT+RL) | **98.7** | **97.9** | **95.6** | **86.7** | **91.3** | 完整时空监督隐式推理 |
| 仅动态先验 (w/o 3D 几何) | 98.5 | 97.7 | 95.2 | 86.7 | 90.9 | 缺失空间深度，DAC 与 TTC 略降 |
| 仅几何先验 (w/o WM 动态) | 98.6 | 97.7 | 95.6 | 86.4 | 91.0 | 动态预见能力受限，行进效率下降 |
| 无中间监督 (Latent w/o sup.) | 98.6 | 96.8 | 95.8 | 84.6 | 89.8 | 隐空间无物理锚定，训练震荡不稳定 |
| 显式文本 CoT (Text CoT) | 98.3 | 94.0 | 94.7 | 83.0 | 87.2 | 存在离散文本语义鸿沟与幻觉干扰 |
| 无思考直接预测 (No Text/Latent) | 98.5 | 94.3 | 95.5 | 79.6 | 86.0 | 缺乏中间推理推演能力，表现垫底 |
| 标准遮蔽 (w/o 结构化因果遮蔽) | 98.1 | 97.3 | 94.6 | 86.6 | 90.4 | 缺乏视觉瓶颈隔离，退步 0.9 PDMS |

### 关键发现
- 几何与动态两路先验具有明显的互补分工：3D 几何特征对齐主要拉升可行驶区域依从性（DAC 从 94.0 飞跃至 97.9），确保路径严格贴合道路物理边界；而世界模型动态对齐主要增强对交通参与者移动趋势的远见，显著提升 TTC（碰撞缓冲裕度）与自车行进效率 EP。
- 无监督潜变量（Latent w/o sup.）虽然能取得 89.8 PDMS，但在 RL 训练中后期呈现出剧烈的性能震荡；引入基础模型特征级监督后不仅将分数推至 91.3，而且训练曲线平滑收敛，证明物理约束是连续隐空间稳定化的关键支柱。
- 隐空间 token 数量在 $N_{\text{3D}} = 12$ 且 $N_{\text{WM}} = 3 \times 12$ 时达到最佳平衡点；过少的 token 会形成信息瓶颈，而过多 token 会引入表征冗余并加重自回归负担。

## 亮点与洞察
- **特征级蒸馏替代像素级生成**：巧妙避开视频生成与密集深度预测的高昂计算开销，直接在多模态语言骨干的隐状态与冻结基础模型表征之间架设计算轻量的投影适配器，以极低代价赋予模型高阶物理感知。
- **视觉瓶颈因果遮蔽破除捷径学习**：在阶段一中通过因果注意力掩码彻底切断动作 token 偷看输入图像的通道，强迫模型将全部决策关键信息在潜在时空流中高维抽象，彻底解决多模态大模型在端到端微调时容易“虚假思考”的通病。
- **从离散向连续的自动驾驶推理新范式**：指出了端到端驾驶中语言符号与物理控制之间的天然失配，证明利用连续隐空间思考兼具“显式 CoT 的逐步推理深度”与“端到端模型的低延迟和精准性”。

## 局限与展望
- **单目视场角局限**：目前系统主要基于单前视相机输入，在极端大曲率急转弯或复杂交叉路口场景中，规划轨迹可能超出相机有效视场范围（FOV），导致感知盲区引起的轨迹越界或避障失败。
- **依赖预训练教师模型的表征质量**：潜在思考的几何与动力学精度高度依赖于外部教师模型（VGGT 与 Cosmos）在上游环境中的预训练表现，若教师模型在极端恶劣天气或夜间低照度场景下表征退化，蒸馏质量将随之下降。
- **未来方向**：作者团队计划将输入扩展为环视多相机全景视频输入，并引入轻量级时序历史记忆交互机制，以彻底消除单目视场盲区并进一步提升长时规划一致性。

## 相关工作与启发
- **vs 显式文本 CoT (如 DriveVLM, AdaThinkDrive)**：显式方法强行通过自回归文本描述场景几何与策略，不仅增加数百毫秒的 token 解码延迟，而且极易由于自然语言的歧义性与视觉幻觉导致致命误判；LaST-VLA 在连续空间完成物理推演，推理更紧凑且避免了语言到控制量的跨模态损失。
- **vs 无监督隐式推理 (如 SIM-CoT, Mull-Tokens)**：通用的隐式 CoT 仅由下游动作损失弱监督，隐状态缺乏物理可解释性且训练极易发生模型崩溃；LaST-VLA 创新性地引入 3D 视觉与视频世界模型先验，提供了稳定的中间层监督锚点。
- **vs 纯端到端前向规划 (如 UniAD, Orion)**：相较于将特征直接映射为控制量的黑盒模型，LaST-VLA 保留了类似思考步骤的解耦生成阶段，大幅强化了应对罕见长尾博弈场景的推理推演深度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出面向自动驾驶的双重基础模型时空隐式思维链机制，范式突破性强。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 NAVSIM v1/v2、nuScenes、SURDS 与 NuDynamics 全方位验证，消融与对比极详实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述深刻，结构化因果遮蔽与渐进训练的逻辑推导严丝合缝。
- 价值: ⭐⭐⭐⭐⭐ 为具身智能与自动驾驶解决离散文本 CoT 固有瓶颈提供了兼顾效率与物理接地的工业级范式参考。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving](https://papernotes.org/NeurIPS2026/autonomous_driving/maple_latent_multi-agent_play_for_end-to-end_autonomous_driving/)
- [\[NeurIPS 2026\] CausalDriveBench: Evaluating Causal Reasoning in Vision-Language-Action Models for Autonomous Driving](https://papernotes.org/NeurIPS2026/autonomous_driving/causaldrivebench_evaluating_causal_reasoning_in_vision-language-action_models_fo/)
- [\[NeurIPS 2026\] CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving](coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving.md)
- [\[NeurIPS 2026\] Scene-Adaptive VLA: Efficient Autonomous Driving via Dynamic Layer Routing](https://papernotes.org/NeurIPS2026/autonomous_driving/scene-adaptive_vla_efficient_autonomous_driving_via_dynamic_layer_routing/)
- [\[NeurIPS 2026\] Grounding Driving VLA via Inverse Kinematics](https://papernotes.org/NeurIPS2026/autonomous_driving/grounding_driving_vla_via_inverse_kinematics/)

</div>

<!-- RELATED:END -->
