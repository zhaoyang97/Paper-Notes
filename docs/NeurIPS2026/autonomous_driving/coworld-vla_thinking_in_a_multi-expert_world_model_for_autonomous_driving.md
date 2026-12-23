---
title: >-
  [论文解读] CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving
description: >-
  [NeurIPS 2026][自动驾驶][端到端自动驾驶] CoWorld-VLA 构建了由语义交互、几何结构、动态演变与自车轨迹四类专家组成的潜空间世界模型思维链，并通过双流扩散分层融合规划器将多专家世界表征显式转化为连续轨迹生成的条件信号。 基于视觉-语言-动作（Vision-Language-Action…
tags:
  - "NeurIPS 2026"
  - "自动驾驶"
  - "端到端自动驾驶"
  - "视觉语言动作模型 (VLA)"
  - "世界模型"
  - "潜空间思维链 (Latent CoT)"
  - "扩散规划器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving

**会议**: NeurIPS 2026  
**arXiv**: [2605.10426](https://arxiv.org/abs/2605.10426)  
**OpenReview**: [https://openreview.net/forum?id=19TafUAsz0](https://openreview.net/forum?id=19TafUAsz0)  
**代码**: [https://github.com/AFARI-Research/CoWorld-VLA](https://github.com/AFARI-Research/CoWorld-VLA)  
**领域**: 自动驾驶  
**关键词**: 端到端自动驾驶、视觉语言动作模型 (VLA)、世界模型、潜空间思维链 (Latent CoT)、扩散规划器  
**网页版**: [https://papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/](https://papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/)  

## 一句话总结
CoWorld-VLA 构建了由语义交互、几何结构、动态演变与自车轨迹四类专家组成的潜空间世界模型思维链，并通过双流扩散分层融合规划器将多专家世界表征显式转化为连续轨迹生成的条件信号。

## 研究背景与动机
基于视觉-语言-动作（Vision-Language-Action, VLA）模型的大端到端自动驾驶范式正在迅速发展。自动驾驶决策本质上高度依赖于对交通参与者交互意图、3D道路拓扑几何、未来动态演变以及自车行为目标的联合推理。然而，现有的直接端到端动作预测模型缺乏显式的中间推理状态，强行要求单一网络在一步生成中同时完成全景感知、未来推演与动作规划，在复杂的动态驾驶工况下极易崩溃。

为了引入显式推理，近期工作尝试将思维链（Chain-of-Thought, CoT）引入自动驾驶，但传统的自然语言 CoT 生成繁琐，不仅引入过大的自回归延迟，而且离散语言表示会彻底丢失连续时空几何与物理运动信息；另一类探索单隐空间世界模型（Latent World Model）的方法，往往只把未来预测隐状态作为训练阶段的辅助监督信号，在推理规划阶段无法直接作为动作生成的显式条件，且单一隐变量表征很难同时兼顾高层交互语义、底层3D物理结构与动态演进。

面对这一核心矛盾，本文提出打破单一世界表征与纯文本推理的束缚，让多来源物理先验进入 VLM 隐空间形成显式条件。**核心 idea：在 VLM 隐空间中构建多专家潜空间思维链（Latent CoT）以解耦表征语义交互、几何结构、动态演化与自车意图，并设计基于扩散的分层多专家融合规划器，将异构世界表征作为去噪生成的显式条件直接输出连续自车轨迹。**

## 方法详解

### 整体框架
CoWorld-VLA 包含三阶段训练与推理管线：首先基于大规模视频生成模型预训练动作条件视频扩散 Transformer（Wan2.2-5B），学习未来场景演变；随后以 Qwen3-VL-2B 为骨干，在隐空间中插入并对齐四类动作专家 token（语义、几何、动态、轨迹），形成面向规划的潜空间思维链；最后冻结上游特征，利用分层多专家融合（Hierarchical Multi-Expert Fusion, HMEF）规划器执行条件扩散去噪，输出最终的时空连续自车轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["当前单目图像 $o_t$ + 导航指令 $c_t$"] --> VLM["Qwen3-VL 隐空间推理<br/>注入 4 类专家动作 Token"]
    subgraph S2["多专家表征对齐与潜空间思维链"]
        direction TB
        VLM --> Sem["语义交互专家 $H_{\text{sem}}$<br/>V-JEPA 特征蒸馏"]
        VLM --> Geo["几何结构专家 $H_{\text{geo}}$<br/>VGGT 3D 几何特征对齐"]
        VLM --> Dyn["动态演化专家 $H_{\text{dyn}}$<br/>Wan 视频世界模型流匹配"]
        VLM --> Traj["自车轨迹专家 $H_{\text{traj}}$<br/>轻量 MLP 航路点回归"]
    end
    Sem --> HMEF["分层多专家融合扩散规划器 (HMEF)"]
    Geo --> HMEF
    Dyn --> HMEF
    Traj --> HMEF
    Scene["场景上下文 Token 压缩 (Perceiver)"] --> HMEF
    HMEF --> Out["去噪生成连续自车轨迹 $\bar{A}_{t+1:t+T}$"]
```

### 关键设计

**1. 多专家潜空间思维链：多源物理先验显式解耦**
现有单一隐空间世界模型无法同时覆盖异构的自动驾驶环境先验。本文在 Qwen3-VL 的输入端直接引入四组可学习动作 token（$t_{\text{sem}}, t_{\text{geo}}, t_{\text{dyn}}, t_{\text{traj}}$），并在隐状态中提取出对应的特征向量，分别由特定的外部前沿基础模型进行监督对齐：
- **语义交互专家（$H_{\text{sem}}$）**：通过冻结的 V-JEPA 模型对未来观测特征进行池化作为监督目标，采用 Smooth L1 与余弦相似度联合损失进行对齐，使 token 捕捉目标级交互语义；
- **几何结构专家（$H_{\text{geo}}$）**：借助 3D 视觉几何基础模型 VGGT 的密集几何特征，通过 MSE 损失对齐，注入道路拓扑与 3D 空间结构约束；
- **动态演化专家（$H_{\text{dyn}}$）**：作为条件变量输入冻结的 Wan2.2-5B 视频扩散世界模型，通过流匹配（Flow Matching）目标直接优化未来动态演进预测；
- **自车轨迹专家（$H_{\text{traj}}$）**：经过轻量 MLP 回归自车未来路点，提供显式的行为目标引导。四类专家 token 共同构成了结构化的潜空间推理链，避免了自然语言 CoT 的离散信息丢失与单世界模型的表征残缺。

**2. 双流条件扩散规划与场景压缩：物理先验参与推理去噪**
以往世界模型通常仅在训练时作为辅助监督，推理阶段被丢弃。本文设计的 HMEF 规划器将学习到的多专家表征直接作为扩散生成的物理条件。为了克服长上下文 token 带来的计算复杂度，HMEF 首先利用可学习的 Perceiver 查询将环境上下文 tokens（包含 VLM 上下文、当前帧 JEPA 与 VGGT 特征）压缩为固定长度的干净上下文流 $C$；同时将四组专家动作 token 经由双向 Transformer 投射并按未来规划时间步对齐平均，与加噪轨迹 $A_\tau$、时间步嵌入 $e_\tau$ 和自车状态拼接构成带噪动作流 $R$。双流去噪骨干网络在各层执行联合自注意力交互，使连续动作生成过程中的每一步去噪都能被多专家世界先验与干净场景特征双重引导。

**3. 可学习解耦专家融合机制：权衡多流动态轨迹**
为了将各专家分支生成的轨迹平滑融合并稳定训练，HMEF 对每个专家分支独立解码出候选轨迹预测 $\hat{A}_e$，并学习全局可学习权重向量 $\alpha = \text{softmax}(w)$ 进行加权求和得到最终轨迹 $\bar{A} = \sum_{e=1}^{N_e} \alpha_e \hat{A}_e$。在反向传播计算融合损失 $\mathcal{L}_{\text{fusion}} = \|\bar{A} - A^{\text{norm}}\|_2^2$ 时，各专家预测的梯度被显式截断（detach），使得融合损失仅用于更新专家权重 $\alpha$ 的分布，而各专家的基础去噪能力由独立的扩散重构损失保障。训练收敛后，动态演化专家与轨迹专家自动获得更高的权重分配（约 0.35 与 0.31），自适应匹配了车辆运动控制对未来动态与自车惯性的高敏感性。

### 损失函数 / 训练策略
模型采取三阶段串行训练：
1. **Stage 1（视频世界模型预训练）**：在 NuPlan 8 Hz 视频上采用流匹配损失 $\mathcal{L}_{\text{flow}}$ 训练 Wan2.2-5B，输入历史潜在特征 $z_h$ 与由静态场景、车速、导航命令和历史轨迹拼接而成的文本提示 $c$；
2. **Stage 2（多专家表征学习）**：在 NAVSIM v1 上联合微调 Qwen3-VL-2B 及对齐适配层，总损失为：
   $$\mathcal{L}_{\text{total}} = w_{\text{dyn}} \mathcal{L}_{\text{dyn}} + w_{\text{sem}} \mathcal{L}_{\text{sem}} + w_{\text{geo}} \mathcal{L}_{\text{geo}} + w_{\text{traj}} \mathcal{L}_{\text{traj}}$$
   其中权重设置为 $w_{\text{dyn}}=1.0, w_{\text{sem}}=0.1, w_{\text{geo}}=0.1, w_{\text{traj}}=1.0$；
3. **Stage 3（扩散动作专家训练）**：冻结 VLM 与外部特征提取器，仅训练 HMEF 规划器，总优化目标为 $\mathcal{L}_{\text{act}} = \mathcal{L}_{\text{diff}} + \lambda_{\text{fusion}} \|\bar{A} - A^{\text{norm}}\|_2^2$。

## 实验关键数据

### 主实验
在 NAVSIM v1 navtest 基准开环评测协议下，仅使用前视单目相机单帧输入，CoWorld-VLA 与代表性端到端、世界模型及 VLA 方法对比表现出色：

| 方法 | 类别 | 传感器 | 帧数 | NC (无碰撞) ↑ | DAC (可行驶区) ↑ | TTC (碰撞时间) ↑ | EP (自车前进) ↑ | PDMS (驾驶综合得分) ↑ |
|------|------|--------|------|-------------|-----------------|-----------------|----------------|----------------------|
| UniAD (CVPR'23) | End-to-End | Camera | 多帧 | 97.8 | 91.9 | 92.9 | 78.8 | 83.4 |
| DiffusionDrive (CVPR'25) | End-to-End | Camera & LiDAR | 多帧 | 98.2 | 96.2 | 94.7 | 82.2 | 88.1 |
| FSDrive (NeurIPS'25) | World Model | Camera | 多帧 | 98.2 | 93.8 | 93.3 | 80.1 | 85.1 |
| ResWorld (ICLR'26) | World Model | Camera & LiDAR | 多帧 | 98.9 | 96.5 | 95.6 | 83.1 | 89.0 |
| DriveLaW (CVPR'26) | World Model | Camera | 多帧 | 99.0 | 97.1 | 96.7 | 81.3 | 89.1 |
| ReCogDrive (ICLR'26) | VLA | Camera | 单帧 | 98.1 | 94.7 | 94.2 | 80.9 | 86.5 |
| Uni-World VLA (arXiv'26) | VLA | Camera | 多帧 | 98.7 | 96.7 | 96.1 | 83.2 | 89.4 |
| **CoWorld-VLA (本文)** | **VLA + World Model** | **Camera** | **单帧** | **99.1** | **97.0** | **96.5** | **84.0** | **90.0** |

在 NAVSIM v2 扩展评测体系中，CoWorld-VLA 同样取得了 90.0 的 EPDMS 得分（修复后版本），在纯单帧纯视觉条件下超越了多帧包含 LiDAR 的基线。

### 消融实验
在 NAVSIM v1 上针对 Stage 2 中多专家潜空间表征与 Stage 3 规划器架构的逐项消融验证：

| 配置 | 包含专家 | 规划器 | NC ↑ | DAC ↑ | TTC ↑ | EP ↑ | PDMS ↑ | 说明 |
|------|---------|--------|------|-------|-------|------|--------|------|
| Baseline | 仅 EgoT | VLM 线性头 | 97.7 | 92.7 | 92.7 | 78.5 | 83.7 | 仅依靠轨迹回归，缺乏世界物理先验 |
| + Geo | EgoT + Geo | VLM 线性头 | 97.7 | 93.9 | 92.7 | 80.3 | 85.1 | 引入 3D 几何拓扑，可行驶区合规性大幅上升 |
| + Sem | EgoT + Sem | VLM 线性头 | 98.1 | 93.7 | 93.8 | 79.0 | 85.2 | 引入高层语义交互，碰撞率与 TTC 显著改善 |
| + Geo + Sem | EgoT + Geo + Sem | VLM 线性头 | 98.4 | 95.6 | 95.0 | 81.9 | 87.7 | 几何与语义产生强互补增益 (+4.0 PDMS) |
| Full Experts (Stage 2) | 全部 4 类专家 | VLM 线性头 | 98.4 | 96.5 | 95.3 | 82.3 | 88.7 | 动态演化补齐未来时序约束，达到阶段最优 |
| Full Experts + AE | 全部 4 类专家 | ReCogDrive AE | 98.5 | 96.9 | 95.4 | 83.2 | 89.1 | 引入外置动作专家扩散头 |
| **Full Model (Stage 3)** | **全部 4 类专家** | **HMEF 扩散规划器** | **99.1** | **97.0** | **96.5** | **84.0** | **90.0** | 分层多专家融合使 PDMS 突破 90.0 大关 |

### 关键发现
- **多专家物理先验具备显著互补性**：单靠自车轨迹 token 仅能取得 83.7 的 PDMS，而几何（VGGT）、语义（JEPA）与动态（Wan）专家的逐一加入使性能连续提升至 88.7。其中几何专家大幅强化了路网贴合度（DAC 提升 3.8），语义与动态专家则有效压低了危险交互工况的碰撞风险。
- **HMEF 扩散规划器将隐空间知识转化为可执行动作**：在固定全专家表征的情况下，HMEF 相比普通 VLM 预测头提升 1.3 PDMS，且相比直接沿用 ReCogDrive 的动作专家仍有 0.9 的增益，证明双流架构与解耦专家权重对于转化隐空间思维链至关重要。
- **扩散去噪步数在 10 步达到最优平衡**：去噪步数消融表明 10 步采样下 PDMS 达到 90.0（5 步为 89.5，20 步为 89.7），兼顾了实时推演与轨迹连续平滑度。

## 亮点与洞察
- **将多物理先验对齐内化为 Latent CoT**：巧妙地规避了自然语言 CoT 自回归推演的延迟与几何失真，利用外部前沿视觉基础模型（V-JEPA, VGGT, Wan）直接在特征级对齐隐空间专家 token，使 VLM 原生具备了 3D 几何与视频动力学直觉。
- **梯度解耦的自适应专家权重融合**：在优化规划器加权融合时，对各分支预测轨迹实施梯度截断（detach），既保留了每个专家动作流学习特定物理约束的独立性，又使全局重要度参数能够自适应调整（动态演化与自车轨迹权重分别达 0.35 与 0.31）。
- **通用性可迁移架构**：通过 Perceiver 压缩长场景上下文、以动作 token 作为统一交互接口的设计，能够即插即用地适配更多未来模态先验（如激光雷达占用栅格 Occupancy 或声学感知），极易泛化到通用具身智能底盘控制。

## 局限与展望
- **训练阶段算力开销巨大**：模型依赖于三阶段训练策略与多教师网络（Wan2.2-5B, VGGT, V-JEPA），Stage 1 与 Stage 2 分别需要 64 卡和 32 卡 A800 运行 70+ 小时，全流程训练成本极高。
- **输入模态局限于单目前视相机**：尽管在单目前视基准下取得优异性能，但对于城市场景下的复杂盲区交互和环视感知（Surround-View）尚未覆盖，多相机时间空间联合对齐仍待扩展。
- **未来优化方向**：探索教师特征离线缓存（Feature Caching）、轻量化动力学蒸馏、LoRA 参数高效微调，并逐步剔除推理阶段的在线重型编码器，拓展至全景多相机端到端自动驾驶系统。

## 相关工作与启发
- **vs DriveLaW / Uni-World VLA**: 二者均尝试将世界模型与规划统一，但多依赖纯 RGB 像素生成或隐变量联合建模，缺乏细粒度 3D 几何与交互语义约束；CoWorld-VLA 通过解耦引入 VGGT 几何先验与 V-JEPA 语义先验，有效弥补了纯视觉生成物理真实感不足的短板。
- **vs ReCogDrive / LaST-VLA**: 后者虽然探索了潜空间连续推理，但其隐状态大多仅依靠末端强化学习或自监督信号驱动，缺乏显式的世界动力学与 3D 拓扑指引；CoWorld-VLA 显式利用多源基础世界模型进行表征蒸馏，为动作生成提供了更扎实的环境先验。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出将多源世界模型（几何、语义、动态）构建为潜空间思维链专家，并通过扩散分层融合生成动作。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 NAVSIM v1/v2 轨迹规划全面基准评测、FVD 视频生成质量评估、细致的专家消融与多随机种子鲁棒性分析。
- 写作质量: ⭐⭐⭐⭐⭐ 架构逻辑严密清晰，动机剖析精准，理论公式与实验分析相互印证。
- 价值: ⭐⭐⭐⭐⭐ 为解决自动驾驶中大语言模型“语言推理无法指导低层物理控制”与“单世界模型表征片面”的两大顽疾提供了极具说服力的可行范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving](last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio.md)
- [\[ICLR 2026\] ResWorld: Temporal Residual World Model for End-to-End Autonomous Driving](../../ICLR2026/autonomous_driving/resworld_temporal_residual_world_model_for_end-to-end_autonomous_driving.md)
- [\[NeurIPS 2026\] Scene-Adaptive VLA: Efficient Autonomous Driving via Dynamic Layer Routing](https://papernotes.org/NeurIPS2026/autonomous_driving/scene-adaptive_vla_efficient_autonomous_driving_via_dynamic_layer_routing/)
- [\[NeurIPS 2026\] Grounding Driving VLA via Inverse Kinematics](https://papernotes.org/NeurIPS2026/autonomous_driving/grounding_driving_vla_via_inverse_kinematics/)
- [\[ECCV 2026\] UniDriveDreamer: A Single-Stage Multimodal World Model for Autonomous Driving](https://papernotes.org/ECCV2026/autonomous_driving/unidrivedreamer_a_single-stage_multimodal_world_model_for_autonomous_driving/)

</div>

<!-- RELATED:END -->
