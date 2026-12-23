---
title: >-
  [论文解读] Look and Tell: A Dataset for Multimodal Grounding Across Egocentric and Exocentric Views
description: >-
  [NeurIPS 2025][多模态VLM][多模态定位] Look and Tell 构建了一个多模态数据集，在厨房场景中使用 Meta Aria 智能眼镜和固定 GoPro 摄像头同步采集 25 名参与者的注视、语音和双视角视频，结合 3D 场景重建和多层级标注流水线，提供了首个跨第一人称/第三人称视角的指称交际研究基准。
tags:
  - "NeurIPS 2025"
  - "多模态VLM"
  - "多模态定位"
  - "第一人称/第三人称"
  - "注视追踪"
  - "指称交际"
  - "空间智能"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/multimodal_vlm/look_and_tell_a_dataset_for_multimodal_grounding_across_egocentric_and_exocentri/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/multimodal_vlm/look_and_tell_a_dataset_for_multimodal_grounding_across_egocentric_and_exocentri/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Look and Tell: A Dataset for Multimodal Grounding Across Egocentric and Exocentric Views

**会议**: NeurIPS 2025  
**arXiv**: [2510.22672](https://arxiv.org/abs/2510.22672)  
**代码**: 无  
**领域**: 多模态VLM  
**关键词**: 多模态定位, 第一人称/第三人称, 注视追踪, 指称交际, 空间智能  
**网页版**: [https://papernotes.org/NeurIPS2025/multimodal_vlm/look_and_tell_a_dataset_for_multimodal_grounding_across_egocentric_and_exocentri/](https://papernotes.org/NeurIPS2025/multimodal_vlm/look_and_tell_a_dataset_for_multimodal_grounding_across_egocentric_and_exocentri/)  

## 一句话总结

Look and Tell 构建了一个多模态数据集，在厨房场景中使用 Meta Aria 智能眼镜和固定 GoPro 摄像头同步采集 25 名参与者的注视、语音和双视角视频，结合 3D 场景重建和多层级标注流水线，提供了首个跨第一人称/第三人称视角的指称交际研究基准。

## 研究背景与动机

**领域现状**：理解人类如何在指称交际（referential communication）中协调注视、手势和语音，是构建能自然交互的具身智能体的核心前提。研究者需要了解人在描述或指认物体时的视觉注意力模式、语言策略及两者的时间关系，才能让机器人在共享环境中理解用户意图。

**现有痛点**：当前多模态交际数据集存在三个关键空白。第一，大多数注视-语音研究关注注视的时间特性（如先注视还是先说话），但忽略了空间表示的影响——2D 图像空间和 3D 重建空间对定位效果的差异未被系统比较。第二，现有数据集几乎没有同时提供同一交互场景下的第一人称（egocentric）和第三人称（exocentric）视角，而人机协作中智能体需要同时理解用户的第一人称意图（你在看什么）和维护客观的第三人称世界模型（东西在哪里）。第三，将注视、语音和视频完整同步记录在自然场景中的数据极为稀缺——多数研究在受控实验室环境下进行，生态效度有限。

**核心矛盾**：具身智能体需要跨视角、跨表示空间地理解多模态交际信号，但缺乏一个同时覆盖 ego/exo 视角、2D/3D 表示、注视/语音同步的数据集来系统研究这些因素对定位效果的影响。

**核心 idea**：构建首个融合双视角同步采集、3D 场景重建和多层级自动标注的自然场景指称交际数据集，为不同空间表示和视角组合下的多模态定位提供标准化基准。

## 方法详解

### 整体框架

数据构建分为三个阶段：（1）双视角同步数据采集——25 名参与者在厨房中佩戴 Meta Aria 智能眼镜回忆菜谱并定位食材，同时 GoPro 记录第三人称视角；（2）多阶段自动标注流水线——将音频转录、语言理解、视觉定位和 mask 追踪串联，生成帧级别的时间对齐标注；（3）3D 场景重建——从独立录制中通过 Meta Aria MPS 服务提取点云并归一化至统一坐标系。

### 关键设计

1. **双视角同步数据采集系统**:

    - 功能：在自然厨房场景中同时获取参与者的第一人称视角（含注视追踪）和第三人称固定视角
    - 核心思路：参与者佩戴 Meta Aria 智能眼镜记忆菜谱步骤后口述并定位食材。Aria 眼镜提供同步的注视向量（fixation events + gaze vectors）、RGB 视频（1408×1408 @ 30fps）和音频；GoPro 固定摄像头从侧面记录环境视频。两套设备通过时间戳同步。每位参与者完成 5 个菜谱，共 125 组录制，总时长 3.67 小时（396,208 RGB 帧）
    - 设计动机：第一人称视角直接反映用户的视觉注意力和交互意图，第三人称视角提供不受头部运动影响的客观场景上下文。两者结合覆盖了人机协作中"理解用户意图"和"维护世界模型"的双重需求——这正是 shared autonomy 场景中的核心挑战

2. **四阶段级联标注流水线**:

    - 功能：将原始的音视频数据自动转化为帧级别的指称表达标注（含时间对齐、目标定位和 mask）
    - 核心思路：Pipeline 由四个模型串联：(a) **WhisperX** 进行词级别语音转录，提供精确的时间戳；(b) **GPT** 从转录文本中提取食材/物体提及，进行共指消解（处理代词"它"、指示词"那个"等），输出结构化的 mention 图谱（含唯一 ID、前指链接）；(c) **Molmo** 视觉语言模型在对应帧中定位被提及物体的 2D 坐标；(d) **SAM2** 从 Molmo 的种子点出发，跨帧传播分割 mask。后处理阶段进行名称归一化、别名扩展、时间对齐校验和共指图构建
    - 设计动机：全自动 pipeline 降低标注成本（25 人×5 菜谱共 2,707 条提及），但在 Molmo 不可靠的情况下（小物体、外观相似物体）引入人工修正——共 747 条提及需人工处理（106 条因目标不可见跳过，641 条因物体过小进行人工标注），保证了标注质量

3. **3D 场景重建与统一坐标系**:

    - 功能：从独立录制的房间视频中提取点云，构建厨房的 3D 重建模型
    - 核心思路：利用 Meta Project Aria MPS 服务从多次录制的不同视角中提取图像帧，生成点云后归一化至统一坐标系（canonicalization）。多次重建的对齐确保了跨录制会话的空间一致性，使得所有参与者的注视和指称行为可以在同一 3D 空间中比较
    - 设计动机：2D 图像空间中的物体位置受拍摄角度和距离影响，而 3D 重建提供了视角无关的绝对空间参考。这使得数据集可以系统比较 2D vs 3D 表示对多模态定位效果的差异——这是此前数据集无法支持的分析维度

### 损失函数 / 训练策略

本文是数据集论文，不涉及模型训练。质量保证策略包括：GPT 提取后的确定性后处理规则（名称归一化到标准菜谱/干扰项名称、别名映射如 tap→sink、时间戳和文本精确对齐、共指图完整性校验）；Molmo 定位的自动+人工双通道验证；以及 WhisperX 转录的词级时间戳与 Aria 注视事件的亚秒级同步。

## 实验关键数据

### 主实验

| 统计指标 | 数值 |
|---------|------|
| 参与者 | 25 人（18 女 7 男，22-37 岁） |
| 总录制时长 | 3.67 小时（220.1 分钟） |
| 总 RGB 帧数 | 396,208 帧（30 fps） |
| 录制会话数 | 125 组（每人 5 个菜谱） |
| 平均会话时长 | 1.8 ± 0.7 分钟（范围 0.7-4.3） |
| 标注指称表达 | 2,707 条（平均 22 条/会话） |
| 母语多样性 | 12 种语言（中文 10 人、瑞典语 4 人、韩语/冰岛语/西班牙语等） |

### 消融实验

| 分析维度 | 数值 | 说明 |
|----------|------|------|
| 成分提及 | 1,680 条 (62.1%) | 指称类型中最主要 |
| 代词/共指 | 614 条 (22.7%) | 间接指称占近 1/4，凸显共指消解重要性 |
| 附加物体 | 154 条 (5.7%) | 非菜谱食材的环境物体 |
| 干扰项 | 28 条 (1.0%) | 不在当前菜谱中的食材 |
| 共指链平均长度 | 6.7 条 | 同一物体被反复提及 |
| 成分覆盖率 | >90% | 几乎所有目标食材都至少被提及一次 |
| 自动定位率 | 72% | Molmo 对大物体可靠 |
| 人工处理率 | 28% (747/2707) | 小物体和外观相似物体需人工标注 |

### 关键发现

- **注视-语音时间关系**：注视提前语音的平均时间差 $\Delta = -189$ ms（中位数 $-102$ ms），即参与者通常在说出物体名称时仍在注视该物体。41.1% 的提及存在注视先于语音的情况，表明注视是语言指称的可预测信号
- **时间重叠**：注视与提及的平均重叠时间为 352 ms（中位数 367 ms），说明两者高度同步但并非严格先后关系
- **注视范围**：$\Delta$ 的范围为 $[-6159, +531]$ ms，极端情况下注视可远早于或略晚于语音
- **代词占比高**：近 23% 的指称是间接形式（代词、指示词），凸显了共指消解对实际多模态理解系统的重要性

## 亮点与洞察

- **独特的跨视角设计填补重要空白**：同时提供 ego 和 exo 视角在同一交互场景中的数据，使得首次可以系统比较视角和空间表示（2D vs 3D）对多模态定位效果的影响。此前数据集要么只有 ego（如 Ego4D）、要么只有 exo，无法做此对比。
- **多层级标注流水线将效率和质量结合**：WhisperX→GPT→Molmo→SAM2 的四级级联流水线实现了从音频到帧级 mask 的自动化标注，同时引入人工修正确保质量。这种"自动为主+人工兜底"的策略在中等规模数据集标注中具有通用参考价值。
- **自然场景的生态效度**：在真实厨房中进行，参与者自由口述菜谱并定位食材，比受控实验室中的指令式任务更接近真实人机交互。多语言参与者（12 种母语）还增加了语言多样性。

## 局限与展望

- 数据规模较小（25 人，3.67 小时），相比 Ego4D（3000 小时）等大型数据集规模差距明显
- 场景单一（仅 KTH 厨房实验室），环境偏差可能影向结论泛化性
- 参与者以大学生/教职工为主（22-37 岁），年龄和社会背景代表性有限
- 标注流水线依赖四个外部模型（WhisperX、GPT、Molmo、SAM2），错误可能级联传播
- 论文未提供任何基线方法的定量评估结果（如跨视角定位准确率），仅提供数据集和分析
- 手势标注尚未完成，当前版本缺少指向和协同语音手势的信息

## 相关工作与启发

- **vs Ego4D**：Ego4D 提供大规模第一人称视频但缺乏同步第三人称视角和注视数据。Look and Tell 规模小但模态组合更完整，适合精细的交际行为分析
- **vs ScanQA / EmbodiedQA**：这些数据集在 3D 重建场景中做问答，但缺少第一人称注视和自然语音数据。Look and Tell 的 3D 重建+注视+语音组合更适合研究具身定位
- **vs VENUS**：VENUS 结合语音、表情和体态，但关注对话情感而非空间定位。Look and Tell 聚焦空间指称任务，与之互补
- **vs Kontogiorgos et al. (2018)**：多模态协作语料库，但在受控环境中收集且缺 3D 重建。Look and Tell 的双视角+3D 设计更适合跨表示空间研究

## 评分

- 新颖性: ⭐⭐⭐⭐ 首个融合 ego/exo 双视角+注视+语音+3D 重建的指称交际数据集，填补了重要的数据空白
- 实验充分度: ⭐⭐⭐ 数据统计分析详细，注视-语音同步分析有价值，但缺少基线模型的定量评估
- 写作质量: ⭐⭐⭐⭐ 数据集构建流程和标注流水线描述清晰，统计分析规范
- 价值: ⭐⭐⭐ 对具身交互和人机协作研究有参考价值，但规模和场景的局限性约束了其直接影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] IndEgo: A Dataset of Industrial Scenarios and Collaborative Work for Egocentric Assistants](../video_understanding/indego_a_dataset_of_industrial_scenarios_and_collaborative_work_for_egocentric_a.md)
- [\[ICLR 2026\] EgoWorld: Translating Exocentric View to Egocentric View using Rich Exocentric Observations](../../ICLR2026/3d_reconstruction/egoworld_translating_exocentric_view_to_egocentric_view_using_rich_exocentric_ob.md)
- [\[ICCV 2025\] EgoM2P: Egocentric Multimodal Multitask Pretraining](../../ICCV2025/self_supervised/egom2p_egocentric_multimodal_multitask_pretraining.md)
- [\[CVPR 2025\] HD-EPIC: A Highly-Detailed Egocentric Video Dataset](../../CVPR2025/video_understanding/hd-epic_a_highly-detailed_egocentric_video_dataset.md)
- [\[CVPR 2025\] EgoPressure: A Dataset for Hand Pressure and Pose Estimation in Egocentric Vision](../../CVPR2025/human_understanding/egopressure_a_dataset_for_hand_pressure_and_pose_estimation_in_egocentric_vision.md)

</div>

<!-- RELATED:END -->
