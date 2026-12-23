---
title: >-
  [论文解读] MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][机器人][3D点轨迹预测] MolmoMotion 以语言指令为条件预测物体表面点的公制 3D 轨迹，在 PointMotionBench 上评测，并展示了对仿真抓取后操作和可控视频生成的迁移。
tags:
  - "NeurIPS 2026"
  - "机器人"
  - "3D点轨迹预测"
  - "语言引导运动预测"
  - "具身智能规划"
  - "视频生成控制"
  - "世界坐标系轨迹"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction

**会议**: NeurIPS 2026  
**arXiv**: [2606.18558](https://arxiv.org/abs/2606.18558)  
**代码**: [https://github.com/allenai/molmo-motion](https://github.com/allenai/molmo-motion)  
**领域**: 机器人  
**关键词**: 3D点轨迹预测, 语言引导运动预测, 具身智能规划, 视频生成控制, 世界坐标系轨迹  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/](https://papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/)  

## 一句话总结
MolmoMotion 从自动标注的视频学习按语言指令预测物体表面点的公制 3D 轨迹，在 PointMotionBench 的多数指标上领先，并展示了对仿真抓取后操作和视频生成的迁移价值。

## 研究背景与动机
像素级预测能描述未来外观，却不直接给出公制运动；参数化模型能提供明确的几何信息，却通常限定在手部或刚体等特定类别。2D 图像点轨迹不依赖类别模板，但往往把物体运动和相机运动混在一起。

少量物体表面点即可描述物体怎么动，不必重建完整几何。用固定参考系表达这些点，可让后续相机运动不进入预测目标的定义。动作描述则缩小可能的未来范围，但并不一定指定唯一的运动路径。

**核心 idea：用自动标注的视频学习语言条件下的 3D 点轨迹预测，并在 PointMotionBench 上比较自回归与流匹配解码。** 论文称标注流程处理了约 116 万个输入视频，不应将它写作筛选后预训练片段的确数；§3.1 与附录 B 表 3 的数据范围和统计口径不同。

## 方法详解

### 整体框架
给定历史 RGB、动作指令和参考时刻 $t_0$ 的一组物体对应点（2D 像素及初始 3D 位置），MolmoMotion 预测这些点未来 $T$ 步的位置。Molmo2 做查询点条件编码，3D 位置做锚点相对编码；分别训练自回归解码与流匹配解码两个变体，并非在推理时用门控选择分支。输出统一还原到 $t_0$ 相机定义的固定世界坐标系，因此坐标定义不依赖后续相机位姿。训练用的未来轨迹来自独立的 3D 伪轨迹标注流程，推理不需要未来视频。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    V["带动作描述的视频"] --> L["3D 伪轨迹标注"]
    I["历史 RGB、指令、2D 查询点"] --> C["查询点条件编码"]
    P["初始 3D 查询点"] --> A["锚点相对编码"]
    C --> R["自回归解码"]
    A --> R
    C --> F["流匹配解码"]
    A --> F
    L -.->|仅训练监督| R
    L -.->|仅训练监督| F
    R --> O["未来 3D 世界坐标轨迹"]
    F --> O
```

### 关键设计

**1. 3D 伪轨迹标注：从普通视频提取公制运动监督**

先从动作描述提取物体短语，再用 MolmoPoint 结合动作线索定位实例，用 SAM 3 把定位点扩为掩码，从掩码内的 K-means 聚类中心取 100 个初始查询点。AllTracker 建立 2D 对应与可见性；ViPE 估计公制深度、内参与相机位姿，把可见点反投影到同一坐标系。最后以有效点的帧间 3D 位移中位数作为物体运动分数，按阈值截取连续运动段，而不是把整段视频都作为动态监督（§3.1、附录 B）。

过滤利用的是**局部近刚性先验**，不是运动预测模型的硬约束。子簇内选 16 条持续可见的低速锚轨，用查询点到各锚轨的距离相对其时间中位数的绝对偏差衡量不一致性，再按平均置信度做中位数绝对偏差（MAD）筛除。剩余点可沿各自像素射线调整深度：置信度高的点留在抬升位置附近，并以 1、3、5 帧步长的 3D 二阶差分抑制抖动与缓慢漂移。明显形变也会改变点间距离，因此一致性分数不是噪声真值。

**2. 查询点条件编码与锚点相对编码：分别说明预测哪个点、坐标从哪起算**

Molmo2 将历史 RGB 和动作描述转成图像与文本 token，并在参考帧特征图上按 2D 查询位置双线性采样，每个点补一个局部视觉 token。语言提供动作方向线索，局部特征则把预测目标落在物体的具体位置。初始 3D 位置可由已测或估计的深度和已知内参反投影得到（§2.1–2.2）。

所有时刻都减去同一个固定锚点：$\bm{\delta}_t^n=\mathbf{p}_t^n-\mathbf{p}_{t_0}^{1}$。因此第一个点只在 $t_0$ 处为零，之后仍可随物体移动。共同平移在相减时抵消，这是坐标表达的代数性质，不意味着对旋转、尺度变化或深度误差不敏感；模型输出加回锚点即可恢复世界坐标。

**3. 自回归解码与流匹配解码：逐时刻生成，或联合采样整段轨迹**

AR 将以米表示的偏移量乘 1000 后取整，按时间戳和点 ID 序列化为毫米量化坐标；复用 Molmo2 语言模型头从早到晚生成，解析后恢复 3D 位置。附录 D.2 的推理配方为贪婪解码，序列不补写遮挡点。早先坐标能为后续坐标提供上下文，但没有硬性平滑约束。

FM 保留连续偏移量，把干净的初始点坐标与加噪的未来轨迹一并送进 36 块 DiT。每块先在轨迹 token 上做自注意力，再交叉关注对应 Molmo2 层的隐藏状态；点和时间两轴的 RoPE 区分点身份与时刻。训练沿高斯噪声 $\epsilon$ 到真实未来 $\bm{\delta}_{\rm future}$ 的直线路径取样，回归流速度 $\bm{\delta}_{\rm future}-\epsilon$，不是回归物体的物理速度。推理从高斯噪声出发用 10 步欧拉积分生成一段轨迹；不同种子可采样不同候选，这不等于实验验证了多模态覆盖率（§2.2、附录 D）。

### 损失函数 / 训练策略

Molmo2-4B（SigLIP2 ViT + Qwen3-4B）在 16 张 H100 上用 FSDP2 和 AdamW 端到端训练；学习率预热 1K 步后余弦衰减，梯度范数裁剪到 1.0。第一阶段以 15 fps、$N=8$、$H=3$ 预测 $T=8$ 步，训练 40K 步；第二阶段继续 10K 步，延长至 $T=32$（约 2.1 秒），分别训练 $H=1$ 和 $H=3$。AR 仅在未来轨迹答案 token 上算交叉熵，FM 仅对未来位置算流速度的均方误差（§4.1、附录 D.3–D.4）。

## 实验关键数据

### 主实验
PointMotionBench 含 742 个片段，覆盖 111 个物体类别、61 类动作：497 个 HOT3D 和 155 个 WorldTrack 片段有 3D 采集数据，90 个 DAVIS 片段则使用人工复核的抬升轨迹。§4.1 报告在 15 fps 下预测至多 2 秒，采用 best-of-5；附录 D.2 又写 AR 使用贪婪解码，未交代如何得到五个不同的 AR 候选。基线按各自原生帧数及文本条件运行。附录 C.4 说明时间对齐，并且只对第 0 帧与评分帧均可见的点在未来帧上计分。ADE 是有效点帧对的平均欧氏误差，FDE 只在最后一个评分帧求平均，二者单位为米；PWT 是在 0.01、0.02、0.05、0.10、0.20 米五档阈值下，误差小于阈值的有效点帧对比例的均值，无单位。

| 范式 / 模型 | 输入帧数 $H$ | 文本指令 | HOT3D (ADE↓ / FDE↓ / PWT↑) | WorldTrack (ADE↓ / FDE↓ / PWT↑) | DAVIS (ADE↓ / FDE↓ / PWT↑) |
|---|---|---|---|---|---|
| 非参数化基线 Static | 1 | ✗ | 0.180 / 0.316 / 0.293 | 0.167 / 0.317 / 0.390 | 2.281 / 4.360 / 0.085 |
| 非参数化基线 Extrapolate | 3 | ✗ | 0.159 / 0.309 / 0.351 | 0.184 / 0.432 / 0.436 | 2.683 / 5.741 / 0.104 |
| 像素级 Wan2.2-5B | 1 | ✓ | 0.200 / 0.308 / 0.253 | 0.852 / 1.046 / 0.090 | 3.074 / 5.192 / 0.051 |
| 像素级 Cosmos Predict | 5 | ✓ | 0.225 / 0.294 / 0.199 | 0.831 / 0.988 / 0.072 | 4.191 / 6.368 / 0.033 |
| 参数化 3D ObjectForesight | 3 | ✗ | 0.129 / 0.192 / 0.353 | – / – / – | – / – / – |
| 参数化 3D EgoScaler | 1 | ✓ | 0.170 / **0.179** / 0.218 | – / – / – | – / – / – |
| 参数化 3D Robot4DGen | 3 | ✗ | 0.212 / 0.271 / 0.112 | 0.548 / 0.704 / 0.121 | 2.120 / 3.382 / 0.081 |
| 2D 轨迹 Track2Act | 1 | ✗ | 0.294 / 0.413 / 0.202 | 1.230 / 1.567 / 0.053 | 4.853 / 8.110 / 0.018 |
| **MolmoMotion-FM (Ours)** | 1 | ✓ | 0.183 / 0.311 / 0.286 | 0.165 / 0.305 / 0.401 | 1.380 / 2.205 / 0.165 |
| **MolmoMotion-FM (Ours)** | 3 | ✓ | 0.135 / 0.255 / 0.382 | 0.158 / 0.295 / 0.438 | 1.480 / 2.520 / 0.130 |
| **MolmoMotion-AR (Ours)** | 1 | ✓ | 0.157 / 0.290 / 0.303 | 0.148 / 0.269 / 0.424 | **1.146** / **1.843** / **0.199** |
| **MolmoMotion-AR (Ours)** | 3 | ✓ | **0.109** / 0.217 / **0.444** | **0.143** / **0.261** / **0.445** | 1.227 / 2.108 / 0.153 |

### 消融实验
附录 E 表 6 的各变体共享 Molmo2-4B 初始化、40K + 10K 训练日程与评测协议。绝对坐标实验保留 1 mm 量化，只改变输入与输出的原点；无语言指令实验用固定 token 替换动作描述。这是 AR 内部的对照，不是 FM 消融，也不能证明跨场景迁移有保证。

| 配置变体 | HOT3D (ADE↓ / FDE↓ / PWT↑) | WorldTrack (ADE↓ / FDE↓ / PWT↑) | DAVIS (ADE↓ / FDE↓ / PWT↑) | 说明 |
|---|---|---|---|---|
| 完整模型 (AR, $H=3$) | 0.109 / 0.217 / 0.444 | 0.143 / 0.261 / 0.445 | 1.227 / 2.108 / 0.153 | 基准配置 |
| 移除 2D 点局部特征 | 0.118 / 0.231 / 0.421 | 0.155 / 0.282 / 0.418 | 1.310 / 2.252 / 0.143 | 小幅但一致退化 |
| 采用绝对坐标 | 0.165 / 0.330 / 0.276 | 0.220 / 0.401 / 0.288 | 1.940 / 3.275 / 0.082 | 移除项中退化最大 |
| 移除语言指令 | 0.158 / 0.318 / 0.291 | 0.215 / 0.392 / 0.305 | 1.890 / 3.182 / 0.092 | 退化幅度接近 |
| 增至 $N=16$ 个查询点 | 0.106 / 0.212 / 0.452 | 0.140 / 0.255 / 0.451 | 1.198 / 2.061 / 0.158 | 小幅改善；答案长度翻倍，并非实测显存翻倍 |

### 关键发现
- **更多历史并非总是更好。** 在相同 $H$ 下，表 1 各项指标均是 AR 优于 FM。三帧 AR 在 WorldTrack 三项均领先，DAVIS 则是单帧 AR 更强。HOT3D 上，依赖网格的 EgoScaler 的 FDE 为 0.179 m，好于三帧 AR 的 0.217 m；三帧 AR 则在 ADE 和 PWT 上领先。像素预测基线的分数同时受预测与后续 3D 恢复影响，不能据此定位单一误差来源。
- **精度与延迟存在取舍。** 表 7 在同一张 A100、$H=3$、$N=8$、$T=32$ 时测得 AR 每片段 148.4 秒、FM 1.1 秒，按表中数值约相差 135 倍。积分步数固定为 10 不代表轨迹张量变大时计算量不变。
- **机器人迁移限于抓取后仿真和离线真实视频预测。** 在 MolmoSpaces 上，保持策略头与 20K 训练轨迹不变，MolmoMotion 初始化将 10K 步成功率从 19% 提升至 51%，最终从 56.0% 提升至 76.3%；两组均由原 MolmoBot 负责抓取。留出的 DROID 视频上，预训练版本约 2K 步达到对照组 12K 步的轨迹误差，不是真机闭环控制结果（§4.2、附录 F）。
- **轨迹引导改善了大部分视频质量指标。** 首帧和描述相同的条件下，DaS + MolmoMotion 的运动平滑度为 0.990，CogVideoX-5B 为 0.988，Wan-14B 为 0.983。它在五项中有四项超过 Wan-14B，但动态程度更低（0.876 对 0.908）。时间一致性用相邻帧的 CLIP 相似度，不是标准 VBench 维度（§4.3、表 2、附录 G）。

## 亮点与洞察
- 迁移实验检验的是学习到的运动表征能否改善主干初始化，并没有让预测坐标直接替代机器人动作。
- 固定世界坐标系与锚点相对编码解决不同问题：前者让坐标定义不依赖未来相机运动，后者更换原点而不改变公制尺度。

## 局限与展望
- 默认 8 点只能稀疏覆盖物体几何。附录 E 报告 $T=32$ 时 16 点 AR 的答案超过论文所述的 4096 token 上下文预算；该实验没有量化显存开销，也未证明 FM 有同样限制。
- 伪标签依赖估计的深度与相机位姿；近刚性筛选可能误惩罚真实形变。DAVIS 的 3D 轨迹是人工复核的估计值，不是独立采集的真值。
- DROID 离线结果与仿真的抓取后闭环结果，都不能替代真机闭环验证。

## 相关工作与启发
- **vs Track2Act**: Track2Act 预测图像平面轨迹，本次比较用真值深度将其抬升；MolmoMotion 直接预测公制 3D 轨迹。
- **vs ObjectForesight / EgoScaler**: 两者用网格预测刚体位姿，因此本次只在 HOT3D 评测。MolmoMotion 以点为目标，不需要类别专用网格模板。
- **vs Cosmos / Wan2.2**: 像素级预测先生成未来帧，再单独抬升 3D 轨迹；MolmoMotion 直接输出几何，将外观合成交给下游生成器。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立语言引导的通用 3D 点轨迹预测任务范式，并打通无约束视频的端到端 4D 伪标注。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 742 个高保真基准视频评测、详尽消融实验以及机器人控制与视频生成两大下游落地验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，问题陈述清晰，数学公式与实现细节完备。
- 价值: ⭐⭐⭐⭐⭐ 为通用具身大模型与物理世界视频生成提供了极具潜力的跨模态统一运动表征基座。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] ObjectForesight: Predicting 3D Object Trajectories from Human Videos](https://papernotes.org/ECCV2026/robotics/objectforesight_predicting_3d_object_trajectories_from_human_videos/)
- [\[NeurIPS 2026\] Point Tracking Improves World Action Models](point_tracking_improves_world_action_models.md)
- [\[NeurIPS 2026\] FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies](finevla_fine_grained_instruction_alignment_for_steerable_vision_language_action.md)
- [\[NeurIPS 2026\] Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring](hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito.md)
- [\[ICLR 2026\] Vision-Language-Action Instruction Tuning: From Understanding to Manipulation](../../ICLR2026/robotics/vision-language-action_instruction_tuning_from_understanding_to_manipulation.md)

</div>

<!-- RELATED:END -->
