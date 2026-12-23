---
title: >-
  [论文解读] Agent3D-Zero: An Agent for Zero-shot 3D Understanding
description: >-
  [ECCV 2024][LLM Agent][Zero-shot 3D Understanding] Agent3D-Zero 提出一个基于 VLM 的零样本 3D 场景理解 Agent 框架，通过鸟瞰图上的 Set-of-Line 视觉提示引导 VLM 主动选择观察视角，并综合多视角图像进行 3D 推理，在 ScanQA 等任务上超越了需要微调的 3D-LLM 方法。
tags:
  - "ECCV 2024"
  - "LLM Agent"
  - "Zero-shot 3D Understanding"
  - "VLM Agent"
  - "提示学习"
  - "Multi-view Reasoning"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/llm_agent/agent3d-zero_an_agent_for_zero-shot_3d_understanding/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/llm_agent/agent3d-zero_an_agent_for_zero-shot_3d_understanding/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Agent3D-Zero: An Agent for Zero-shot 3D Understanding

**会议**: ECCV 2024  
**arXiv**: [2403.11835](https://arxiv.org/abs/2403.11835)  
**代码**: 无  
**领域**: LLM Agent / 3D Scene Understanding  
**关键词**: Zero-shot 3D Understanding, VLM Agent, Visual Prompting, Multi-view Reasoning, Set-of-Line Prompting  
**网页版**: [https://papernotes.org/ECCV2024/llm_agent/agent3d-zero_an_agent_for_zero-shot_3d_understanding/](https://papernotes.org/ECCV2024/llm_agent/agent3d-zero_an_agent_for_zero-shot_3d_understanding/)  

## 一句话总结

Agent3D-Zero 提出一个基于 VLM 的零样本 3D 场景理解 Agent 框架，通过鸟瞰图上的 Set-of-Line 视觉提示引导 VLM 主动选择观察视角，并综合多视角图像进行 3D 推理，在 ScanQA 等任务上超越了需要微调的 3D-LLM 方法。

## 研究背景与动机

**领域现状**：3D 场景理解是计算机视觉的核心任务，对机器人、自动驾驶、增强现实至关重要。近年来 LLM/VLM 在 2D 任务上展现了强大能力，自然地催生了将这些能力扩展到 3D 领域的需求。

**现有痛点**：当前主流方法（如 3D-LLM、3DMIT）需要先获取 3D 数据（点云/mesh），然后用 perceiver 微调将 3D 特征对齐到 LLM 空间。但 3D 数据规模远小于 2D 数据——采集依赖深度相机/LiDAR 等专业设备，标注成本极高，且公开数据集局限于 CAD 模型、室内场景和自动驾驶场景。

**核心矛盾**：微调范式的天花板被 3D 训练数据的规模和多样性所限制，而 VLM 预训练时已吸收了海量 2D 知识，这些知识未被充分利用于 3D 理解。

**本文目标**：如何在不需要任何 3D 数据训练的前提下，利用现有 VLM 的 2D 能力完成 3D 场景理解。

**切入角度**：受人类认知启发——人类理解 3D 世界并不需要显式 3D 重建，而是通过从多个角度观察来建立空间理解。因此可以将 3D 场景理解转化为"多张图像的理解与综合"问题。

**核心 idea**：让 VLM 作为 Agent 主动选择观察视角、渲染对应图像、再综合推理，用 2D 视觉 + 语言能力解决 3D 任务，完全零样本。

## 方法详解

### 整体框架

Pipeline: 3D Mesh $M$ → 渲染鸟瞰图 $I_b$ → VLM + SoLP 视觉提示选择 $N$ 个相机位姿 $\mathcal{T}$ → 渲染 $N$ 张视角图像 $\mathcal{I}$ → VLM 综合多视角图像回答下游任务。

核心流程分三步：
1. **BEV 视角规划**：从 3D mesh 渲染鸟瞰图，用 SoLP 增强后送入 VLM 选择相机位姿
2. **多视角图像渲染**：根据 VLM 选定的位姿渲染图像
3. **任务推理**：将多视角图像 + 任务提示送入 VLM 完成推理

整体过程是迭代式的——VLM 每次选 $N'$ 个视角，基于之前的观察经验选下一批。

### 关键设计

1. **Set-of-Line Prompting (SoLP)**:

    - 功能：在鸟瞰图上叠加网格线和坐标刻度，将原始图像 $I_b$ 转换为带有空间参考系的提示图 $I_b^p$
    - 核心思路：受地图经纬度系统启发，在 BEV 图像上建立笛卡尔坐标系统。VLM 可以用网格交叉点（如 $(0,0)$）指定相机位置，用方向集合 $\{left, right, front, back\}$ 指定朝向，将连续空间定位问题离散化为可文本描述的形式：
    $\mathcal{T} = \textbf{VLM}(I_b^p, P_b^p)$
    - 设计动机：VLM 对精确的距离度量和空间定位能力很弱，直接给裸 BEV 图让 VLM 输出相机位姿完全不可行（消融实验中 0x0 配置直接失败）。SoLP 通过引入离散化的视觉参考系，把精确定位问题转化为"选格点"的离散决策问题，大幅降低了 VLM 的空间推理难度。

2. **主动视角选择策略**:

    - 功能：让 VLM 基于当前已有的观察自主决定下一步应该从哪些角度观察场景
    - 核心思路：并非一次性让 VLM 输出所有 $N$ 个视角，而是迭代式地每次输出 $N'$ 个，使 VLM 能利用之前的观察经验。形式化为：
    $A_t = \textbf{VLM}(\mathcal{I}, P_t^p)$
    - 设计动机：一次性规划所有视角可能导致冗余或遗漏，迭代式选择能根据已获取信息自适应调整，类似人类探索环境的策略。消融实验显示 selected 比 random 在 CIDEr 上高出 31.8 分。

3. **3D 感知能力扩展（Tool-augmented Perception）**:

    - 功能：将 Agent3D-Zero 从纯推理任务扩展到 3D 语义分割等感知任务
    - 核心思路：Agent 可以调用外部视觉工具（如 SAM 分割模型），先对每张选定图像做 2D 语义分割，VLM 给分割区域赋予语义标签，再通过深度信息反投影到 3D 点云：
    $R_i = \textbf{VLM}(I_i, P_f, f)$
    - 设计动机：VLM 本身没有像素级感知能力，但作为 Agent 可通过编排工具来完成感知任务，体现了 Agent 框架的通用性和可扩展性。

### 损失函数 / 训练策略

Agent3D-Zero 是完全零样本的方法，**不需要任何训练或微调**。核心 VLM 使用 GPT-4V，整个系统通过 prompt engineering 驱动。所有"学习"都隐含在 VLM 的预训练知识中。

## 实验关键数据

### 主实验

**ScanQA 验证集**：

| 方法 | 类型 | METEOR | ROUGE-L | CIDEr | EM |
|------|------|--------|---------|-------|-----|
| ScanQA | Two-stage | 13.1 | 33.3 | 64.9 | 21.0 |
| 3D-LLM (BLIP2-flant5) | Fine-tune | 14.5 | 35.7 | 69.4 | 20.5 |
| Agent3D-Zero (random) | Zero-shot | 12.2 | 26.9 | 40.0 | 4.9 |
| **Agent3D-Zero (selected)** | **Zero-shot** | **16.0** | **37.0** | **71.8** | 17.5 |

**ScanQA 测试集**：

| 方法 | METEOR | ROUGE-L | CIDEr | EM |
|------|--------|---------|-------|-----|
| 3D-LLM (BLIP2-flant5) | 14.9 | 35.3 | 69.6 | 19.1 |
| **Agent3D-Zero** | **16.9** | **39.3** | **77.5** | 21.3 |

**3D-assisted Dialog（Held-In Dataset）**：

| 方法 | METEOR | ROUGE-L |
|------|--------|---------|
| 3D-LLM (BLIP2-flant5) | 18.9 | 39.3 |
| Agent3D-Zero (selected) | **19.3** | 39.3 |

**Task Decomposition**：

| 方法 | BLEU-4 | METEOR | ROUGE-L |
|------|--------|--------|---------|
| 3D-LLM (BLIP2-flant5) | 7.4 | 15.9 | 37.8 |
| Agent3D-Zero (selected) | **15.5** | **22.9** | **45.1** |

### 消融实验

**视角数量的影响（ScanQA 验证集 20% 子集）**：

| 视角数 | BLEU-1 | METEOR | CIDEr | EM |
|--------|--------|--------|-------|-----|
| 6 | 17.1 | 12.8 | 50.8 | 13.1 |
| 12 | 23.3 | 15.0 | 67.9 | 16.9 |
| 24 | 34.1 | 16.5 | 82.0 | 21.1 |

**SoLP 网格线密度的影响**：

| 密度 | BLEU-1 | METEOR | CIDEr | 说明 |
|------|--------|--------|-------|------|
| 0×0 | - | - | - | VLM 完全无法输出有效结果 |
| 4×4 | 23.2 | 14.2 | 66.0 | 基本可用 |
| 8×8 | 34.1 | 16.5 | 82.0 | 最佳配置 |
| 16×16 | - | - | - | 太密导致 VLM 无法识别 |

### 关键发现

- **零样本超越微调**：在 METEOR、ROUGE-L、CIDEr 等语义评估指标上，Agent3D-Zero 大幅超越了需要 3D 数据微调的 3D-LLM（CIDEr: 77.5 vs 69.6）
- **主动选视角 vs 随机**：有策略地选择视角带来巨大提升（CIDEr 71.8 vs 40.0），说明 VLM 确实能有效规划观察策略
- **视角越多越好**：模型性能随视角数量单调递增，受限于 VLM 的 context 窗口
- **SoLP 是必需的**：没有网格线（0x0）VLM 完全无法完成视角规划，8x8 是最佳密度
- **EM/BLEU 指标弱于微调方法**：这些指标重视精确匹配，对零样本方法不友好；但语义指标（METEOR、CIDEr）更能反映理解能力

## 亮点与洞察

- **范式创新**：首次证明 3D 场景理解可以完全不依赖 3D 数据，仅通过 VLM + 多视角图像就能超越微调方法，这是一个范式级的贡献
- **SoLP 视觉提示**：将连续空间定位离散化为网格选择的思路非常巧妙，简单但极其有效，可以推广到任何需要 VLM 做空间推理的场景
- **Agent 框架的通用性**：通过不同的 task prompt 和工具调用，同一框架覆盖 QA、对话、分割、导航等多种任务
- **迭代式视角选择**：模仿人类探索行为，让 Agent 基于已有观察自适应地选下一步，是 embodied AI 的自然思路
- **人类认知启发的 transferable trick**：将 3D 理解拆解为多个 2D 观察的综合，这个"降维"思路可以推广到其他模态

## 局限与展望

- **依赖 3D Mesh**：需要预先重建好的 3D mesh 才能渲染任意视角，不能直接用于仅有图片/视频的场景
- **成本高**：使用 GPT-4V 做多轮推理，计算和 API 成本极高
- **3D 语义分割效果差**：mIoU 仅 8.7，远低于传统 3D 分割方法，感知能力仍有很大差距
- **视角数受限**：受 VLM context 长度限制，目前最多用 24 张图片
- **无深度推理能力**：依赖渲染管线提供深度信息，VLM 本身无法估计精确距离
- **SoLP 密度受限**：太密（16x16）VLM 无法识别，太疏空间分辨率不够，最优密度需要针对不同 VLM 调整

## 相关工作与启发

- **vs 3D-LLM**：3D-LLM 走"微调 perceiver 路线"，数据效率低且受限于 3D 数据分布；Agent3D-Zero 走"零样本 Agent 路线"，灵活但受限于 VLM 能力
- **vs SpatialVLM**：SpatialVLM 增强单张图像的空间理解；Agent3D-Zero 用多视角图像覆盖完整场景
- **vs Set-of-Mark (SoM)**：SoM 在图像上标注分割区域编号来增强 VLM 的 grounding 能力；SoLP 在 BEV 上标注坐标网格来增强空间定位能力，二者都是视觉提示工程的代表
- **启发**：任何需要精确空间推理的 VLM 应用都可以借鉴 SoLP 的"添加坐标参考系"思路

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 零样本 3D 理解的 Agent 框架是全新范式，SoLP 是原创性设计
- 实验充分度: ⭐⭐⭐⭐ 覆盖 QA/对话/分割/导航等多任务，有消融实验，但 3D 分割实验不够深入
- 写作质量: ⭐⭐⭐⭐ 逻辑清晰，方法描述直观易懂，但公式符号有些冗余
- 价值: ⭐⭐⭐⭐⭐ 证明了零样本 3D 理解的可行性，对后续 Agent 研究有重要启发意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Play2Prompt: Zero-shot Tool Instruction Optimization for LLM Agents via Tool Play](../../ACL2025/llm_agent/play2prompt_zero-shot_tool_instruction_optimization_for_llm_agents_via_tool_play.md)
- [\[ACL 2025\] MIND: A Multi-agent Framework for Zero-shot Harmful Meme Detection](../../ACL2025/llm_agent/mind_a_multi-agent_framework_for_zero-shot_harmful_meme_detection.md)
- [\[CVPR 2026\] History to Future: Evolving Agent with Experience and Thought for Zero-shot Vision-and-Language Navigation](../../CVPR2026/llm_agent/history_to_future_evolving_agent_with_experience_and_thought_for_zero-shot_visio.md)
- [\[ECCV 2024\] VideoAgent: A Memory-augmented Multimodal Agent for Video Understanding](videoagent_a_memory-augmented_multimodal_agent_for_video_understanding.md)
- [\[NeurIPS 2025\] Zero-Shot Large Language Model Agents for Fully Automated Radiotherapy Treatment Planning](../../NeurIPS2025/llm_agent/zero-shot_large_language_model_agents_for_fully_automated_radiotherapy_treatment.md)

</div>

<!-- RELATED:END -->
