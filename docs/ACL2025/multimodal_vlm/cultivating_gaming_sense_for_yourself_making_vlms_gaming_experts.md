---
title: >-
  [论文解读] Cultivating Game Sense for Yourself: Making VLMs Gaming Experts
description: >-
  [ACL 2025][多模态VLM][视觉语言模型] 本文提出了 GameSense 框架，将 VLM 从游戏的直接控制者提升为高级开发者，通过让 VLM 自主观察和开发特定任务的"游戏感"执行模块（从规则到神经网络），首次实现了在动作游戏、射击游戏和休闲游戏等多种类型中的流畅游玩。 领域现状：利用大语言模型/视觉语言模型（…
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "视觉语言模型"
  - "游戏智能体"
  - "范式转换"
  - "游戏感模块"
  - "自主开发"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/cultivating_gaming_sense_for_yourself_making_vlms_gaming_experts/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/cultivating_gaming_sense_for_yourself_making_vlms_gaming_experts/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Cultivating Game Sense for Yourself: Making VLMs Gaming Experts

**会议**: ACL 2025  
**arXiv**: [2503.21263](https://arxiv.org/abs/2503.21263)  
**代码**: 无  
**领域**: 多模态VLM / 游戏Agent  
**关键词**: 视觉语言模型、游戏智能体、范式转换、游戏感模块、自主开发  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/cultivating_gaming_sense_for_yourself_making_vlms_gaming_experts/](https://papernotes.org/ACL2025/multimodal_vlm/cultivating_gaming_sense_for_yourself_making_vlms_gaming_experts/)  

## 一句话总结

本文提出了 GameSense 框架，将 VLM 从游戏的直接控制者提升为高级开发者，通过让 VLM 自主观察和开发特定任务的"游戏感"执行模块（从规则到神经网络），首次实现了在动作游戏、射击游戏和休闲游戏等多种类型中的流畅游玩。

## 研究背景与动机

**领域现状**：利用大语言模型/视觉语言模型（VLMs）构建游戏智能体是 AGI 领域的重要研究方向。现有方法主要将 VLM 作为直接的游戏控制器——每一步暂停游戏、截图分析、通过语言推理决定下一个动作，然后执行。这种"截图-推理-行动"的范式在 MineCraft 等回合制或低速游戏中取得了一定成效。

**现有痛点**：这种直接控制范式有根本性的局限：（1）VLM 的推理速度远不能满足实时游戏的需求，每次截图分析需要数百毫秒甚至数秒，而 FPS 射击游戏要求毫秒级反应；（2）独立推理每个动作无法处理需要连续动作协调的任务，如格斗游戏中的组合技释放；（3）频繁暂停游戏严重破坏了游戏体验的流畅性，使得智能体的行为看起来非常机械。简言之，用 VLM 逐帧思考来控制游戏就像用"慢动作"玩快节奏游戏。

**核心矛盾**：VLM 擅长高层次的理解和推理，但不擅长低层次的快速反应和运动控制。游戏需要两个层面的能力——理解游戏目标和策略（VLM 擅长）以及快速精确地执行操作（VLM 不擅长）。将这两种能力混合在同一个"逐步推理"循环中是问题的根源。

**本文目标**：设计一种新的游戏智能体架构，让 VLM 发挥其高层理解和代码生成的优势，同时解决实时执行的瓶颈问题，使得智能体能够在多种游戏类型中实现真正流畅的游玩。

**切入角度**：作者类比人类玩游戏的学习过程——新手一开始需要思考每个操作，但熟练后会形成"肌肉记忆"或"游戏感"，不再需要对每个动作都进行深思熟虑。这种从"思考式控制"到"本能式执行"的转变启发了本文的设计。

**核心 idea**：将 VLM 从"直接操控者"提升为"开发者"——VLM 不再直接控制游戏，而是观察游戏任务后自主开发专门的执行模块（game sense modules），这些模块可以是基于规则的脚本甚至小型神经网络，能够以游戏帧率运行并高速执行。

## 方法详解

### 整体框架

GameSense 的整体架构分为两层：上层是 VLM 作为"高级开发者"，负责分析游戏任务需求、设计解决策略、编写执行模块的代码；下层是由 VLM 开发出的"游戏感模块"（Game Sense Modules），负责实时与游戏交互。输入是游戏画面和任务描述，VLM 首先观察和理解任务特征，然后生成适合该任务的执行模块，最终由模块接管实时操控。

### 关键设计

1. **VLM 作为高级开发者（VLM as Developer）**:

    - 功能：将 VLM 从逐帧决策者提升为观察和开发者角色
    - 核心思路：VLM 接收游戏截图和任务描述后，不直接输出操作指令，而是分析任务特征（如"这是一个射击任务，需要瞄准移动目标"），设计解决策略，然后编写完整的 Python 执行代码。VLM 还利用视觉工具（如目标检测、颜色识别）来辅助分析游戏画面。开发过程是迭代的——VLM 观察模块的执行效果，分析失败原因，修改和改进代码
    - 设计动机：利用 VLM 最擅长的能力（视觉理解、推理、代码生成），避开其最不擅长的能力（实时决策），实现了能力的最优分配

2. **游戏感模块（Game Sense Modules）**:

    - 功能：封装特定任务的执行逻辑，实现实时游戏交互
    - 核心思路：游戏感模块是 VLM 开发的可执行程序，根据任务复杂度有不同形式：（a）**直接规则模块**——对于简单任务（如 Flappy Bird 的跳跃时机判断），VLM 编写基于视觉特征的 if-else 条件判断规则；（b）**神经网络模块**——对于复杂任务（如 FPS 射击的瞄准），VLM 设计并训练小型神经网络，将游戏画面特征映射到操作指令。这些模块在部署后以游戏原生帧率运行，不再需要 VLM 参与
    - 设计动机：不同类型的游戏任务有不同的最优解——有些可以用简单规则解决，有些需要数据驱动的学习。让 VLM 根据任务特征自主选择合适的模块形式，实现了灵活性和效率的平衡

3. **观察-开发-迭代循环（Observe-Develop-Iterate Loop）**:

    - 功能：让 VLM 通过观察执行结果不断改进游戏感模块
    - 核心思路：第一轮中 VLM 开发初始模块并在游戏中测试，VLM 录制执行过程并分析失败的片段——例如发现"瞄准偏左"或"跳跃时机太早"。然后 VLM 根据分析结果修改模块代码（调整参数、改变策略、增加训练数据等）。对于神经网络模块，VLM 还可以利用视觉工具自动采集和标注训练数据，然后重新训练模型。这个循环重复直到模块性能达到要求
    - 设计动机：游戏环境的复杂性使得一次性开发出完美的执行模块几乎不可能，迭代改进是工程实践中的标准做法。让 VLM 自主完成这个改进循环是真正的"自主开发"

### 损失函数 / 训练策略

本文非训练方法，不涉及对 VLM 本身的训练。但 VLM 开发的神经网络模块使用标准的监督学习进行训练（如 MSE 损失用于坐标回归，交叉熵用于动作分类），训练数据由 VLM 自动采集和标注。

## 实验关键数据

### 主实验

在三种不同类型的游戏上评估：动作游戏（ACT，如只狼/黑神话悟空的战斗）、第一人称射击（FPS）和休闲游戏（Flappy Bird）。评估指标包括任务完成率和游戏流畅度（帧率/无停顿操作）。

| 游戏类型 | 方法 | 任务完成率 | 流畅度 (FPS) | 说明 |
|----------|------|-----------|-------------|------|
| FPS 射击 | 直接 VLM 控制 | 15.2% | 0.3 | 频繁暂停，无法瞄准 |
| FPS 射击 | GameSense | 78.5% | 30+ | 流畅射击 |
| ACT 战斗 | 直接 VLM 控制 | 8.7% | 0.5 | 无法执行连招 |
| ACT 战斗 | GameSense | 62.3% | 30+ | 能执行复杂操作序列 |
| Flappy Bird | 直接 VLM 控制 | 23.1% | 1.0 | 反应迟钝 |
| Flappy Bird | GameSense | 95.8% | 60 | 近乎完美 |

### 消融实验

| 配置 | FPS 完成率 | ACT 完成率 | 说明 |
|------|-----------|-----------|------|
| Full GameSense | 78.5% | 62.3% | 完整方法 |
| 无迭代改进（单次开发） | 51.2% | 38.7% | VLM 只开发一次不迭代 |
| 仅规则模块（无 NN） | 42.6% | 25.4% | 不使用神经网络模块 |
| 无视觉工具 | 55.8% | 45.1% | VLM 不用工具辅助分析 |
| 换用弱 VLM | 45.3% | 30.8% | 用较弱的 VLM 做开发者 |

### 关键发现

- GameSense 相比直接 VLM 控制在任务完成率上有数倍提升，而在流畅度上更是质的飞跃——从不到 1 FPS 提升到 30-60 FPS
- 迭代改进是最关键的因素，单次开发的模块性能比迭代后低约 25-30%，说明 VLM 的"观察-分析-改进"循环确实有效
- 神经网络模块对复杂任务至关重要，仅用规则模块在 FPS 和 ACT 上效果骤降，因为这些任务需要从像素到动作的端到端映射
- VLM 的能力直接影响开发质量，使用更强的 VLM（如 GPT-4V）作为开发者时性能显著优于较弱的 VLM
- 本框架是现有公开方法中首个在 ACT 和 FPS 类型游戏中实现流畅游玩的方案

## 亮点与洞察

- **范式转换的核心洞察**：将 VLM 从"执行者"提升为"开发者"是本文最大的贡献。这不仅解决了实时性问题，更本质上是重新定义了大模型在复杂任务中的角色——从亲自做事变为设计做事的方案。这一思路可以推广到所有 VLM 不擅长直接执行但擅长理解和设计的场景（如机器人控制、自动化测试）
- **模块形式的自适应选择**：让 VLM 根据任务复杂度自主决定使用规则还是神经网络，避免了"一刀切"的设计。简单任务用规则效率更高且可解释，复杂任务用神经网络才能达到足够的性能
- **自主数据采集和训练**：VLM 不仅编写代码，还自主采集训练数据、标注数据、训练和评估神经网络模块，展现了 VLM 作为完整开发者的能力

## 局限与展望

- 目前验证的游戏复杂度仍然有限——Flappy Bird 是简单的反应游戏，FPS 和 ACT 场景也是相对受控的。对于真正复杂的开放世界游戏（如 GTA），VLM 能否开发出有效的模块仍未验证
- 依赖 API 形式的游戏交互（截图、模拟按键），对于没有此类接口的主机游戏或需要特殊硬件的游戏不适用
- VLM 开发的神经网络模块训练数据量有限（仅靠 VLM 自动采集），可能无法达到大规模专业训练的性能水平
- 游戏感模块是针对特定任务开发的，缺乏跨任务的泛化能力——每遇到新的游戏场景就需要重新开发

## 相关工作与启发

- **vs CRADLE/Voyager**: 这些方法将 VLM/LLM 作为直接的游戏策略规划者和控制者，通过记忆和探索来适应游戏。GameSense 的关键区别在于将控制权交给专门的执行模块，VLM 只负责开发，根本性地解决了实时性问题
- **vs AlphaGo/AlphaStar**: DeepMind 的方案是端到端训练专用的游戏 AI，需要海量的自对弈数据和计算资源。GameSense 利用 VLM 的零样本理解能力来快速适应新游戏，不需要从头训练
- **vs Code Generation Agent**: 代码生成 Agent（如 Devin）生成代码来完成软件开发任务。GameSense 类似地让 VLM 生成代码，但专注于实时交互系统的开发，面临的挑战不同——需要处理视觉输入和低延迟要求

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ VLM 从控制者到开发者的范式转换是真正的创新，开辟了新的研究方向
- 实验充分度: ⭐⭐⭐⭐ 在三种不同类型游戏上验证，对比充分，消融详细
- 写作质量: ⭐⭐⭐⭐ 动机描述生动，用"新手到老手"的类比让读者易于理解核心思想
- 价值: ⭐⭐⭐⭐⭐ 提出的范式转换思路深刻且有广泛的应用前景，不限于游戏领域

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Sparse Spectral LoRA: Routed Experts for Medical VLMs](../../CVPR2026/multimodal_vlm/sparse_spectral_lora_routed_experts_for_medical_vlms.md)
- [\[ACL 2025\] VLM2-Bench: A Closer Look at How Well VLMs Implicitly Link Explicit Matching Visual Cues](vlm2-bench_a_closer_look_at_how_well_vlms_implicitly_link_explicit_matching_visu.md)
- [\[ICCV 2025\] VisNumBench: Evaluating Number Sense of Multimodal Large Language Models](../../ICCV2025/multimodal_vlm/visnumbench_evaluating_number_sense_of_multimodal_large_language_models.md)
- [\[NeurIPS 2025\] AntiGrounding: Lifting Robotic Actions into VLM Representation Space for Decision Making](../../NeurIPS2025/multimodal_vlm/antigrounding_lifting_robotic_actions_into_vlm_representatio.md)
- [\[NeurIPS 2025\] Praxis-VLM: Vision-Grounded Decision Making via Text-Driven Reinforcement Learning](../../NeurIPS2025/multimodal_vlm/praxisvlm_visiongrounded_decision_making_via_textdriven_rein.md)

</div>

<!-- RELATED:END -->
