---
title: >-
  [论文解读] From Woofs to Words: Towards Intelligent Robotic Guide Dogs with Verbal Communication
description: >-
  [AAAI 2026][机器人][导盲机器人] 本文提出了一套面向导盲机器犬的对话系统，利用 LLM 和任务规划器实现 **计划语言化（Plan Verbalization）** 和 **场景语言化（Scene Verbalization）**，通过多轮自然语言对话辅助视障用户完成导航决策，并通过真人用户研究和仿真实验验证了系统的有效性。
tags:
  - "AAAI 2026"
  - "机器人"
  - "导盲机器人"
  - "对话系统"
  - "LLM"
  - "任务规划"
  - "场景语言化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/robotics/from_woofs_to_words_towards_intelligent_robotic_guide_dogs_with_verbal_communica/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/robotics/from_woofs_to_words_towards_intelligent_robotic_guide_dogs_with_verbal_communica/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Woofs to Words: Towards Intelligent Robotic Guide Dogs with Verbal Communication

**会议**: AAAI 2026  
**arXiv**: [2603.12574](https://arxiv.org/abs/2603.12574)  
**代码**: [项目主页](https://sites.google.com/view/woofs-words)  
**领域**: 机器人  
**关键词**: 导盲机器人, 对话系统, LLM, 任务规划, 场景语言化  
**网页版**: [https://papernotes.org/AAAI2026/robotics/from_woofs_to_words_towards_intelligent_robotic_guide_dogs_with_verbal_communica/](https://papernotes.org/AAAI2026/robotics/from_woofs_to_words_towards_intelligent_robotic_guide_dogs_with_verbal_communica/)  

## 一句话总结

本文提出了一套面向导盲机器犬的对话系统，利用 LLM 和任务规划器实现 **计划语言化（Plan Verbalization）** 和 **场景语言化（Scene Verbalization）**，通过多轮自然语言对话辅助视障用户完成导航决策，并通过真人用户研究和仿真实验验证了系统的有效性。

## 研究背景与动机

### 现实需求

导盲犬对视障人群的独立出行至关重要，但培育和训练导盲犬耗时数年、费用高昂，且训练中心的毕业率不足 50%。美国仅约 2% 的视障者使用导盲犬；中国超 1000 万视障人群中只有约 400 只导盲犬。部分视障者因过敏或体力原因无法饲养导盲犬。因此，机器人导盲犬是一个有重大社会价值的替代方案。

### 现有系统的局限

- **单向通信系统**：仅通过牵引绳的力反馈与人通信，人完全跟随机器人，假设双方事先知道目标
- **有限双向通信**：通过按钮、预定义语音指令或牵引绳拉扯进行有限交互
- **核心缺陷**：现有系统均不支持自然语言多轮对话——而真实场景中，导盲犬和人需要作为团队协作决策路线

### 两大新颖挑战

**开放词汇语言的环境对接（Grounding）**：当用户说"我口渴了"时，系统需要将模糊请求映射到环境中已知的可导航位置（如饮水机、自动贩卖机），并生成可行的导航计划

**视障用户的空间感知**：不同于常见误解，视障者并非完全跟随导盲犬——他们作为团队共同决策路线。系统需要在导航过程中持续描述周围环境，帮助用户维持空间意识

## 方法详解

### 整体框架

系统由两大核心能力组成：

- **Plan Verbalization（导航前）**：将任务规划器生成的候选导航计划用自然语言呈现给用户，包含路径代价、需开门数等信息，辅助用户选择
- **Scene Verbalization（导航中）**：在执行导航时，实时将周围场景描述转化为语音播报，提升用户的空间感知

整个流程分为两个并发线程：线程 1 执行导航动作；线程 2 处理对话与场景语言化。

### 关键设计

#### 1. **基于 LLM 的多轮对话管理**

系统使用 GPT-4 作为对话的核心引擎。LLM 被设定为一个导盲犬角色，系统提示中包含环境中所有合法导航位置和期望输出格式。当用户发出模糊请求时，LLM 通过多轮对话澄清意图。

**安全护栏机制**：由于 LLM 输出的不确定性，系统加入了后处理安全守卫——如果 LLM 未按预期格式回复或未建议任何有效位置，系统会用预设消息替换 LLM 的回复："我只能协助导航到附近我知道的位置。您想去附近的某个地方吗？"

#### 2. **Task Planner 与计划语言化**

系统使用 Answer Set Programming (ASP) 规划器来生成导航计划。规划器考虑如下动作集：

- `approach(door_id)` — 接近某门
- `gothrough(door_id)` — 穿过某门
- `opendoor(door_id)` — 开门
- `goto(location)` — 前往某位置

规划器通过最小化总动作代价（基于导航距离 + 开门附加代价）来生成最优动作序列。ASP 规则编码了领域知识，例如门的可达性关系。

**关键创新**：LLM 将规划器的输出"翻译"为自然语言——例如"去厨房需要开一扇门，大约 3 分钟；去饮水机没有门，大约 1 分钟。您想去哪里？" 这使得用户可以基于实际约束做出知情决策。

#### 3. **场景语言化**

导航开始后，系统在以下条件下触发场景描述：
- 机器人的位置跨越语义区域边界（如从"走廊"进入"厨房"）
- 对话中出现长时间沉默

播报内容如："我们正在一条长走廊中导航……我们正在接近一扇办公室门……我们已经到达办公室门前。"

### 训练策略

系统无需训练。语音转文本使用 Vosk 模型，对话由 GPT-4 驱动，规划由 ASP 求解器完成。整体框架基于 ROS 构建，使用 Unitree Go2 四足机器人平台。

## 实验关键数据

### 主实验：真人用户研究

7 名合法盲人参与者（5 男 2 女，年龄 40-68 岁），在真实室内环境中从入口导航到会议室。采用三种语言化条件的被试内设计：

| 条件 | Q1 实用性 | Q2 帮助性 | Q3 对比帮助 | Q4 安全性 | Q5 通信容易 | Q6 偏好偏移 |
|------|----------|----------|------------|----------|------------|------------|
| 最小语言化 | 4.33 | 4.67 | 3.50 | 4.00 | 4.33 | 3.17 |
| 仅场景语言化 | 4.67 | 4.83 | 4.00 | 4.00 | 4.00 | 3.17 |
| **本文方法（场景+计划）** | **4.83** | **4.83** | **4.33** | 3.83 | **4.50** | **3.67** |

- 本文方法在界面实用性（Q1）、通信容易度（Q5）和相对于真实导盲犬的偏好度（Q6）上均取得最高分
- 安全感评分（Q4=3.83）略低，定性反馈表明可能是因为初次与机器人行走的不适应感

### 仿真实验：准确性与效率

使用 GPT-4 模拟视障用户，基于 77 个 <位置, 目的> 对进行对话：

| 方法 | 准确率 | 平均对话轮数 |
|------|--------|-------------|
| 关键词匹配 | ~75% | ~5轮（冗长） |
| 单轮 LLM | ~85% | 1轮 |
| **本文方法** | **94.8%** | **~3轮** |

### 消融实验：鲁棒性与规划信息

**噪声鲁棒性**（0.3 概率字符扰动）：

| 方法 | 无噪声准确率 | 有噪声准确率 | 下降幅度 |
|------|-------------|-------------|---------|
| 关键词匹配 | ~75% | ~15% | 崩溃 |
| **本文方法** | 94.8% | 89.6% | 仅 5.2% |

**规划信息的效果**：

| 配置 | 对话长度 | 导航代价 | 总时间 |
|------|---------|---------|--------|
| 含规划信息 | 115.67 | 55.17 | **230.15** |
| 不含规划信息 | 84.83 | 73.00 | 277.27 |

提供规划信息虽增加了对话长度，但减少了导航代价，总时间降低约 17%。

### 关键发现

1. 方案+场景双语言化是最受用户欢迎的通信策略
2. 基于 LLM 的多轮对话系统对语音识别噪声具有强鲁棒性，而关键词匹配方法在噪声下完全失效
3. 向用户提供规划级信息（距离、门数等）能显著帮助用户选择更高效的路线

## 亮点与洞察

- **将 NLP/LLM 能力与经典符号规划深度结合**：LLM 负责理解意图和生成自然语言，ASP 规划器负责精确空间推理——这种互补设计弥补了 LLM 在空间推理上的短板
- **面向真实用户的 HRI 研究态度值得称赞**：招募真实视障参与者而非模拟用户，使结论更可靠
- **安全护栏设计**：对 LLM 输出的格式检查和无效回复替换，体现了对安全性的重视

## 局限与展望

- 人类研究样本量非常小（仅 6 名有效参与者），定量结论的统计效力有限
- 真人实验使用 Wizard of Oz 远程操控机器人运动，未验证完全自主导航的效果
- 场景语言化策略相对简单（基于区域边界触发），未探索学习型策略
- 未讨论户外场景、动态障碍物、机器人跌倒恢复等复杂情况

## 相关工作与启发

- 与 Kim et al. (2023)、DeFazio et al. (2023) 等现有导盲机器人系统相比，本文首次实现了自然语言多轮对话
- ASP 规划器可被 LLM-based task planning 方法替代（如 SayCan 等），但符号规划器在精确空间推理上仍有优势
- 启发：导盲场景中的对话系统设计需要特别关注信息密度和呈现方式——过多信息可能分散注意力，过少则无法支持决策

## 评分

- 新颖性: ⭐⭐⭐⭐ — 首次将 LLM 对话+任务规划用于导盲机器犬的语言化交互
- 实验充分度: ⭐⭐⭐ — 真人实验有价值但样本量太小；仿真实验设计合理
- 写作质量: ⭐⭐⭐⭐ — 动机清晰，系统描述完整
- 价值: ⭐⭐⭐⭐ — 对辅助机器人和视障辅助具有重要社会意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Towards Affordance-Aware Robotic Dexterous Grasping with Human-like Priors](towards_affordance-aware_robotic_dexterous_grasping_with_human-like_priors.md)
- [\[CVPR 2026\] Obstruction Reasoning for Robotic Grasping](../../CVPR2026/robotics/obstruction_reasoning_for_robotic_grasping.md)
- [\[AAAI 2026\] SemanticVLA: Semantic-Aligned Sparsification and Enhancement for Efficient Robotic Manipulation](semanticvla_semantic-aligned_sparsification_and_enhancement_for_efficient_roboti.md)
- [\[AAAI 2026\] SpatialActor: Exploring Disentangled Spatial Representations for Robust Robotic Manipulation](spatialactor_exploring_disentangled_spatial_representations_for_robust_robotic_m.md)
- [\[CVPR 2025\] Robotic Visual Instruction](../../CVPR2025/robotics/robotic_visual_instruction.md)

</div>

<!-- RELATED:END -->
