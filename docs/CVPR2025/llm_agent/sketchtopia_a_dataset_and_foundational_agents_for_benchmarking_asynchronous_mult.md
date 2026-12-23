---
title: >-
  [论文解读] Sketchtopia: A Dataset and Foundational Agents for Benchmarking Asynchronous Multimodal Communication with Iconic Feedback
description: >-
  [CVPR 2025][LLM Agent][草图] 提出 Sketchtopia 大规模数据集（20K+ 游戏会话、263K 草图、916 名玩家）和三组件 Agent 框架（ActionDecider + DRAWBOT + GUESSBOT），在 Pictionary 场景下研究异步、目标驱动的多模态协作通信，引入 AAO/FRS/MATS 三个新评估指标。
tags:
  - "CVPR 2025"
  - "LLM Agent"
  - "草图"
  - "多模态通信"
  - "异步交互"
  - "Pictionary"
  - "Agent评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/llm_agent/sketchtopia_a_dataset_and_foundational_agents_for_benchmarking_asynchronous_mult/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/llm_agent/sketchtopia_a_dataset_and_foundational_agents_for_benchmarking_asynchronous_mult/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Sketchtopia: A Dataset and Foundational Agents for Benchmarking Asynchronous Multimodal Communication with Iconic Feedback

**会议**: CVPR 2025  
**代码**: [https://sketchtopia25.github.io/](https://sketchtopia25.github.io/)  
**领域**: LLM Agent  
**关键词**: 草图, 多模态通信, 异步交互, Pictionary, Agent评估  
**网页版**: [https://papernotes.org/CVPR2025/llm_agent/sketchtopia_a_dataset_and_foundational_agents_for_benchmarking_asynchronous_mult/](https://papernotes.org/CVPR2025/llm_agent/sketchtopia_a_dataset_and_foundational_agents_for_benchmarking_asynchronous_mult/)  

## 一句话总结
提出 Sketchtopia 大规模数据集（20K+ 游戏会话、263K 草图、916 名玩家）和三组件 Agent 框架（ActionDecider + DRAWBOT + GUESSBOT），在 Pictionary 场景下研究异步、目标驱动的多模态协作通信，引入 AAO/FRS/MATS 三个新评估指标。

## 研究背景与动机
**领域现状**：多模态 AI 研究主要集中在同步交互场景（如视觉问答、对话系统），agent 接收输入后立即生成回复，交互模式以轮次制为主。

**现有痛点**：(a) 现有多模态研究忽视异步通信——现实中人类协作经常是非同步的，双方可以同时行动、随时给出反馈；(b) 缺乏大规模数据集来研究 AI 在约束条件下（如仅通过草图、不能用语言描述目标词）的协作通信能力；(c) 现有的草图数据集多为静态单帧（如 QuickDraw），缺乏迭代绘制与反馈的动态交互过程。

**核心矛盾**：要实现有效的异步多模态协作，agent 需要同时具备三种能力——生成式草图绘制、基于视觉线索的开放猜测、对图标反馈（👍👎❓）的响应性——这远超现有 VQA 或对话系统的能力范畴。

**本文目标** (1) 构建大规模异步多模态交互数据集；(2) 设计能在异步场景中协作的多模态 agent；(3) 定义合适的评估指标衡量异步通信质量。

**切入角度**：以 Pictionary（你画我猜）游戏为载体。这个场景天然具备异步性（画者和猜者可以同时行动）、多模态性（草图 + 文本猜测 + 图标反馈）、目标驱动性（必须让对方猜中目标词）。

**核心 idea**：用 Pictionary 游戏作为异步多模态通信研究的 benchmark，设计 ActionDecider 实现真正的异步 agent 交互。

## 方法详解

### 整体框架
Sketchtopia 系统包含两部分：(1) **数据集**：来自 916 名真实玩家的 20K+ 游戏会话，包含完整的异步交互时序数据；(2) **Agent 框架**：DRAWBOT（画者）+ GUESSBOT（猜者）+ ActionDecider（异步控制器），三个组件协同工作完成 Pictionary 任务；(3) **评估体系**：800 个人-agent 交互 session + 三个专用评估指标。

### 关键设计

1. **ActionDecider（异步控制器）**:

    - 功能：作为轻量级控制器，持续监控游戏状态（当前画布、猜测历史、反馈信号），决定 agent 何时行动以及执行什么操作
    - 核心思路：打破传统的轮次制交互，允许画者和猜者同时并行操作。ActionDecider 基于游戏状态变化（如画布更新量、新猜测出现、反馈信号触发）判断是否需要 agent 采取行动
    - 设计动机：人类在 Pictionary 中的交互是自然流动的（画者在画、猜者同时在猜、画者根据猜测调整），强制轮次制会破坏这种自然性

2. **DRAWBOT（画者 Agent）**:

    - 功能：根据目标词生成草图，并基于猜者的猜测和反馈迭代式精炼绘制
    - 核心思路：使用 SOTA 生成模型进行草图生成，结合当前画布状态、猜者反馈（👍表示方向对、👎表示需要改变策略、❓表示不理解）动态调整绘画策略
    - 设计动机：单次静态生成无法适应协作场景，需要 agent 能根据通信反馈自适应地补充或修改草图

3. **GUESSBOT（猜者 Agent）**:

    - 功能：观察逐步演化的草图，结合历史交互上下文生成猜测
    - 核心思路：采用检索增强框架——用视觉模型理解当前草图内容，结合历史交互数据（之前的猜测、收到的反馈）进行检索和过滤，生成新的文本猜测
    - 设计动机：开放式猜测需要综合视觉理解、常识推理和排除已否定猜测的能力

4. **Sketchtopia 数据集**:

    - 规模：20K+ 游戏会话、263K 草图、10K 次擦除操作、56K 次开放式猜测、19.4K 次图标反馈
    - 参与者：916 名真实玩家，确保交互模式的多样性
    - 特点：保留完整的时序信息（每个操作的精确时间戳），支持异步行为分析

### 评估指标设计
- **AAO（Asynchronous Action Overlap）**：衡量 agent 间动作的时间重叠度，越接近人类的 AAO 值说明交互越自然
- **FRS（Feedback Responsiveness Score）**：量化 agent 对反馈（👍👎）的响应效果，即收到反馈后行为是否朝着目标方向调整
- **MATS（Multimodal Action Timing Similarity）**：比较 agent 与人类在动作时间模式上的相似度，评估节奏的自然性

## 实验关键数据

### 数据集统计

| 指标 | 数值 | 说明 |
|------|------|------|
| 游戏会话 | 20K+ | 完整异步交互记录 |
| 参与者 | 916人 | 多样化玩家群体 |
| 草图数量 | 263K | 含迭代绘制过程 |
| 猜测数量 | 56K | 开放式文本猜测 |
| 图标反馈 | 19.4K | 👍👎❓三种类型 |
| 人-Agent session | 800 | 用于 benchmark |

### 关键发现
- AI agent 在异步通信任务上仍显著落后于人类，特别是在 MATS（时间节奏自然性）上差距明显
- 图标反馈对协作成功率有显著正向影响——有反馈的 session 成功率高于无反馈 session
- DRAWBOT 的生成式草图能力是 agent 系统的核心瓶颈，其草图的可辨识度和迭代精炼能力与人类画者差距大
- GUESSBOT 在简单目标词上表现尚可，但语义抽象的概念（如情感词 ANGRY）仍然困难
- 异步控制（ActionDecider）的引入使 agent 交互更接近人类的自然交互模式

## 亮点与洞察
- **"以游戏为载体"的研究范式**非常巧妙：Pictionary 天然具备异步性、多模态性和目标驱动性，无需人工构造复杂场景即可收集高质量的协作通信数据。这种"游戏即 benchmark"的思路可推广到其他协作 AI 研究
- **ActionDecider 的异步架构设计**是关键创新：大多数 multi-agent 系统采用轮次制交互，而 ActionDecider 允许 agent 根据环境变化自主决定行动时机，更接近真实人类协作
- **三个评估指标（AAO/FRS/MATS）**填补了异步交互评估的空白，不仅衡量任务完成度，还关注交互过程的自然性和响应性

## 局限与展望
- Pictionary 场景虽然巧妙但相对简单（单一目标词、有限动作空间），向复杂真实世界异步协作的迁移性需要验证
- DRAWBOT 的草图生成能力有限，可考虑引入更强的草图生成模型（如 SketchRNN 的改进版本或扩散模型生成草图）
- 当前仅支持三种图标反馈（👍👎❓），可扩展为更丰富的非语言反馈信道（如指向性标注、局部高亮）
- 未探索多轮策略学习——agent 是否能从历史 session 中学习通信策略
- 论文不在 arXiv 上，需通过 CVF 获取全文，不利于广泛传播

## 相关工作与启发
- **vs QuickDraw 数据集**: QuickDraw 仅包含单帧草图识别，无迭代交互和反馈机制，Sketchtopia 则捕捉完整的动态协作过程
- **vs 传统 Multi-Agent 通信研究**: Emergent Communication 等工作关注 agent 自主发展通信协议，而 Sketchtopia 研究 agent 是否能理解和使用人类已有的通信方式（草图 + 图标）
- **对 LLM Agent 领域的启发**: 异步交互和非语言反馈机制对构建更自然的 AI 助手有参考价值

## 评分
- 新颖性: ⭐⭐⭐⭐ 异步多模态通信的研究角度独特，ActionDecider 概念新颖
- 实验充分度: ⭐⭐⭐⭐ 大规模数据集 + 800 人-agent session + 专用指标，但缺乏与更多基线的对比
- 写作质量: ⭐⭐⭐⭐ 清晰完整，项目页面设计精良
- 价值: ⭐⭐⭐ 对多模态 AI 协作评估有价值，但在 CV 主体会议中应用面相对窄

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Gaia2: Benchmarking LLM Agents on Dynamic and Asynchronous Environments](../../ICLR2026/llm_agent/gaia2_benchmarking_llm_agents_on_dynamic_and_asynchronous_environments.md)
- [\[CVPR 2025\] SceneAssistant: A Visual Feedback Agent for Open-Vocabulary 3D Scene Generation](sceneassistant_a_visual_feedback_agent_for_open-vocabulary_3d_scene_generation.md)
- [\[NeurIPS 2025\] Are Large Language Models Sensitive to the Motives Behind Communication?](../../NeurIPS2025/llm_agent/are_large_language_models_sensitive_to_the_motives_behind_communication.md)
- [\[ACL 2025\] Caution for the Environment: Multimodal LLM Agents are Susceptible to Environmental Distractions](../../ACL2025/llm_agent/caution_environment_gui_agent_distractions.md)
- [\[NeurIPS 2025\] T1: A Tool-Oriented Conversational Dataset for Multi-Turn Agentic Planning](../../NeurIPS2025/llm_agent/t1_a_tool-oriented_conversational_dataset_for_multi-turn_agentic_planning.md)

</div>

<!-- RELATED:END -->
