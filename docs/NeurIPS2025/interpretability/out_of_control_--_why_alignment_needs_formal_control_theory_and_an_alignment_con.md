---
title: >-
  [论文解读] Out of Control -- Why Alignment Needs Formal Control Theory (and an Alignment Control Stack)
description: >-
  [NeurIPS 2025][可解释性][AI对齐] 本文是一篇 position paper，主张将形式化最优控制理论作为 AI 对齐研究的核心工具，并提出"对齐控制栈"(Alignment Control Stack, ACS)——一个从物理硬件层到社会治理层的十层分层框架，用于系统地组织和分析不同对齐方法的测量、控制与互操作性。
tags:
  - "NeurIPS 2025"
  - "可解释性"
  - "AI对齐"
  - "控制论"
  - "对齐控制栈"
  - "形式化验证"
  - "随机最优控制"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/interpretability/out_of_control_--_why_alignment_needs_formal_control_theory_and_an_alignment_con/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/interpretability/out_of_control_--_why_alignment_needs_formal_control_theory_and_an_alignment_con/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Out of Control -- Why Alignment Needs Formal Control Theory (and an Alignment Control Stack)

**会议**: NeurIPS 2025  
**arXiv**: [2506.17846](https://arxiv.org/abs/2506.17846)  
**代码**: 无  
**领域**: 可解释性  
**关键词**: AI对齐, 控制论, 对齐控制栈, 形式化验证, 随机最优控制  
**网页版**: [https://papernotes.org/NeurIPS2025/interpretability/out_of_control_--_why_alignment_needs_formal_control_theory_and_an_alignment_con/](https://papernotes.org/NeurIPS2025/interpretability/out_of_control_--_why_alignment_needs_formal_control_theory_and_an_alignment_con/)  

## 一句话总结
本文是一篇 position paper，主张将形式化最优控制理论作为 AI 对齐研究的核心工具，并提出"对齐控制栈"(Alignment Control Stack, ACS)——一个从物理硬件层到社会治理层的十层分层框架，用于系统地组织和分析不同对齐方法的测量、控制与互操作性。

## 研究背景与动机

**领域现状**：当前 AI 对齐研究涵盖了 RLHF、Constitutional AI、红队测试、机制可解释性等多种方法，但这些方法大多依赖经验观测，缺乏数学化的形式保障。

**现有痛点**：
   - **形式化缺失**（formalisation problem）：对齐研究（包括技术性研究）往往局限于对特定模型的经验观察，缺少控制文献中常见的形式化证明，难以泛化或严格比较不同技术。
   - **协调缺失**（coordination problem）：不同对齐方法（从理论到工程到治理）之间缺乏清晰的层次化控制分类体系，无法分析不同控制手段之间的互操作性和潜在冲突。

**核心矛盾**：对齐方法分散、经验化，缺乏统一的形式化框架来组织和证明安全性；不同层次的控制措施之间缺乏系统性整合。

**本文目标**
   - 提供一个层次化分类体系（对齐控制栈）来系统化对齐研究
   - 展示形式化控制理论如何补充现有对齐方法的不足

**切入角度**：从经典控制论的角度审视 AI 对齐——控制论已在航空航天、化工等领域有百年成功历史，AI 系统同样可以被视为一个需要测量、估计和控制的动态系统。

**核心 idea**：用分层控制栈组织对齐研究 + 用形式化最优控制理论填补对齐方法的形式化空白。

## 方法详解

### 整体框架
作者提出了一个两层贡献：(1) 对齐控制栈（ACS）——一个10层的分层框架，描述 AI 系统生命周期中各个控制点；(2) 形式化控制理论——展示如何将 LQR、LQG、博弈论等工具应用于对齐栈的不同层级。

### 关键设计

1. **对齐控制栈 (ACS)**：

    - 功能：将 AI 系统分解为 10 层，从底层到顶层依次为物理基础设施（Layer 1-2）→ AI 框架与模型架构（Layer 3-4）→ 训练与行为输出（Layer 5-6）→ 可解释性与对齐（Layer 7-8）→ 多智能体与社会治理（Layer 9-10）。
    - 核心思路：每一层都有自己的状态变量、可测量信号和可用控制手段。低层（1-4）的控制本质上是物理/软件级的，使用线性或混合控制；中层（5-7）涉及高维、部分可观测的学习动态，需要随机控制和鲁棒控制；高层（8-10）融合技术控制与人类治理。
    - 设计动机：不同层之间存在垂直耦合——低层的动作会向上传播为参数变化或分布漂移，而高层发现的错误必须通过向下的干预来纠正。这要求层次化控制综合：每层的局部控制器保证本层性能，同时暴露接口变量供上层使用。

2. **垂直对齐 (Vertical Alignment)**：

    - 功能：建模不同层之间的相互作用，展示如何用 LQG 框架同时优化训练层（Layer 5）和行为输出层（Layer 6）。
    - 核心思路：将 Layer 5 建模为确定性控制问题，状态为模型参数 $w_t$，动态为 $w_{t+1} = w_t - u_t + \xi_t$（SGD + 噪声）；将 Layer 6 建模为随机观测 $y_t = c^\top w_t + v_t$。组合后得到增广系统，用离散时间 LQG 求解——Riccati 递推给出最优反馈增益 $K_w$，Kalman 滤波器提供最优状态估计。分离原理保证 ($L$, $K_w$) 联合最优。
    - 设计动机：展示即使只能观测行为输出（而非直接观测权重），形式化控制也能提供最优的闭环策略，这正是对齐中"不完全可观测"场景的核心挑战。

3. **水平对齐 (Horizontal Alignment)**：

    - 功能：建模多个 AI 系统（或多个栈）之间的交互，用动态博弈论分析协同或对抗场景。
    - 核心思路：将两个 AI 栈建模为耦合随机微分方程 $dx_A = f_A(t, x_A, u_A, x_B, u_B)dt + \sigma_A dW_A$，每个栈有自己的目标函数 $J_A, J_B$。通过 Hamilton-Jacobi-Isaacs (HJI) 方程求解纳什均衡策略。
    - 设计动机：解决多智能体场景中的对齐问题——多个 AI 之间可能出现合谋、隐写通信、资源争夺等问题，需要用博弈论框架来分析和设计机制。

### 控制论工具箱
作者列举了可用于不同层级的控制理论工具：
- **离线控制**（动态规划、Pontryagin 最大值原理）→ 架构设计和训练初始化
- **在线控制**（自适应控制、MPC）→ 行为监控和实时干预
- **随机控制** → 处理梯度噪声和 LLM 输出的概率性
- **鲁棒控制**（$\mathcal{H}_\infty$）→ 在不确定性下保持稳定
- **博弈论控制** → 多智能体和对抗场景

## 实验关键数据

### 主要分析框架
本文是 position paper，没有传统实验。核心贡献是理论框架和概念验证：

| 对齐方法类别 | 现有不足 | 控制论补充 |
|---|---|---|
| RLHF/偏好学习 | 缺乏形式化保障，reward hacking | 目标函数形式化，约束优化，鲁棒 MPC |
| 红队测试 | 仅在特定条件下提供安全证据 | 稳定性分析，可达性分析，worst-case 保障 |
| Constitutional AI | 规则执行缺乏可验证性 | 形式化验证，控制器综合 |
| 机制可解释性 | 了解内部但缺乏干预设计工具 | 可观测性分析，最优干预设计 |
| 多智能体对齐 | 缺乏交互建模 | 动态博弈论，纳什均衡分析 |

### ACS 分层控制对比

| 层级 | 控制类型 | 适用控制工具 | 复杂度 |
|------|---------|-------------|--------|
| Layer 1-2 (物理) | 确定性 | 线性控制，PID | 低 |
| Layer 3-4 (架构) | 混合 | 几何控制，混合系统 | 中 |
| Layer 5-6 (训练/行为) | 随机 | LQG, 随机最优控制 | 高 |
| Layer 7-8 (解释/对齐) | 部分可观测 | POMDP, 自适应控制 | 很高 |
| Layer 9-10 (多智能体/社会) | 博弈论 | 动态博弈, 机制设计 | 极高 |

### 关键发现
- 形式化控制的核心优势在于提供**可证明的安全保障**，而非仅仅是经验性的安全评估
- 垂直耦合（层间依赖）意味着单层优化不够——需要层次化控制综合
- 水平耦合（多系统交互）中的纳什均衡分析可以预测和防范合谋等对齐风险

## 亮点与洞察
- **分层思维**：将对齐问题从"一锅粥"变成结构化的分层工程问题，每层有明确的状态/控制/观测，这对实际部署很有指导意义。控制论中的分层分解（hierarchical decomposition）是工程实践中管理复杂系统的核心方法。
- **LQG 玩具模型的启发性**：虽然是简化模型，但垂直对齐中用 LQG 同时优化 training 和 behavior 的思路很新颖——分离原理保证观测器和控制器可以独立设计，这暗示对齐中的"监控"和"干预"也许也可以解耦设计。
- **互操作性视角**：首次系统地提出对齐方法之间的互操作性问题——不同方法可能协同也可能冲突，这在实际部署中非常重要但极少被讨论。
- **博弈论与多智能体对齐**：水平对齐中的 HJI 方程框架为分析多 AI 系统间的对齐提供了数学基础，可以迁移到任何涉及多个自主 AI 交互的场景（如 AI 市场、多智能体协作等）。

## 局限与展望
- **纯理论无实验验证**：作为 position paper，所有框架都是概念性的，LQG 玩具模型过于简化（线性高斯假设），无法直接应用于真实 LLM。
- **可扩展性疑问**：作者自己也承认，对于数十亿参数的 LLM，经典控制理论的计算可行性是一个严肃挑战。随机最优控制在高维空间中的维度灾难并未真正解决。
- **形式化的边界不清**：哪些层级可以有效形式化、哪些本质上难以形式化（如社会治理层），论文未给出清晰的可行性分析。
- **与现有方法的集成路径不明**：论文说控制论应该"补充"现有方法，但具体如何将 RLHF、Constitutional AI 等嵌入控制论框架，缺乏具体的技术路线图。
- **改进方向**：可以选择 ACS 中的某一两层（如 Layer 5-6），用真实 LLM 训练数据验证控制论方法的有效性——比如用 MPC 做 RLHF 的在线调参，对比传统方法。

## 相关工作与启发
- **vs Greenblatt et al. (AI Control)**: 他们做经验性的控制协议设计（如监控 + 审计），本文主张用控制论形式化这些协议，提供数学保障。本文的框架可以将 AI Control 的协议放入 ACS 的具体层级中分析。
- **vs Mechanistic Interpretability**: 机制可解释性关注"理解内部电路"，控制论关注"如何用这些理解来设计最优干预"。两者互补——可解释性提供状态估计，控制论提供干预策略。
- **vs Constitutional AI**: Constitutional AI 用规则约束行为，控制论用形式化约束优化保证规则被可验证地执行。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将控制论系统地应用于对齐研究是一个有价值的视角，ACS框架有结构化的新意
- 实验充分度: ⭐⭐⭐ Position paper无实验，LQG玩具模型过于简化
- 写作质量: ⭐⭐⭐⭐⭐ 论述清晰有条理，数学推导严谨，但篇幅偏长
- 价值: ⭐⭐⭐⭐ 提供了有用的思维框架，但距离实际应用还有很大距离

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Probabilistic Token Alignment for Large Language Model Fusion](probabilistic_token_alignment_for_large_language_model_fusion.md)
- [\[AAAI 2026\] SCoPe: Intrinsic Semantic Space Control for Mitigating Copyright Infringement in LLMs](../../AAAI2026/interpretability/scope_intrinsic_semantic_space_control_for_mitigating_copyright_infringement_in_.md)
- [\[NeurIPS 2025\] VL-SAE: Interpreting and Enhancing Vision-Language Alignment with a Unified Concept Set](vlsae_interpreting_and_enhancing_visionlanguage_alignment_wi.md)
- [\[ICLR 2026\] PERSONA: Dynamic and Compositional Inference-Time Personality Control via Activation Vector Algebra](../../ICLR2026/interpretability/persona_dynamic_and_compositional_inference-time_personality_control_via_activat.md)
- [\[ICLR 2026\] SALVE: Sparse Autoencoder-Latent Vector Editing for Mechanistic Control of Neural Networks](../../ICLR2026/interpretability/salve_sparse_autoencoder-latent_vector_editing_for_mechanistic_control_of_neural.md)

</div>

<!-- RELATED:END -->
