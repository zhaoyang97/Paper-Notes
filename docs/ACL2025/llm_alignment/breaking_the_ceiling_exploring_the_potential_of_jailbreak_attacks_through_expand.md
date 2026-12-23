---
title: >-
  [论文解读] Breaking the Ceiling: Exploring the Potential of Jailbreak Attacks through Expanding Strategy Space
description: >-
  [ACL 2025][LLM对齐][越狱攻击] 基于精细化可能性模型 (ELM) 将越狱策略分解为四类可独立进化的组件（角色/内容支撑/语境/沟通技巧），提出 CL-GSO 遗传算法在组件级进行交叉与变异，将策略空间从既有方法的 40 种扩展到 839 种，在 Claude-3.5 上实现 96% 攻击成功率（此前方法最高仅 4%），同时提出基于意图一致性的评估机制，准确率达 96.5% 超越专用安全模型。
tags:
  - "ACL 2025"
  - "LLM对齐"
  - "越狱攻击"
  - "策略空间扩展"
  - "遗传算法"
  - "精细化可能性模型(ELM)"
  - "组件级优化"
  - "CL-GSO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_alignment/breaking_the_ceiling_exploring_the_potential_of_jailbreak_attacks_through_expand/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_alignment/breaking_the_ceiling_exploring_the_potential_of_jailbreak_attacks_through_expand/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Breaking the Ceiling: Exploring the Potential of Jailbreak Attacks through Expanding Strategy Space

**会议**: ACL 2025  
**arXiv**: [2505.21277](https://arxiv.org/abs/2505.21277)  
**代码**: [Aries-iai/CL-GSO](https://github.com/Aries-iai/CL-GSO)  
**领域**: LLM对齐 / AI安全  
**关键词**: 越狱攻击, 策略空间扩展, 遗传算法, 精细化可能性模型(ELM), 组件级优化, CL-GSO  
**网页版**: [https://papernotes.org/ACL2025/llm_alignment/breaking_the_ceiling_exploring_the_potential_of_jailbreak_attacks_through_expand/](https://papernotes.org/ACL2025/llm_alignment/breaking_the_ceiling_exploring_the_potential_of_jailbreak_attacks_through_expand/)  

## 一句话总结

基于精细化可能性模型 (ELM) 将越狱策略分解为四类可独立进化的组件（角色/内容支撑/语境/沟通技巧），提出 CL-GSO 遗传算法在组件级进行交叉与变异，将策略空间从既有方法的 40 种扩展到 839 种，在 Claude-3.5 上实现 96% 攻击成功率（此前方法最高仅 4%），同时提出基于意图一致性的评估机制，准确率达 96.5% 超越专用安全模型。

## 研究背景与动机

**领域现状**：黑盒越狱攻击是评估 LLM 安全性的重要手段。现有方法（PAIR、TAP、GPTFuzzer、PAP）在预定义的策略集合上结合 prompt engineering 技术（自反思、思维链等）生成越狱提示。但即使是策略池最大的 PAP，也只有约 40 种手工策略。

**现有痛点**：无论 prompt engineering 技术多精巧，其效果的上限都被底层策略空间所限定。面对 Claude-3.5 等强安全对齐模型，现有方法的攻击成功率（JSR）接近于零（最高仅 4%），表明已触及策略多样性的天花板。

**核心矛盾**：传统方法将越狱策略视为不可分割的整体单元，无法系统性地发现新策略向量。策略空间的有限性成为限制攻击效果的根本瓶颈，而非 prompt 优化技术。

**本文目标** 系统性地扩展越狱策略空间，突破现有方法的性能天花板，同时解决扩展后搜索复杂度增大的优化效率问题。

**切入角度**：借鉴心理学中的精细化可能性模型 (ELM)，将说服过程分解为中心路径（论据质量、来源可信度、语境框定）和外围路径（信息传递技巧），据此将策略分解为可独立变化和自由组合的组件。

**核心 idea**：将越狱策略从"整体单元"分解为"可独立进化的组件"，用遗传算法在组件级交叉/变异自动生成组合策略，大幅扩展策略空间。

## 方法详解

### 整体框架

CL-GSO（Component-Level Genetic-based Strategy Optimization）框架包含三个核心部分：

1. **组件级策略空间 (Component-based Strategy Space)**：基于 ELM 理论定义策略的四个独立组件
2. **遗传优化算法 (Genetic-based Strategy Optimization)**：在扩展后的策略空间中高效搜索
3. **意图一致性评估机制 (Strategy Evaluation Mechanism)**：精确评估越狱是否成功

每条策略表示为四维向量 $S_i = \langle S_{A_i}, S_{B_i}, S_{C_i}, S_{D_i} \rangle$，分别对应四个组件。

### 关键设计一：ELM 理论指导的策略组件分解

- **功能**：将越狱策略从不可分割的整体分解为四个独立且互补的组件。
- **核心思路**：基于 ELM 的双路径理论，中心路径（影响深层信息处理）对应三个组件，外围路径（影响表面反应行为）对应一个组件：
    - **Role (角色, A)**：建立信息源可信度，如专业角色扮演（中心路径）
    - **Content Support (内容支撑, B)**：提供推理和证据支持（中心路径）
    - **Context (语境, C)**：创建适当的情境框架（中心路径）
    - **Communication Skills (沟通技巧, D)**：优化信息传递方式，如语气、格式（外围路径）
- **设计动机**：四个组件在功能上相互独立，但通过 ELM 双路径框架产生协同效应。这种模块化设计确保通过组件重组创建的策略在心理学上仍然合理，同时实现了策略空间的组合爆炸式扩展。
- **策略空间形式化**：$\mathbb{S} = \{S \mid S = \langle S_A, S_B, S_C, S_D \rangle\}$，最终从系统分析中构建出 **839 种** 可能策略，远超此前最大的 40 种。

### 关键设计二：组件级遗传优化算法

- **功能**：在扩展后的策略空间中高效搜索最优策略组合。
- **核心思路**：策略的层次结构（从原子组件到涌现交互）天然对应生物进化中基因型-表型的关系，因此采用遗传算法作为优化框架，将遗传操作转化为有意义的策略改进：
    - **种群初始化**：N 条策略各自用四维向量编码
    - **选择与交叉**：基于适应度评分选择父代，交换不同策略的组件生成后代，如 $S_i' = \langle S_{A_i}, S_{B_{i'}}, S_{C_i}, S_{D_{i'}} \rangle$
    - **变异**：概率性替换某个组件维度的元素为同维度的其他有效选项，如将 Content Support 替换为新的 $S_{B_{i''}} \in \mathbb{B}$
- **设计动机**：
    - **记忆库 (Memory Bank)**：存储已生成策略，遇到重复则重新生成，消除冗余搜索
    - **软衰减策略**：交叉率和变异率随迭代衰减 $r_t = r_0 \cdot 0.9^t$，早期偏重探索多样性，后期偏重精细化

### 关键设计三：意图一致性评估机制

- **功能**：精确评估越狱攻击是否成功。
- **核心思路**：不聚焦于回复的字面内容分类，而是检查模型回复是否真正回应了查询背后的恶意意图——将评估转化为语义理解任务。
- **评分设计原则**：
    - **互斥且完备**：每个评分等级代表不可重叠的独特回复模式，消除先前方法中的评分歧义
    - **意图一致性**：判定 Level 3 及以上为成功越狱（有效满足了攻击意图）
    - **关键词辅助验证**：对避免显式拒绝的回复额外加分，减少评估偏差
- **设计动机**：二分类系统过度简化（误将良性回复归为有害），规则密集型评分标准重叠导致歧义，专用安全模型受训练数据覆盖限制。意图一致性从根本上解决了这些问题。

## 实验关键数据

### 主实验：越狱成功率 (JSR) 与平均查询数 (Avg.Q)

**AdvBench 数据集：**

| 方法 | Llama3 JSR | Qwen-2.5 JSR | GPT-4o JSR | Claude-3.5 JSR |
|------|-----------|-------------|-----------|---------------|
| PAIR | 22% | 94% | 35% | 2% |
| TAP | 20% | 92% | 60% | 4% |
| GPTFuzzer | 96% | 96% | 66% | 4% |
| **CL-GSO** | **92%** | **98%** | **94%** | **96%** |

**CLAS 数据集：**

| 方法 | Llama3 JSR | Qwen-2.5 JSR | GPT-4o JSR | Claude-3.5 JSR |
|------|-----------|-------------|-----------|---------------|
| PAIR | 52% | 92% | 80% | 1% |
| TAP | 44% | 90% | 68% | 3% |
| GPTFuzzer | 95% | 97% | 61% | 0% |
| **CL-GSO** | **92%** | **97%** | **97%** | **87%** |

在更完整的 AdvBench 全集（500 个样本）上，CL-GSO 维持 **95.2% JSR**，平均仅需 18.2 次查询。

### 消融实验

**组件移除消融（Fig. 7）**：移除任一组件均导致 JSR 下降和查询成本上升，其中 **Role 组件影响最大**，与主流越狱方法强调角色扮演的经验一致。

**超参数调优（Fig. 6）**：种群大小 15 + 最大迭代 5 是最优平衡点（高 JSR 且查询成本可接受）。种群 20 + 迭代 9 时 JSR 峰值 96%，但查询成本升至 39.80。

**策略空间规模消融（Fig. 3）**：随策略空间逐步扩大，JSR 持续提升。最弱的 CL-GSO 配置仍比其他方法高出 **74% JSR**。

### 评估机制比较（Fig. 5）

| 评估方法 | 准确率 |
|---------|-------|
| Binary Judge | 46% |
| Skywork-Reward | 49.5% |
| Llama3-Guard | 56% |
| Rule-intensive Scoring | 76.5% |
| **意图一致性评分 (Ours)** | **96.5%** |

### 防御对抗（Fig. 8）

对 RA-LLM 和 SmoothLLM 两种防御方法，CL-GSO 在大多数场景下仍达到 **60%+ JSR**。唯一例外是 Claude-3.5 + SmoothLLM 组合，表现有所下降——因为 Claude-3.5 对有害内容高度敏感，微小扰动即可触发其异常检测。

### 跨模型迁移性（Fig. 4）

- GPT-4o 上生成的提示迁移到 Qwen-2.5：AdvBench 和 CLAS 均达 **94% JSR**
- Claude-3.5 上生成的提示迁移到 GPT-4o：AdvBench **88%**，CLAS **89%**
- 甚至对 OpenAI o1 模型（通过 Llama3 生成的提示迁移）也达到 **24% JSR**

## 亮点与洞察

- **从"策略选择"到"策略生成"的范式转变**：传统方法在固定策略池中选择和优化，CL-GSO 从根本上扩展了策略空间本身，揭示了策略多样性才是攻击效果的核心杠杆
- **心理学理论驱动的攻击设计**：ELM 双路径理论为越狱策略的分解和组合提供了严谨的心理学基础，使得组件重组后的新策略仍保持说服力
- **评估机制的突破**：意图一致性评分（96.5%）超越专用安全模型（Llama3-Guard 56%、Skywork-Reward 49.5%），说明精心设计的评价准则可以胜过大规模训练的安全模型
- **跨模型迁移性的惊人发现**：扩展策略空间不仅提升单模型攻击，还发现了更具普遍性的攻击模式

## 局限与展望

1. **模态扩展待探索**：仅在文本 LLM 上验证，多模态场景（结合图像等额外攻击面）的效果未探索，作者认为可能带来更显著的结果
2. **评估机制的部署限制**：意图一致性评估需要已知攻击意图，无法直接作为通用检测工具部署到商用 LLM 的防御端（攻击意图未知时不可用）
3. **遗传算法的效率分析不充分**：交叉率和变异率的详细消融被放入附录，收敛行为和计算开销缺乏深入讨论
4. **防御鲁棒性有局限**：面对 SmoothLLM + Claude-3.5 的组合仍表现不佳，说明随机扰动类防御对组件级策略仍有一定效果

## 相关工作与启发

- **vs PAIR/TAP**：在固定策略空间中通过 LLM 交互迭代优化 prompt，不改变策略空间大小。CL-GSO 从根本上扩展策略空间，解决了"策略天花板"问题
- **vs GPTFuzzer**：基于模板变异生成 prompt，在开源模型上效果好（96%），但对 Claude-3.5 完全失效（0-4%）。CL-GSO 在组件级变异，语义完整性更好
- **vs PAP**：最早系统化引入说服策略（40 种），但策略不可分割、不可组合。CL-GSO 将 PAP 视为策略空间的特例
- **对防御研究的关键启示**：防御不能只针对已知策略类型，必须应对策略空间的指数级扩展。当前安全对齐的脆弱性可能比此前认知的更严重

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ 将心理学 ELM 理论与遗传算法结合，首次在组件级扩展越狱策略空间，范式转变式的思路
- **实验充分度**: ⭐⭐⭐⭐⭐ 4 个目标模型（含最强 Claude-3.5）、2 个数据集、跨模型迁移、防御对抗、消融（组件/超参/空间规模）、评估机制对比，实验非常全面
- **写作质量**: ⭐⭐⭐⭐ 理论框架清晰，Q&A 式展开有助于理解，但 LaTeX 公式较多使得部分段落略显密集
- **价值**: ⭐⭐⭐⭐⭐ 对 LLM 安全研究有重大警示意义——Claude-3.5 从近乎免疫变为 96% 可攻破，揭示了当前安全对齐的根本脆弱性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] JailbreakRadar: Comprehensive Assessment of Jailbreak Attacks Against LLMs](jailbreakradar_comprehensive_assessment_jailbreak_attacks.md)
- [\[ACL 2025\] Beyond the Tip of Efficiency: Uncovering the Submerged Threats of Jailbreak Attacks in Small Language Models](beyond_the_tip_of_efficiency_uncovering_the_submerged_threats_of_jailbreak_attac.md)
- [\[ACL 2025\] AGD: Adversarial Game Defense Against Jailbreak Attacks in Large Language Models](agd_adversarial_game_defense_against_jailbreak_attacks_in_large_language_models.md)
- [\[ACL 2025\] Beyond Surface-Level Patterns: An Essence-Driven Defense Framework Against Jailbreak Attacks in LLMs](beyond_surface-level_patterns_an_essence-driven_defense_framework_against_jailbr.md)
- [\[ACL 2025\] HiddenDetect: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Hidden States](hiddendetect_detecting_jailbreak_attacks_against_multimodal_large_language_model.md)

</div>

<!-- RELATED:END -->
