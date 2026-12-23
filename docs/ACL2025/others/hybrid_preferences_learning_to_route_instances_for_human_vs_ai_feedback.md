---
title: >-
  [论文解读] Hybrid Preferences: Learning to Route Instances for Human vs. AI Feedback
description: >-
  [ACL 2025][偏好学习] 本文提出HyPER（混合偏好路由器），通过训练性能预测模型来智能决定每个标注实例应由人类还是AI完成偏好标注，在RewardBench上比纯人类或纯AI标注分别提升7-13%，同时大幅降低标注成本。 领域现状：从人类反馈中学习（RLHF）已成为语言模型对齐的核心范式。然而…
tags:
  - "ACL 2025"
  - "偏好学习"
  - "人类反馈"
  - "AI反馈"
  - "路由策略"
  - "奖励模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/hybrid_preferences_learning_to_route_instances_for_human_vs_ai_feedback/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/hybrid_preferences_learning_to_route_instances_for_human_vs_ai_feedback/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hybrid Preferences: Learning to Route Instances for Human vs. AI Feedback

**会议**: ACL 2025  
**arXiv**: [2410.19133](https://arxiv.org/abs/2410.19133)  
**代码**: 有  
**领域**: 其他  
**关键词**: 偏好学习, 人类反馈, AI反馈, 路由策略, 奖励模型  
**网页版**: [https://papernotes.org/ACL2025/others/hybrid_preferences_learning_to_route_instances_for_human_vs_ai_feedback/](https://papernotes.org/ACL2025/others/hybrid_preferences_learning_to_route_instances_for_human_vs_ai_feedback/)  

## 一句话总结

本文提出HyPER（混合偏好路由器），通过训练性能预测模型来智能决定每个标注实例应由人类还是AI完成偏好标注，在RewardBench上比纯人类或纯AI标注分别提升7-13%，同时大幅降低标注成本。

## 研究背景与动机

**领域现状**：从人类反馈中学习（RLHF）已成为语言模型对齐的核心范式。然而，人类偏好标注成本高昂、速度缓慢，且标注质量参差不齐。近年来，利用LLM生成合成偏好标注（AI反馈）成为低成本替代方案，但也引入了模型固有的偏差和错误。

**现有痛点**：目前的做法要么完全依赖人类标注（昂贵且标注者间一致性低），要么完全依赖AI标注（系统性偏差，如偏好更长的回复、过于礼貌的回答等）。两种方式各有优劣，但没有人系统地研究如何将两者结合以取得最优效果。

**核心矛盾**：人类标注和AI标注各有盲区——某些实例人类更擅长标注（如涉及微妙价值判断、安全问题的场景），另一些实例AI表现更好（如清晰的事实性判断）。将所有实例统一交给一方处理必然是次优的。

**本文目标**：设计一个智能路由机制，对每个待标注实例自动决定由人类还是AI完成标注，使得最终的混合偏好数据集能训练出最好的奖励模型。

**切入角度**：将标注分配建模为优化问题——给定预算约束，选择人类-AI标注的最优组合以最大化奖励模型性能。

**核心 idea**：训练一个"性能预测模型"（PPM），能预测任意人类+AI标注组合下奖励模型的表现，然后用路由策略找到最优组合。

## 方法详解

### 整体框架

HyPER的流程包含三个阶段：（1）构建MultiPref数据集——为10K实例同时收集人类和LM偏好标注；（2）训练性能预测模型（PPM）——在已知标注来源的数据子集上训练奖励模型，学习预测标注来源组合对RM性能的影响；（3）路由优化——利用PPM的预测，通过贪心或搜索策略找到最优的实例级标注分配方案（每个实例分配给人类或AI）。最终输出混合偏好数据集用于训练最终的奖励模型。

### 关键设计

1. **MultiPref多源偏好数据集**:

    - 功能：为路由策略的训练提供人类和AI标注的配对数据
    - 核心思路：构建了一个10K规模的偏好数据集，每个实例同时包含人类标注者的偏好判断和LM（如GPT-4）的偏好判断。数据集覆盖多种任务类型和难度级别。每个实例记录双方标注的一致性/分歧情况，为后续分析"什么样的实例适合人类标注"提供了数据基础。
    - 设计动机：没有配对数据就无法训练路由模型。同时，配对数据也允许分析人类与AI在不同类型实例上的标注质量差异。

2. **性能预测模型（PPM）**:

    - 功能：预测给定任意标注源组合时奖励模型的性能
    - 核心思路：PPM的输入是一个实例集合及其标注源分配（哪些用人类标注、哪些用AI标注），输出是在该分配下训练出的RM的预测性能。训练方法是在MultiPref的子集上以不同的人类/AI组合训练多个RM，记录其在验证集上的性能，以此作为PPM的训练数据。PPM可以学到如"安全相关实例用人类标注效果更好"、"简单事实判断用AI标注即可"等模式。
    - 设计动机：直接搜索所有可能的标注分配组合是指数级复杂度，PPM通过学习泛化规律大幅降低了搜索成本。

3. **路由策略优化**:

    - 功能：在给定人类标注预算下找到最优的实例分配方案
    - 核心思路：将路由优化形式化为约束优化问题——在人类标注预算（如总标注量的30%由人类完成）约束下，最大化PPM预测的RM性能。采用贪心策略：从全AI标注出发，迭代地将PPM预测"换为人类标注后收益最大"的实例切换为人类标注，直到达到预算上限。
    - 设计动机：贪心策略虽非全局最优但效率高，实验证明效果已足够好。

### 损失函数 / 训练策略

奖励模型使用标准的Bradley-Terry偏好学习损失训练。PPM使用回归损失预测RM性能。路由优化使用基于PPM预测的贪心策略。

## 实验关键数据

### 主实验

| 标注策略 | RewardBench性能 | 相对提升 | 说明 |
|---------|----------------|---------|------|
| 纯人类标注 | 基线 | - | 成本高 |
| 纯AI标注 | 基线 | - | 成本低但有偏差 |
| 随机混合(50/50) | 小幅提升 | +2-3% | 简单混合有帮助 |
| **HyPER路由** | **最优** | **+7-13%** | 智能路由效果显著 |

### 消融实验

| 实验设置 | 关键指标 | 说明 |
|---------|---------|------|
| HyPER (RewardBench) | +7-13% | 主评估基准 |
| Best-of-N Reranking | +2-3% | 在下游任务上也一致提升 |
| 迁移到新数据集 | 泛化良好 | 路由策略跨数据集有效 |
| 迁移到新基础模型 | 泛化良好 | 不局限于特定模型 |

### 关键发现

- **混合标注一致优于单一标注来源**：无论是在RewardBench还是Best-of-N等多个评估基准上，HyPER的混合标注方案都优于纯人类或纯AI标注。这证明了两种标注来源的互补性。
- **7-13%的显著提升**证明智能路由远胜于随机混合，说明"什么实例由谁标注"对最终性能影响巨大。
- **安全和复杂度是路由的关键特征**：分析HyPER学到的路由模式发现，涉及中等安全风险或中等复杂度的提示从人类标注中获益最多。极简单的实例AI标注即可，极复杂的人类也难以可靠标注。
- **跨数据集和跨模型的泛化能力**：HyPER在未见过的偏好数据集和不同的基础模型上都能保持优势，说明学到的路由策略反映了人类vs AI标注的内在互补性，而非数据集特有的偏差。
- **减少标注成本**：在达到同等RM性能的前提下，HyPER可以用30-50%的人类标注量替代全人类标注，大幅降低成本。

## 亮点与洞察

- **"路由"思想**是本文最核心的贡献：将"人类vs AI"从二选一的对立转化为可优化的分配问题。这一范式可以广泛迁移到其他需要人机协作的场景——数据清洗、代码审查、内容审核等任何需要在成本和质量间权衡的标注任务。
- **性能预测模型的元学习思路**很巧妙：通过在多种标注组合上训练多个RM并记录性能，PPM实际上在做"关于标注方案效果的元学习"。这种间接优化方式避免了直接搜索的指数级复杂度。
- **对路由特征的分析**提供了实用洞察：中等安全风险和中等复杂度的实例最适合人类标注——这与直觉一致（极端情况反而模式明确）。

## 局限与展望

- **MultiPref规模有限**：10K实例可能不足以覆盖所有任务类型和难度级别，扩大规模可能发现更细粒度的路由规则。
- **仅支持二元路由**：当前只支持"人类or AI"的二选一，实际场景中可能有多个标注者/标注策略可选（如不同LLM、不同人类群体、不同提示策略）。
- **PPM训练开销**：需要训练多个RM来生成PPM的训练数据，前期成本不低。
- **标注质量的动态变化**：人类标注者随时间推移可能出现疲劳效应，AI模型也会更新。静态的路由策略可能需要周期性重新训练。
- 未来方向：探索在线学习架构，边收集标注边更新路由策略；扩展到多标注源路由。

## 相关工作与启发

- **vs RLAIF (Constitutional AI等)**：RLAIF完全用AI替代人类标注，本文证明完全替代是次优的，智能混合才是正确方向。HyPER可以看作RLAIF的上位替代。
- **vs 主动学习**：主动学习选择"最有信息量的实例"让人类标注，HyPER更进一步——不仅选择实例，还选择标注者。可以看作对主动学习框架的推广。
- **vs 数据混合/课程学习**：这些工作关注以什么顺序使用数据，HyPER关注数据的来源选择，是一个正交但互补的方向。

## 评分

- 新颖性: ⭐⭐⭐⭐ "路由标注"的问题定义新颖，PPM+路由优化的技术方案优雅
- 实验充分度: ⭐⭐⭐⭐ RewardBench + Best-of-N + 跨数据集 + 跨模型的全面验证
- 写作质量: ⭐⭐⭐⭐ 问题建模清晰，优化目标形式化严谨
- 价值: ⭐⭐⭐⭐⭐ 对RLHF实践有直接指导意义，路由思想可广泛迁移

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Learning to Reason from Feedback at Test-Time](learning_to_reason_from_feedback_at_test-time.md)
- [\[ACL 2025\] HelpSteer3: Human-Annotated Feedback and Edit Data to Empower Inference-Time Scaling](helpsteer3_human-annotated_feedback_and_edit_data_to_empower_inference-time_scal.md)
- [\[ACL 2025\] A Little Human Data Goes A Long Way](a_little_human_data_goes_a_long_way.md)
- [\[ACL 2025\] Behavioural vs. Representational Systematicity in End-to-End Models: An Opinionated Survey](behavioural_vs_representational_systematicity_in_end-to-end_models_an_opinionate.md)
- [\[ICML 2026\] Mapping Human Anti-collusion Mechanisms to Multi-agent AI Systems](../../ICML2026/others/mapping_human_anti-collusion_mechanisms_to_multi-agent_ai_systems.md)

</div>

<!-- RELATED:END -->
