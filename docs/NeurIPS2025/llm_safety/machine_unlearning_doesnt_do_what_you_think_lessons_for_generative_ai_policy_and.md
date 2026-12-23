---
title: >-
  [论文解读] Machine Unlearning Doesn't Do What You Think: Lessons for Generative AI Policy and Research
description: >-
  [NeurIPS 2025 Oral][AI安全][机器遗忘] 本文系统性地揭示了机器遗忘（Machine Unlearning）在生成式AI场景下的五大根本性错配——技术方法与政策目标之间存在不可忽视的鸿沟，论证了机器遗忘无法作为通用方案解决隐私、版权和安全问题，并为ML研究者和政策制定者提供了务实的认知框架。
tags:
  - "NeurIPS 2025 Oral"
  - "安全"
  - "机器遗忘"
  - "生成式AI政策"
  - "隐私合规"
  - "版权保护"
  - "安全治理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_safety/machine_unlearning_doesnt_do_what_you_think_lessons_for_generative_ai_policy_and/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_safety/machine_unlearning_doesnt_do_what_you_think_lessons_for_generative_ai_policy_and/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Machine Unlearning Doesn't Do What You Think: Lessons for Generative AI Policy and Research

**会议**: NeurIPS 2025 Oral  
**arXiv**: [2412.06966](https://arxiv.org/abs/2412.06966)  
**代码**: 无  
**领域**: 安全  
**关键词**: 机器遗忘, 生成式AI政策, 隐私合规, 版权保护, 安全治理  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_safety/machine_unlearning_doesnt_do_what_you_think_lessons_for_generative_ai_policy_and/](https://papernotes.org/NeurIPS2025/llm_safety/machine_unlearning_doesnt_do_what_you_think_lessons_for_generative_ai_policy_and/)  

## 一句话总结

本文系统性地揭示了机器遗忘（Machine Unlearning）在生成式AI场景下的五大根本性错配——技术方法与政策目标之间存在不可忽视的鸿沟，论证了机器遗忘无法作为通用方案解决隐私、版权和安全问题，并为ML研究者和政策制定者提供了务实的认知框架。

## 研究背景与动机

**领域现状**：机器遗忘最早在2016年前后被提出，用于响应欧盟GDPR第17条"被遗忘权"的数据删除请求。随着生成式AI的兴起，机器遗忘被广泛宣传为一种万能工具——从删除个人隐私数据、移除受版权保护的内容到消除生物武器等危险知识，仿佛只要"遗忘"掉不想要的东西，问题就能迎刃而解。

**现有痛点**：这种对机器遗忘的理解存在严重的概念混淆。一方面，研究者和政策制定者将"从模型参数中移除训练数据的影响"（removal）与"抑制模型输出中出现特定内容"（suppression）混为一谈，但这两个目标在技术实现和法律意义上截然不同。另一方面，大量政策文件和媒体报道将机器遗忘视为隐私、版权、安全等多个领域的通用解决方案，忽略了其根本性的技术局限。

**核心矛盾**：从ML模型中删除信息不像从数据库中删除记录那样简洁——模型参数是不可直接解释的，无法精准定位和"删除"特定数据的影响。同时，即使成功从训练集中移除了某些数据，模型仍可能通过泛化能力在输出中生成类似内容。这导致了"遗忘方法能做什么"与"政策期望遗忘方法做什么"之间的根本性不匹配。

**本文目标** 构建一个跨学科的分析框架，系统梳理机器遗忘在技术层面的五大错配，并分析这些错配在美国版权法、隐私法和安全政策中的具体表现与后果。

**切入角度**：作者团队横跨ML、法律和政策三个领域（涵盖斯坦福、Google DeepMind、微软研究院、康奈尔法学院等机构），从第一性原理出发，逐一拆解技术与政策目标之间的错位。

**核心 idea**：机器遗忘在生成式AI中存在五个根本性错配（removal≠suppression、removal不保证output、模型≠输出≠使用），因此不能作为单一通用方案实现法律合规。

## 方法详解

### 整体框架

本文不是一篇传统的技术论文，而是一篇分析性论文。其核心框架是：首先定义机器遗忘的两种目标（removal和suppression），然后梳理主流技术方法，继而提炼出五大根本性错配，最后分别分析这些错配在版权、隐私和安全三个政策领域的具体影响。

### 关键设计

1. **两类遗忘目标的区分与技术方法梳理**:

    - 功能：将模糊的"机器遗忘"概念拆分为两个不同目标
    - 核心思路：**Removal**（移除）指的是从训练数据中删除特定样本并重新训练，使其不影响模型参数。"金标准"是从头重训，但代价极高；结构性移除（exact unlearning）和近似方法提供了更高效的替代，但均有局限。**Suppression**（抑制）指通过模型修改（如RLHF微调）或系统级干预（如输出过滤器）来防止特定内容出现在生成结果中。这两类方法在技术原理和法律效力上完全不同。
    - 设计动机：政策讨论中经常将这两者混为一谈，导致对技术能力的误判

2. **五大根本性错配（Five Mismatches）**:

    - 功能：构成本文的核心分析框架
    - 核心思路：
        - **Mismatch 1**：输出抑制不能替代训练数据移除——信息仍存在于模型参数中，可能被攻击者提取
        - **Mismatch 2**：移除训练数据不保证有意义的输出抑制——即使删除了所有蜘蛛侠版权图片，模型仍可能通过泛化生成类似蜘蛛侠的图像（CommonCanvas实验证实了这一点）
        - **Mismatch 3**：模型不等于其输出——通过prompt注入其他信息，模型可结合潜在知识生成被"遗忘"的内容
        - **Mismatch 4**：模型不等于其输出的使用方式——看似无害的输出可被下游使用者用于有害目的，这超出了技术控制范围
        - **Mismatch 5**：遗忘会产生非预期后果——移除特定信息会意外影响模型在不相关任务上的表现
    - 设计动机：揭示技术方法与政策目标之间的根本性鸿沟

3. **三大政策领域分析（版权、隐私、安全）**:

    - 功能：将抽象的技术错配具体化到真实的法律和政策场景中
    - 核心思路：**版权方面**——"实质相似性"（substantial similarity）的判断高度主观且无法程序化，遗忘方法无法区分合理使用和侵权使用，且移除范围的边界难以确定（过宽则损害模型功能，过窄则无法阻止侵权输出）。**隐私方面**——数据删除请求需要识别所有相关训练数据（这本身就很困难），且即使完成删除，潜在信息仍可使模型推断出个人隐私。**安全方面**——危险知识（如生物武器合成）的边界极其模糊，高中化学知识的组合就可能推导出有毒分子配方，而用户通过prompt可以重新引入被遗忘的知识。
    - 设计动机：让ML研究者和政策制定者都能从各自领域理解机器遗忘的局限性

## 实验关键数据

### 主实验

本文是分析性论文，没有传统意义上的定量实验，但使用了一个关键的实证案例：

| 案例 | 现象 | 说明 |
|------|------|------|
| CommonCanvas（无版权蜘蛛侠图片的训练集） | 仍生成类似Mickey Mouse的图像 | 训练集中仅有Creative Commons许可的个人照片（如迪士尼乐园游客照），但模型通过泛化生成了类似Mickey Mouse的输出 |
| Shumailov et al. "ununlearning"现象 | 被遗忘的知识通过上下文重新引入 | 通过prompt提供相关信息，遗忘效果被逆转 |
| WMDP安全基准测试 | 多选题评估方式不充分 | 无法测试开放式推理场景下的安全风险 |

### 错配影响分析

| 政策领域 | 核心困难 | 根源错配 |
|---------|----------|---------|
| 版权 | 实质相似性无法程序化，移除范围不确定 | Mismatch 2, 5 |
| 隐私 | 训练数据识别困难，潜在推断无法阻止 | Mismatch 1, 2, 3 |
| 安全 | 危险知识边界模糊，prompt可绕过遗忘 | Mismatch 2, 3, 4 |

### 关键发现
- 机器遗忘的"金标准"（从头重训）本身也有问题：移除范围的选择是主观的，且无法阻止模型通过泛化生成类似内容
- 开放权重模型（如Llama）面临更大挑战：无法实施系统级guardrails，下游开发者需自行实现输出抑制
- 双重用途系统的本质矛盾：生成式AI越通用越有用，但也越难限制

## 亮点与洞察
- **"几乎通用计算机的谬误"引用（Ed Felten）**：作者将生成式AI类比为PC和互联网，指出通用生成技术无法通过单一方法阻止所有有害使用，就像PC无法阻止用户用它进行欺诈一样——这是一个深刻的比喻
- **removal vs. suppression的清晰区分**：将模糊的"机器遗忘"拆分为两个截然不同的技术目标，这个概念框架可以直接迁移到其他AI治理讨论中
- **CommonCanvas案例**极具说服力：用Creative Commons许可数据训练的模型仍能生成Mickey Mouse，直观展示了泛化能力与遗忘目标之间的矛盾

## 局限与展望
- 论文主要聚焦美国法律体系（尤其是版权部分），对其他法律管辖区（如中国、日本）的适用性讨论不足
- 分析偏定性，缺乏对现有遗忘方法的系统性定量比较（如成功率、效率、副作用的量化评估）
- 论文对"什么是合理努力"（reasonable best efforts）的标准仅做了原则性讨论，未给出可操作的判断框架
- 未讨论技术进步（如更好的可解释性方法、更精准的信息定位技术）是否有望在未来缩小这些错配

## 相关工作与启发
- **vs 传统机器遗忘综述（如Nguyen et al., Xu et al.）**: 这些综述侧重于技术分类和方法比较，本文则从政策视角审视技术能力的边界
- **vs EU AI Act相关工作**: 本文虽以美国法律为主，但其错配框架同样适用于分析EU AI Act中关于高风险AI系统的合规要求
- **vs Differential Privacy方法**: DP关注训练过程中不泄露个体信息，与遗忘方法互补但不等价——即使DP模型也可能生成类似个体的输出

## 评分
- 新颖性: ⭐⭐⭐⭐ 跨学科框架的构建有明确价值，但核心观点（遗忘不完美）并非全新
- 实验充分度: ⭐⭐⭐ 作为分析性论文，案例论证充分，但缺乏系统性的定量实验
- 写作质量: ⭐⭐⭐⭐⭐ 跨学科写作极为清晰，概念定义精准，逻辑链条完整
- 价值: ⭐⭐⭐⭐ 对AI政策制定和ML研究方向具有重要参考价值，但实践指导性仍需加强

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Position: Bridge the Gaps between Machine Unlearning and AI Regulation](position_bridge_the_gaps_between_machine_unlearning_and_ai_regulation.md)
- [\[CVPR 2025\] Towards Source-Free Machine Unlearning](../../CVPR2025/llm_safety/towards_source-free_machine_unlearning.md)
- [\[NeurIPS 2025\] Rewind-to-Delete: Certified Machine Unlearning for Nonconvex Functions](rewind-to-delete_certified_machine_unlearning_for_nonconvex_functions.md)
- [\[NeurIPS 2025\] Efficient Verified Machine Unlearning for Distillation](efficient_verified_machine_unlearning_for_distillation.md)
- [\[NeurIPS 2025\] The Unseen Threat: Residual Knowledge in Machine Unlearning under Perturbed Samples](the_unseen_threat_residual_knowledge_in_machine_unlearning_under_perturbed_sampl.md)

</div>

<!-- RELATED:END -->
