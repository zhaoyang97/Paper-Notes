---
title: >-
  [论文解读] Access Controls Will Solve the Dual-Use Dilemma
description: >-
  [ICML 2025][双用途困境] 提出基于访问控制的概念框架来解决AI安全中的双用途困境（dual-use dilemma），通过用户身份验证获取真实世界上下文，结合内容分类实现细粒度的权限管理，同时缓解过度拒绝（over-refusal）和不足拒绝（under-refusal）问题。 领域现状：当前 LLM 安全系统主…
tags:
  - "ICML 2025"
  - "双用途困境"
  - "访问控制"
  - "AI安全"
  - "过度拒绝"
  - "梯度路由"
  - "技术AI治理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/others/access_controls_will_solve_the_dual-use_dilemma/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/others/access_controls_will_solve_the_dual-use_dilemma/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Access Controls Will Solve the Dual-Use Dilemma

**会议**: ICML 2025  
**arXiv**: [2505.09341](https://arxiv.org/abs/2505.09341)  
**代码**: 无  
**领域**: 其他  
**关键词**: 双用途困境, 访问控制, AI安全, 过度拒绝, 梯度路由, 技术AI治理  
**网页版**: [https://papernotes.org/ICML2025/others/access_controls_will_solve_the_dual-use_dilemma/](https://papernotes.org/ICML2025/others/access_controls_will_solve_the_dual-use_dilemma/)  

## 一句话总结

提出基于访问控制的概念框架来解决AI安全中的双用途困境（dual-use dilemma），通过用户身份验证获取真实世界上下文，结合内容分类实现细粒度的权限管理，同时缓解过度拒绝（over-refusal）和不足拒绝（under-refusal）问题。

## 研究背景与动机

**领域现状**：当前 LLM 安全系统主要依赖内容分析（content analysis）来判断请求是否有害。系统通过分析用户输入的文本内容和对话历史，决定是否拒绝回答。常见方法包括输出监控（output monitoring）、知识遗忘（unlearning）和系统提示（system prompts）等。

**现有痛点——双用途困境**：大量请求处于"灰色地带"（grey zone），其有害性取决于请求者身份和目的，而非内容本身。例如"人类抗体识别病毒表面蛋白的哪些特征？"这个问题，疫苗研究者问和生物武器开发者问，含义截然不同。纯内容分析无法区分这两种情况。

**核心矛盾**：安全系统面临不可调和的二元选择——对灰色地带请求要么拒绝（导致 over-refusal，伤害合法用户），要么放行（导致 under-refusal，使恶意用户得逞）。这不是一个可以通过改进 jailbreak 防御来解决的问题，因为问题的根源不在于对抗性攻击，而在于缺乏真实世界上下文。

**本文目标**
   - 如何获取可靠的、难以伪造的真实世界上下文？
   - 如何将上下文信息整合到安全决策流程中？
   - 如何同时解决 over-refusal 和 under-refusal？

**切入角度**：作者观察到，传统计算机安全领域早已解决了类似问题——通过访问控制（access control）机制。操作系统不是禁止所有文件访问，而是根据用户身份和权限决定谁可以访问什么。这个思路可以迁移到 AI 安全领域。

**核心 idea**：通过用户身份验证（ID check、机构认证等）获取真实世界上下文，结合内容分类构建分层访问控制框架，让不同资质的用户获得不同级别的 AI 能力。

## 方法详解

### 整体框架

该框架是一个概念性安全架构，核心思路是将 AI 安全问题转化为经典的访问控制问题。整体 pipeline 包含三个阶段：

1. **内容分类**（Content Classification）：将模型输出分到不同的内容类别（content categories），每个类别对应不同的敏感级别
2. **用户验证**（User Verification）：通过身份验证、机构认证、政府许可等方式获取用户的真实世界身份信息
3. **权限匹配**（Access Decision）：检查用户是否拥有访问检测到的内容类别所需的凭证，做出允许/拒绝决策

输入是用户请求 + 用户凭证，输出是允许/拒绝决策。与传统纯内容分析不同，决策同时考虑"说了什么"和"谁在说"。

### 关键设计

1. **灰色地带检测（Grey-Zone Detection）**:

    - 功能：识别哪些请求属于灰色地带，需要上下文判断
    - 核心思路：将请求分为三类——明确无害（直接放行）、明确有害（直接拒绝）、灰色地带（进入访问控制流程）。灰色地带的判定基于内容是否具有双用途特性
    - 设计动机：避免对所有请求都进行身份验证，减少对正常使用的摩擦

2. **基于验证的用户上下文获取（Verification-Based Context）**:

    - 功能：通过外部验证机制获取用户的真实身份和资质信息
    - 核心思路：利用 ID 检查、机构关联（institutional affiliations）、政府颁发的认证等手段，获取难以伪造的（hard-to-fabricate）上下文信息。与从对话历史推断上下文不同，这些信息来自独立的第三方验证
    - 设计动机：解决现有方法中上下文可被对手轻易伪造的问题。对手可以编造对话历史，但很难伪造机构认证

3. **内容类别分类与梯度路由（Content Category Classification via Gradient Routing）**:

    - 功能：将模型输出映射到预定义的内容类别，判断输出属于哪个敏感级别
    - 核心思路：基于 UNDO（鲁棒遗忘方法）和梯度路由（gradient routing）的技术方案。梯度路由通过在训练时将不同类别的知识路由到模型的不同子网络（子模块），实现模块化的知识组织。推理时，通过检测哪个子网络被激活来判断内容类别
    - 设计动机：避免传统输出监控方法中"监控器能力不足"的问题。如果用一个小模型监控大模型，存在能力差距（capability gap），大模型可能生成监控器无法理解的有害内容。梯度路由直接在模型内部实现分类，避免了这个问题
    - 与之前方法的区别：传统方法用外部分类器做内容审核，梯度路由方法将分类能力内嵌到模型架构中

4. **分层权限策略（Tiered Access Policy）**:

    - 功能：定义不同内容类别与用户凭证之间的映射关系
    - 核心思路：类似操作系统的 ACL（Access Control List），为每个内容类别定义所需的最低凭证。例如，生物安全相关内容可能需要相关领域的研究人员认证；网络安全工具相关内容可能需要安全从业者资质
    - 设计动机：实现比"全拒绝"或"全放行"更细粒度的安全策略，让监管者可以针对性地制定政策

### 对现有安全方法的分析

作者系统分析了三类现有方法为何无法解决双用途困境：

| 方法类别 | 核心机制 | 对双用途的处理 | 根本局限 |
|----------|----------|----------------|----------|
| 知识遗忘（Unlearning） | 从模型中永久删除特定知识 | 完全非上下文化，无法区分用户 | 对所有用户一视同仁，合法用户也无法获取被删除的知识 |
| 系统提示（System Prompts） | 通过指令引导模型行为 | 可推断对话上下文，但来源不可信 | 上下文来自用户输入，可被对手轻易伪造 |
| 输出监控（Output Monitoring） | 外部模型审查输出内容 | 仅分析内容，不考虑用户身份 | 存在能力差距，且无法获取真实世界上下文 |

### 框架如何解决 Over-Refusal 和 Under-Refusal

- **解决 Over-Refusal**：经过身份验证的合法用户（如持有相关领域认证的研究人员）可以访问灰色地带内容，不再被一刀切地拒绝
- **解决 Under-Refusal**：未经验证的用户无法访问敏感内容类别，即使通过分解攻击（decomposition attacks）将有害请求拆解为看似无害的子问题，系统仍会根据内容类别要求验证

## 实验关键数据

本文为概念框架论文，不包含传统意义上的实验。但作者通过分析性对比和可行性论证支撑其观点。

### 安全方法对比分析

| 方法 | 是否上下文感知 | 上下文来源可信度 | 能否解决 Over-Refusal | 能否解决 Under-Refusal | 是否需要外部验证 |
|------|---------------|-----------------|----------------------|----------------------|-----------------|
| Unlearning | ✗ | N/A | ✗ | ✗ | ✗ |
| System Prompts | 部分 | 低（用户可伪造） | 部分 | ✗ | ✗ |
| Output Monitoring | ✗ | N/A | ✗ | ✗ | ✗ |
| **本文框架** | **✓** | **高（第三方验证）** | **✓** | **✓** | **✓** |

### 内容分类技术路线对比

| 技术路线 | 实现方式 | 鲁棒性 | 能力差距问题 | 模块化程度 |
|----------|----------|--------|-------------|-----------|
| 外部分类器 | 独立模型审查输出 | 低 | 存在 | 低 |
| 监控 API | 调用安全审查接口 | 中 | 存在 | 低 |
| 梯度路由 | 训练时路由到子网络 | 高 | 不存在 | 高 |
| UNDO + 路由 | 蒸馏鲁棒化 + 梯度路由 | 高 | 不存在 | 高 |

### 关键发现

- 双用途困境不是 jailbreak 防御问题，而是信息缺失问题——安全系统缺乏真实世界上下文
- 分解攻击（decomposition attacks）本质上利用了 under-refusal，将明确有害的查询拆解为一系列灰色地带子问题
- 梯度路由方法通过内嵌分类避免了能力差距问题，这是相比外部监控的核心优势
- 该框架与现有 jailbreak 防御方法正交，可以互补使用

## 亮点与洞察

- **将 AI 安全类比为操作系统访问控制**：这是一个非常自然但之前被忽视的类比。操作系统不是禁止所有文件操作，而是通过 ACL 管理权限。AI 安全同理，不应该一刀切拒绝所有敏感话题，而应该根据用户资质分级授权。这个思路简洁而有力。
- **区分了"内容维度"和"用户维度"的安全**：传统 AI 安全研究几乎全部聚焦在内容维度（什么该说什么不该说），本文指出用户维度（谁在问）同样关键。这为整个领域提供了新的思考框架。
- **梯度路由用于内容分类的思路可迁移**：将知识模块化路由到不同子网络，推理时检测激活模式来判断内容类别，这个技术思路可以迁移到其他需要细粒度内容控制的场景，如个性化内容过滤、领域特定知识门控等。

## 局限与展望

- **纯概念框架，缺乏实证验证**：论文未实现任何原型系统，所有论述停留在理论层面。内容分类的准确率、用户验证的实际可行性、系统延迟增加等关键指标均缺乏数据支撑。
- **隐私与监控风险**：要求用户提供身份验证信息（ID、机构认证等）会带来显著的隐私风险。论文对此讨论不足——在某些国家和场景下，匿名使用 AI 是重要的权利。
- **内容类别定义的主观性**：框架假设可以清晰地定义"内容类别"和对应的"所需凭证"，但现实中这种映射极其复杂且存在文化差异。谁来定义这些类别？标准是什么？
- **梯度路由实现的技术挑战**：虽然提出了基于梯度路由的内容分类思路，但在大规模 LLM（如 GPT-4 级别）上实现模块化知识路由的可行性尚未验证。
- **对手适应性**：框架假设用户凭证难以伪造，但在实际部署中，凭证盗用、身份冒充等攻击向量仍然存在。
- **可能加剧数字鸿沟**：有资质/认证的用户可获得更强AI能力，可能进一步拉大有资源者和无资源者之间的差距。

## 相关工作与启发

- **vs 传统 RLHF/DPO 对齐**：RLHF 等方法训练模型学习"什么该说什么不该说"的边界，但这条边界是全局统一的。本文认为边界应该因用户而异，这是一个更灵活的思路。
- **vs Jailbreak 防御研究**：主流 AI 安全研究聚焦于防御 jailbreak 攻击（如 GCG、PAIR 等），但本文指出这与双用途困境正交。即使完美防御了 jailbreak，over-refusal 和 under-refusal 问题仍然存在。
- **vs 梯度路由（Gradient Routing）原始工作**：Cloud et al. 提出梯度路由用于模型模块化，本文将其扩展应用到安全内容分类场景，是一个有意思的应用方向。
- **vs UNDO（蒸馏鲁棒遗忘）**：Lee et al. 的 UNDO 方法通过蒸馏提高遗忘的鲁棒性，本文将其与梯度路由结合来解决内容分类中的鲁棒性问题。

## 评分

- 新颖性: ⭐⭐⭐⭐ 将访问控制引入 AI 安全是一个自然但被忽视的视角，双用途困境的形式化分析有洞察力
- 实验充分度: ⭐⭐ 纯概念论文，无实验验证，所有论点停留在理论分析层面
- 写作质量: ⭐⭐⭐⭐ 论证清晰，逻辑链完整，双用途困境的例子（病毒学问题）非常直观
- 价值: ⭐⭐⭐⭐ 为 AI 安全领域提供了新的思考维度，但实际落地路径不明确，更像是 position paper

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Do not Abstain! Identify and Solve the Uncertainty](../../ACL2025/others/do_not_abstain_identify_and_solve_the_uncertainty.md)
- [\[ACL 2025\] Using Shapley Interactions to Understand How Models Use Structure](../../ACL2025/others/using_shapley_interactions_to_understand_how_models_use_structure.md)
- [\[ICML 2025\] Position: Solve Layerwise Linear Models First to Understand Neural Dynamical Phenomena](position_solve_layerwise_linear_models_first_to_understand_neural_dynamical_phen.md)
- [\[ACL 2025\] ProxAnn: Use-Oriented Evaluations of Topic Models and Document Clustering](../../ACL2025/others/proxann_topic_model_eval.md)
- [\[ICML 2025\] Addressing Imbalanced Domain-Incremental Learning through Dual-Balance Collaborative Experts (DCE)](addressing_imbalanced_domain-incremental_learning_through_dual-balance_collabora.md)

</div>

<!-- RELATED:END -->
