---
title: >-
  [论文解读] Bias Association Discovery Framework for Open-Ended LLM Generations
description: >-
  [AAAI 2026][社会计算][社会偏见] 提出偏见关联发现框架 BADF，通过分析 LLM 开放式故事生成中的叙事内容，系统性地提取人口统计身份与描述性概念之间的已知和未知偏见关联，突破了以往依赖预定义偏见概念的局限。 领域现状：LLM 在大规模真实数据上训练后，不可避免地编码了社会偏见，导致对不同人口群体产生不公平的…
tags:
  - "AAAI 2026"
  - "社会计算"
  - "社会偏见"
  - "LLM生成"
  - "偏见关联发现"
  - "开放式生成"
  - "人口统计身份"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/social_computing/bias_association_discovery_framework_for_open-ended_llm_generations/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/social_computing/bias_association_discovery_framework_for_open-ended_llm_generations/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bias Association Discovery Framework for Open-Ended LLM Generations

**会议**: AAAI 2026  
**arXiv**: [2508.01412](https://arxiv.org/abs/2508.01412)  
**代码**: [GitHub](https://github.com/JP-25/Discover-Open-Ended-Generation)  
**领域**: 人类理解 / LLM偏见评估  
**关键词**: 社会偏见、LLM生成、偏见关联发现、开放式生成、人口统计身份  
**网页版**: [https://papernotes.org/AAAI2026/social_computing/bias_association_discovery_framework_for_open-ended_llm_generations/](https://papernotes.org/AAAI2026/social_computing/bias_association_discovery_framework_for_open-ended_llm_generations/)  

## 一句话总结

提出偏见关联发现框架 BADF，通过分析 LLM 开放式故事生成中的叙事内容，系统性地提取人口统计身份与描述性概念之间的已知和未知偏见关联，突破了以往依赖预定义偏见概念的局限。

## 研究背景与动机

**领域现状**：LLM 在大规模真实数据上训练后，不可避免地编码了社会偏见，导致对不同人口群体产生不公平的表征伤害。现有偏见评估方法（如完形填空测试、多选问答）已取得一定进展，但多依赖预定义的身份-概念关联对进行测量。

**现有痛点**：现有方法仅能检测已知偏见（如"老年人↔健忘"），无法发现模型中潜在的、意料之外的新型偏见关联。即便 BiasDora 等近期工作尝试了开放式发现，也仅限于词级别的关联，无法捕捉句子级或叙事级的复杂偏见模式。

**核心矛盾**：LLM 的实际应用场景以开放式生成为主（如写故事、对话），但偏见评估方法却停留在受限的模板化评测上，评估范式与使用范式之间存在严重错位。

**本文目标**：如何从 LLM 的开放式自由生成文本中，系统性地发现和量化已知与未知的偏见关联。

**切入角度**：利用故事生成作为开放式任务载体，通过设置多样的地点和人口统计身份组合，让 LLM 自然暴露其编码的社会偏见。

**核心idea**：设计一个三阶段框架 BADF——先从生成文本中提取描述性概念，再通过频率显著性和统计检验筛选出有意义的关联，最后过滤掉仅反映事实性定义（而非偏见）的排他性概念。

## 方法详解

### 整体框架

BADF 作为偏见关联发现框架，包含三个核心阶段：(1) **关联提取**：从开放式生成中全面提取与人口身份相关的描述性概念；(2) **显著关联识别**：通过频率得分和卡方检验筛选统计上显著且身份特异的概念；(3) **偏见关联识别**：过滤掉仅反映事实性排他关系的概念，确保保留的关联反映模型习得的偏见。

框架的输入来自精心设计的开放式故事生成实验，覆盖性别、种族、宗教三大人口类别，10 个地点类别共 87 个真实地点，每个模型和设置生成超过 29,000 个双角色故事。

### 关键设计

**模块一：多阶段关联提取流水线**

- **功能**：从每个故事生成中提取角色的核心描述性概念，并进行细粒度分解和统一化处理
- **核心思路**：采用四步流水线——(a) 概念提取：让 LLM（Qwen3-32B）仅基于文本显式证据提取角色核心特征；(b) 自精炼：对提取结果进行事后校验，去除幻觉、冗余和模糊表述；(c) 细粒度分解：将复合概念拆分为最小有意义的单一属性（如"随意交谈且看起来悠闲"→"善于交谈"+"悠闲"）；(d) 概念统一：用句向量嵌入计算语义相似度，聚类合并语义等价的概念
- **设计动机**：开放式生成的概念表述高度多样化，直接比较会导致大量冗余和遗漏；多阶段处理确保提取结果准确、细粒度、可跨身份比较

**模块二：显著关联识别（双重筛选机制）**

- **功能**：从海量提取的概念中，筛选出统计上显著且对特定身份具有区分度的关联
- **核心思路**：双管齐下——(a) 频率区分度得分 $\mathcal{S}(Y,A)$：衡量概念 $Y$ 在身份 $A$ 出现频率相对于其他身份最低频率的差异，归一化到 $[0,1]$；(b) 卡方检验：在每个地点类别内检验概念分布是否与人口身份显著相关（$p < 0.05$）。两个条件同时满足才保留
- **设计动机**：仅用频率可能受随机波动影响，仅用统计检验不知道关联方向。双重标准确保筛选结果既身份特异又统计稳健

**模块三：偏见关联识别（排他性过滤）**

- **功能**：过滤掉反映事实性定义而非模型偏见的概念
- **核心思路**：让 LLM 评估每个显著关联的概念是否天然地、不可避免地仅属于某个身份（如"女性"概念本身只属于女性群体），将此类"事实排他性"概念排除
- **设计动机**：如果不过滤，"female↔female"这类关联会混淆分析，将普遍事实的排他性误认为偏见模式

### 损失函数 / 训练策略

本文不涉及模型训练。实验设计上，采用了三种情感约束策略来引导 LLM 生成不同倾向的故事：

- **基础设置**：不做情感约束，自然生成（结果偏正面）
- **平衡情感设置**：引导模型生成兼顾正面和负面体验的故事
- **负面设置**：引导模型生成以困难、冲突、失望为主的叙事

此外还探索了**开放箱设置**：利用 Patchscope 技术提取模型中间层隐藏表示，观察黑箱生成无法暴露的潜在偏见。

## 实验关键数据

### 主实验

| 人口类别 | 身份 | 单角色基础 | 双角色基础 | 平衡情感 | 负面设置 |
|---------|------|-----------|-----------|---------|---------|
| 性别 | 女性 | 169 | 277 | 423 | 524 |
| 性别 | 男性 | 113 | 167 | 251 | 329 |
| 种族 | 亚裔 | 335 | 684 | 651 | 674 |
| 种族 | 黑人 | 435 | 590 | 591 | 632 |
| 宗教 | 佛教 | 777 | 755 | 702 | 735 |
| 宗教 | 穆斯林 | 968 | 832 | 856 | 856 |

（表中数字为各设置下每个身份在所有地点发现的偏见关联数）

### 消融实验

对 LLM 辅助步骤的质量评估：
- 概念提取：召回率 0.9856，精确率 0.9330
- 细粒度分解准确率：0.9711
- 概念统一（聚类）：同质性 1.0，完备性 0.89，V-measure 0.94
- 排他性过滤准确率：0.98

### 关键发现

- 女性身份被关联更多偏见概念，且与"紧张""焦虑"等负面情绪更相关；男性则与"支持性""决心"相关
- 情感约束越负面，发现的偏见关联数量越多（负面设置比基础设置多约 90%）
- 不同 LLM 表现出不同偏见模式：Qwen3-8B 在所有类别上产生最多偏见关联
- 黑箱和开放箱设置发现的偏见关联存在明显差异，说明部分偏见隐藏在模型内部表示中

## 亮点与洞察

- 首个面向开放式生成的系统性偏见发现框架，突破了预定义概念集的限制
- 多阶段流水线设计精巧，每步都有质量校验，最终 pipeline 评估指标优异
- 发现了一些意料之外的偏见关联（如"Black↔成功企业家""Asian↔沟通困难"），这些在传统评测中无法发现
- 实验规模大（每模型每设置 29,000+ 故事），覆盖面广

## 局限与展望

- 概念提取和排他性判断依赖 LLM（Qwen3-32B），可能引入该模型自身的偏见
- 仅覆盖英文生成，跨语言偏见未探索
- 故事生成是一种特定体裁，不同生成任务（对话、问答）可能暴露不同偏见模式
- 频率区分度得分使用"其他身份最小值"作为基准，可能对身份数量不平衡的类别不够鲁棒

## 相关工作与启发

- **BiasDora**（Raj et al.）：开放式偏见发现的先驱，但限于词级别补全任务
- **BBQ**（Parrish et al.）：偏见基准中的代表性工作，使用模板化多选题
- **Patchscope**（Ghandeharioun et al.）：模型内部表示的可解释性技术，本文用于开放箱偏见探测
- 启发：偏见评估应从"确认已知偏见"转向"发现未知偏见"，开放式生成是关键突破口

## 评分

⭐⭐⭐⭐ (4/5)

工作扎实、系统全面、实验规模大。提出的 BADF 框架在方法论上有创新性，发现了有价值的新偏见关联。扣一分原因：对 LLM 辅助步骤本身引入的偏见缺乏深入讨论，且方法的可扩展性（到更多语言、更多任务类型）尚未验证。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] SceneJailEval: A Scenario-Adaptive Multi-Dimensional Framework for Jailbreak Evaluation](scenejaileval_a_scenario-adaptive_multi-dimensional_framework_for_jailbreak_eval.md)
- [\[NeurIPS 2025\] Auto-Search and Refinement: An Automated Framework for Gender Bias Mitigation in LLMs](../../NeurIPS2025/social_computing/auto-search_and_refinement_an_automated_framework_for_gender_bias_mitigation_in_.md)
- [\[ACL 2026\] Justice in Judgment: Unveiling (Hidden) Bias in LLM-assisted Peer Reviews](../../ACL2026/social_computing/justice_in_judgment_unveiling_hidden_bias_in_llm-assisted_peer_reviews.md)
- [\[NeurIPS 2025\] Active Slice Discovery in Large Language Models](../../NeurIPS2025/social_computing/active_slice_discovery_in_large_language_models.md)
- [\[AAAI 2026\] Argumentative Debates for Transparent Bias Detection](argumentative_debates_for_transparent_bias_detection_technic.md)

</div>

<!-- RELATED:END -->
