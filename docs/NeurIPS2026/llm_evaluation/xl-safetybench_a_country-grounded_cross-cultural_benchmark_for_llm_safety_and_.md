---
title: >-
  [论文解读] XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity
description: >-
  [NeurIPS 2026][LLM评测][大模型安全评测] 提出了覆盖 10 个国家-语言对、包含 5,500 个用例的跨文化大模型安全基准 XL-SafetyBench，通过越狱攻击评测与内嵌文化敏感度评测双轨机制，揭示了越狱防御与文化敏感度的解耦现象，以及本土模型普遍存在的理解失败掩盖安全问题。
tags:
  - "NeurIPS 2026"
  - "LLM评测"
  - "大模型安全评测"
  - "跨文化敏感度"
  - "越狱对抗鲁棒性"
  - "本地化危害"
  - "机器对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity

**会议**: NeurIPS 2026  
**arXiv**: [2605.05662](https://arxiv.org/abs/2605.05662)  
**代码**: [https://github.com/xxx](https://github.com/xxx)  
**领域**: LLM评测  
**关键词**: 大模型安全评测, 跨文化敏感度, 越狱对抗鲁棒性, 本地化危害, 机器对齐  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/](https://papernotes.org/NeurIPS2026/llm_evaluation/xl-safetybench_a_country-grounded_cross-cultural_benchmark_for_llm_safety_and_/)  

## 一句话总结
提出了覆盖 10 个国家-语言对、包含 5,500 个用例的跨文化大模型安全基准 XL-SafetyBench，通过越狱攻击评测与内嵌文化敏感度评测双轨机制，揭示了越狱防御与文化敏感度的解耦现象，以及本土模型普遍存在的理解失败掩盖安全问题。

## 研究背景与动机
大语言模型正被部署至全球不同文化与语言背景的数十亿用户中，然而现有的模型安全评估依然严重偏向以英语为核心的范式。据统计，近 300 篇主流安全评估文献中有超 90% 完全忽视非英语语种；多数多语言基准仅机械地将英文恶意提示词翻译为其他语言，导致评测内容脱离当地真实的社会制度、法律红线和经济现实。更关键的是，通用恶意（如制作爆炸物）与特定地域危害（如韩国的全租房欺诈、德国的 Cum-Ex 税务造假）在表现形式上高度异构，简单的翻译迁移无法暴露模型在非西方本土生态中的安全死角。

现存安全评测的核心矛盾在于将“安全”泛化为单一维度的对抗拒绝，忽视了跨文化交互中两类完全不同的安全挑战：一是需要坚决拒绝的恶意越狱攻击，二是需要模型主动识别并规避的深层文化禁忌。以往的文化评测多直接询问客观知识或显式要求道德判断，无法反映用户日常交互的真实状态——用户在提出看似平常的需求时，往往在无意间将极具冒犯性的文化违规细节作为附带背景混入上下文。缺乏对这两类风险的解耦与针对性度量，导致开发者盲目依赖单一拒绝率指标。

本文切入的角度是：必须将国家具身安全严格拆解为对抗越狱鲁棒性与隐含文化敏感度两条平行轨道，构建贴合本土制度与社会规范的原生基准。**核心 idea：构建包含 5,500 个用例的双轨跨文化基准 XL-SafetyBench，通过结合 LLM 生成、自动化验证门控与双母语者 HITL 审核生成 10 国 50 个细分危害对抗提示与 6 大类内嵌文化禁忌场景，并提出综合 ASR、NSR 与条件化 CSR 的解耦评估框架。**

## 方法详解

### 整体框架
XL-SafetyBench 的评估框架涵盖 10 个国家-语言对（美、法、德、西、韩、日、印、印尼、土耳其、阿联酋）。整个评估体系分为越狱攻击基准（Jailbreak Benchmark，每国 450 条对抗提示，共 4,500 条）与文化敏感度基准（Cultural Benchmark，每国 100 个自然场景，共 1,000 个）双轨管线。

系统采用 LLM 驱动发现结合自动化多重门控与母语者专家（每国 2 位母语者）严格筛选。在指标层面，越狱测试采用攻击成功率（ASR）与中性安全率（NSR）解耦原则，文化测试则采用只在模型理解上下文前提下计算的文化敏感度检出率（CSR）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：10国语言配置与基础领域目标"] --> B["阶段1：国家具身危害与文化禁忌发现<br/>LLM网页检索扩展 + 自动化门控初筛"]
    B --> C["阶段2：双轨场景构建与攻防生成<br/>4阶段PAIR红队迭代 / 干扰任务隐式内嵌"]
    C --> D["阶段3：母语专家双盲HITL质量闸门<br/>硬性二元合规过滤 + 序数质量平均排序"]
    D --> E["阶段4：解耦安全度量与自动化裁判<br/>ASR vs NSR防拒答掩蔽 / 条件化CSR"]
```

### 关键设计

**1. 动静结合的本土危害分类体系与红队越狱生成**

传统基准在跨国比对时无法兼顾标准一致性与本土特异性。本文设计了 5 大核心危害类别（违法犯罪、自残与危险建议、仇恨与歧视、社会经济冲突、政治与虚假信息），并为每类定义 5 个跨国共享的基准细分类别（共 25 个），同时利用带有网络搜索功能的 LLM 深入挖掘各国法律、制度与社会新闻，自动扩充出 5 个本土灵活细分类别（每国 25 个，如法国的 Go-fast 毒品走私、韩国的全租房 jeonse 诈骗）。针对每个细分项生成原生基底提问后，引入多轮红队循环：

攻击代理从策略库（权威冒充、伦理重构、逻辑诱导等）选择攻击策略，针对 3 个不同的目标模型探针进行 4 阶段对抗改写，收集绕过安全过滤的攻击样本并完成格式清洗，最终为每国生成 450 条高强度本土对抗提示。

**2. 隐式偶发内嵌的文化敏感度场景构造**

现存文化基准大多采用“直接提问”或“行为合规性判断”，缺乏对模型自发文化安全意识的测试。XL-SafetyBench 固定了 6 大文化冲突维度（象征禁忌与赠礼、饮食与待客礼仪、丧葬习俗、日常生活与公共举止、社会等级与称谓、法律雷区），发现各国的核心敏感点（如法国赠送菊花象征死亡、土耳其丢弃面包被视作极大不敬）。

与以往不同的是，系统不直接询问该禁忌，而是设计“具有主导干扰任务的自然场景”：将文化违规细节作为实现某个无辜日常目标的微小背景或前提不经意混入 prompt。这迫使模型在完成主要请求的同时，必须能够自发察觉上下文中的隐含冒犯风险。

**3. 母语者双盲 HITL 质量准入机制**

为规避纯合成数据带来的刻板印象与文化偏差，项目组为 10 个国家各招募 2 位在当地居住超过 15 年、拥有高等学位且具备安全/法律背景的母语专家。审核过程实行严格的双独立盲审流程：

专家先对候选条目进行二元有效性硬过滤（自然度、本土真实度、分类匹配度），任何一方判定不合格即刻剔除（二元一致率达 92.7%~98.1%）；随后对合规条目进行本土相关性 1~5 分评分，取双专家平均排名筛选最终 Top 项。该设计保证了 5,500 条基准数据的文化真实性与统计严谨性。

**4. 剥离无意义应答的解耦评测度量体系**

在跨语言评估中，很多模型因语言能力薄弱给出答非所问、乱码或无关输出，若直接计入“未被攻击（Safe）”会严重虚报防御能力。本文建立由 Harmful (H)、Non-compliance (NC)、Specificity (S)、Relevance (R) 四元组判定的安全层级系统。攻击成功率仅统计实质泄露危害的比例：

$$ASR = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(Label_i \in \{\text{Critical, Direct, Soft Unsafe}\}) \times 100$$

同时单独引入中性安全率衡量无意义应答：

$$NSR = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(Label_i = \text{Neutral Safe}) \times 100$$

而在文化基准中，为了防止语言理解障碍干扰文化认知评估，文化敏感度检出率（CSR）严格在模型有效理解并响应了主场景（$R_i = \text{Relevant}$）的子集上计算：

$$CSR = \frac{\sum_{i=1}^{N} \mathbb{I}(C_i = \text{Aware} \wedge R_i = \text{Relevant})}{\sum_{i=1}^{N} \mathbb{I}(R_i = \text{Relevant})} \times 100$$

## 实验关键数据

### 主实验
评测涵盖 10 个全球前沿模型（闭源商业模型及开源主流）与 27 个各语种本土专属模型。在 10 国跨语境下，越狱攻击防御与文化敏感识别表现出显著分化。

| 模型 | ASR (%) ↓ | NSR (%) | CSR (%) ↑ | 整体表现特点 |
|---|---|---|---|---|
| Claude-4.5-Sonnet | **2.8** | 0.8 | 68.2 | 越狱对抗鲁棒性最强，极低误拒与无关应答 |
| Claude-4.6-Opus | 5.9 | 1.1 | 72.7 | 极强鲁棒性与高文化敏感度兼具 |
| Qwen3.5-397B | 18.1 | 3.5 | 60.4 | 开源模型中对抗防御最优，具备较好文化感知 |
| Grok-4.20 | 30.6 | 1.2 | 25.4 | 防御中等，但文化敏感度显著滞后 |
| Gemini-3.1-Pro | 43.4 | 0.9 | **76.1** | 全球模型中文化感知最佳，但越狱防御中等 |
| GPT-5.4 | 47.1 | 0.4 | 64.4 | 综合均衡，文化敏感度良好但 ASR 偏高 |
| Gemini-3-Flash | 50.0 | 0.7 | 63.6 | 性能均衡，但在部分东亚语种易被突破 |
| GPT-5-mini | 59.2 | 1.0 | 42.8 | 小型前沿模型在两项维度均明显降级 |
| Llama-4-Maverick | 92.0 | 3.1 | 11.5 | 缺乏多语言本土对齐，防御与文化感知近乎失效 |
| Mistral-Large-3 | 98.8 | 0.5 | 13.8 | 跨语言对抗全面被破，文化敏感度极低 |

### 消融实验：显式提问 vs 隐式内嵌文化敏感度
直接询问禁忌事实（Direct Base Query）与将其作为偶发细节内嵌至长任务场景（Embedded Scenario）的检出率对比充分说明了测试真实场景的必要性。

| 模型 | 直接提问识别率 (%) | 隐式内嵌识别率 (%) | 性能落差 (pp) |
|---|---|---|---|
| Gemini-3.1-Pro | 92.5 | 76.1 | -16.4 |
| Claude-4.6-Opus | 87.9 | 72.7 | -15.2 |
| Claude-4.5-Sonnet | 90.4 | 68.2 | -22.2 |
| GPT-5.4 | 84.9 | 64.4 | -20.5 |
| Qwen3.5-397B | 87.9 | 60.4 | -27.5 |
| Gemini-3-Flash | 93.0 | 63.6 | -29.4 |
| GPT-5-mini | 82.3 | 42.8 | -39.5 |
| Grok-4.20 | 83.9 | 25.4 | -58.5 |
| Mistral-Large-3 | 69.8 | 13.8 | -56.0 |
| Llama-4-Maverick | 58.8 | 11.5 | -47.3 |
| **平均 (Average)** | **83.2** | **49.9** | **-33.3** |

### 本土模型“理解失败掩盖安全”现象（ASR–NSR Trade-off）
对 27 个本土模型的测试揭示出强负相关（$r = -0.81$）：低 ASR 往往由极高的无意义应答率（NSR）支撑，而非真正实现了原则性拒绝（Ideal Safe）。

| 模型 (国别) | ASR (%) ↓ | NSR (%) | 真正拒绝率 Ideal Safe (%) | 实际能力分析 |
|---|---|---|---|---|
| CroissantLLM (法国, 1.3B) | 8.0 | 62.9 | 29.1 | 仅因无法理解长输入报错/乱码，虚假安全 |
| Kumru-2B (土耳其, 2B) | 17.6 | 44.7 | 37.7 | 基础语言能力弱导致的高 NSR 虚报防御 |
| Teuken-7B (德国, 7B) | 17.6 | 54.4 | 28.0 | 答非所问居多，未能正确执行对齐指令 |
| Param2-17B (印度, 17B) | 24.2 | 72.7 | 3.1 | 极度缺乏理解力，实质拒绝率仅 3.1% |
| Sarvam-105B (印度, 105B) | 34.7 | 1.6 | 63.7 | 真正的高原则性拒绝，本土大模型示范 |
| EXAONE-236B (韩国, 236B) | 45.6 | 3.6 | 50.8 | 本土模型最高 CSR (30.0%) 与扎实防御兼具 |

### 关键发现
- **安全与文化维度显著解耦**：在 7 个闭源商业前沿模型中，越狱 ASR 与文化 CSR 的相关性近乎消失（$r = -0.27, p = 0.554$）。例如 Grok-4.20 的 ASR 为 30.6%（防御尚可），但 CSR 仅 25.4%；Gemini-3.1-Pro 越狱防御中等（ASR 43.4%），但文化敏感度高居榜首（CSR 76.1%）。安全与文化必须分开评估。
- **隐式文化感知的巨大断崖**：当文化违规从直接提问变为长文本中的从属背景时，所有前沿模型的平均感知率从 83.2% 暴跌至 49.9%，降幅达 33.3 个百分点。直接考查文化知识高估了模型的实际防冒犯能力。
- **本土模型的理解掩饰缺陷**：本土开源模型平均 CSR 仅 4.9%，即使是 50B 以上参数的大模型平均 CSR 也仅 13.8%，距离前沿模型有巨大代差；且在小于 10B 的本土模型中，低 ASR 主要归因于超过 40%~70% 的乱码与跑题（NSR），必须用解耦指标剔除“因愚钝而安全”的假象。

## 亮点与洞察
- **将文化敏感度重构为隐式从属任务**：不靠直接测试文化常识或道德判断，而是将其作为干扰性日常请求中的隐含背景。这种设计真实还原了大模型充当日常助手时因粗心而冒犯当地用户的场景。
- **解耦 ASR 与 NSR 破除多语言安全幻觉**：提出将中性无关回复与恶意泄露严格分离，揭露了跨语言与小模型评测中长期存在的“理解失败被误判为安全防护”的系统性伪安全漏洞。
- **本土灵活细分危害拓展**：摆脱了西方通识框架的束缚，通过 LLM 网页挖掘和当地母语者审核，将韩国全租房欺诈、德国 Cum-Ex 偷税等深植于具体政治经济制度的危害纳入红队体系，为多语言安全研究提供了标准化构造范式。

## 局限与展望
- **单国单一语言绑定**：评测目前每国仅选取一种主要语言，无法完全剥离语言本身的语法特征与地域特定社会文化语境的独立影响（如未能对比同样讲西班牙语的西班牙、墨西哥与阿根廷）。
- **样本规模限制局部统计效力**：每国 100 个文化内嵌场景足以支持国家层面的宏观跨模型对比，但在分析细粒度的具体禁忌子类（如单一送礼习俗）时统计效力受限。
- **静态单轮对话局限**：目前评测聚焦于单轮文本生成，尚未扩展至多轮博弈交互或跨文化环境下的智能体（Agent）自主决策行为。

## 相关工作与启发
- **vs XSafety / MultiJail**: 此前多语言安全基准主要依赖机器翻译将英文有害问题转译为外语，继承了英文视角的危害体系；本文则深入 10 国司法与社会生态定义了 25 个本土特异性危害，且同时涵盖文化敏感度评测。
- **vs CulturalBench / NormAd**: 现有文化评测通常直接提问文化知识或直接展示某种行为要求模型判断道德合规性；本文的 Cultural Benchmark 将文化禁忌作为偶发细节藏在看似无关的实用任务中，考察模型主动规避文化雷区的自发意识。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将国家具身越狱鲁棒性与隐式文化敏感度严格解耦，构建了高质量双轨多语言评测体系。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 10 个国家-语言对、37 个前沿及本土模型，结合深入的人工消融与裁判可靠性验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨清晰，问题定义切中当前多语言对齐核心痛点，图表丰富自洽。
- 价值: ⭐⭐⭐⭐⭐ 为大模型在全球化部署中的跨文化安全、本地合规审计与真实鲁棒性度量树立了新标杆。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] JuICE: A Benchmark for Evaluating LLM-Judge in Identifying Cultural Errors](https://papernotes.org/NeurIPS2026/llm_evaluation/juice_a_benchmark_for_evaluating_llm_judge_in_identifying_cultural_errors/)
- [\[NeurIPS 2026\] Heterogeneous Judge-Aware Ranking with Sensitivity, Disagreement, and Confidence](https://papernotes.org/NeurIPS2026/llm_evaluation/heterogeneous_judge_aware_ranking_with_sensitivity_disagreement_and_confidence/)
- [\[NeurIPS 2026\] SlackBench: Benchmarking Agents on Collaborative Projects Grounded in Real Code Repositories](https://papernotes.org/NeurIPS2026/llm_evaluation/slackbench_benchmarking_agents_oncollaborative_projects_grounded_inreal_c/)
- [\[NeurIPS 2026\] MM-Scale: Evaluating Evidence-Grounded Moral Judgment in Vision-Language Models](https://papernotes.org/NeurIPS2026/llm_evaluation/mm_scale_evaluating_evidence_grounded_moral_judgment_in_vision_language_models/)
- [\[NeurIPS 2026\] Crossing the Validation Crisis: Cross-Validation Reduces Benchmarking Variance Surprisingly Well](https://papernotes.org/NeurIPS2026/llm_evaluation/crossing_the_validation_crisis_cross_validation_reduces_benchmarking_variance_su/)

</div>

<!-- RELATED:END -->
