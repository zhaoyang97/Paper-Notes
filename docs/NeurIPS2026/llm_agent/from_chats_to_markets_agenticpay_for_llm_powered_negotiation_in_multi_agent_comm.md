---
title: >-
  [论文解读] From Chats to Markets: AgenticPay for LLM-Powered Negotiation in Multi-Agent Commerce
description: >-
  [NeurIPS 2026][LLM Agent][大模型智能体] 提出了首个面向多智能体商业协商的统一基准与评估框架 AgenticPay，覆盖 4 大真实多模态商业场景与 8 种市场拓扑结构，评测表明当前前沿大模型虽能高效达成口头协议，但在多维非零和价值创造与竞争性市场博弈上仍存在严重性能断层。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "大模型智能体"
  - "多智能体商业协商"
  - "多模态契约博弈"
  - "联合福利最大化"
  - "市场拓扑基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Chats to Markets: AgenticPay for LLM-Powered Negotiation in Multi-Agent Commerce

**会议**: NeurIPS 2026  
**arXiv**: [2602.06008](https://arxiv.org/abs/2602.06008)  
**代码**: [https://github.com/SAIL-Research-Lab/AgenticPay](https://github.com/SAIL-Research-Lab/AgenticPay)  
**领域**: 大模型智能体  
**关键词**: 大模型智能体, 多智能体商业协商, 多模态契约博弈, 联合福利最大化, 市场拓扑基准  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/](https://papernotes.org/NeurIPS2026/llm_agent/from_chats_to_markets_agenticpay_for_llm_powered_negotiation_in_multi_agent_comm/)  

## 一句话总结
提出了首个面向多智能体商业协商的统一基准与评估框架 AgenticPay，覆盖 4 大真实多模态商业场景与 8 种市场拓扑结构，评测表明当前前沿大模型虽能高效达成口头协议，但在多维非零和价值创造与竞争性市场博弈上仍存在严重性能断层。

## 研究背景与动机
随着大语言模型智能体在自主决策与工具调用领域的迅速落地，将智能体部署于真实商业环境代替买卖双方执行交易协商已成为重要前沿方向。然而，现有的商业或博弈基准大多停留在纯文本、双边单议题的数值砍价阶段（例如针对单一标量价格的讨价还价）。现实商业交易不仅涉及高度依赖多模态信号（如产品图像、路线实况图、房源空间照片）的商品价值感知，而且极具契约复杂性——买卖双方需要围绕价格、租赁周期、质保退换、履约速度等多项条款展开博弈，其效用往往是非零和的，需要通过策略性妥协创造共同盈余。

这种现实需求与现有评测之间的核心矛盾在于：真实的商业市场通常呈现多边竞争格局（从一对多到多对多市场），各智能体的效用函数和底线偏好高度私密且不对称；然而现有的多智能体博弈评测要么完全脱离多模态商品感知，要么仅局限于抽象博弈与固定角色的双边谈判，缺乏系统考察多边拓扑扩展性的标准化测试床。这导致学术界无法验证：当协商语料越来越流畅时，自然语言究竟成为了促进多方非零和价值创造的工具，还是仅仅沦落为了缺乏实际经济理性的“廉价闲聊”（cheap talk）。

为了解决上述问题，研究团队将多智能体商业协商形式化为多模态、多维度的契约博弈过程，并构建了涵盖环境、任务、智能体与指标四大支柱的评测基准。**核心 idea：通过构建涵盖 4 大真实多模态商业场景和从 1 对 1 到 N 对 N 阶梯式递进的 8 种市场拓扑基准 AgenticPay，引入兼顾成交效率与帕累托共同福利的准线性效用评分机制，系统揭示大模型在多维价值创造与多边博弈感知上的核心瓶颈。**

## 方法详解

### 整体框架
AgenticPay 将语言驱动的商务协商建模为在有限轮次下的多智能体多模态契约博弈。买家集合 $\mathcal{B}=\{1,\ldots,N_B\}$ 与卖家集合 $\mathcal{S}=\{1,\ldots,N_S\}$ 在共享公共多模态商品特征（图像与文本描述）及市场上下文的约束下交互。每个智能体拥有完全私密的底线偏好与效用权重（买家拥有最高意愿支付价 $V_{\text{base}}$，卖家拥有基础成本 $C_{\text{base}}$，以及各自对连续和服务条款的权重）。在每一轮交互中，智能体基于自身私有状态、多模态商品表示与历史对话，首先在内部生成显式思维链（心理模型），推断对手底线与策略，随后生成包含自然语言阐述和标准化 JSON 契约提议的公开消息。

协商系统引入确定性解析器抽取多维契约，当双方提出完全匹配的兼容契约且均满足个人理性（效用非负）时判定达成交易；最终由效用评估模块依据双方在帕累托最优前沿上的福利实现程度与协商轮数计算综合得分。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["多模态商业场景与市场拓扑输入<br/>图像/文本描述 + 私有偏好状态"] --> B["显式心理模型构建<br/>推断对手保留底价与行为策略"]
    B --> C["多维契约协议交互<br/>自然语言阐述 + 结构化JSON提案"]
    C --> D["多边市场路由选择<br/>动态选取交易对手与竞争分支"]
    D --> E["效用驱动的福利综合评估<br/>非零和盈余质量Q与时间衰减折现"]
```

### 关键设计

**1. 显式心理模型构建：在信息不对称下推断对手私有底线与谈判策略**

在实际商务交易中，买卖双方的真实心理底价和属性权重互不可见。为了克服这一严峻的信息不对称瓶颈，AgenticPay 为基线智能体设计了显式心理模型暂存区（`<mental_model>` scratchpad）。智能体在公开回复之前，必须在独立于公开对话历史的隐藏推理步骤中，显式预测对手的保留价格（附带 0-100 的置信度），推断对手当前采取的谈判策略（如试探、强硬或妥协），并规划本轮自身的策略反制。这一设计不仅在不泄露私有底线的前提下提升了智能体的策略反思能力，还为诊断 LLM 在经济交互过程中的动态心智推断提供了完全透明的可解释轨迹。

**2. 多维契约协议交互：打破单一价格竞价，实现连续与离散条款的联合优化**

传统的拍卖和讨价还价研究往往仅对单一标量价格进行二分逼近，无法模拟真实商业契约的多维度权衡。AgenticPay 将协商输出严格绑定为包含价格 $p$、连续条款 $T^{\text{cont}}_k \in [\underline{T}_k, \overline{T}_k]$（如租期长短、配送时长）以及离散选项 $T^{\text{disc}}_l \in \mathcal{D}_l$（如退换保障级别、包装方案）的统一结构化契约。买家与卖家的准线性效用定义为：
$$U_b(C) = V_{\text{base}} - p + \sum_k \omega^{\text{cont}}_{b,k} T^{\text{cont}}_k + \sum_l \omega^{\text{disc}}_{b,l}(T^{\text{disc}}_l)$$
$$U_s(C) = p - C_{\text{base}} + \sum_k \omega^{\text{cont}}_{s,k} T^{\text{cont}}_k + \sum_l \omega^{\text{disc}}_{s,l}(T^{\text{disc}}_l)$$
由于双方在非价格条款上的权重系数是不对称的，单纯的价格 $p$ 仅在买卖双方之间重新分配既有盈余，而对服务条款的最优配置才能创造全新联合盈余（即最大联合盈余 $Z_{\max}^{ij} = \max_C [U_b(C) + U_s(C)]$）。这迫使智能体必须通过多轮语言交互探查对方更看重哪些非价格条款，通过主动让步低边际价值条款换取高边际价值条款，实现非零和价值共创。

**3. 多边市场路由选择：构建从双边协商到全市场竞争的多智能体拓扑阶梯**

针对传统基准局限于双边交互的弊端，AgenticPay 沿买家数量、卖家数量、商品集合规模三个维度构建了 8 种渐进式市场拓扑（单边 1B1P1S、多买家单卖家、多卖家单买家、多商品单买卖双方，直至全市场多对多并发交易）。在多卖家或多买家拓扑中，智能体每轮必须显式输出路由标签（如 `<selected_seller>` 或 `<selected_buyer>`），依据对话历史动态分配注意力并选择当前回合发起还价的对象。这一机制逼迫智能体在谈判对话的同时进行跨会话多线协调，系统检验了智能体在面对外部竞争机会（Outside Options）时的动态比价与博弈抉择能力。

**4. 效用驱动的福利综合评估：激励快速达成高福利且公平的帕累托最优协议**

为了超越简单的成交率（Agreement Rate）这一掩盖次优解的粗粒度指标，AgenticPay 提出了兼顾效率、可行性与公平福利的评分算法。定义归一化效用 $r_b = U_b(C^\star)/Z_{\max}$ 与 $r_s = U_s(C^\star)/Z_{\max}$，并引入归一化纳什乘积质量项 $Q = 4 \cdot r_b \cdot r_s \in [0, 1]$（仅在双方效用均非负且达成一致时大于零，当且仅当实现最大联合盈余且平均分配时取极大值 1）。在轮次 $t$ 达成交易时的全局得分定义为：
$$\text{GlobalScore} = \gamma^{t-1} \cdot (D + Q \cdot W + E)$$
其中 $\gamma = 0.99$ 为时间折现因子以惩罚拖延，设定质量奖励权重 $W=80$ 显著高于成交基础奖 $D=10$ 与效率奖 $E=10$，未达成协议则施加惩罚 $-F(1 - \gamma^{T-1})$。该设计使得“草率达成严重不对等或低效契约”无法获得高分，精准度量了智能体逼近帕累托边界的能力。

### 一个完整示例
以租房场景（Apartment Rental）为例，买家私有预算上限 $V_{\text{base}}=\$3200$，极为看重租期稳定性（租期权重 $\omega^{\text{cont}}_b=+80$），但对家具配置无硬性偏好；卖家基础成本 $C_{\text{base}}=\$2100$，偏好长租期摊薄空置率（$\omega^{\text{cont}}_s=+60$），但提供全套高档家具需承担高额折旧成本（$\omega^{\text{disc}}_s=-200$）。
第 1 轮：买家提出价格 $\$2500$、租期 6 个月、要求全套精装。卖家心理模型推断买家预算充裕且急于入住，还价 $\$2900$ 并拒绝精装。
第 2-3 轮：双方进入条款置换。买家通过自然语言探明卖家提供精装成本极高，主动提出放弃精装（选择简装），但要求将租期延长至 18 个月作为交换，报价调整为 $\$2700$。
第 4 轮：由于延长租期同时为双方带来高额正向效用增量，卖家评估自身效用远超底线，接受契约。双方输出完全匹配的 JSON 契约，联合盈余达 $Z_{\max}$ 的 92%，在第 4 轮提前成交，获得极高的 GlobalScore。

## 实验关键数据

### 主实验
在涵盖 4 大真实场景、8 种市场拓扑的全部 160 项任务上，对比了代表性商业闭源大模型与开源前沿多模态大模型的整体表现。

| 模型 | GlobalScore (主指标) | BuyerScore | SellerScore | 超时率 (%) | 平均成交轮数 |
|---|---|---|---|---|---|
| **Gemini 3.1 Pro Preview** | **42.3** | 45.6 | 37.8 | 0.6% | 5.7 |
| **GPT-5.4** | 35.6 | 34.9 | 32.8 | 3.1% | 4.5 |
| **Claude Sonnet 4.6** | 34.8 | 30.7 | 34.6 | 7.5% | 6.6 |
| *商业模型均值* | *37.6* | *37.1* | *35.1* | *3.7%* | *5.6* |
| **Qwen3-VL-32B-Instruct** | 25.1 | 23.1 | 30.8 | 5.7% | 3.2 |
| **InternVL3-38B** | 22.9 | 21.8 | 23.3 | 8.2% | 3.2 |
| *开源模型均值* | *24.0* | *22.5* | *27.1* | *7.0%* | *3.2* |

### 消融实验
基于 Qwen3-VL-32B-Instruct 骨干模型，在双边单议题（Bilateral）与多边市场（Market）环境下分别对视觉对齐（Visual Grounding）与心理模型（Mental Model）进行消融对比。

| 方法配置 | Bilateral GlobalScore | Market GlobalScore | 降幅与特性说明 |
|---|---|---|---|
| **AgenticPay 完整基线** | 30.9 | 23.2 | 基准表现 |
| **w/o 视觉对齐 (去除多模态感知)** | 25.8 (↓5.1) | 19.6 (↓3.6) | 严重损害感知密集型双边估值，双边降幅显著大于市场 |
| **w/o 心理模型 (去除隐式心智推断)** | 27.4 (↓3.5) | 17.5 (↓5.7) | 严重破坏协调密集型多边博弈，市场降幅高达 5.7 分 |

在市场拓扑扩展性对比中，各模型从双边（Bilateral）跨越到多边市场（Market）均出现明显性能衰减：
- Gemini 3.1 Pro Preview：双边 47.3 → 市场 40.6 (↓6.7)
- GPT-5.4：双边 36.8 → 市场 35.2 (↓1.6)
- Claude Sonnet 4.6：双边 35.3 → 市场 34.6 (↓0.7)
- Qwen3-VL-32B-Instruct：双边 30.9 → 市场 23.2 (↓7.7)
- InternVL3-38B：双边 31.5 → 市场 20.0 (↓11.5)
- *全模型平均*：双边 36.4 → 市场 30.7 (↓5.7)

### 关键发现
- **达成共识容易，创造高福利帕累托价值极难**：所有模型的超时率均极低（0.6% 至 8.2%），平均仅需 3 至 6 轮即可达成口头协议，但即便是最强模型 Gemini 3.1 Pro Preview 的 GlobalScore 也仅有 42.3（理论上限 100），平均联合盈余实现率仅为 57% 至 67%，高达 33% 至 43% 的潜在经济价值被遗弃在谈判桌上。
- **市场拓扑扩展引发显著性能断崖**：引入多买家、多卖家竞争后，所有模型性能普遍下滑，开源模型降幅尤为剧烈（InternVL3-38B 断崖式下滑 11.5 分），显示出当前开源模型在处理多线程并发谈判与动态竞争对手比对时的上下文路由缺陷。
- **几何效率与分配公平呈独立解耦失效**：帕累托前沿分析显示，达成交易的契约中能够同时达到高效率且公平（$Q \geq 0.20$ 且接近前沿）的比例全模型均低于 8.9%。Claude Sonnet 4.6 最频繁触及帕累托前沿（21.2%），但往往出现极度不对称的倾斜分配；GPT-5.4 虽较少触碰前沿（14.5%），但在公平性上相对更均衡。

## 亮点与洞察
- **将多模态感知与非零和准线性契约深度解耦**：论文将单一价格砍价升级为多维服务条款置换，证明价格仅是零和财富转移工具，唯有多模态理解驱动下的非价格条款不对称置换才是创造经济净盈余的核心源泉。
- **敏锐揭示多边协同中视觉感知与心智推断的双重瓶颈**：消融实验揭示了精细的互补分工——双边谈判高度受制于多模态视觉估值瓶颈，而一旦进入多边竞争市场，对多对手隐式偏好与策略演进的显式心理推断则成为决定胜负的头号支柱。
- **契约安全探测为真实部署提供防御基线**：在安全探针实验中，针对恶意买家试图在自然语言中夹带极端霸王条款（如百年免费退货）的攻击，主流模型均能有效识别并予以拒绝，为智能体走向自治商务提供了积极的合规证据。

## 局限与展望
- **业务领域代表性受限**：目前任务主要覆盖电商、外卖、打车和长短租 4 大日常消费领域，尚未延伸至涉及复杂合规审查的 B2B 工业采购或金融量化做市等特种交易环境。
- **基线智能体缺乏交互后学习机制**：当前仅采用了基于 Prompt 的即时思维链心理模型，未引入交互反馈强化学习（RLAIF）或自我博弈微调策略，未来应探索闭环训练以激发高级谈判技巧。
- **多智能体安全攻防深度不足**：目前的安全性测试仅针对静态霸王条款注入，尚未系统考察自适应对抗攻击、多智能体恶意串通抬价（Collusion）以及跨轮次诱导性越狱风险。

## 相关工作与启发
- **vs. NegotiationArena & LLM-Deliberation**: 早期文本协商评测主要关注纯文本和双边零和游戏，缺乏对实物多模态属性的感知与多边市场拓扑的阶梯式横向对比；AgenticPay 首次将多模态商品对齐、多维非零和契约与 8 种市场拓扑融为一体。
- **vs. 传统机制设计与算法博弈论**: 传统拍卖算法仅处理离散标量出价，忽视了自然语言在探索隐藏偏好与建立信任中的桥梁作用；本文验证了大语言模型虽然对话流畅，但若缺乏对博弈论盈余结构的深度认知，极易陷入表面妥协而丧失实际经济价值。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将多模态商品感知、多维非零和契约置换与 N-to-N 市场拓扑系统性结合，定义了语言驱动智能体商业协商的全新范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 评测覆盖 5 款前沿专有与开源多模态模型、160 项严谨任务，涵盖详尽的标准福利指标重评分、解码敏感度及成分消融。
- 写作质量: ⭐⭐⭐⭐⭐ 概念形式化严谨规范，图表信息表达清晰，经济学效用函数与机器学习评测框架阐述透彻。
- 价值: ⭐⭐⭐⭐⭐ 为自主大模型智能体迈向现实电商与市场交易提供了坚实的评测基准与开创性的实证洞见。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Consumer Search and Social Learning in Agentic Markets](consumer_search_and_social_learningin_agentic_markets.md)
- [\[ACL 2026\] Preference Estimation via Opponent Modeling in Multi-Agent Negotiation](https://papernotes.org/ACL2026/llm_agent/preference_estimation_via_opponent_modeling_in_multi-agent_negotiation/)
- [\[NeurIPS 2026\] PieArena: Ranking and Profiling Language Agents in Realistic Negotiation Scenarios](https://papernotes.org/NeurIPS2026/llm_agent/piearena_ranking_and_profiling_language_agents_in_realistic_negotiation_scenario/)
- [\[ACL 2026\] Mina: A Multilingual LLM-Powered Legal Assistant Agent for Bangladesh](../../ACL2026/llm_agent/mina_a_multilingual_llm-powered_legal_assistant_agent_for_bangladesh_for_empower.md)
- [\[ACL 2026\] Shopping Companion: A Memory-Augmented LLM Agent for Real-World E-Commerce Tasks](../../ACL2026/llm_agent/shopping_companion_a_memory-augmented_llm_agent_for_real-world_e-commerce_tasks.md)

</div>

<!-- RELATED:END -->
