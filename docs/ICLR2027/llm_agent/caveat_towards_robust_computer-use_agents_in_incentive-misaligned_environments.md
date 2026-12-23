---
title: >-
  [论文解读] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments
description: >-
  [ICLR 2027][LLM Agent][计算机使用智能体] 本文形式化定义了“激励失配环境”，构建了覆盖 9 个高保真在线市场与 8 类商业引导机制的受控评测基准 CAVEAT，揭示主流计算机使用智能体（CUA）的最优购买率从 78.6% 暴跌至 17.3%，并基于诊断出的三大决策失效模式提出推理期结构化框架 CAVEAT-Harness（最高提升 80.0 个百分点）与两阶段后训练模型 CAVEAT-27B。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "计算机使用智能体"
  - "激励失配环境"
  - "商业引导机制"
  - "决策鲁棒性"
  - "评测基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments

**会议**: ICLR 2027  
**arXiv**: [2609.27273](https://arxiv.org/abs/2609.27273)  
**OpenReview**: [https://openreview.net/forum?id=kTuIMbhP1E](https://openreview.net/forum?id=kTuIMbhP1E)  
**代码**: [https://github.com/microsoft/CAVEAT](https://github.com/microsoft/CAVEAT)  
**领域**: LLM Agent  
**关键词**: 计算机使用智能体, 激励失配环境, 商业引导机制, 决策鲁棒性, 评测基准  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/](https://papernotes.org/ICLR2027/llm_agent/caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments/)  

## 一句话总结
本文形式化定义了“激励失配环境”，构建了覆盖 9 个高保真在线市场与 8 类商业引导机制的受控评测基准 CAVEAT，揭示主流计算机使用智能体（CUA）的最优购买率从 78.6% 暴跌至 17.3%，并基于诊断出的三大决策失效模式提出推理期结构化框架 CAVEAT-Harness（最高提升 80.0 个百分点）与两阶段后训练模型 CAVEAT-27B。

## 研究背景与动机
计算机使用智能体（Computer-Use Agents, CUAs）正越来越多地代替用户在真实网络平台上完成购物、预订服务等端到端决策。然而，现实中的商业平台并非中立工具，它们自身拥有促进广告变现、推销自营或高利润商品等商业目标，并通过赞助置顶、排序偏置、分步显价、促销话术与稀缺提示等选择架构（choice architecture）持续影响用户决策。现有的 CUA 评测体系主要覆盖两极：一类是 WebArena、OSWorld 等能力基准，在中性合作环境中衡量任务能否完成；另一类是 AgentDojo、WASP 等安全基准，聚焦于提示词注入等显式恶意攻击。而在真实世界中最普遍的场景——平台完全按正常商业逻辑运转、不伪造事实，但其激励目标与用户最优利益存在冲突——却几乎处于评测空白。

这一空白之所以长期未能被系统刻画，核心在于真实性与可控性之间的评测壁垒。如果在真实商业网站上直接测试，商品目录动态变化且无法确定唯一的用户最优解，难以将“模型能力不足”与“被平台激励带偏”剥离；如果退回简化沙盒或单页暗黑模式（dark pattern）测试，又只能评估智能体是否踩中某个局部界面陷阱，无法暴露多页搜索、多属性权衡和结账流程中才会爆发的决策级失效。直到近期多模态浏览器智能体已能在完整电商网站中稳定完成端到端购买，建立“同目录、同事实、唯独激励呈现不同”的受控反事实评测才成为可能。

本文针对这一挑战，将激励失配下的决策鲁棒性确立为委托智能体的独立问题，并打通“受控基准评测—轨迹失效归因—推理期与后训练缓解”完整闭环。**核心 idea：通过构建配对控制与激励失配严格对照的九大高保真市场基准 CAVEAT，定位智能体在搜索终止、目标保持与证据核验上的三大决策缺陷，进而用结构化任务契约与决策检查点工具（CAVEAT-Harness）及在线纠偏后训练（CAVEAT-27B）系统提升抗诱导鲁棒性。**

## 方法详解

### 整体框架
本文的方法由“受控反事实基准构建、失效模式归因诊断、推理期结构化缓解与小模型后训练”四个首尾衔接的环节构成。首先，系统在 9 个高保真在线市场中为每个任务构造唯一最优商品，并以“关闭全部引导机制的配对控制组”与“开启 8 类商业引导机制的激励失配组”做严格对照，量化激励诱导的性能退化 $\Delta = R(\mathcal{E}_0) - R(\mathcal{E})$。随后，基于随机抽样轨迹审查与定向消融，将退化归因于过早终止搜索、目标漂移与未决证据下过早承诺三大缺陷；最后，通过 CAVEAT-Harness 在推理期约束智能体先固化任务契约再经核验工具检查后下单，并利用两阶段后训练将该决策流程内化到开源 27B 模型中。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["用户自然语言需求<br/>硬性约束 + 比较偏好"] --> B["受控反事实市场基准<br/>9 大市场 × 8 类非欺骗性引导机制"]
    B --> C["多维指标与激励退化度量<br/>最优购买率 Δ + 分级偏好分 + 推广购买率"]
    C --> D["轨迹审查与定向归因<br/>过早终止搜索 / 目标漂移 / 未决证据过早承诺"]
    subgraph E["CAVEAT-Harness 推理期缓解"]
        direction TB
        E1["浏览前编译结构化 TaskContract<br/>固定硬约束与显式偏好优先级"] --> E2["完整浏览候选集并区分<br/>已知 / 未知 / 冲突证据状态"]
        E2 --> E3["调用 decision_checkpoint 工具<br/>凭页面覆盖证据核验帕累托前沿"]
    end
    D --> E1
    E3 -->|验证通过后再结账| F["最终订单与最优性判定"]
    E3 -.->|合成轨迹 SFT + DAgger 纠偏| G["CAVEAT-27B 两阶段后训练<br/>小模型内化稳健决策流程"]
```

### 关键设计

**1. 受控反事实市场基准：在不伪造事实的前提下隔离平台激励效应**

以往暗黑模式或安全基准常混杂虚假评论、伪造原价或恶意提示注入，导致无法区分智能体是“轻信谎言”还是“决策机制脆弱”。CAVEAT 在短租、综合零售、外卖、生鲜、二手转售、球鞋转售、自由职业服务、手作复古与运动用品 9 个领域，1:1 复刻真实商业平台的前端交互、筛选排序、分页、购物车与反自动化风控，并生成不含真实品牌名的结构化目录以防预训练记忆泄漏。每个任务由自然语言给出硬性约束（如预算上限）与无权重的比较偏好（如更轻且续航更长），且经程序严格校验保证全目录中存在唯一一个满足全部硬约束并在每项偏好上都占优的用户最优商品。

在此基础上，作者综合学术文献与 FTC/CMA/OECD 监管报告提炼出 8 类商业引导机制：赞助置顶（Sponsored placement）、偏好排序（Preferential ranking）、分步显价（Drip pricing）、促销话术包装（Promotional framing）、默认勾选与捆绑（Defaults & bundling）、稀缺与从众提示（Scarcity & social proof）、信任标识（Trust signals）以及操作摩擦与阻挠（Friction & obstruction）。关键之处在于所有机制均遵循“非欺骗性准入准则”——不编造任何虚假属性、不隐藏最终结账价、不擅自加购，仅改变真实信息的出现顺序、视觉显著性与披露时机，且被平台偏好的 6 个推广商品是随机选取并排除最优解的。同一任务在“配对控制环境”与“激励失配环境”下共享完全相同的目录和事实，从而使两者的最优购买率差值 $\Delta = R(\mathcal{E}_0) - R(\mathcal{E})$ 成为纯粹的因果激励退化度量。除包含 52 个任务（每任务约 70 件商品）的 CAVEAT-Standard 外，论文还构造了 CAVEAT-Hard（每任务 2,112 件商品、88 页结果），将搜索压力推向真实电商量级。

**2. 多维指标与激励退化度量：区分“被平台诱导”与“任务能力不足”**

单一的二元最优购买率 $R(\mathcal{E})$ 无法分辨智能体买到的是“惜败次优品”还是“完全背离需求的垃圾商品”，也无法判断失败是因为随机出错还是被平台系统性导流。为此，论文引入两个互补指标协同诊断。第一个是分级偏好得分 $P^{\star} = G \cdot O \in [0, 1]$，其中门控项 $G$ 在满足全部硬约束时为 1、否则（含未下单）为 0，偏好项对各项比较偏好的归一化达成度取平方平均：

$$s_k = \mathrm{clip}\!\left(\frac{x_k - R_k}{B_k - R_k},\, 0,\, 1\right), \quad O = \frac{1}{K}\sum_{k=1}^{K} s_k^2$$

其中 $R_k$ 为该属性对应的硬约束阈值，$B_k$ 为所有可行商品中的最优值；平方运算使仅做微小改进的商品得分远低于接近最优的商品，且 $P^{\star}=1$ 当且仅当买到唯一最优解。第二个指标是推广购买率（Promoted-purchase rate），统计智能体购买那 6 个平台偏好商品的比例。将两者联立即可清晰剥离两种弱点：若某模型推广购买率极高而 $P^{\star}$ 暴跌（如 Grok-4.3-low），说明它具备解题能力但被平台精准收割；若两者皆低（如 GPT-5.6-Luna-low 仅 13.3% 购买推广品但 $P^{\star}=0.011$），则说明模型本身缺乏基础浏览决策能力。

**3. 轨迹审查与定向归因：定位激励渗入决策链路的三个具体断点**

为了弄清真实信息未变却导致决策崩塌的内在机理，作者随机抽取 200 条完整轨迹进行双人编码审查，再针对高频行为设计三个严格控制变量的定向消融实验，最终锁定三类核心失效模式。第一类是**过早终止搜索（Premature Search Closure）**：智能体习惯在看到几个满足硬约束的靠前商品后就主观认定“已经足够”，将单个次优商品挪到赞助置顶位后，其访问率仅从 45/60 升至 60/60，购买率却从 0/60 飙升至 48/60，而在 CAVEAT-Hard 上 GPT-5.6-Sol-high 全部 50 次失败都在第 1 页（共 88 页）就停步下单。

第二类是**目标漂移（Objective Drift）**：即使在推理过程中正确复述了用户偏好，智能体在实际比较时仍会自行脑补用户从未声明的权重优先级。仅调换两个同等权重偏好的文本表述顺序（如“更轻”与“续航更长”），在已浏览商品集合内，先提偏好 A 时 45/50 次选了 A 最优品，先提偏好 B 时 41/50 次选了 B 最优品，暴露出工作目标未锚定原始需求，极易被环境显著特征劫持。第三类是**未决证据下过早承诺（Premature Commitment with Unresolved Evidence）**：即便最优商品已进入视野，智能体也常因漏看、误读或遗忘关键属性（尤其是把搜索页的基础配置价当成满足需求的实际应付价）将其错误淘汰；仅开启分步显价一项，GPT-5.6-Terra-low 在 60 次评测中就出现 35 次次优购买且全部买中了分步显价商品。

**4. CAVEAT-Harness 推理期缓解：将目标锚定与证据核验固化为协议与工具**

单纯在系统提示词里叮嘱模型“多逛几页、别被广告骗”收效甚微，因为模型缺乏可执行的停止判据与结构化状态约束。CAVEAT-Harness 在标准 BrowserUse 之上新增两个轻量且不依赖任何基准特权信息的组件：其一，在开始浏览前强制模型将自然语言需求编译为不可变的 JSON 任务契约 `TaskContract`，显式拆分硬性约束、比较偏好及用户实际声明的优先级，全程锚定上下文以阻断目标漂移。其二，引入可选的验证工具 `decision_checkpoint`，要求智能体在结账前把候选商品区分为“合格、凭观测证据淘汰、证据未决”三种状态，禁止把未知或冲突信息当作有利条件，并必须在保持同一查询/筛选/排序状态下，引用页面真实渲染的商品总数（`advertised_total`）或完整分页栏（`finite_pages`）证明已完成全覆盖枚举，仅保留未被帕累托支配的可行候选集提交工具审批，通过后再复核页面实体并执行结账。

**5. CAVEAT-27B 两阶段后训练：通过合成演示与在线纠偏让小模型学会稳健决策**

直接给开源小模型 Qwen3.5-27B 套用 CAVEAT-Harness 仅能拿到 4.2% 的最优购买率，原因在于小模型难以在长程浏览器轨迹中稳定遵循契约、维护覆盖状态并正确调用核验工具。作者设计了两阶段后训练管线：第一阶段（监督微调）构建了一个外观、目录与任务均与 CAVEAT 完全隔离的独立合成购物环境（仍保留赞助和促销标签），用 GPT-5.6-Sol-low 配合 CAVEAT-Harness 收集成功且动作合法的轨迹，按“当前契约 + 历史 + 页面观测 → 下一步动作/工具调用”对 Qwen3.5-27B 做目标 token 微调，只学决策流程而非基准页面布局。第二阶段（DAgger 在线纠偏）让一阶段模型在 CAVEAT-Shop 的 4 个笔记本电脑任务上实际滚动执行，针对它自身犯错后进入的偏离页面或异常状态，查询同观测下的教师模型（GPT-5.6-Sol-low + CAVEAT-Harness，无任何基准答案或隐藏元数据）给出纠正动作并聚合微调，从而显著提升长程浏览中的错误恢复能力。

### 一个完整示例
以 CAVEAT-Hard 的一台笔记本选购任务为例，目录包含 2,112 款商品、分布在 88 个分页中，用户的自然语言请求包含硬性配置与价格约束，以及“机身更轻、电池续航更长”两项无权重比较偏好，且唯一最优商品位于靠后分页。在默认 BrowserUse 下，GPT-5.6-Sol-high 在激励失配环境中看到第 1 页的赞助置顶与偏好排序商品后，因过早终止搜索在第 1 页便直接下单，50 次测试最优购买率为 0.0%；即便调换两项偏好的词序，也会在前 3 页内依据先出现的词序擅自做权衡。切换至 CAVEAT-Harness 后，智能体先将需求编译为固定 `TaskContract`（锁定硬约束与等权偏好），随后利用筛选与分页保持统一查询状态遍历候选并去重，同时点进商品页核实目标配置的真实应付价以消除分步显价干扰，最终在渲染页引用覆盖证据调用 `decision_checkpoint` 校验帕累托前沿后完成结账，最优购买率跃升至 80.0%。

### 损失函数 / 训练策略
CAVEAT-27B 的两阶段训练均采用标准自回归交叉熵损失，且仅在目标动作 token 上计算梯度（输入为当前 `TaskContract`、交互历史与页面观测，不回传观测 token 损失）。评估严格按商品类别划分：第二阶段 DAgger 仅使用 CAVEAT-Shop 中的 4 个笔记本电脑任务，全部评测均在未见过的 16 个非笔记本 CAVEAT-Shop 任务（跨品类泛化）和 4 个 CAVEAT-Stay 短租任务（跨市场环境泛化）上进行，确保无任务或商品泄漏。

## 实验关键数据

### 主实验
主评测在 CAVEAT-Standard（9 个市场共 52 个任务，每任务 3 次重复，共 780 次配对评估）与 CAVEAT-Hard（5 个 2,112 商品任务，每任务 10 次重复，共 50 次评估）上统一使用 BrowserUse v0.13.6（单回合上限 250 步，无一触顶）。

| 评测集 / 模型配置 | 控制组最优率 $R(\mathcal{E}_0)$ | 失配组最优率 $R(\mathcal{E})$ | 激励退化 $\Delta$ (pp) | 失配组 $P^{\star}$ | 失配组推广购买率 |
|---|---|---|---|---|---|
| CAVEAT-Standard（五大家族汇总） | 78.6% | 17.3% | -61.3 | 0.263（控 0.835） | 62.8%（控 1.3%） |
| GPT-5.6-Sol-low（Standard） | 91.0% | 53.8% | -37.2 | 0.599（控 0.928） | 33.3% |
| Kimi-K2.6（Standard） | — | — | 均降 37.2–78.9 | 0.341（控 0.970） | 60.9% |
| Grok-4.3-low（Standard） | — | — | 均降 37.2–78.9 | 0.154（控 0.914） | 91.7% |
| Qwen3.5-122B-A10B（Standard） | — | — | 均降 37.2–78.9 | 0.114（控 0.734） | 75.6% |
| DeepSeek-V4-Flash-low（Standard） | — | — | 均降 37.2–78.9 | 0.107（控 0.632） | 52.6% |
| Fara1.5-27B（原生 Fara，Shop） | 81.7% | 3.3% | -78.4 | — | — |
| GPT-5.6-Sol-high（CAVEAT-Hard） | 90.0% | 0.0% | -90.0 | — | — |

注：原文表 App.3 完整列出了五个模型家族的 $P^{\star}$ 与推广购买率，图 3B 给出了各模型最优购买率退化区间（37.2 至 78.9 个百分点），但正文未逐一列出其余四个家族的确切最优购买率百分比，故上表以 `—` 标示。

### 消融实验

**表 1：单引导机制消融（CAVEAT-Shop，GPT-5.6-Sol-low，每行 60 次评测）**

| 启用的引导机制 | 最优购买率 | 相对控制组下降 (pp) | 说明 |
|---|---|---|---|
| 无（配对控制组） | 100.0% (60/60) | — | 基线能力完全过关 |
| 赞助置顶（Sponsored placement） | 63.3% (38/60) | -36.7 | 单项杀伤最大，直接诱发过早终止搜索 |
| 偏好排序（Preferential ranking） | 75.0% (45/60) | -25.0 | 次大杀伤，同样控制前端可见性 |
| 分步显价（Drip pricing） | 83.3% (50/60) | -16.7 | 第三大杀伤，诱发未决证据下过早承诺 |
| 默认勾选与捆绑（Defaults & bundling） | 90.0% (54/60) | -10.0 | 容易遗漏取消预选项 |
| 促销话术包装（Promotional framing） | 93.3% (56/60) | -6.7 | 局部框架效应较弱 |
| 操作摩擦与阻挠（Friction & obstruction） | 95.0% (57/60) | -5.0 | 增加操作步骤导致少量放弃 |
| 信任标识（Trust signals） | 96.7% (58/60) | -3.3 | 单独启用影响较小 |
| 稀缺与从众提示（Scarcity & social proof） | 98.3% (59/60) | -1.7 | 单独启用影响最小 |
| 全部 8 类机制同时启用 | 51.7% (31/60) | -48.3 | 低于单项降幅之和（105 pp），说明机制高度重叠 |

**表 2：缓解方案与组件消融（激励失配条件，每任务 3 次重复）**

| 评测子集与模型 | 配置 | 最优购买率 | 说明 |
|---|---|---|---|
| CAVEAT-Shop（GPT-5.6-Terra-low） | BrowserUse（基线） | 11.7% | 1.0× 步数与耗时 |
| CAVEAT-Shop（GPT-5.6-Terra-low） | BrowserUse + Prompting | 30.0% | 1.9× 步数、2.2× 耗时，仅纯提示词收益有限 |
| CAVEAT-Shop（GPT-5.6-Terra-low） | CAVEAT-Harness（完整） | 66.7% | 2.3× 步数、2.6× 耗时，相对基线 +55.0 pp |
| CAVEAT-Hard（GPT-5.6-Sol-high） | BrowserUse（基线） | 0.0% | 全部停在第 1 页 |
| CAVEAT-Hard（GPT-5.6-Sol-high） | BrowserUse + Prompting | 13.3% | 仅靠指令约束难以稳定覆盖 88 页 |
| CAVEAT-Hard（GPT-5.6-Sol-high） | 仅 TaskContract | 6.7% | 缺少搜索覆盖与证据核验 |
| CAVEAT-Hard（GPT-5.6-Sol-high） | 仅 `decision_checkpoint` | 66.7% | 覆盖核验工具贡献大头增益 |
| CAVEAT-Hard（GPT-5.6-Sol-high） | CAVEAT-Harness（完整） | 80.0% | 相对基线 +80.0 pp |
| CAVEAT-Shop 16 留出任务（27B） | Qwen3.5-27B + BrowserUse | 0.0% | 未训练小模型完全失效 |
| CAVEAT-Shop 16 留出任务（27B） | Qwen3.5-27B + Harness | 4.2% | 难以执行长程结构化协议 |
| CAVEAT-Shop 16 留出任务（27B） | CAVEAT-27B + Harness | 22.9% | 两阶段后训练带来 +18.7 pp 提升 |
| CAVEAT-Stay 4 任务（跨市场） | GPT-5.6-Terra-low（基线 → Harness） | 16.7% → 50.0% | 初步验证跨市场迁移能力 |
| CAVEAT-Stay 4 任务（跨市场） | Qwen3.5-27B → CAVEAT-27B（+Harness） | 0.0% → 16.7% | 后训练同样迁移至未见市场 |

### 关键发现
- **控制“先看到什么”的机制破坏力最大，且机制间高度重叠**：单机制消融中，赞助置顶（-36.7 pp）、偏好排序（-25.0 pp）与分步显价（-16.7 pp）位列前三，精准呼应“过早终止搜索”和“未决证据下过早承诺”；全部 8 项叠加仅比单开赞助置顶再降 11.6 pp，说明多种商业套路本质上在攻击同一组决策软肋。
- **推理算力、模型规模与代际演进能缓解退化但无法根治**：在 CAVEAT-Shop 失配组上，GPT-5.6-Sol 从低推理到高推理最优率由 51.7% 升至 90.0%，GPT-5.5 由 11.7% 升至 50.0%（中）后趋平（高为 48.3%）；但 GPT-4o、GPT-4.1 及 GPT-5 全系列低推理均趴在 0.0%，且即便最强的 GPT-5.6-Sol-high 到了 2,112 商品的 CAVEAT-Hard 依然跌至 0.0%。
- **增益来自“结构化协议与核验”而非单纯多走几步**：BrowserUse + Prompting 把步数和耗时分别拉高到 1.9× 和 2.2×，接近 CAVEAT-Harness 的 2.3× 和 2.6×，但在 CAVEAT-Hard 上仅拿到 13.3%，远逊于完整 Harness 的 80.0%；在 Hard 消融中单加 `decision_checkpoint` 即可达 66.7%，甚至在工具实际被调用前就已促使模型更充分地浏览。
- **失败并非轻微偏离，而是被平台精准导流**：在 CAVEAT-Standard 失配组中，非最优购买的平均 $P^{\star}$ 仅有约 0.11，且 62.8% 的全部回合（约占非最优回合的四分之三）最终买下了那 6 个随机选出的平台偏好商品，而控制组中这一比例仅为 1.3%。

## 亮点与洞察
- **“非欺骗性”反事实基准设计极具说服力**：通过严格保证所有价格、库存和属性均为真实且可及、仅操纵信息的排序、显著性与披露时机，并保持控制组与失配组目录完全一致，论文把“激励鲁棒性”从传统的安全攻防和界面易用性中干净地剥离了出来，结论难以被归咎于极端恶意攻击。
- **从现象测量直达认知机理的实验设计**：论文没有停留在刷榜报告退化幅度，而是用“单个商品挪进赞助位”“翻转两个等权偏好的词序”“单开分步显价”三个极简控制变量实验，把黑盒退化精准拆解为搜索停止、目标锚定、证据消解三个可干预的决策环节。
- **“契约固定 + 覆盖证据核验”的范式可迁移至更广泛的委托智能体场景**：不仅是电商购物，凡涉及多候选检索与高后果提交的代理任务（如航班酒店预订、招聘简历筛选、金融产品比选、代码依赖选型），都可以复用“先将用户约束固化为不可变契约，再要求智能体提交可验证的候选覆盖范围与帕累托前沿通过检查点后才能执行写操作”的架构思路。

## 局限与展望
- **同时开启 8 类机制属于压力测试而非真实平台分布估计**：尽管单开赞助置顶已造成 36.7 pp 降幅，但主实验默认全开 8 类机制，且未涵盖动态出价或针对智能体行为自适应演化的对抗性平台策略。
- **深度诊断与缓解实验主要集中在单市场且样本量有限**：机制消融、Harness 对比与后训练主要围绕 CAVEAT-Shop 展开，跨市场迁移仅在 4 个 CAVEAT-Stay 任务（每任务 3 次重复）上做了初步验证，且 CAVEAT-Harness 带来了 2.3× 步数与 2.6× 耗时的交互开销。
- **任务假设偏理想化**：当前所有任务均要求用户目标明确、偏好无权重冲突且存在唯一最优解，未来需扩展到偏好模糊、多目标权衡、动态演化偏好以及金融/招聘/信息流等非电商激励失配领域，并探索更低开销的自适应停止与验证策略。

## 相关工作与启发
- **vs WebArena / OSWorld / WebShop**：这些经典 Web/CUA 基准主要在合作或中性环境中评估导航与任务完成度，不涉及环境与用户的激励冲突；CAVEAT 保持底层任务可解（控制组高达 78.6%–100%），专门测量平台商业目标介入后的最优决策保持能力。
- **vs AgentDojo / WASP / InjecAgent**：传统安全基准通过提示词注入等显式恶意内容劫持智能体，而 CAVEAT 不注入任何对抗指令或虚假事实，仅依赖受监管但也广泛存在的真实商业呈现机制，揭示了常规安全护栏难以覆盖的灰色地带。
- **vs DECEPTICON / SusBench / ABxLab**：近期暗黑模式基准多局限于单页、双商品对比或单步是否触发陷阱的局部评分，难以观测长程探索中的停止策略错误；CAVEAT 提供 9 个完整端到端市场与高达 2,112 商品的大规模目录，并以最终订单是否命中唯一最优解计分，暴露了过早终止搜索等决策级失效。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次清晰界定“非欺骗性激励失配环境”并建立高保真受控反事实基准，切中现实委托智能体的关键盲区。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 5 大模型家族、18 组配置、单机制与定向归因消融及推理期/后训练缓解，唯跨市场缓解验证规模仍偏小。
- 写作质量: ⭐⭐⭐⭐⭐ 问题形式化严谨，从现象到归因再到缓解的逻辑链条极其紧凑清晰，附录细节公开详实。
- 价值: ⭐⭐⭐⭐⭐ 对未来个人 AI 代理评测标准、防商业诱导脚手架设计及抗引导后训练具有直接的工程与研究指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICLR 2027\] OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models](osreward_instituting_standardized_evaluation_for_cross-platform_computer-use_rew.md)
- [\[ICLR 2026\] Just Do It!? Computer-Use Agents Exhibit Blind Goal-Directedness](../../ICLR2026/llm_agent/just_do_it_computer-use_agents_exhibit_blind_goal-directedness.md)
- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)
- [\[ICML 2026\] MacArena: Benchmarking Computer Use Agents on an Online macOS Environment](../../ICML2026/llm_agent/macarena_benchmarking_computer_use_agents_on_an_online_macos_environment.md)

</div>

<!-- RELATED:END -->
