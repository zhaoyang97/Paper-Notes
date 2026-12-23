---
title: >-
  [论文解读] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents
description: >-
  [ICLR 2027][LLM Agent][长程智能体] 本文提出面向对象的长程智能体上下文运行时 CarryOn，以可复用的任务对象（续接载体）替代压缩历史作为任务续接核心，结合互补的执行上下文与实时交互尾段动态折叠上下文，在 OSWorld 2.0 和 BrowseComp-Plus 上分别将任务得分提升 5.8% 和 7.0%，同时将总 token 消耗降低 51.9% 和 22.9%。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "长程智能体"
  - "面向对象上下文"
  - "上下文折叠"
  - "续接载体"
  - "执行上下文"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents

**会议**: ICLR 2027  
**arXiv**: [2610.18784](https://arxiv.org/abs/2610.18784)  
**OpenReview**: [https://openreview.net/forum?id=ld4BYzroVP](https://openreview.net/forum?id=ld4BYzroVP)  
**论文**: [Project Page](https://ethannju.github.io/carryon)  
**领域**: LLM Agent  
**关键词**: 长程智能体, 面向对象上下文, 上下文折叠, 续接载体, 执行上下文  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/](https://papernotes.org/ICLR2027/llm_agent/pack_light_carryon_building_object-oriented_context_for_long-horizon_agents/)  

## 一句话总结
本文提出面向对象的长程智能体上下文运行时 CarryOn，以可复用的任务对象（续接载体）替代压缩历史作为任务续接核心，结合互补的执行上下文与实时交互尾段动态折叠上下文，在 OSWorld 2.0 和 BrowseComp-Plus 上分别将任务得分提升 5.8% 和 7.0%，同时将总 token 消耗降低 51.9% 和 22.9%。

## 研究背景与动机
长程 LLM 智能体在执行复杂桌面操作或多轮信息检索任务时，进展实际上同时沉淀在两个地方：一是持久化的任务状态（如已插入图片的幻灯片、已录入数据的实验报告），直接体现了"已经完成了什么"；二是交互历史，冗长地记录了"当初是如何一步步做出来的"。随着执行步数拉长到数百轮，交互历史中充斥着大量过程性冗余，智能体被迫反复重读早已落盘或已体现在当前界面中的操作经过。现有上下文管理方案主要沿着两条路径缓解窗口膨胀：一是对历史交互做摘要、剪枝或外部检索（如 LLMLingua、MemGPT、ReSum、ACON、AgentFold），二是把历史改写成结构化记忆或任务状态记录（如 StructAgent、AgentProg）。

这些方法虽然压低了上下文长度，却存在一个根本矛盾：它们依然把"压缩后的历史叙述或重建的进度账本"当成续接执行的主要依据。当智能体需要继续工作时，不得不依赖一份选择性改写、且可能与真实环境状态发生漂移的二手摘要，而不是直接面向环境中已经存在的可复用任务成果。如果直接丢弃周围历史，又会面临三个实际难题：如何识别脱离上下文后仍可复用的进展及其使用前提；如何在任务演化中增量更新这些进展，避免每次折叠都从头重算且防止记录过期失真；以及历史退役后，如何保留那些不会写入任务对象本身的目标、约束和未决事项。

本文从软件工程的面向对象思想切入，认为长程上下文不应围绕"怎么做的历史"组织，而应围绕"可直接复用的任务对象"组织。**核心 idea：构建上下文运行时 CarryOn，将智能体的活跃上下文拆分为绑定使用条件的续接载体、保留未决目标与约束的执行上下文以及未折叠的实时交互尾段，并通过候选追踪、只读环境核验、联合编译与原子校验提交，在不丢弃续接所需信息的前提下渐进退役冗余历史。**

## 方法详解

### 整体框架
CarryOn 作为与宿主智能体并行运行的上下文运行时，通过基准专属适配器挂载在智能体交互循环之外，底层保留只追加的原始交互日志，同时为智能体维护一个紧凑的面向对象上下文视图。当实时交互尾段累积到触发阈值时，运行时依次执行四个阶段：先由 Tracker 追踪并筛选具备复用价值的候选进展，再由证据准备模块与 Grounder 绑定来源并执行只读环境核验，随后由 Compiler 基于授权证据与实时尾段联合更新续接载体和执行上下文，最后经一致性校验原子提交并完成一次折叠，用更新后的视图替换已覆盖的旧交互历史。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["宿主智能体交互循环<br/>写入只追加日志与实时尾段"] --> B["三元组上下文视图<br/>续接载体 + 执行上下文 + 实时尾段"]
    B -->|达到折叠触发阈值| C["候选追踪与只读环境核验<br/>Tracker 筛选候选 + Grounder 核验"]
    C -->|仅通过核验的候选| D["载体与执行上下文联合编译<br/>Compiler 增量更新载体并修订 EC"]
    D --> E["原子校验提交与折叠触发<br/>版本/来源校验与安全回滚"]
    E -->|校验通过：退役旧尾段| B
    E -->|校验失败：保持原视图| A
```

### 关键设计

**1. 三元组上下文视图与三类续接载体：用可复用任务对象替代历史重述**

为了摆脱对线性历史摘要的依赖，CarryOn 在第 $t$ 步（最近一次折叠为第 $k$ 次，覆盖至第 $b_k$ 步）将宿主智能体可见的活跃上下文显式定义为三元组 $V_t = (A_k, E_k, L_t)$，分别对应续接载体集合 $A_k$、执行上下文 $E_k$ 以及自上次折叠以来累积的原始交互实时尾段 $L_t = (h_{b_k+1}, \dots, h_t)$。其中每个续接载体都具备稳定身份标识、版本链以及显式的使用条件和适用范围；当同一对象后续被修改时，系统在同一身份下生成后继版本，而未受影响的载体原样跨折叠延续，避免重复重建。

根据可复用进展的物理落点，CarryOn 定义了三种互补而非互斥的续接载体：外部对象（External Objects）指向环境中独立存在、可随时重新打开修改的文件、文档或表格，其记录以规范化路径作为身份，只保存进展摘要与复用条件而不把全文抄进提示词；信息产品（Information Products）用于尚未落盘但跨步复用的调研结论、排错发现或价格映射表，直接以带编号、命题、数值与来源引用的结构化声明（claims）存储，支持后续增量增删改；情境状态（Situated State）则覆盖依赖特定应用、登录会话或未保存工作簿的进程内状态，记录环境锚点、已建立状态和有效作用域。与之互补，执行上下文 $E_k$ 专门承接载体无法表达的当前焦点、未完成义务（上限 8 条，带来源步号）、活跃约束与下一步原子续接指令，确保对象与任务要求各司其职。

**2. 候选追踪与只读环境核验：先判就绪再以真实环境锚定证据**

并非所有中间交互都值得进入载体，而仅凭模型口头声称"已保存"又容易引入幻觉。为此，CarryOn 在编译前设置了 Tracker 和 Grounder 两道前置防线。Tracker 持续观察交互流，同时履行两项职责：一是维护稀疏的候选台账，允许一个候选跨越多次扫描逐步积累进展；二是判断哪些候选已达到足以支撑后续续接的就绪状态，并发出编译请求（每次扫描最多 4 个），指明目标候选及所需支撑证据。Tracker 还可以识别实时尾段中已完成的开放义务，提出义务关闭建议。

在编译前，运行时为每个获准的编译请求打包固定版本的输入包 $U_t$。对于信息产品，系统校验所选片段与原始来源的一致性；对于外部对象和情境状态，Grounder 会针对绑定的环境对象执行有范围限制的只读环境核验（在 OSWorld 2.0 中包含 6 类检查：文件是否存在、内容哈希相对初始快照是否变化、文件是否非空、docx/pptx/xlsx 文档容器结构是否合法、文档文本单元差异与占位符检查、以及任务指令关键文本匹配）。每项核验给出支持、矛盾或未知三种裁决；只有全部声明条件均被支持的对象请求才会获准进入编译，出现矛盾或未知的候选会被拦下，防止未经证实的状态污染载体库。

**3. 载体与执行上下文的联合编译：耦合更新以消除冗余并防止遗漏**

如果把任务进展和待办事项分开摘要，很容易出现载体已经记录了成果、执行上下文却还在要求智能体重复操作，或者因为新建了文件就误删尚未满足的细粒度约束。CarryOn 通过 Compiler 执行耦合的联合编译：

$$(\Delta A_t, \widehat{E}_{k+1}) = \operatorname{Compile}(U_t, E_k, \Pi(L_t))$$

其中 $\Pi(L_t)$ 是实时尾段按时间顺序排列的文本投影。Compiler 只能在严格受限的授权证据包 $U_t$ 内为选中候选生成载体增改提案 $\Delta A_t$，不允许凭空捏造环境事实、验证结果或新增未授权候选；与此同时，它会结合完整的实时尾段投影修订执行上下文 $\widehat{E}_{k+1}$，把已经被载体吸收的已完成事实移出执行上下文，并保留仍未解决的义务、冲突、活跃约束以及候选范围之外的在途工作。如果基于当前证据无法诚实构造出可替代尾段的紧凑表示，Compiler 可以显式弃权（abstain），宁可不折叠也不丢失关键续接信息。

**4. 原子校验提交与折叠触发机制：保障运行时一致性与长程成本收益**

Compiler 输出提案后并不会直接覆盖上下文，而是由运行时执行严格校验：检查候选与载体版本是否仍是最新（CAS 语义）、身份与引用是否闭合、来源是否经过授权、输出是否满足格式约束，并强制要求一次有效折叠必须包含至少一项实际的载体变更（单纯改写执行上下文不能退役交互历史）。校验通过后，系统原子提交载体更新与新执行上下文，将折叠边界推进至整个实时尾段，随后新交互开启下一段尾段；若校验失败，则保持当前视图与尾段不变。此外，适配器在向宿主智能体安装新上下文前会先对消息状态做快照，一旦安装失败立即回滚并验证恢复，把运行时内部提交与宿主上下文安装解耦。

在触发策略上，OSWorld 2.0 适配器在自上次扫描或折叠以来累积的交互文本（不含思考摘要，按字符数除以 4 估算）超过 6,000 token 时触发 Tracker，并在安装折叠检查点时保留原生图像过滤器所需的最近 10 张截图对应的完整消息后缀；BrowseComp-Plus 适配器则依据提示词规模增量（初始阈值 120,000 token 加 1,024 token 余量且包含新检索结果）触发，若连续扫描未产生折叠，则阈值指数退避翻倍（最多 6 次），成功折叠后重置，避免无意义的辅助模型调用开销。

### 一个完整示例
以 OSWorld 2.0 中的论文提交表单任务（Task 009）和奖品分配任务（Task 013）为例，可以直观看到折叠后的续接过程。在 Task 009 中，智能体在第 203–205 步已录入四位外部作者及会议元数据；第 240 步触发第 4 次折叠（F4）后，早期录入步骤（早于保留窗口 221–240 步）从活跃上下文中退役，而续接载体明确记录了已填入的作者与发表信息，执行上下文仅保留"按发表时的机构归属复核作者分类"这一未决要求。第 247–250 步智能体复核指南后，直接回到仍在表单中的既有状态点击 Save & Submit 完成提交，无需重新填写任何作者信息。相反，在 Task 013 中，完整 CarryOn 在第 57 步折叠后借助载体保留的 15 件目录商品价格映射与分档方案，第 58–60 步无缝继续填写三等奖总额（125）和参与奖商品；而屏蔽载体后，智能体在第 55 步陷入怀疑（"I don't actually have the item prices confirmed"），被迫重新打开终端执行 `pdftotext`、`pdftoppm` 和 `xdg-open` 重复解析 PDF 目录，显著增加交互步数与开销。

## 实验关键数据

### 主实验
实验在两个不同类型的长程基准上进行：全量 OSWorld 2.0（桌面电脑操控，500 步预算）和 BrowseComp-Plus 随机 100 题子集（BM25 多轮检索问答，60 轮预算，Qwen3-32B 评判）。宿主智能体、Tracker 和 Compiler 均直接使用 Claude Opus 4.7，无需额外微调；统计的 token 与费用均包含宿主智能体与 CarryOn 辅助调用之和。

| 基准 | 模型 / 方法 | 核心准确率指标 | 总 Token (M) | 单任务成本 ($) |
|---|---|---|---|---|
| OSWorld 2.0 | GPT-5.5 (xhigh) | Binary 13.0% / Partial 49.5% | – | 25.50 |
| OSWorld 2.0 | Claude Opus 4.8 (max) | Binary 18.5% / Partial 49.3% | – | 76.10 |
| OSWorld 2.0 | Claude Opus 4.7 (max) Baseline | Binary 15.7% / Partial 43.9% | 40.10 | 36.83 |
| OSWorld 2.0 | **Claude Opus 4.7 (max) + CarryOn** | **Binary 19.4% (+3.7%) / Partial 49.7% (+5.8%)** | **19.30 (-51.9%)** | **23.62 (-35.9%)** |
| BrowseComp-Plus | OpenAI GPT-5 (BM25) | Accuracy 52.0% | – | – |
| BrowseComp-Plus | OpenAI o3 (BM25) | Accuracy 50.0% | – | – |
| BrowseComp-Plus | Claude Opus 4.7 Baseline (BM25) | Accuracy 49.0% | 1.56 | 1.89 |
| BrowseComp-Plus | **Claude Opus 4.7 + CarryOn (BM25)** | **Accuracy 56.0% (+7.0%)** | **1.20 (-22.9%)** | **1.76 (-7.1%)** |

在资源拆解上，OSWorld 2.0 中 CarryOn 运行时自身仅消耗 0.69M token（$3.11），却将宿主智能体消耗从 40.10M（$36.83）压降至 18.61M（$20.51）；BrowseComp-Plus 上运行时消耗 0.03M token（$0.14），宿主智能体从 1.56M（$1.89）降至 1.17M（$1.62）。

### 消融实验
在 OSWorld 2.0 共享的 40 任务子集上，作者同时对比了不同上下文管理策略（表一）与 CarryOn 上下文视图各组件的遮蔽消融（表二）。

| 上下文管理策略（40 任务子集） | 折叠后文本长度 (k chars) | Binary (%) | Partial (%) | 说明 |
|---|---|---|---|---|
| Baseline（无额外压缩） | – | 22.50 | 50.32 | 完整保留历史 |
| Sliding Window | 12.08 | 15.00 | 37.41 | FIFO 截断，大幅掉点 |
| Generic Summary (GS) | 17.60 | 15.00 | 44.94 | 常规摘要仍低于基线 |
| CarryOn-Guided Summary (CGS) | 23.94 | 20.00 | 50.93 | 用本文原则指导纯文本摘要 |
| **CarryOn (ours)** | **21.54** | **22.50** | **55.93** | 比 CGS 短约 10% 且 Partial 高 5.00% |

| 视图组件消融（40 任务子集） | Agent 调用次数 | 单任务成本 ($) | Binary (%) | Partial (%) | 说明 |
|---|---|---|---|---|---|
| **CarryOn（完整）** | 282.25 | 20.55 | 22.50 | **55.93** | 载体与执行上下文齐全 |
| w/o Execution Context | 274.33 | 18.33 | 17.50 | 44.00 | 丢失目标与未决约束，Partial 降 11.93% |
| w/o Continuation Carriers | 349.45 (+23.8%) | 25.14 (+22.3%) | 25.00 | 44.62 | 需反复重做或重新查证，Partial 降 11.31% |

### 关键发现
- **单纯压缩历史反而伤性能，面向对象组织与显式状态维护各有贡献**：Sliding Window 和 Generic Summary 尽管折叠后最短，但 Partial 分数分别比 Baseline 低 12.91% 和 5.38%。仅把 CarryOn 的面向对象原则写进摘要提示词（CGS）就能把 Partial 拉回 50.93%；而启用完整 CarryOn 运行时后，折叠后文本更短（21.54k vs 23.94k 字符），Partial 进一步跃升至 55.93%。
- **续接载体与执行上下文高度互补**：去掉执行上下文时调用次数变化不大，但 Binary 与 Partial 分别跌至 17.50% 和 44.00%，说明智能体虽能看见已完成成果却不知道还缺什么；去掉续接载体后，Partial 跌至 44.62%，且调用次数和成本分别暴涨 23.8% 和 22.3%，印证了缺失可复用进展会迫使智能体反复重做。
- **上下文规模趋稳，长程轨迹越长省钱越多**：OSWorld 2.0 上基线的平均输入上下文随步数持续膨胀并突破 200K token，CarryOn 则在初期增长后稳定在约 65K token。虽然早期折叠会带来额外辅助调用成本，但累计成本曲线在第 200 轮前即与基线交叉，到第 500 轮时累计总成本（含运行时开销）降低 34.1%。
- **载体跨折叠持续演化而非推倒重建**：在 OSWorld 2.0 的 494 次已提交折叠、共 813 条载体观察记录中，有 278 条保持不变、372 条版本更新，仅 163 条为全新添加，约 80%（650/813）的载体记录在跨折叠中被保留或增量更新。

## 亮点与洞察
- **范式视角切换非常精准**：大多数长程智能体工作把上下文管理视为"文本压缩问题"，本文一针见血地指出任务状态和交互历史之间存在结构性冗余，把上下文重构为"以任务对象为中心 + 残差执行上下文"，实现了性能与成本的双赢，而非传统的精度-压缩率折中。
- **受限语义编译 + 只读环境核验有效抑制摘要漂移**：相比自由发挥的摘要模型，CarryOn 用 Grounder 做只读文件/文档结构核验，用证据包 $U_t$ 锁死 Compiler 的事实边界，并允许 Compiler 弃权和要求原子提交至少包含一项载体变更，把工程上的事务一致性思想引入了 LLM 上下文管理。
- **设计思路易于迁移到软件工程与深度研究智能体**：外部对象、信息产品、情境状态三类载体抽象非常通用——例如在 SWE-Agent 中，代码仓库改动与测试报告天然是外部对象，根因分析是信息产品，调试器/容器会话是情境状态；只需按领域编写轻量只读 Grounder 检查器即可复用整套运行时。

## 局限与展望
- **模型依赖与辅助调用延迟未充分展开**：主实验全链路（宿主、Tracker、Compiler）均使用昂贵的顶级模型 Claude Opus 4.7，论文尚未评估用更小、更便宜的模型担任 Tracker/Compiler 时的精度-成本曲线，也未报告额外串行扫描和编译带来的端到端 wall-clock 延迟。
- **单次折叠粒度较粗且只读核验覆盖有限**：当前实现每次成功折叠都会覆盖整个实时尾段，缺乏对尾段内局部已完成子任务的细粒度部分折叠；此外，Grounder 目前仅做只读一致性校验（如文件存在、哈希变化、文档容器有效），无法验证任务语义正确性，在缺乏结构化文件接口的纯 GUI 交互中核验能力也较弱。
- **任务长度敏感性**：在步骤较短或历史重复读取较少的任务上（如 BrowseComp-Plus 仅 60 轮上限），CarryOn 虽仍将准确率提升 7.0%，但总成本降幅明显收窄（7.1%，对比 OSWorld 2.0 的 35.9%）；未来可结合自适应触发策略与轻量专用编译模型进一步降低短中程开销。

## 相关工作与启发
- **vs 上下文压缩与摘要方法（LLMLingua / ReSum / ACON / AgentFold）**：这类方法通过对交互历史做词元剪枝或周期性重写摘要来缩短上下文，核心单元仍是历史叙述；CarryOn 改为围绕可复用任务对象维护版本化载体，只在执行上下文中保留未决事项，在 40 任务子集上显著优于常规摘要（55.93% vs 44.94%）和 CarryOn 引导摘要（50.93%）。
- **vs 状态外化与程序化上下文（MemGPT / StructAgent / AgentProg）**：这类工作通过外部记忆库、执行状态树或工作区快照显式管理状态，但往往仍需重放或检索大量历史来重建当前进度；CarryOn 将对象定位、声明级证据绑定、只读环境核验与残差执行上下文组合成统一事务运行时，确保活跃上下文直接对齐环境中的真实可复用进展。
- **vs 轨迹验证型压缩（Slipstream）**：Slipstream 通过后续执行反馈检验压缩表示是否丢信息，而 CarryOn 在折叠提交前就借助 Grounder 只读检查、授权证据闭合和 CAS 原子校验把关，从源头减少状态漂移。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出"面向对象的长程上下文"范式，将续接载体、只读环境核验与事务型联合编译结合得非常自然。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖桌面操作与多轮检索两大长程基准，含策略对比、组件消融、成本曲线与轨迹案例，若补充小模型充当 Tracker/Compiler 及延迟分析会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 问题抽象清晰，架构与附录实现细节（含完整核验规则、计费口径与提示词）公开透明、复现友好。
- 价值: ⭐⭐⭐⭐⭐ 在不微调模型的前提下同时大幅降本（Token -51.9%）与提效（Partial +5.8%），对构建生产级长程智能体运行时极具参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] AgentFold: Long-Horizon Web Agents with Proactive Context Folding](../../ICLR2026/llm_agent/agentfold_long-horizon_web_agents_with_proactive_context_folding.md)
- [\[ICLR 2027\] Context Language Models](context_language_models.md)
- [\[ICLR 2027\] LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles](longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles.md)
- [\[ICLR 2027\] Emergent Collusion in Long-Horizon LLM Agent Interaction](emergent_collusion_in_long-horizon_llm_agent_interaction.md)
- [\[ICML 2026\] ACON: Optimizing Context Compression for Long-horizon LLM Agents](../../ICML2026/llm_agent/acon_optimizing_context_compression_for_long-horizon_llm_agents.md)

</div>

<!-- RELATED:END -->
