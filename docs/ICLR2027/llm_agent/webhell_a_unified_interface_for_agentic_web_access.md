---
title: >-
  [论文解读] Web$hell: A Unified Interface for Agentic Web Access
description: >-
  [ICLR 2027][LLM Agent][网页智能体] 本文提出统一网页访问接口 Web$hell，通过 WebContract、WebCompiler 和 WebCache 将实时网页确定性编译为带上下文关联的可寻址信息与动作对象，在网页搜索、网页导航和深度研究六大基准上全面领先基线且推理成本更低。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "网页智能体"
  - "统一接口"
  - "可寻址对象"
  - "状态化缓存"
  - "网页编译"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Web$hell: A Unified Interface for Agentic Web Access

**会议**: ICLR 2027  
**arXiv**: [2610.13416](https://arxiv.org/abs/2610.13416)  
**OpenReview**: [https://openreview.net/forum?id=CByAJ2zQdl](https://openreview.net/forum?id=CByAJ2zQdl)  
**领域**: LLM Agent  
**关键词**: 网页智能体, 统一接口, 可寻址对象, 状态化缓存, 网页编译  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/](https://papernotes.org/ICLR2027/llm_agent/webhell_a_unified_interface_for_agentic_web_access/)  

## 一句话总结
本文提出统一网页访问接口 Web$hell，通过 WebContract、WebCompiler 和 WebCache 将实时网页确定性编译为带上下文关联的可寻址信息与动作对象，在网页搜索、网页导航和深度研究六大基准上全面领先基线且推理成本更低。

## 研究背景与动机
大语言模型（LLM）智能体正逐渐成为开放网页的直接使用者，但面向长程端到端任务时，现有网页访问模式存在明显割裂。搜索增强型智能体（如 Search-o1、WebThinker）与文件系统型智能体（如 Fetch-then-Explore）依赖搜索 API 和清洗后的纯文本，擅长跨多页汇总信息，却在文本抽取中丢弃了按钮、输入框等页面控件的结构与属性，难以完成多步网页交互；浏览器型智能体（如 Agent-E、AgentOccam、BrowserUse）依托无障碍树（AXTree）支持页面操作，但观测冗长且噪声大，在广泛信息搜集时迅速耗尽上下文。作者的前置分析印证了这一点：两类智能体在各自非主场任务上均明显低于对手组的平均水平。

更关键的矛盾在于，简单拼装现有访问模式并不能无损融合二者能力。将搜索与浏览器直接组合的 HybridSB 虽然同时覆盖了搜索和导航，但在 WideSearch 和 WebArena-Verified 上的单次调用输入词元（token）分别暴涨 290% 和 626%，原因在于智能体会反复在纯文本和 AXTree 之间交叉查验同一网页。进一步引入文件系统与 shell 操作（HybridSBF）虽降低了信息检索成本，却在导航任务中引发新的权衡：局部检索（如 `grep`）往往只命中文字片段而丢失附近控件的操作上下文，导致智能体把轮次耗费在反复寻找按钮和表单上。

由此，一个面向通用网页访问的统一接口必须同时满足三项要求：兼顾高效检索与交互的**可操作性**、消除重复解析的**一致性**，以及支持按需回溯且不丢失控件语义的**持久性**。**核心 idea：构建作为智能体与开放网页中间层的统一接口 Web$hell，以确定性 HTML 语义规则将实时网页编译为带有「地址-值-关联」三元组的可寻址信息与动作对象，并在支持状态演进的持久化缓存中通过共享操作集统一读写与执行。**

## 方法详解

### 整体框架
Web$hell 作为智能体与实时网页之间的标准化中间层，通过统一的请求-响应循环驱动网页访问。智能体每步只需结合当前上下文选择标准操作（如 `retrieve`、`grep`、`read`、`lookup`、`execute` 等）并附上页面或对象地址；接口侧负责在后台调用搜索与浏览器抓取网页，由 **WebCompiler** 依据 **WebContract** 规范将实时 DOM 编译为结构化的信息对象与动作对象，再交由 **WebCache** 持久化存储并维护交互前后的状态快照。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["用户查询与智能体上下文"] --> B["WebContract 统一操作请求<br/>retrieve / grep / read / lookup / execute"]
    B -->|retrieve / 网页加载| C["WebCompiler 确定性网页编译<br/>DOM 语义遍历→信息与动作对象"]
    C --> D["WebCache 持久化与状态化缓存<br/>文件树存储 + 只读历史快照"]
    B -->|grep / read / lookup / resolve| D
    B -->|execute / focus| E["实时浏览器执行控件交互"]
    E -->|页面变化则重新编译| C
    D --> F["返回结构化内容、对象地址与状态变更"]
    F -->|下一轮请求或生成最终答案| A
```

### 关键设计

**1. WebContract：以「地址-值-关联」统一网页信息、页面结构与操作协议**

前文分析表明，纯文本丢控件、AXTree 噪声大、局部 `grep` 丢上下文，根源在于网页信息与交互控件分属不同表示体系。WebContract 从对象、页面和操作三个层面建立统一契约：每个最小交互单元都被抽象为对象，同时包含稳定的**地址**（页面地址与本地标识符组合，文本/表格项用文件路径加行号，链接/图像/资源/动作则用 `L0000`、`I0000`、`R0000`、`A0000` 等短标识符）、具体的**值**（文本内容或可执行动作规格）以及**关联**（解释该值所需的上下文及指向相关对象的引用，例如表格单元格同时记录所属行列标签与对应的点击动作地址）。

在页面层面，所有网站都被映射为一致的文件树结构：根目录的 `_map.md` 作为总目录列出各文本章节与对象分组；`content/` 与 `boilerplate/` 按标题层级组织正文与页眉导航；`tables/` 以带行列语义的单元格形式保存表格；`links.tsv`、`images.tsv`、`actions.tsv`、`facts.kv` 与 `resources.tsv` 分别归档链接、图像、动作、键值对和同源响应资源。在操作层面，WebContract 定义了 `retrieve`、`list`、`grep`、`read`、`lookup`、`resolve`、`execute` 和 `focus` 共 8 个共享原语，使智能体无需切换访问范式即可在同一套地址空间中完成跨站检索、表格精确查询和控件操作。

**2. WebCompiler：零模型推理的确定性 HTML 语义编译**

现有页面增强方法往往依赖额外模型推理或离线遍历，难以在开放网页上低成本落地。WebCompiler 完全基于 HTML 与 ARIA 语义设计了一组有限的确定性构造器（constructor），按文档顺序递归遍历捕获的 DOM 树即可完成编译，不引入任何 LLM 推理开销，实测单页平均编译耗时仅 0.46–2.79 秒。

在构建信息与动作对象时，编译器重点保留元素间的嵌套与引用关系：正文按标题分节，行内格式标签包裹的碎片会合并为连贯文本对象，表格构造器正确处理跨行跨列合并单元格并绑定行列标签；对于下拉菜单、输入框与表单等交互控件，编译器结合 `<label>` 与 ARIA 属性把控件用途、可选项、当前值及必填约束打包进自包含的动作对象（表单中的关联字段与提交按钮还会合并为单一动作）。此外，编译器还会提取页面内嵌的结构化数据及加载期间捕获的同源文本响应，并将超过 2,000 字符的超长字段剥离到 `long-values/` 中保留地址与长度元数据，避免单个超长字段（原文提到某车评页单字段高达 1,767,349 字符）撑爆智能体上下文。

**3. WebCache：预抓取持久化与带版本演进的状态化访问**

面对多源长程任务，既要避免重复抓取与全量阅读，又要在点击交互后追踪页面变化并允许回看历史证据。WebCache 在 `retrieve` 阶段即预先抓取并编译排名靠前的搜索结果页，同时直接上报 404 或 CAPTCHA 等访问失败，省去智能体额外试错轮次；借助 `_map.md` 总目录与短地址体系，智能体可以快速鸟瞰多页内容并按需读取或反复回溯，而不必每次列出整个工作区。

更重要的是，WebCache 为交互过程提供状态化管理。当智能体发起 `execute` 时，接口通过编译期保留的浏览器连接在真实网页上执行控件操作；若页面跳转至新 URL 或同 URL 下的编译内容发生变化，系统会将新状态编译并分配新的页面地址，同时在响应中汇报前置状态、所执行动作以及增删改的文件清单，若状态未变或回到历史状态则复用已有地址。旧页面状态始终保留为只读快照，且 `list` 会以 `[active]` 和 `[live]` 标记当前活跃与仍打开的标签页，既保证历史证据永不丢失，又防止智能体在失效状态上误执行动作。

### 一个完整示例

以原文附录中的服装商品页选尺码任务为例，演示信息对象与动作对象如何在 Web$hell 中无缝衔接：

1. 智能体先通过 `retrieve` 抓取商品页，WebCompiler 将尺码选项表编译存入 `tables/options.cells`，并把点击选择「Medium」的交互编译为动作对象 `A0000`。其中信息对象 `tables/options.cells:12` 的值为 `Medium`，关联字段写明 `Column: Size. Related action: A0000.`；动作对象 `A0000` 的值为 `Click to select Medium.`，关联字段反向指向该表格与行列。
2. 智能体需要核对中码胸围时，调用 `lookup` 按行 `Medium`、列 `Chest (cm)` 精准查得数值 `96` 及其行上下文，无需读取整页。
3. 确认尺码后，智能体无需再切换工具去解析 AXTree，直接沿信息对象中的关联地址调用 `execute(page=N0000, action=A0000, size=m)`，接口在实时页面选中 Medium，编译更新后的页面状态并分配新页面地址返回，同时将原页面 `N0000` 保持为只读记录以便后续比对。

## 实验关键数据

所有主实验统一使用 `gpt-5.6-luna`（`reasoning: high`）作为主智能体基座，Web Search、Web Navigation 和 Deep Research 的轮次上限分别为 100、50 和 200 轮，覆盖 6 个基准（WideSearch 200 题、SealQA Seal-Hard 254 题、WebArena-Verified 789 题、WebWalkerQA 420 题、DeepResearchBench 100 题、DeepWeb-Bench 100 题）。

### 主实验

表 1：六大基准的任务性能对比（指标越高越好）。

| 智能体 | WideSearch (Item F1) | SealQA (Acc.) | WA-Verified (SR) | WebWalker (Acc.) | DR-Bench (RACE) | DW-Bench (Overall) |
|--------|----------------------|---------------|------------------|------------------|-----------------|--------------------|
| HybridSBF | 0.738 | 0.646 | 0.578 | 0.590 | 0.528 | 28.37 |
| Fetch-then-Explore | 0.745 | 0.665 | 0.264 | 0.636 | 0.527 | 28.27 |
| CLI-Any-Browser | 0.660 | 0.650 | 0.575 | 0.588 | 0.528 | 26.59 |
| **Web$hell (ours)** | **0.782** | **0.720** | **0.679** | **0.671** | **0.534** | **31.11** |

表 2：三大任务类别的平均效率对比（每任务平均轮次、总词元数 M、推理成本 USD，越低越好）。

| 智能体 | Web Search (轮次 / 词元M / 成本$) | Web Navigation (轮次 / 词元M / 成本$) | Deep Research (轮次 / 词元M / 成本$) |
|--------|-----------------------------------|---------------------------------------|--------------------------------------|
| HybridSBF | 28.3 / 1.84 / 0.070 | 24.1 / 0.58 / 0.024 | 30.9 / 2.75 / 0.111 |
| Fetch-then-Explore | 26.3 / 1.24 / 0.063 | 27.3 / 0.60 / 0.027 | 27.8 / 2.20 / 0.097 |
| CLI-Any-Browser | 47.4 / 3.08 / 0.102 | 25.6 / 1.15 / 0.044 | 52.4 / 4.03 / 0.137 |
| **Web$hell (ours)** | **20.8** / 1.51 / **0.062** | **15.0** / **0.47** / **0.022** | **17.6** / **1.87** / **0.096** |

### 消融实验

原文在分析章节围绕关联引用、干扰噪声、预抓取规模和词元构成进行了系统消融与诊断（其中关联消融在 100 道 WebArena-Verified 和 100 道 WebWalkerQA 上以折线/柱图呈现，附录额外给出提示词缓存拆分与编译开销实测）。

| 实验维度 | 对比配置 | 关键观测与数据 | 说明 |
|----------|----------|----------------|------|
| 信息-动作关联消融 | 完整 Web$hell vs. 移除关联引用 | 两个导航基准上成功率均下降、推理成本均上升（图 6） | 缺少直接动作引用时，智能体需额外请求控件列表，割裂阅读与交互 |
| 干扰页鲁棒性 (SealQA) | 注入 50 / 100 / 200 / 400 篇干扰页 | 准确率保持稳定；成本几乎不变，而 FtE 成本翻倍以上、HybridSBF 持续上升（图 7） | 短地址机制避免长文件路径出错及退化为全工作区目录列举 |
| 预抓取规模 (WideSearch) | $k \in \{5, 7, 10\}$ 页/次搜索 | 平均成本几乎不变；被检视缓存页比例从 14.7% ($k=5$) 降至 10.4% ($k=10$)，但 $k=10$ 时仍有 9.5% 黄金证据留在缓存未被读取 | 按需读取将「信息可得性」与「即时消费」解耦，扩大覆盖不显著涨价 |
| 词元构成对比 (Web Search) | Web$hell vs. Fetch-then-Explore | 缓存输入 1,410.3k vs. 1,120.5k；非缓存输入 **87.2k** vs. 110.5k；输出 **9.1k** vs. 10.0k；成本 **$0.0623** vs. $0.0626 | 尽管接口说明带来更高缓存输入，但因提示词缓存单价仅 10% 且有效轮次更少，总成本更低 |
| 编译延迟 | 6 个基准单页平均编译耗时 | WebWalkerQA 0.46s，WA-Verified 0.98s，DR-Bench 1.38s，WideSearch 1.62s，SealQA 2.02s，DW-Bench 2.79s | 确定性规则编译无需模型推理，端到端开销温和 |

### 关键发现
- **跨任务全面领跑且轮次大幅压缩**：Web$hell 在全部 6 个基准上均取得最高分，尤其在 WebArena-Verified 上比 HybridSBF 高出 10.1 个百分点（0.679 vs. 0.578），在 SealQA 上比最强基线 Fetch-then-Explore 高出 5.5 个百分点（0.720 vs. 0.665）；同时 Deep Research 平均轮次仅为 CLI-Anything Browser 的约三分之一（17.6 vs. 52.4）。
- **关联字段是连接「搜得到」与「点得准」的枢纽**：案例分析显示，在 WideSearch 中对象关联直接指引智能体从联赛实体跳转至赛季榜单数据，从而取得最高的黄金证据覆盖率；在导航任务中，自包含的动作对象（保留 `<label>` 和查询参数）让智能体直接调用站内搜索表单，而 HybridSBF 因面对无标签文本框只能反复点击 `load more` 直至耗尽轮次。
- **短地址体系决定长程工作区的扩展性**：当工作区累积多达 400 篇无关网页时，Fetch-then-Explore 频繁列举完整文件列表导致成本翻倍，HybridSBF 容易记错长路径而回退到全目录列举，Web$hell 的短页号与对象 ID（如 `N0000`、`A0000`）则使选择性检索的开销几乎不受噪声规模影响。
- **跨域表现更均衡**：按主题类别拆分 WebWalkerQA 后，Fetch-then-Explore 在 Education 上略占优但在 Game 上跌至 52.3%，而 Web$hell 在四个类别上均稳定保持在 63.5%–69.7% 之间。

## 亮点与洞察
- **用「接口层编译」替代「多工具拼装」**：面对搜索与浏览器的割裂，本文没有堆叠更多子智能体或双路观测，而是通过 WebContract 和确定性 WebCompiler 在底层统一数据模型。这一设计彻底消除了双表示交叉验证带来的词元浪费，也证明了良好的 Agent-Computer Interface 设计本身就能释放显著的性能红利。
- **「地址-值-关联」三元组让选择性检索不再丢失上下文**：文件系统型智能体虽然省词元，却天然容易把局部文本从页面结构中剥离。Web$hell 在对象级显式绑定行列语义、所属章节和关联动作 ID，让智能体在 `grep` 命中任意一行后即可顺藤摸瓜执行交互或跳转关联表格，巧妙化解了「省上下文」与「保可操作性」之间的矛盾。
- **只读历史快照与状态差异反馈**：交互后保留旧状态只读、为新状态分配新地址并上报文件级 diff，既满足长程研究任务回溯早期证据的需求，又给网页导航提供了明确的执行结果验证信号。这种版本化工作区思路可以直接迁移到桌面 GUI 智能体、IDE 代码智能体以及多轮数据库探索等有状态环境中。
- **超长字段外置与按范围读取**：针对真实网页中百万字符级 JSON/表格字段的工程痛点，通过 `long-values/` 外置并保留长度和地址元数据，使智能体可以按行或字符区间增量读取，是一个非常实用且易复用的上下文工程技巧。

## 局限与展望
- **高度依赖语义化 HTML 与 ARIA 标注**：WebCompiler 的确定性构造器以标准 HTML 标签和 ARIA 角色为基础，面对重度依赖 Canvas/WebGL 渲染、非标准自定义前端组件或缺少语义标签的纯视觉控件网站时，纯 DOM 规则编译可能无法提取完整可操作信息，未来需要结合视觉定位或轻量多模态补全。
- **预抓取缓存中的「高潜未读证据」仍有挖掘空间**：作者在扩展性实验中指出，当每次搜索预抓取 $k=10$ 页时，仍有 9.5% 已进入 WebCache 的黄金证据从未被智能体读取到上下文中；这说明如何结合更强的索引摘要或轻量重排来提升缓存命中率仍是值得继续研究的方向。
- **单一闭源基座模型与图化消融细节**：全文实验统一基于单一高性能模型（`gpt-5.6-luna`，高推理预算）展开，尚未验证开源或中小尺寸模型对 8 种 WebContract 原语和文件树协议的遵循能力；此外，部分关键消融（如移除关联引用、噪声注入）在正文中仅以图表展示，未附带精确数值表。

## 相关工作与启发
- **vs Fetch-then-Explore (Liu et al., 2026)**：二者都采用持久化工作区配合 `grep`/`read` 实现按需读取，但 Fetch-then-Explore 只存清洗后的纯文本，完全不支持需要操作表单和按钮的网页导航（WA-Verified 仅 0.264），且工作区变大时目录列举成本飙升；Web$hell 通过统一对象契约、动作关联和短地址体系同时在搜索与导航上全面胜出。
- **vs AgentOccam (Yang et al., 2025) / BrowserUse / CLI-Anything Browser**：这类方法围绕无障碍树（AXTree）做剪枝或 shell 化交互，擅长单页操作但观测噪声大、跨多源汇总成本高（CLI-Anything Browser 在 Deep Research 上平均需要 52.4 轮、4.03M 词元）；Web$hell 将页面按 HTML 语义编译为结构化对象树并内置预抓取缓存，在导航胜率更高的同时大幅压缩了轮次和词元开销。
- **vs WebMCP / NLWeb (Steiner et al., 2026)**：WebMCP 与 NLWeb 要求网站提供方主动封装面向智能体的专属接口，受限于生态普及度；Web$hell 则在客户端侧以零网站改造的确定性编译方式提供通用统一接口，可直接适用于任意开放网页。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从「统一网页访问接口」视角切入，将信息检索、浏览器交互与版本化文件系统缓存融为一体，问题定义精准且抽象干净。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖搜索、导航、深度研究三大类共 6 个基准，并配有前置分析、关联消融、噪声压力测试和词元构成拆解，若补充中小模型泛化测试会更完善。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑链路从前置实证分析自然推导出三项接口需求与三大核心组件，案例直观，附录协议细节翔实。
- 价值: ⭐⭐⭐⭐⭐ 确定性编译、零推理开销和低成本高效能使其具备很强的工程落地潜力，对构建通用 Web Agent Harness 具有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Web-Shepherd: Advancing PRMs for Reinforcing Web Agents](../../NeurIPS2025/llm_agent/web-shepherd_advancing_prms_for_reinforcing_web_agents.md)
- [\[ACL 2026\] MOOSE-Copilot: A Web-Based Interactive Assistant for Unified Exploratory and Fine-Grained Scientific Hypothesis Discovery](../../ACL2026/llm_agent/moose-copilot_a_web-based_interactive_assistant_for_unified_exploratory_and_fine.md)
- [\[ICML 2026\] Weasel: 通过重要性-多样性数据选择实现 Web Agent 的域外泛化](../../ICML2026/llm_agent/weasel_out-of-domain_generalization_for_web_agents_via_importance-diversity_data.md)
- [\[ICLR 2026\] Web-CogReasoner: Towards Multimodal Knowledge-Induced Cognitive Reasoning for Web Agents](../../ICLR2026/llm_agent/web-cogreasoner_towards_multimodal_knowledge-induced_cognitive_reasoning_for_web.md)
- [\[ACL 2025\] Explorer: Scaling Exploration-Driven Web Trajectory Synthesis for Multimodal Web Agents](../../ACL2025/llm_agent/explorer_scaling_exploration-driven_web_trajectory_synthesis_for_multimodal_web_.md)

</div>

<!-- RELATED:END -->
