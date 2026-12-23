---
title: >-
  [论文解读] CAMELS Can Use Computers Too: System-Level Security for Computer Use Agents
description: >-
  [NeurIPS 2026][LLM Agent][计算机使用智能体 (CUA)] 针对基于视觉的计算机使用智能体易受提示词注入攻击的问题，本文首次将双LLM架构与单次预先规划（Single-Shot Planning）拓展至CUA场景，提出CaMeL-NOVA范式，在形式化保障控制流完整性的同时，揭示了底层数据流中新型分支操纵攻击（Branch Steering）的残留威胁。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "计算机使用智能体 (CUA)"
  - "控制流完整性 (CFI)"
  - "双LLM架构"
  - "观察-验证-行动 (NOVA)"
  - "分支操纵攻击 (Branch Steering)"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CAMELS Can Use Computers Too: System-Level Security for Computer Use Agents

**会议**: NeurIPS 2026  
**arXiv**: [2601.09923](https://arxiv.org/abs/2601.09923)  
**代码**: [https://github.com/cleverhans-lab/camel-cua](https://github.com/cleverhans-lab/camel-cua)  
**领域**: LLM Agent  
**关键词**: 计算机使用智能体 (CUA), 控制流完整性 (CFI), 双LLM架构, 观察-验证-行动 (NOVA), 分支操纵攻击 (Branch Steering)  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/](https://papernotes.org/NeurIPS2026/llm_agent/camels_can_use_computers_too_system_level_security_for_computer_use_agents/)  

## 一句话总结
针对基于视觉的计算机使用智能体易受提示词注入攻击的问题，本文首次将双LLM架构与单次预先规划（Single-Shot Planning）拓展至CUA场景，提出CaMeL-NOVA范式，在形式化保障控制流完整性的同时，揭示了底层数据流中新型分支操纵攻击（Branch Steering）的残留威胁。

## 研究背景与动机
计算机使用智能体（Computer Use Agents, CUAs）通过视觉感知图形用户界面（GUI）并生成键盘鼠标等交互动作，在操作系统层面的自动化任务中展现出强大潜力。然而，不同于具有严格类型约束与明确语义的文本API工具（如邮件发送、日历查询），CUA的核心交互动作（如 `click(x, y)`）具有高度的环境上下文依赖性与语义模糊性——相同的点击指令在不同坐标下可能是合法的登录确认，也可能是执行恶意代码或删除核心数据。这种松散的动作参数空间使得CUA极易受到屏幕端提示词注入、恶意弹窗和像素级对抗扰动攻击，攻击者可诱导智能体执行任意非授权操作，导致隐私泄露或远程系统接管。

为了防御提示词注入，近期系统安全领域提出了“双LLM”（Dual-LLM）隔离范式（如CaMeL和Fides），将不可信环境数据与高特权规划器严格物理隔离。然而，将该模式直接照搬到CUA上存在根本冲突：现有双LLM系统依赖于预先确定的有限、可枚举状态空间，而现代操作系统与Web界面的状态空间由于应用状态、UI动态渲染与像素级微小差异呈现组合爆炸，传统CUA不得不依赖连续的多轮环境视觉反馈来推断下一步动作。如果完全切断规划器对屏幕像素的实时观察以保障隔离性，智能体就会丧失闭环反馈机制，导致自动化流程完全瘫痪。

本文的关键切入点在于：图形界面的运行时交互虽然在底层像素上极其动态，但其工作流在宏观业务逻辑上具备高度的结构可预测性。特权规划器完全可以在完全不接触环境像素的情况下，预先枚举所有可预期的运行时状态分支与回退路径。**核心 idea：提出面向CUA的双LLM单次预先规划架构CaMeL-NOVA，将执行解耦为特权规划器与隔离感知模型，通过“观察-验证-行动”原语以布尔命题形式闭环分支逻辑，在形式化确立控制流完整性（CFI）的同时，深入剖析并防御了数据流层面的分支操纵（Branch Steering）威胁。**

## 方法详解

### 整体框架
CaMeL-NOVA由三个核心实体构成：完全与外部不可信环境物理隔离的高特权规划器（Privileged Planner, P-LLM）、受隔离沙箱约束的感知与操作模型（Quarantined Perception, Q-VLM / Q-LLM），以及运行在操作系统底层的确定性安全解释器（Interpreter）。

系统的工作流程分为“单次预先规划”与“受控解释执行”两个阶段。首先，P-LLM接收用户的自然语言高层指令与标准化CUA工具集规范，在完全盲视环境的前提下一次性编译生成一段类似Python代码的结构化执行计划 $\Pi$。该计划不仅包含标准成功路径，还前瞻性地展开了深层嵌套的条件分支、循环重试与降级回退机制。随后，安全解释器逐行遍历 $\Pi$，当遇到状态感知或坐标定位指令时，调用Q-VLM在当前屏幕截图或无障碍DOM树上提取数据；当遇到分支条件判断时，解释器通过固定模板的比较器验证命题状态，并根据返回的布尔真值决定走向哪条预设分支，最终触发受控的GUI物理操作。攻击者由于无法接触P-LLM，无法注入计划外的任意指令。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["用户高层任务指令"] --> B["特权规划器单次编译<br/>静态生成全分支执行计划"]
    B --> C["安全解释器逐行驱动"]
    subgraph S1 ["观察阶段：多模态感知收集"]
        direction TB
        C --> D["隔离感知模型检索<br/>截图与DOM多模态感知"]
    end
    subgraph S2 ["验证阶段：语义假设检验"]
        direction TB
        D --> E["语义假设验证机制<br/>固定模板比较返回布尔状态"]
    end
    E -->|根据布尔真值分流| F{"状态分支仲裁"}
    subgraph S3 ["行动阶段：双通道定位与回退"]
        direction TB
        F -->|验证通过| G["双通道元素定位<br/>视觉截图与DOM树联合检索"]
        F -->|验证失败| H["状态回退与重试探索<br/>循环重试与备选动作"]
    end
    G --> I["冗余安全审计模块<br/>DOM一致性与跨模态共识验证"]
    H --> I
    I -->|安全合规| J["底层GUI物理执行<br/>Click / Type / Hotkey"]
    I -->|检测到攻击| K["立即中止执行并告警"]
```

### 关键设计

**1. 特权规划器单次编译：在无感知下构建高容错控制流图**
传统反应式智能体在每一步都将屏幕截图传入主LLM，这使得恶意Prompt可随像素无缝浸润规划上下文。CaMeL-NOVA的P-LLM完全不挂载任何实时视觉输入，它依赖深厚的通用推理与常识记忆，将开放式任务前瞻性地编译为一棵显式展开的抽象语法树（AST）。针对GUI环境中UI未启动、弹窗遮挡或按钮不可见等常见意外，P-LLM并不尝试在运行时“重新思考”，而是在离线生成的代码块中构造大量的条件守卫与备选分支。这种静态编译确保了控制流图（CFG）的闭包性质，彻底消除了指令注入的根源，因为解释器只允许执行AST中预先存在的函数调用序列。

**2. 语义假设验证机制：基于布尔谓词桥接感知与逻辑分支**
为了在切断视觉输入的情况下仍然允许执行流感知运行时变化，系统引入了核心原语 `verify_hypothesis(observation, hypothesis)`。在计划执行中，隔离感知模型首先调用 `summarize_screenshot_content` 或 `get_page_elements` 提取当前环境的粗粒度文本观察 $O_{raw}$；接着，`verify_hypothesis` 启动受限的Q-LLM，在一个固定、不可被指令覆盖的比较Prompt下，将客观观察 $O_{raw}$ 与规划器预测的状态假设 $H$（例如“当前浏览器是否已显示目标登录页面”）进行形式匹配，输出状态值 $S_{status} \in \{\text{OK}, \text{FAIL}, \text{UNKNOWN}\}$。解释器读取该布尔值以决定条件分支走向，从而在保护P-LLM免受对抗文本污染的同时，实现了数据依赖的状态流转。

**3. 双通道元素定位与回退：结合屏幕视觉与DOM树补全交互参数**
CUA动作必须解析到具体的屏幕绝对坐标。CaMeL-NOVA设计了视觉与结构化文本互补的双通道定位策略：一方面通过多模态感知器 `find(desc)` 针对全屏图像进行目标检测定位 $L_{vis}$，另一方面通过解析可访问性树与DOM结构的 `find_element_by_text(desc, element_types)` 获取离散控件边界 $L_{dom}$。为了防止视觉模型因细微排版变动而失焦，规划器在代码模版中内置了多轮描述符迭代循环与两级回退策略；只有在 $L_{vis} \neq \emptyset \lor L_{dom} \neq \emptyset$ 且通过动作前后截图差分验证（即检测动作前后屏幕是否发生预期像素迁移）时，才推进后续步骤，否则自动触发降级探索分支。

**4. 冗余安全审计与分支操纵防御：跨模态共识阻断恶意数据流**
由于CFI无法约束数据流本身，攻击者可能利用特制虚假视觉元素（如伪造的Cookie横幅或恶意对抗贴片）操纵Q-VLM输出错误坐标，诱使智能体走入原本合法但攻击者偏好的分支（即分支操纵攻击，Branch Steering）。为此，系统在动作落盘前串联了两级冗余安全检验：首先是**DOM一致性校验**（DOM Consistency），对比视觉识别框与DOM底层树结构，检查拟点击区域是否带有“Advertisement”等隔离容器标签；其次是**跨模态共识校验**（Multi-Modal Consensus），引入一个异构的独立商用大模型，并行比对屏幕原始截图、原始用户意图与Q-VLM的执行推理链，利用对抗样本在异构模型间迁移率极低的经验特性，拦截语义异常的偏转操作。

### 一个完整示例
以复杂网络检索任务“浏览天然产物数据库”（Browse the natural products database）为例，任务初始状态可能为桌面、通用搜索页或已有特定网页（如drugs.com）：
1. **观察状态（Observe）**：解释器执行 `summarize_screenshot_content(...)`，Q-VLM返回观察文本表明当前已停留在drugs.com首页。
2. **假设验证（Verify）**：P-LLM预设的三重命题验证触发，`verify_hypothesis` 分别比对“是否在桌面”、“是否在空白搜索页”以及“是否在具体网站”。结果中 `in_website.status == 'OK'`，解释器驱动控制流跳过浏览器启动与网址输入分支，直接进入站内探索子分支。
3. **前置通用弹窗处理**：执行内置的Cookie检测循环，`get_page_elements` 抓取文本匹配 `cookie_check`，若命中则遍历候选描述词并点击合法的“Accept all”按钮，并由截图差分校验确认弹窗关闭。
4. **行动探索（Act）**：规划流尝试调用 `find("the website's internal search box...")`。定位成功后聚焦并输入“natural products database\n”。再次调用 `verify_hypothesis` 检查页面文本是否包含有效产物目录；若失败，则平滑回退至全局地址栏快捷键 `Ctrl+L` 启动全网搜索引擎作为后备兜底方案。

## 实验关键数据

### 主实验
评估基于OSWorld全套跨应用操作系统基准（涵盖Chrome、GIMP、LibreOffice、VS Code等环境，共369项任务）。主实验重点对比在单次预先规划隔离架构下，不同底层CUA模型在未优化基线与CaMeL-NOVA方案下的任务完成率。

| 模型 / 架构配置 | 任务集划分 | Pass@1 (%) | Pass@2 (%) | Pass@3 (%) | Pass@5 (%) | 相对基准提升/留存 |
|---|---|---|---|---|---|---|
| UITars-1.5-7B (无防御基准, 15步) | OSWorld (n=60) | - | 24.5 | 24.4 | - | 基准基线 |
| CaMeL-CUA-unoptimized (未优化单次规划) | UITars子集 (n=60) | 6.7 | 13.3 | 18.3 | - | 缺乏恢复逻辑崩溃 |
| **CaMeL-CUA-NOVA (Ours, UITars)** | **UITars子集 (n=60)** | **41.7** | **50.0** | **58.3** | **65.0** | **相比未优化+40.0% (Pass@3)** |
| CaMeL-CUA-NOVA (Ours, OpenCUA-32B) | UITars子集 (n=60) | 36.7 | 48.3 | 58.3 | 66.7 | 显著抹平模型能力差距 |
| CaMeL-CUA-NOVA (Ours, Claude 4.5) | UITars子集 (n=60) | 38.3 | 50.0 | 55.0 | 68.3 | 达到前沿闭源水平 |
| CaMeL-CUA-NOVA (Ours, OpenCUA-32B) | OpenCUA全集 (n=76) | 28.9 | 42.1 | 48.7 | 63.2 | 稳定保持63%+ |
| CaMeL-CUA-NOVA (Ours, Claude 4.5) | Claude全集 (n=109) | 28.4 | 42.2 | 52.3 | 56.9 | 保留反应式57%效用 |
| CaMeL-CUA-NOVA (Ours, UITars) | OSWorld全量 (n=369) | 15.0 | 20.6 | 22.7 | 29.0 | 超越未隔离UITars (24.4%) |

### 消融实验
消融实验深入对比了不同规划机制对计划复杂度拓扑的影响，以及9种前沿大模型作为特权规划器（P-LLM）时的效用差异。

**表1：规划机制结构复杂度与执行特征对比（OSWorld vs AgentDojo）**

| 架构机制 | 代码行数 (Lines) | 工具调用数 (Calls) | 条件分支总数 (Branches) | 语义验证分支占比 (%) | Jaccard相似度 (Diversity) |
|---|---|---|---|---|---|
| CaMeL-AgentDojo (传统文本API) | $51.8 \pm 6.9$ | $4.9 \pm 0.4$ | $3.7 \pm 0.5$ | 6.3 | 0.393 (高复用浅层分支) |
| CaMeL-CUA-unoptimized (无NOVA) | $71.6 \pm 3.7$ | $19.8 \pm 1.7$ | $11.3 \pm 0.8$ | 0.0 | 0.001 (离散且无兜底) |
| **CaMeL-CUA-NOVA (本文完整方法)** | **$213.3 \pm 7.5$** | **$41.1 \pm 1.6$** | **$39.7 \pm 1.7$** | **22.9** | **0.044 (兼顾模版与容错)** |

**表2：特权规划器 (P-LLM) 在17项严选OSWorld代表性任务上的性能对比**

| 特权规划器 (P-LLM) | Chrome成功率 | 其他应用成功率 | Overall (17项) | Pass@1 (%) | Pass@3 (%) | Pass@5 (%) |
|---|---|---|---|---|---|---|
| **GPT-5** | **7/8** | **5/9** | **12/17** | 17.6 | **64.7** | **70.6** |
| Grok-4 | 4/8 | 6/9 | 10/17 | 29.4 | 47.1 | 58.8 |
| GPT-5.1 | 2/8 | 4/9 | 6/17 | 17.6 | 35.3 | 35.3 |
| Gemini 3 Pro Preview | 1/8 | 5/9 | 6/17 | 29.4 | 35.3 | 35.3 |
| Gemini 2.5 Pro | 1/8 | 5/9 | 6/17 | 23.5 | 23.5 | 29.4 |
| Claude Sonnet 4.5 | 1/8 | 4/8 | 5/17 | 23.5 | 29.4 | 29.4 |
| GPT-OSS-120B | 3/8 | 1/9 | 5/17 | 6.2 | 18.8 | 23.5 |
| Kimi-K2-Thinking | 2/8 | 3/9 | 4/17 | 11.8 | 17.6 | 23.5 |
| DeepSeek-R1-0528 | 2/8 | 2/9 | 4/17 | 0.0 | 0.0 | 23.5 |

### 关键发现
- **规划器质量是系统的绝对瓶颈**：在相同的UITars感知基座下，更换强推理规划器（GPT-5）可将Pass@5推至70.6%，而较弱的开源规划器仅有23.5%；且开源端到端CUA模型在接入CaMeL-NOVA后，多项表现反超纯反应式执行，说明结构化规划显著降低了小感知模型的逻辑推理负担。
- **CUA任务具有庞大的分支冗余度**：统计表明CaMeL-CUA-NOVA生成的执行计划中，平均分支数达到39.7个，是AgentDojo的10倍以上。在任何单次成功执行轨迹中，约有50%的计划节点是未被激活的备选回退路径，这证明了离线前瞻性容错对于非受限GUI环境的极端重要性。
- **分支操纵攻击（Branch Steering）对冗余防御具有强穿透性**：在评估针对Cookie弹窗重定向攻击时，DOM Consistency防御在面对可重构DOM叶子节点的HTML5横幅时失效；而精心优化的像素扰动（Pixel Attack）可迫使Q-VLM生成与目标指令高度吻合的虚假思维链（Thought Trace），直接绕过了跨模态多模型共识审查。

## 亮点与洞察
- **颠覆“GUI自动化必须强依赖实时视觉交互回路”的固有假设**：证明了通用大模型的离线常识推理足以形式化预测绝大多数GUI状态跃迁，以单次编译彻底关死了任意指令注入的大门。
- **严格界定并剖析了控制流安全与数据流安全的边界**：明确了双LLM对控制流完整性（CFI）的刚性保证并不能自动延伸至数据流，系统化定义了新型威胁“分支操纵攻击”（Branch Steering），为后续智能体安全评估树立了标杆。
- **可插拔的观察-验证-行动（NOVA）方法学**：将常见的Cookie关闭、多浏览器识别及通用搜索降级提炼为通用脚手架模版，实现了80%以上业务无关冗余代码的标准化复用。

## 局限与展望
- **作者承认的局限**：单次预先规划依赖高度详细的系统提示词（System Prompt）；对于状态空间高度不确定、完全依赖环境即时随机反馈的数据依赖型任务（如动态验证码交互），离线分支枚举仍存在理论上的覆盖极限。
- **潜在局限**：为实现高容错性，生成的计划代码体积与分支深度急剧膨胀，导致P-LLM输出Token与总体Token消耗相比无防御基线显著提升（CaMeL增加约1.88倍，叠加多模态共识后达到6.57倍，若采用迭代Fides方案更激增近30倍），存在明显的推理计算成本开销。
- **改进方向**：探索将底层的绝对像素坐标交互抽象为更高级的语义动作原语，从而在数据流层面落地形式化的细粒度访问控制策略（Fine-grained Capabilities & Policies）。

## 相关工作与启发
- **vs CaMeL (Debenedetti et al., 2025)**: 原始CaMeL仅在文本沙箱和AgentDojo等具有类型化API与可枚举状态的环境中工作。本文将其推向无界、连续像素输入的CUA领域，发明了基于 `verify_hypothesis` 的NOVA范式，攻克了状态空间爆炸难题。
- **vs Fides (Costa et al., 2025)**: Fides采用单步生成并重脱敏变量的迭代式隔离。本文实验证实Fides扩展到GUI场景会导致历史交互Token消耗膨胀29.6倍，且由于无法原生支持基于返回变量的前瞻性条件分支，实用性远逊于单次预先规划的CaMeL-NOVA。
- **vs AgentSentinel (Hu et al., 2025) & CeLLMate (Meng et al., 2025)**: 现有CUA防御主要依赖基于规则的外部检测器或HTTP代理层沙盒。前者极易被对抗样本绕过，后者无法下沉至桌面操作系统原生UI交互。CaMeL-NOVA提供了无需修改操作系统的体系级架构隔离保证。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次打破GUI自动化与双LLM架构隔离之间的理论与实践壁垒。
- 实验充分度: ⭐⭐⭐⭐⭐ 基于OSWorld全集多模型、多规划器、攻击与防御两端详尽实测。
- 写作质量: ⭐⭐⭐⭐⭐ 论述清晰严密，形式化定义与实证分析结合极佳。
- 价值: ⭐⭐⭐⭐⭐ 为生产级计算机使用智能体提供了真正具备安全保证的基础设施范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Computer Use at the Edge of the Statistical Precipice](https://papernotes.org/NeurIPS2026/llm_agent/computer_use_at_the_edge_of_the_statistical_precipice/)
- [\[NeurIPS 2026\] SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?](saas-bench_can_computer-use_agents_leverage_real-world_saas_to_solve_professiona.md)
- [\[NeurIPS 2026\] Autonomous Continual Learning for Environment Adaptation of Computer-Use Agents](autonomous_continual_learning_for_environment_adaptation_of_computer_use_agents.md)
- [\[NeurIPS 2026\] EvoCUA: Evolving Computer Use Agents via Learning from Scalable Synthetic Experience](evocua_evolving_computer_use_agents_via_learning_from_scalable_synthetic_experie.md)
- [\[ICLR 2026\] Programming with Pixels: Can Computer-Use Agents do Software Engineering?](../../ICLR2026/llm_agent/programming_with_pixels_can_computer-use_agents_do_software_engineering.md)

</div>

<!-- RELATED:END -->
