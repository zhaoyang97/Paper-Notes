---
title: >-
  [论文解读] Context Language Models
description: >-
  [ICLR 2027][LLM Agent][上下文管理] 本文提出 Context Language Models（CLM），将语言模型的实时上下文镜像为可由模型自由编辑的文件，并结合上下文技能进化、成功门控分步 GRPO 与后缀缓存复用（SCR），在深度研究、长程代码优化与多智能体协同任务上以更低计算开销超越人工设计的上下文管理框架。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "上下文管理"
  - "长程智能体"
  - "强化学习"
  - "技能进化"
  - "后缀缓存复用"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/context_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/context_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Context Language Models

**会议**: ICLR 2027  
**arXiv**: [2609.37725](https://arxiv.org/abs/2609.37725)  
**OpenReview**: [https://openreview.net/forum?id=U1ObEVC4A7](https://openreview.net/forum?id=U1ObEVC4A7)  
**代码**: [https://github.com/facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models)  
**领域**: LLM Agent  
**关键词**: 上下文管理, 长程智能体, 强化学习, 技能进化, 后缀缓存复用  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/context_language_models/](https://papernotes.org/ICLR2027/llm_agent/context_language_models/)  

## 一句话总结
本文提出 Context Language Models（CLM），将语言模型的实时上下文镜像为可由模型自由编辑的文件，并结合上下文技能进化、成功门控分步 GRPO 与后缀缓存复用（SCR），在深度研究、长程代码优化与多智能体协同任务上以更低计算开销超越人工设计的上下文管理框架。

## 研究背景与动机
上下文是语言模型在多轮交互中维持状态与记忆的载体，但长期以来上下文管理并不属于模型自身的原生能力。主流智能体系统普遍依赖外部框架（harness）按固定规则触发压缩，例如 Codex、Cursor、Terminus2 在上下文长度触及阈值时调用预设摘要流程，或如 MEM1 在每轮强制重写状态。近期的改进（如 AutoCompact、Self-Compact、ACM、Sculptor 等）开始把压缩、卸载或检索封装为工具交给模型主动触发，但可执行的动作集合与底层策略依然被人类预先写死；Recursive Language Models（RLM）虽然把超长输入外置为 REPL 变量以支持按需读取，却仍将检索结果不断追加进只增不减的实时上下文中。

作者通过自建诊断基准 ContextBench（涵盖精确保留、原地更新、卸载检索四类合成任务，并在 32K 窗口下将上下文压力推高至 $24\times$）揭示了现有范式的核心矛盾：不同长程任务对上下文操作的需求截然不同——有时需要逐字保留关键证据，有时需要对局部状态做外科手术式原地修改，有时则必须即时将冗长日志卸载出上下文。固定摘要策略极易丢信息或产生幻觉，缺少原地编辑能力的方案面对微小状态更新只能反复重写全局，而普通代码工具虽能写盘却无法主动驱逐已在上下文中的历史消息。换言之，受限于人类先验的外部策略难以适配复杂多变的长程交互，反而成了限制模型发挥的瓶颈。

顺应 Sutton《苦涩的教训》，本文选择把上下文的控制权彻底交还给模型本身，而不是继续堆砌更复杂的外部管理规则。**核心 idea：将语言模型的实时上下文映射为可读写的普通文件，允许模型通过通用 Bash/代码接口对其做无约束编辑并即时同步到下一轮推理，从而让上下文管理从外部框架逻辑转化为可通过指令引导、技能进化与强化学习持续优化的原生模型能力。**

## 方法详解

### 整体框架
传统语言模型只能以只追加（append-only）的方式演化上下文，而 CLM 将上下文直接变成模型自身生成与维护的产物：每轮推理前，模型当前的实时上下文会被镜像到工作区文件；模型既可以直接输出新 token（默认追加），也可以调用 Bash 脚本对上下文文件做任意增删改查，修改结果会立刻同步回服务端用于下一轮生成。围绕这一机制，论文构建了完整的「运行—优化—部署」闭环：推理期通过上下文文件化支持单智能体与多智能体协同，并引入前缀复用 FLOPs 统一度量编辑带来的重预填充代价；策略优化期支持自然语言指令、文本技能进化与成功门控分步 GRPO 强化学习；服务部署期则协同设计后缀缓存复用（SCR），降低中间编辑引发的 KV cache 重算开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长程任务输入与实时上下文"] --> B["上下文文件化与多智能体扩展<br/>镜像为可写文件，Bash 自由编辑并即时同步"]
    B --> C["前缀复用 FLOPs 与上下文技能进化<br/>统一度量重预填充代价，文本进化迭代技能"]
    B --> D["成功门控效率优势的分步 GRPO<br/>在成功轨迹内部按推理 FLOPs 奖励高效率"]
    C --> E["后缀缓存复用（SCR）服务<br/>迁移未改动后缀 KV 缓存与循环状态快照"]
    D --> E
    E --> F["低开销长程推理与多智能体产出"]
```

### 关键设计

**1. 上下文文件化与多智能体扩展：解除只追加限制并统一多智能体编排**

传统自回归语言模型的上下文转移遵循只追加范式 $c_{t+1} = c_t \oplus f_\theta^{\mathrm{LM}}(c_t)$，而 CLM 将其推广为由模型完全掌控的任意映射：

$$c_{t+1} = f_\theta^{\mathrm{CLM}}(c_t)$$

实现上，系统把当前实时上下文镜像到存储空间中的一个文件，并在系统提示中告知路径。模型可以像操作普通代码文件一样用 Bash 或 Python 脚本自由编辑它——例如用正则删除无关检索结果、折叠超长工具输出、原地刷新进度看板，甚至自定义新的消息角色（如 `role=notes`）或编写可复用的辅助压缩函数（如 `compact_turns`）。每次文件修改都会自动同步为下一轮发送给推理服务器的实时上下文；若模型未改动文件，则退化为常规的默认追加，兼顾灵活性与常规缓存复用。这套抽象还能无缝扩展到多智能体场景：在工作区并存多个上下文文件即可驱动并行智能体集群（agent swarm），而动态创建或删除文件则直接对应子智能体的拉起与销毁。

**2. 前缀复用 FLOPs 与上下文技能进化：真实核算编辑开销并支持零参数策略迭代**

一旦允许模型在上下文中间做任意编辑，标准前缀缓存（prefix caching）会在首个不匹配位置失效，迫使服务端对后续所有 token 重新预填充（re-prefill）。仅靠上下文长度或删除字数衡量效率会严重失真，因此作者定义了前缀复用 FLOPs，把每轮未命中前缀后缀的预填充开销与新生成 token 的解码开销合并核算，真实反映整条轨迹的推理成本：

$$\mathrm{FLOPs}_{\mathrm{prefix\text{-}reuse}} = \mathrm{FLOPs}_{\mathrm{prefill}}(\text{unmatched context suffix}) + \mathrm{FLOPs}_{\mathrm{decode}}(\text{generated tokens})$$

由于上下文管理已成为模型原生行为，用户只需在提示词中附带一句话指令 $s$（如指定在 16K/24K/32K 处压缩、在子问题边界压缩或压缩前备份），就能零样本改变模型的管理策略，即 $c_{t+1} = f_\theta^{\mathrm{CLM}}(c_t; s)$。进一步地，论文引入类似 GEPA 的文本技能进化循环：在训练集上收集智能体轨迹，由提议模型（可以是更强的外部模型构成「辅助进化」，也可以是模型自身构成「自进化」）分析成功与失败样本并重写技能文档，再在验证集上按精度与前缀复用 FLOPs 维护帕累托前沿，从而在不更新权重的情况下持续发现更优的上下文管理流程。

**3. 成功门控效率优势的分步 GRPO：避免奖励黑客并同步提升精度与算力效率**

对于较小模型，零样本自主编辑上下文的能力仍较弱，需要通过强化学习将有效策略内化到权重中。然而上下文编辑破坏了轨迹的只追加结构，最终上下文已不再保留早期动作生成时的原始输入，因此论文采用分步 GRPO（stepwise GRPO）：为每个问题采样一组完整轨迹，保留每次上下文修改前的中间片段，再把整条轨迹的结果优势广播到其所有组成片段上，避免对编辑操作求导。

单靠任务成败奖励对上下文编辑的监督过于稀疏，而直接奖励编辑次数或删减长度又容易诱发模型乱删关键信息、甚至破坏前缀缓存。为此，论文设计了成功门控效率优势（success-gated efficiency advantage）：记轨迹 $\tau_i$ 的前缀复用 FLOPs 为 $c_i$，同一采样组 $g$ 中成功轨迹集合为 $\mathcal{G}_g^+$，其平均开销为 $\bar{c}_g$，则效率优势定义为：

$$A_i^{\mathrm{eff}} = \begin{cases} \operatorname{clip}\!\left(\dfrac{\bar{c}_g - c_i}{\bar{c}_g}, -1, 1\right), & i \in \mathcal{G}_g^+, \\ 0, & i \notin \mathcal{G}_g^+. \end{cases}$$

当组内成功轨迹少于两条时全部置零，总优势为 $A_i = A_i^{\mathrm{out}} + w_{\mathrm{eff}} A_i^{\mathrm{eff}}$。该设计只在「把题做对」的轨迹之间按实际推理 FLOPs 重新排序，既杜绝了失败轨迹靠偷懒省算力骗取正奖励，又迫使模型在保留关键信息与维护前缀缓存之间学会真正的权衡。

**4. 后缀缓存复用（Suffix Cache Reuse, SCR）：从推理引擎侧消除中间编辑的重预填充代价**

即便模型学会了克制编辑，只要修改发生在上下文中部（例如将 $[A\,B\,C]$ 中的 $B$ 替换为 $B'$），SGLang 等标准前缀缓存引擎仍只能复用 $A$，必须重算 $B'$ 与未改动的后缀 $C$。论文以补丁形式在 SGLang 中实现 SCR：新请求到达时，系统先与该会话上一轮提示做 diff，找出编辑后保留下来的未改动片段，按长度从大到小选取最多 $K$ 个片段（主实验取 $K=6$）迁入会话私有的缓存槽位，复用于全注意力层的 KV 条目并按新位置重新旋转 RoPE，从而仅对新增或改写的 $B'$ 执行预填充。

针对 Qwen3.6-27B 这类交替堆叠 48 层线性注意力与 16 层全注意力的混合架构，线性注意力层维护的是固定大小的循环状态而非逐 token 缓存，SCR 在编辑前对其循环状态做快照并直接从快照续跑，仅在全注意力层重算 $B'$ 的表示，再通过后续层输入间接传递编辑信息。限制迁移片段数 $K$ 可控制近似误差累积；此外，标准推理模型对话模板通常会剥离历史轮次的思考过程（reasoning tokens），SCR 将其同样视为上下文编辑并复用后续保留文本的缓存，因此在非 CLM 的常规推理服务中也能直接省算力。

### 损失函数 / 训练策略
强化学习实验在 3,040 条 OpenResearcher 深度研究样本上对 Qwen3.5-9B 进行 70 步 GRPO 后训练：每步采样 8 个问题、每个问题 32 条轨迹，采用截断重要性采样、系数 0.01 的低方差 KL 惩罚、过滤无奖励方差组的动态采样，学习率 $10^{-6}$、权重衰减 0.1、裁剪区间 $[0.2, 0.28]$。推理采样温度 0.7、top-$p$ 0.95，开启思考模式且单轮最多生成 4,096 token；CLM 设 28K 上下文预算（预留 2,048 token）和最多 80 轮（编辑轮次不计入上限），任务二值奖励由 GPT-5.4-nano 按 DeepSearchQA 标准打分，效率优势权重 $w_{\mathrm{eff}}=0.25$ 施加于上下文管理相关 token，并对失败工具调用和格式错误施加惩罚。训练使用 16 张 H200 更新策略、48 张 H200 生成 rollout，并在 500 条留出验证集上择优后于全部 830 题 BrowseComp-Plus 上评测。文本技能进化在 ContextBench（32K 预算）上进行：候选技能依次经过 6+12 条训练实例初筛与 102 条验证实例评估，辅助进化额外在 102 条×3 随机种子的留出测试集上做一次性验收。

## 实验关键数据

### 主实验
论文在零样本设定下跨深度研究、终端编程、数学开放优化、12 小时单仓优化与 24 小时多仓智能体集群五类长程任务全面评测 CLM，并与 Codex 风格摘要（Summary）、MEM1、Self-Compact、ACM、RLM 及专用进化框架 OpenEvolve（OE）对比。

| 任务 / 基准 | 模型与预算 | 指标 | 本文（CLM） | 最强基线 | 对比结果 |
|--------|------|------|----------|----------|------|
| BrowseComp-Plus（830 题） | Qwen3.6-27B, 32K | 准确率 / FLOPs | 59.4% | Summary | 准确率相对 +11.4%，FLOPs -21.5%（较 MEM1 -28.9%） |
| TerminalBench 2.1（89 题） | Qwen3.6-27B, 32K | 通过率 / FLOPs | 持平 Summary | Summary | 精度持平，FLOPs -29.5%（仅为基线 70%） |
| TBLite | Qwen3.6-27B, 32K | 验证器平均分 / FLOPs | 73.7% | Summary (67.0%) | +6.7 个百分点，FLOPs 仅为基线 91% |
| Math: Circle Packing (↑) | Claude 4.6 Sonnet, 32K | 最佳得分 | 2.618 / 2.636 (SA) | OE (2.541) | CLM +3.0%，CLM (SA) +3.7% |
| Math: Heilbronn (↑) | Claude 4.6 Sonnet, 32K | 最佳得分 | 0.03653 / 0.03617 (SA) | OE (0.03127) | CLM +16.8% |
| Math: Min-max/min-dist (↑) | Claude 4.6 Sonnet, 32K | 最佳得分 | 0.07758 / 0.07758 (SA) | OE-Agent (0.07724) | 高于 OE (0.07690) 与 OE-Agent |
| Math: Erdős Overlap (↓) | Claude 4.6 Sonnet, 32K | 最佳得分（越低越好） | 0.38094 / 0.38109 (SA) | OE (0.38123) | 优于 OE 与 OE-Agent (0.38167) |
| EdgeBench-10（12h, 32K） | Qwen3.6-27B | Best-of-3 / PFLOPs | 44.6 (179 PF) | Summary: 42.3 (437 PF) | 得分 +5%，FLOPs -59% |
| EdgeBench-10（12h, 32K） | Claude 4.6 Sonnet | Best-of-3 | 51.0 / 50.4 (SA) | Summary: 42.3 | 领先 +8.7 分 |
| Software World（24h, 6 仓集群） | GPT-5.6-Sol, 272K | 17 项未见下游加速比 | 同开销下更高加速比 | Summary 集群 | 相对初始版本端到端加速提升幅度高出 65% |

### 消融实验
下表汇总了在线强化学习、上下文技能进化、上下文预算/子智能体扩展以及 SCR 服务优化的关键对比结果。

| 实验维度与配置 | 评测基准与模型 | 关键指标变化 | 说明 |
|------|---------|---------|------|
| RL：Summary 基线（仅任务奖励） | BrowseComp-Plus, Qwen3.5-9B | 34.7% → 42.1%，4.01 → 2.19 PFLOPs/Q | 训后精度提升，但推理开销仍高 |
| RL：CLM（含成功门控效率优势） | BrowseComp-Plus, Qwen3.5-9B | 28.8% → 42.5%，1.52 → 1.34 PFLOPs/Q | 相对 +47.6% 精度、-12% FLOPs；比训后 Summary 高 0.4 分且省 38.8% FLOPs |
| 技能进化：Needle Retention (dev) | ContextBench, Qwen3.6-27B | 97.6% → 100.0% | Claude Fable 5.1 辅助进化 |
| 技能进化：Sudoku Sketchpad (dev) | ContextBench, Qwen3.6-27B | 45.3% → 65.8% | 原地编辑策略显著改进 |
| 技能进化：KV Store (dev / test) | ContextBench, Qwen3.6-27B | 22.3% → 83.8% (dev) / 38.3% → 74.2% (test) | 留出测试集提升 +35.9 分且成本更低 |
| 技能进化：Log Triage (dev) | ContextBench, Qwen3.6-27B | 0.0% → 100.0% | 从完全失败进化到满分 |
| 128K 预算与子智能体（EdgeBench-10） | Qwen3.6-27B, 128K | CLM(SA) 50.2 (219 PF) vs CLM 47.3 (142 PF) | 128K 下子智能体明显胜出，超越 Summary 47.8 (222 PF) |
| 推理服务：SGLang + SCR ($K=6$) | BrowseComp-Plus, Qwen3.6-27B | 准确率持平，服务端 FLOPs 降至 65.0% | 节省 35% 服务端算力；7.8% 额外复用 token 中 5.3% 来自思考块剥离、2.5% 来自上下文编辑 |

### 关键发现
- **模型能力决定零样本编辑积极性，RL 能有效补齐小模型短板**：在 TerminalBench 2.1 上，Qwen3.6-27B 平均每题编辑上下文 2.6 次，中位峰值上下文仅 17.6K；而 Qwen3.5-9B 平均仅编辑 1.4 次（半数任务从未编辑），峰值高达 30.2K，且零样本在 BrowseComp-Plus 上落后 Summary 6 个百分点。经过带效率门控的 GRPO 训练后，9B 模型反超训后 Summary 并大幅拉低 FLOPs。
- **子智能体的收益取决于上下文预算与任务形态**：在 32K 紧预算的单仓 EdgeBench-10 上，带子智能体的 CLM（44.2）与单智能体 CLM（44.6）几乎无差；但在 128K 宽预算下，CLM (SA) 升至 50.2，明显优于单智能体 CLM（47.3）与 Summary（47.8），并在 6 仓协同的 Software World 中展现显著优势。
- **单句自然语言即可可靠操控上下文策略**：在 BrowseComp-Plus 上仅追加一句话指令，Claude 4.6 Sonnet 就能把首次压缩时机精准对齐到 16K/24K/32K 阈值、在四连问的语义边界触发压缩，或将编辑前自动备份上下文的比例大幅拉高，无需改动任何框架代码。
- **现有模型缺乏精确的上下文长度感知**：附录 G 的探针实验表明，模型在长上下文下倾向于输出固定的分桶估计值（如 6.2K、9.8K、10.4K），其中 Claude 4.6 Sonnet 偏低估、GPT-5.4 校准最好；在上下文中插入距当前位置较近的 token 计数提示能大幅降低估计误差。
- **混合架构前缀缓存仍有工程优化空间**：分析 SCR 残余重预填充发现，未改动后缀的冗余计算已基本消除，剩余重算主要源于 SGLang 仅在请求边界保存线性注意力循环状态，导致分支点无法就近命中前缀缓存。

## 亮点与洞察
- **用最极简的「文件」抽象打破上下文管理的设计天花板**：不预设摘要/折叠/检索原语，而是直接把实时上下文暴露为可由 Bash 读写的文件。这种极简接口不仅零样本涌现出进度看板、自定义 `role=notes`、复用压缩函数等人类未预设的策略，还顺理成章地把单智能体、子智能体与多智能体集群统一在同一文件系统范式下。
- **把「前缀缓存失效代价」直接写进评测与 RL 奖励**：以往上下文压缩工作常以 token 长度论英雄，忽视了中间编辑触发全量重预填充的隐性算力惩罚。本文提出的前缀复用 FLOPs 与成功门控效率优势，使算法优化与真实推理系统的计算瓶颈完全对齐。
- **算法与推理引擎协同设计（SCR）具有普适外溢价值**：SCR 不仅解决 CLM 中间编辑的 KV 缓存失效问题，还意外发现其 7.8% 额外复用 token 中有 5.3 个百分点来自推理模型对话模板剥离历史思考块（reasoning tokens），意味着该补丁可直接迁移到所有推理型 LLM 的常规多轮对话服务中。

## 局限与展望
- **可编辑上下文引入新的安全攻击面**：作者明确指出，赋予模型实时改写上下文的权限后，提示词注入或模型自生成的未授权指令可能被持久化写入后续轮次（类似近期在摘要压缩中观察到的自注入现象），未来亟需构建兼顾灵活性与完整性的防护机制。
- **仍依赖外部预算提醒与回滚兜底**：由于当前模型在长上下文下的长度感知能力有限，CLM 在部分实验中仍需系统在距上限 2,048 token 时注入编辑提醒，并在超限时执行最多 6~50 次单轮回滚；未来可将长度感知直接纳入预训练或后训练目标。
- **小模型零样本收益有限且 SCR 存在近似与混合架构瓶颈**：较小模型在未经 RL 训练时往往不敢或不善编辑上下文；同时 SCR 复用了旧上下文下计算的 KV 状态与线性注意力快照，属于有损近似，且当前 SGLang 对混合模型循环状态检查点粒度过粗，限制了进一步提速。
- **从「外部框架」到「蒸馏内化」的演进方向**：未来可将各类成熟人工框架（harness）的操作视为过程记忆，先翻译为 CLM 技能再通过大规模 RL 蒸馏进模型权重，实现更通用的上下文管理基座。

## 相关工作与启发
- **vs Codex / Cursor / MEM1（框架调度式上下文管理）**：它们由外部框架在固定长度阈值或每轮按预设流程压缩历史；本文则将何时编辑、如何编辑全部交给模型通过代码自主决定，在深度研究与 12~24 小时优化任务上同时获得更高精度与更低 FLOPs。
- **vs AutoCompact / Self-Compact / ACM / Sculptor（受限动作空间管理）**：这些工作允许模型主动调用预定义的压缩、卸载、检索或片段隐藏工具，但操作原语仍被接口锁死；本文通过上下文文件化提供图灵完备的编辑空间，允许模型现场发明新格式与复用脚本。
- **vs Recursive Language Models（RLM）**：RLM 把超长输入外置为 REPL 变量以控制「如何读入」，但实时上下文仍是只增不减的只读历史；本文让实时上下文自身可读写，二者天然互补（RLM 管大输入按需读取，CLM 管实时工作记忆的整理与驱逐）。
- **vs CacheBlend / EPIC / PIE / Memento（非前缀 KV 缓存复用）**：前人多面向 RAG 文档块拼接、代码编辑补全或推理块驱逐；本文将后缀迁移与循环状态快照集成进 SGLang，专门服务于智能体驱动的动态上下文编辑，并首次扩展到全注意力与线性注意力交错的混合架构。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将实时上下文抽象为可写文件，并打通技能进化、成功门控分步 GRPO 与 SCR 服务优化，范式简洁而极具突破性。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖诊断基准、深度研究、终端编程、数学开放优化、12h/24h 软件工程及 RL/系统级实测，规模与严谨度俱佳。
- 写作质量: ⭐⭐⭐⭐⭐ 动机层层递进，形式化定义、定性涌现案例与附录工程细节（FLOPs 公式、SCR 混合层实现、长度感知探针）交代得非常透彻。
- 价值: ⭐⭐⭐⭐⭐ 对长程智能体架构设计与推理引擎协同优化都有直接落地意义，开源实现与 SCR 思路具备很高的复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](../../ICLR2026/llm_agent/agentic_context_engineering_evolving_contexts_for_self-improving_language_models.md)
- [\[ICLR 2027\] From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls](from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func.md)
- [\[ICLR 2027\] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents](pack_light_carryon_building_object-oriented_context_for_long-horizon_agents.md)
- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)
- [\[ICLR 2027\] Agent-Reflex: Teaching Language Agents to Act Reflectively](agent-reflex_teaching_language_agents_to_act_reflectively.md)

</div>

<!-- RELATED:END -->
