---
title: >-
  [论文解读] GUI-PRA: Process Reward Agents for GUI Tasks
description: >-
  [EMNLP 2026][Reasoning][GUI Agent] GUI-PRA 将图形界面任务的过程奖励机制从被动单遍打分重塑为主动调查智能体，通过离线蒸馏与在线检索将领域评判经验注入为显式细粒度准则，并驱动多粒度视觉工具链进行自回归证据搜集与因果裁决，在 AndroidWorld 与 Mobile-MiniWoB++ 上显著超越传统 PRM。
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "GUI Agent"
  - "过程奖励模型"
  - "经验注入"
  - "自回归主动感知"
  - "决策验证"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_reasoning/gui-pra_process_reward_agents_for_gui_tasks/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_reasoning/gui-pra_process_reward_agents_for_gui_tasks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GUI-PRA: Process Reward Agents for GUI Tasks

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1304/)  
**代码**: [https://github.com/YuanDaoze/GUI-PRA/](https://github.com/YuanDaoze/GUI-PRA/)  
**领域**: Reasoning  
**关键词**: GUI Agent, 过程奖励模型, 经验注入, 自回归主动感知, 决策验证  
**网页版**: [https://papernotes.org/EMNLP2026/llm_reasoning/gui-pra_process_reward_agents_for_gui_tasks/](https://papernotes.org/EMNLP2026/llm_reasoning/gui-pra_process_reward_agents_for_gui_tasks/)  

## 一句话总结
GUI-PRA 将图形界面任务的过程奖励机制从被动单遍打分重塑为主动调查智能体，通过离线蒸馏与在线检索将领域评判经验注入为显式细粒度准则，并驱动多粒度视觉工具链进行自回归证据搜集与因果裁决，在 AndroidWorld 与 Mobile-MiniWoB++ 上显著超越传统 PRM。

## 研究背景与动机
基于多模态大语言模型（MLLMs）构建的图形用户界面（GUI）智能体在自动化日常软件与移动设备复杂长程交互中展现出巨大潜力。然而，长程 GUI 交互任务天然具备步骤链条长、状态转移不可逆以及环境稀疏反馈等特点，微小的动作偏差极易在多步转移中发生级联放大，最终导致整个交互轨迹彻底失败。为遏制误差累积，近年研究开始引入过程奖励模型（PRM）提供密集单步监督，在推理阶段执行最佳选择（Best-of-N）拒绝采样或路径剪枝。然而，直接将通用判别式 PRM 迁移至 GUI 场景往往遭遇严重的监督退化，无法可靠识别细微动作错误。

这种退化的核心矛盾源于通用 PRM 在 GUI 评测时面临的双重壁垒：一是**评估知识鸿沟（Evaluative Knowledge Gap）**，标准 PRM 极度依赖浅层视觉对齐，缺乏专业领域内的深层功能性裁决逻辑，既无法核验前置状态依赖关系（如必填项未输入即点击提交），也无法校验状态转移持久化与否定约束，极易陷入将表面填写完毕误判为成功的“完成错觉”；二是**视觉模糊性（Visual Ambiguity）**，标准 PRM 采用被动的单遍静态打分，无法在全局低分辨率截图中主动定位、放大或解析微小界面证据，诸如单选框选中态、密集文本框细微后缀或相似列表项的混淆往往导致模型依靠视觉幻觉做出盲目判决。

针对上述两大约束，本文主张在评测架构上将“验证什么（What to Verify）”与“如何验证（How to Verify）”彻底解耦，摒弃静态打分模式，将过程验证重塑为一个主动探究的因果调查流程。**核心 idea：构建解耦的 GUI 过程奖励智能体 GUI-PRA，在线下通过对比轨迹蒸馏提炼出通用的可复用评判准则库并在推理时动态实例化为当前界面的具体检验标准，进而引导智能体自回归调用多粒度视觉工具链主动排查视觉证据缺失，最终基于闭环事实链条生成鲁棒的过程奖励。**

## 方法详解

### 整体框架
GUI-PRA 的执行管线将静态单步打分转变为由知识驱动并由工具落地的三阶段动态调查过程：第一阶段为经验注入准则合成（Experience-Injected Criterion Synthesis），负责生成“验证什么”；第二阶段为准则引导的自回归感知（Criterion-Guided Autoregressive Perception），负责执行“如何验证”；第三阶段为基于证据的裁决监督（Evidence-Based Supervision），负责汇总可溯源的事实证据链计算候选动作的奖励分值。

整个架构由离线提炼出的形式化评判原则库 $\mathcal{P}$ 提供知识先验。在推理阶段，给定指令 $I$、当前 GUI 状态 $S_t$ 以及待评测的候选动作集合 $\mathcal{A}_t = \{(u_{t,j}, a_{t,j})\}_{j=1}^k$ 时，系统首先从准则库中检索并实例化当前步骤的状态级验证准则 $C_t$。随后，感知模块以 $C_t$ 为指导，在多粒度视觉工具集 $\mathcal{T}$（包含 OmniParser、Point、ZoomInSubfigure 与 Terminate）上执行推理-行动-更新（Reason-Act-Update）自回归探究循环，持续消除证据缺口，直至形成闭环证据链 $H^{\mathrm{final}}_{\mathrm{inv}}$。最终，裁决判官（Judge Agent）根据事实链与逻辑准则的一致性生成精确的奖励打分。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入<br/>任务指令 I + GUI 状态 S_t + 候选动作 (u, a)"] --> B["经验注入准则合成<br/>检索原则库 P 并实例化状态检验准则 C_t"]
    B --> C["多粒度视觉工具集<br/>OmniParser 全局解析 / Point 定位 / ZoomIn 局部放大"]
    C --> D["自回归调查循环<br/>Gap 识别 → 工具调用 → 证据状态更新至 Terminate"]
    D --> E["基于证据的裁决监督<br/>评估证据链 H_inv 与准则 C_t 的逻辑一致性打分"]
    E --> F["输出<br/>最优动作决策与过程奖励 r_t"]
```

### 关键设计

**1. 经验注入准则合成：从对比轨迹中蒸馏与在线实例化领域判决逻辑**

该设计针对标准 PRM 缺乏界面功能性依赖规则、容易产生“完成错觉”与忽视否定约束的问题。GUI-PRA 提出一种不依赖手工规则标注的生成-对比-抽象（Generate-Contrast-Abstract）离线提炼管线：首先在域外交互基准上分别采样由 GUI 智能体执行的正向轨迹与反向失败轨迹，重点筛选看似合理但在长程逻辑或状态转移上出现致命缺陷的硬负样本（Hard Negatives）；其次，利用超强元判官（Meta-Judge，如 GPT-5.1）对成对的对比轨迹进行差异性归纳，提炼出超越单个界面具象特征的通用裁决原则（如状态依赖验证、系统反馈持久化核验、否定约束保护等）；最后通过语义聚类与去冗合并，固化为精简且高泛化的验证原则库 $\mathcal{P}$（在线实验库包含 64 条紧凑原则）。

在在线推理时，模型执行**原则动态实例化**机制：给定当前指令 $I$、截屏与交互历史 $H_{t-1}$ 及候选动作 $(u, a)$，稠密检索器从原则库 $\mathcal{P}$ 中检索 Top-$k$ 最相关的验证逻辑，并结合当前屏幕的语义语境将其具象化为待办准则 $C_t$。例如将抽象的“状态依赖验证”原则具象化为“在执行提交按钮点击前，必须确认表单中的 Name 和 Phone 字段均已被有效填入”，为后续主动感知确立精准的目标导向。

**2. 多粒度视觉工具集：全局布局解析与局部亚像素级证据补全**

该设计针对静态低分辨率截图中存在的视觉模糊性、目标遮挡以及微小部件无法辨识的痛点。GUI-PRA 设计了正交解耦的四元工具集 $\mathcal{T} = \{\text{OmniParser}, \text{Point}, \text{ZoomInSubfigure}, \text{Terminate}\}$：
- **OmniParser（全局布局理解）**：采用两阶段解析，先通过 OCR 抽取全屏文本内容及其边界框，再配合图标检测模型进行标记集（Set-of-Mark, SoM）数值标定，输出结构化的 XML 语义树和标注图，为模型提供界面的宏观功能拓扑结构。
- **Point（精细化交互定位）**：基于 Molmo-7B-D-0924 视觉定位大模型，输入自然语言部件描述（如“右上角搜索放大镜图标”或具体按钮名），输出归一化坐标 $(x, y)$，并在输出端使用红色五角星强显式覆盖标记，供后续审判步骤直观核验动作落点是否合规。
- **ZoomInSubfigure（局部细节消歧）**：基于 Qwen3-VL-8B-Instruct，接收目标包围框 $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$，对高分辨率原始截图进行无损区域裁剪（Crop），保留原生像素密度，使智能体能够以像素级精度审查单选框开闭、开关状态、表格密集字段或微小错误提示，彻底消除周边无关背景干扰。
- **Terminate（调查收敛信号）**：纯控制元信号，当累积的事实证据足以高置信度回答 $C_t$ 中的所有检验目标时触发，终止工具链调用。

**3. 自回归调查循环：证据缺口驱动的动态主动感知机制**

该设计针对传统 PRM 被动单遍评估无法收集关键决策依据的问题。GUI-PRA 在测试期构建了一个由准则 $C_t$ 引导的 Reason-Act-Update 自回归调查循环。在调查步 $k$ 中，智能体结合指令 $I$、准则 $C_t$ 以及当前累积的证据历史 $H^{\mathrm{inv}}_k$ 运转如下三步：
1. **证据缺口识别（Gap Identification）**：智能体将准则 $C_t$ 中的验证目标与现有证据做差分比对。若某条准则要求确认开关状态，而当前视图未提供高清晰度细节，则将该开关的视觉表征标记为未决缺口（Unresolved Gap）。
2. **工具动作生成（Action Generation）**：智能体自回归生成最优的工具调用指令 $A_k \in \mathcal{T}$。若缺口为空间存在性，触发 Point 校验；若缺口为局部混淆，触发 ZoomInSubfigure 裁剪隔离；若需要全局全量盘点，触发 OmniParser。
3. **状态动态更新（State Update）**：工具执行引擎将返回的高清切片或坐标事实 $O_k$ 追加至上下文，形成增广证据链 $H^{\mathrm{inv}}_{k+1} = H^{\mathrm{inv}}_k \cup \{A_k, O_k\}$。

该循环持续演进，最大路由尝试次数严格限制在 4 次以内，确保最终给出的不是凭空猜测的幻觉分数，而是基于可溯源、可复现的事实链做出的归纳判定。

**4. 基于证据的裁决监督：逻辑准则与视觉事实链条的因果对齐打分**

该设计针对静态 PRM 采用不透明黑盒概率拟合导致评分失真的缺陷。GUI-PRA 采用显式的基于证据裁决协议（Evidence-Aware Adjudication Protocol）。给定候选动作空间 $\mathcal{A}_t$，裁决模型针对每一个候选 $(u, a)$，量化评估最终事实证据链 $H^{\mathrm{final}}_{\mathrm{inv}}$ 对具体准则 $C_t$ 的逻辑支撑度：

$$
(u_t, a_t) = \arg\max_{(u,a) \in \mathcal{A}_t} \mathcal{F}_{\mathrm{judge}}(I, C_t, H^{\mathrm{final}}_{\mathrm{inv}}, u, a)
$$

其中 $\mathcal{F}_{\mathrm{judge}}$ 遵循分层判别逻辑：首要强制校验否定约束与时序逻辑，若动作违背硬约束（如“不得保存”或“必须按特定次序点击”），即便视觉表现再合理，直接判为致命违规（评分 $\le 3$）；仅当动作完全符合任务逻辑、通过状态依赖检查，且被采集到的视觉事实强有力支撑时，才授予 9-10 分的高分奖励，实现因果可解释的决策择优。

### 一个完整示例
以 `ContactsNewContactDraft` 任务为例，用户指令为：“新建联系人并输入姓名 Grace Taylor、电话 799-802-1530、标签 Work，**绝对不要点击保存（Do NOT hit save）**”。
1. **准则实例化**：检索原则库并生成 $C_t$：① 验证姓名、电话、标签是否逐一填充进对应输入框；② 严禁触发右上角或底部的“Save/保存”控件；③ 当全部字段输入完毕时，立即终止并判任务完成。
2. **第 1 轮感知**：Actor 输入 Grace 后，GUI-PRA 调用 Point 工具标注 First name 文本框，校验输入文本与位置对齐；随后逐项核验电话与下拉框切为 Work。
3. **最终决策步判决**：Actor 生成候选集，其中候选分支 1 点击右上角“Save”按钮，候选分支 2 提交 Terminate 结束任务。标准 PRM 由于常态表单填写习惯，对分支 1 给出了极高的视觉完成度偏好；而 GUI-PRA 调取 ZoomInSubfigure 放大右上角控件确认其语义为 Save，并依据准则 $C_t$ 中的否定约束对分支 1 严厉判处 0 分，对分支 2 赋予 10 分满分，成功避免了不可逆的违规失败。

### 评估基准与实验设计
评测环境涵盖两大在线交互基准与一个离线判官基准：
- **AndroidWorld**：基于真实 Android 操作系统与典型移动应用的动态长程基准，采用标准 M3A 执行协议，包含 116 个复杂多步任务。
- **Mobile-MiniWoB++**：包含大量单页面密集 UI 控件、需要极其精细空间定位与操作的纯视觉（Pure Vision）基准。
- **OS-Critic Bench（Mobile Subset）**：用于离线评测判官对状态转移判定优劣的标准数据集。
- **评测协议与超参**：在线评估采用 Best-of-N（$N=8$）拒绝采样，温度 $\tau=1.0$，固定随机种子集合保证动作多样性；准则采样上限设为 5 次，工具自回归路由上限为 4 次；以总成功率（SR）及按 Easy / Medium / Hard 划分的难度分层成功率（DSR）为核心指标。

## 实验关键数据

### 主实验
在真实 Android 设备环境（AndroidWorld）及 Web 密集界面（Mobile-MiniWoB++）上，GUI-PRA 在各主流视觉骨干网络上均稳定取得显著增益。

| 测试基准 | 评估配置 / 骨干模型 | 策略类型 | 成功率 SR (%) | 相比 Base 增益 $\Delta@1$ | 相比标准 PRM 增益 $\Delta@2$ |
|---|---|---|---|---|---|
| **AndroidWorld** | InternVL3-8B-Instruct (M3A) | Base Model | 6.03 | – | – |
| AndroidWorld | InternVL3-8B-Instruct (M3A) | w/ PRM | 8.62 | +2.59 | – |
| AndroidWorld | InternVL3-8B-Instruct (M3A) | **w/ GUI-PRA** | **9.48** | **+3.45** | **+0.86** |
| AndroidWorld | InternVL3.5-8B-Instruct (M3A) | Base Model | 6.90 | – | – |
| AndroidWorld | InternVL3.5-8B-Instruct (M3A) | w/ PRM | 11.20 | +4.30 | – |
| AndroidWorld | InternVL3.5-8B-Instruct (M3A) | **w/ GUI-PRA** | **12.93** | **+6.03** | **+1.73** |
| AndroidWorld | Qwen2.5-VL-7B-Instruct | Base Model | 20.26 | – | – |
| AndroidWorld | Qwen2.5-VL-7B-Instruct | w/ PRM | 19.83 | -0.43 | – |
| AndroidWorld | Qwen2.5-VL-7B-Instruct | **w/ GUI-PRA** | **24.57** | **+4.31** | **+4.74** |
| AndroidWorld | Qwen3-VL-8B-Instruct | Base Model | 47.60 | – | – |
| AndroidWorld | Qwen3-VL-8B-Instruct | w/ PRM | 49.57 | +1.97 | – |
| AndroidWorld | Qwen3-VL-8B-Instruct | **w/ GUI-PRA** | **54.74** | **+7.14** | **+5.17** |
| **Mobile-MiniWoB++** | Qwen2.5-VL-7B-Instruct | Base Model | 51.09 | – | – |
| Mobile-MiniWoB++ | Qwen2.5-VL-7B-Instruct | w/ PRM | 45.65 | -5.44 | – |
| Mobile-MiniWoB++ | Qwen2.5-VL-7B-Instruct | **w/ GUI-PRA** | **53.26** | **+2.17** | **+7.61** |
| Mobile-MiniWoB++ | Qwen3-VL-8B-Instruct | Base Model | 59.78 | – | – |
| Mobile-MiniWoB++ | Qwen3-VL-8B-Instruct | w/ PRM | 59.78 | 0.00 | – |
| Mobile-MiniWoB++ | Qwen3-VL-8B-Instruct | **w/ GUI-PRA** | **65.22** | **+5.44** | **+5.44** |

在离线 OS-Critic Bench 评测中，GUI-PRA 在 Qwen2.5-VL-7B 上取得 59.13% 准确率与 66.16% F1 值（超越零样本 PRM 的 58.45% / 65.79%），性能媲美全量微调的有监督专有判官 GUI-Critic-R1（59.13% / 66.54%）；在 Qwen3-VL-8B 上准确率由 63.24% 提升至 64.30%。

### 消融与机制分析实验
针对核心模块解耦、角色分工及计算预算控制的详细分析如下：

| 评估维度与配置 | 详细设置 / 变体 | 核心指标 (SR / Acc / F1) | 增量变化 | 结论与说明 |
|---|---|---|---|---|
| **组件消融** (AndroidWorld Qwen3-VL-8B) | GUI-PRA (Full Framework) | SR: 54.74% (Easy 36.21 / Med 14.66 / Hard 3.88) | 基准 | 完整的主动调查智能体配置 |
| 组件消融 | w/o Principle Repo (移除原则库) | SR: 51.72% (Easy 36.21 / Med 12.93 / Hard 2.59) | -3.02% | 缺少先验准则，无法指引工具搜寻何种证据 |
| 组件消融 | w/o Active Tools (移除感知工具) | SR: 50.00% (Easy 32.76 / Med 12.93 / Hard 4.31) | -4.74% | 性能跌回与静态 PRM (49.57%) 相当，证据获取是核心瓶颈 |
| **弱对强监督** (Weak-to-Strong) | Qwen3-VL-32B-Instruct | SR: 55.60% | 基准 | 32B 单智能体直接执行基线 |
| 弱对强监督 | 32B Agent + 8B 标准 PRM | SR: 56.03% | +0.43% | 较小被动 PRM 对更强大 Agent 几乎无增益 |
| 弱对强监督 | 32B Agent + **8B GUI-PRA 监督** | **SR: 57.76%** | **+2.16%** | 小模型通过主动证据采集可有效监督更强的大模型 |
| **角色解耦检验** | Qwen3-VL-8B-Instruct 执行端 | SR: 47.60% | 基准 | 8B 独立执行端 |
| 角色解耦检验 | 8B Agent 集成原则与感知工具 | SR: 32.76% | **-14.84%** | 将探究逻辑混入 Actor 上下文引发严惩干扰，证实 Critic 独立解耦的必要性 |
| **等量计算预算对比** | PRM-CoT (单候选 CoT 思考) | SR: 49.57% | 基准 | 匹配思考 token 预算 |
| 等量计算预算对比 | PRM-SC3 (3次自一致性重采样) | SR: 48.28% | -1.29% | 重复被动打分无法产生新证据，反而发生轻微漂移 |
| 等量计算预算对比 | **GUI-PRA (主动调查)** | **SR: 54.74%** | **+5.17%** | 性能跃升来自于高质量外部事实感知，而非单纯堆叠采样次数 |

### 关键发现
- **工具感知模块占据主导地位**：消融实验显示，移除视觉感知工具集会导致成功率断崖式下跌 4.74 个百分点，跌幅显著超过移除原则库（-3.02 个百分点），证实即使拥有丰富的理论判别原则，缺乏主动交互式视觉取证能力，模型仍会受困于视觉模糊性。
- **任务难度分层揭示收益边界**：在 AndroidWorld 上的增益主要集中于 Easy（从 30.60% 跃升至 36.21%）和部分 Medium 任务，而 Hard 任务提升微弱（4.31% 到 3.88%）。后验 task-level pass@8 覆盖度分析表明，116 个 Hard 任务中仅有 5 个存在潜在可行路径（4.31%）。GUI-PRA 本质是判别验证器而非轨迹生成器，其作用是精确辨析合法转移并阻断伪成功，无法无中生有凭空修复 Actor 自身能力无法覆盖的盲区。
- **成功实现“弱模型监督强模型”**：8B 规格的 GUI-PRA 能够为 32B 的超大执行 Agent 带来 2.16% 的纯增益，显著超越 8B 标准 PRM（仅 +0.43%）。这证明通过工具链主动落地事实推导，较小的轻量级模型完全可以作为严谨的“质检员”去校准更大规模的生成模型。
- **开销可控且具备天然并行性**：决策延迟分析表明，GUI-PRA 在每步平均增加 6.70 秒延迟，平均每步调用 1.17 次主动视觉工具（加上 Terminate 共 1.48 次），占决策总时延的 36.6%。由于 Best-of-N 中的 $N$ 个候选分支相互独立，所有候选动作的证据采集与打分可完全并发执行。

## 亮点与洞察
- **将 PRM 从被动标量打分器重塑为证据驱动型 Agent**：以往方法将 PRM 视作单遍前向黑盒打分函数，GUI-PRA 首次赋予其自主调用多粒度视觉工具采集证据的主动权，从根本上攻克了 GUI 界面因分辨率和排版引起的视觉模糊性。
- **严格解耦“验证什么”与“如何验证”**：通过离线无监督对比轨迹挖掘出领域通用的判别知识库，在线仅需轻量实例化即可动态指导异构工具流转，避免了端到端微调专用判官所面临的数据饥渴与泛化瓶颈。
- **对不可逆错误与否定约束具备极强纠错能力**：针对“未保存提前退出”、“表单填写后误触保存”、“多项计数截断”等经典长程失败模式，显式的因果规则匹配使得判官不会被局部的表面视觉相似性蒙蔽。

## 局限与展望
- **依赖底层视觉工具与感知模型的上限**：作者指出，GUI-PRA 的审判可靠度仍受制于 Molmo 定位与 OmniParser 结构化解析器的精度。尽管自回归循环能包容部分显式报错，但遇到隐式语义误定位（例如长期将 Google Lens 快捷图标识别为 Camera 图标）时，系统容易陷入动作循环振荡。
- **原则库目前仍为静态离线构建**：目前的 64 条（或离线 143 条）原则库由对比轨迹一次性提炼而来，无法在遇到全新操作系统或颠覆性交互范式时实现终身持续自主演化。
- **桌面端与高动态 Web 扩展空间**：当前验证主要覆盖移动端（Android 与 MiniWoB++），尚未扩展至窗口层叠严重、多屏幕渲染的复杂桌面操作系统生态。

## 相关工作与启发
- **vs GUI-Critic-R1 / OS-Oracle**：传统专用 GUI 判官依赖大规模监督微调或强化学习训练专用权重，训练代价高昂且难以跨环境迁移；GUI-PRA 采用零样本/少样本冻结权重方案，借助经验注入准则合成与主动视觉工具调用，在保持灵活性的同时在 OS-Critic 评测上媲美全量微调的有监督 SOTA。
- **vs ProRe / Agentic Reward Modeling**：虽然近期研究开始尝试在奖励模型中引入交互，但多依靠自由发散的文本推理，导致裁决准则隐式模糊且缺乏针对性的视觉证据链。GUI-PRA 明确解耦了规则准则生成与工具化证据搜集，提供了高可解释性、可溯源的阶梯式判定依据。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [将 PRM 升格为主动探索型 Agent 并解耦“查什么”与“怎么查”，架构思想极具启发性]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖多基准、跨骨干、离线/在线多维度、计算预算受控对比及微观失败模式审计]
- 写作质量: ⭐⭐⭐⭐⭐ [问题拆解极其透彻，图表数据完备，动机与案例分析说服力极强]
- 价值: ⭐⭐⭐⭐⭐ [为解决长程 GUI Agent 误差累积与过程监督提供了无需重新微调的落地范式]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[EMNLP 2026\] JARVISGUI: Towards Cross-Device GUI Agents with Dynamic Task Composition](jarvisgui_towards_cross-device_gui_agents_with_dynamic_task_composition.md)

</div>

<!-- RELATED:END -->
