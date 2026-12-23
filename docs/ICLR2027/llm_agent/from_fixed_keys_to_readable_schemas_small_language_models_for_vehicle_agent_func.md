---
title: >-
  [论文解读] From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls
description: >-
  [ICLR 2027][LLM Agent][函数调用] 本文构建了基于 Android Automotive API 的 79 函数车载单轮函数调用基准（9,822 条样本），并在 270M–1.7B 小语言模型上系统对比了 Functional Token（FT）与 Schema-in-Prompt（SIP）两种函数界面表示，证明在函数集动态变化时决定泛化与拒答能力的是表示方式而非单纯模型规模——SIP 在未见函数上最高达 84.1% 准确率（FT 结构性为 0%）且可用性感知拒答率高达 98.4%，但代价是未缓存前缀时 26–98 倍的首调用延迟。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "函数调用"
  - "小语言模型"
  - "车载智能体"
  - "提示学习"
  - "Functional Token"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls

**会议**: ICLR 2027  
**arXiv**: [2609.09476](https://arxiv.org/abs/2609.09476)  
**OpenReview**: [https://openreview.net/forum?id=rsy4r7SUT9](https://openreview.net/forum?id=rsy4r7SUT9)  
**领域**: LLM Agent  
**关键词**: 函数调用, 小语言模型, 车载智能体, Schema-in-Prompt, Functional Token  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/](https://papernotes.org/ICLR2027/llm_agent/from_fixed_keys_to_readable_schemas_small_language_models_for_vehicle_agent_func/)  

## 一句话总结
本文构建了基于 Android Automotive API 的 79 函数车载单轮函数调用基准（9,822 条样本），并在 270M–1.7B 小语言模型上系统对比了 Functional Token（FT）与 Schema-in-Prompt（SIP）两种函数界面表示，证明在函数集动态变化时决定泛化与拒答能力的是表示方式而非单纯模型规模——SIP 在未见函数上最高达 84.1% 准确率（FT 结构性为 0%）且可用性感知拒答率高达 98.4%，但代价是未缓存前缀时 26–98 倍的首调用延迟。

## 研究背景与动机
车载语音助手需要将驾驶员的自然语言指令准确映射为带合法参数的车辆控制函数调用，或在功能不可用时可靠拒答。与普通文本生成不同，车载函数调用的误触发可能直接驱动车窗、座椅、空调等物理硬件；同时，不同车型、配置、年款和 OTA 软件更新都会改变当前车辆实际可用的「函数界面（Function Surface）」。受限于车端算力、内存、交互延迟以及离线可用性要求，依赖云端大模型并不可行，端侧小语言模型（SLM）成为自然选择。

然而，端侧 SLM 面临一个核心设计抉择：应该以何种方式向小模型呈现当前可用的函数集合？代表性的两种路线各具短板：以 Octopus v2、ToolkenGPT 及既有车载剪枝模型为代表的 Functional Token（FT）方案为每个支持的函数分配专属词表 token，推理极其紧凑，但输出空间被写死在训练期见过的函数集合内，每次新增功能都必须扩充词表并重新训练；以 xLAM、Hammer 为代表的 Schema-in-Prompt（SIP）方案在推理时把当前可用函数的结构化 schema 直接拼入上下文，使模型能够动态理解并调用未见函数，却显著拉长输入序列并抬高推理延迟。更棘手的是，既有车载函数调用研究多基于私有小规模函数集（如仅 8 个函数），缺乏覆盖函数集演化与可用性拒答的公开基准，导致学界难以判断模型规模与界面表示各自扮演什么角色。

本文的切入角度是把「函数界面如何表示」与「模型参数规模」解耦，在统一、外部规范化的真实车载 API 基准与严格对齐的微调配置下，同时考察已见函数、未见函数、超范围拒答以及端侧推理开销。**核心 idea：通过从 Android Automotive 规范构建带函数级留出与动态可用集的基准，并在 270M–1.7B SLM 上对 FT 与 SIP 进行受控对比与输出支集理论刻画，揭示决定车载 SLM 泛化与安全拒答上限的关键在于函数界面表示而非单纯扩大参数量。**

## 方法详解

### 整体框架
本文并非提出某种新的模型结构，而是建立了一套涵盖「基准构建 → 理论刻画 → 受控微调对比 → 端侧代理测速」的完整研究与评测框架。首先从 Android Automotive OS 的 `VehiclePropertyIds` 规范抽取 79 个可控车辆属性作为固定函数界面，通过「先采样并校验结构化调用、再生成自然语言指令」的流程构建含 Seen、Unseen 与 Out-of-Scope 三类划分的基准；随后从任务级输出支集与序列长度复杂度角度形式化对比 FT 与 SIP；最后在 4 个 270M–1.7B SLM 上用相同训练集和配方分别微调 FT 与 SIP，在统一解析标准下评估准确率、误执行、误触发以及 llama.cpp 量化代理环境的延迟与内存开销。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Android Automotive<br/>VehiclePropertyIds 规范"] --> B["标签优先基准构建与质量控制<br/>79 个可控函数 → 9,822 条样本"]
    B --> C["函数级留出与动态可用集划分<br/>Seen 56 / Unseen 18 / OOS 5"]
    C --> D["任务级输出支集与推理开销建模<br/>FT 固定支集 vs SIP 动态 schema"]
    D --> E["受控双表示微调与端侧代理评测<br/>4 款 SLM × 3 种子 + Q4_K_M 测速"]
    E --> F["精度 / 误执行 / 拒答 / 延迟权衡结论"]
```

### 关键设计

**1. 标签优先基准构建与质量控制：确保目标调用绝对合法并剥离语言噪声**

合成函数调用数据集最常见的问题是「先写自然语言再让 LLM 反推标签」，容易产生非法参数或与真实车辆规范脱节的虚构接口。本文直接从 Android Automotive `VehiclePropertyIds` 过滤掉只读状态属性，保留 79 个可控属性并转为带严格类型、数值范围、单位、布尔/枚举值与座舱区域（如驾驶座、后窗）约束的函数 schema。构建调用样本时，先随机采样函数与合法参数并通过程序校验器确认完全符合规范，再交由 `Llama-3.3-70B-Instruct` 按多样化口语风格改写为驾驶员请求，最后去重归一化，从根源上保证目标调用 100% 合法。

为防止自然语言请求直接暴露函数标识符导致评测虚高（即 Target Leakage），作者先做确定性标识符泄露检测并对触发样本重生成或剔除，再使用异构模型家族的 `Mistral-Small-3.2-24B-Instruct` 进行独立语义筛查（仅作诊断，不盲目自动删样本），最后人工抽检覆盖 42 个分层的 217 条 Verified Slice 样本，测得忠实度 100.0%、无歧义率 99.1%。最终评测前再执行一次泄露过滤，得到 545 条 Seen、2,136 条 Unseen 和 533 条 Out-of-Scope 的最终计分集。

**2. 函数级留出与动态可用集划分：模拟 OTA 新增功能与配置差异下的真实拒答**

若仅从同一控制族里留出单个函数（例如训练含座椅前后移动、测试留出座椅高度），模型可能靠表面近义词投机取巧。本文按**完整控制族**将 18 个 Unseen 函数划分出来，覆盖 8 个独立功能族（座椅腰托、后视镜调节、除霜、车窗儿童锁、雾灯、EV 充电、巡航控制、方向盘加热），并涵盖布尔、步进、有界数值、带单位数值和枚举全部参数类型。训练期间这些 Unseen 函数绝不作为正确标签出现，但它们的 schema 会作为非目标候选项混入训练样本的可用集（每条样本提供 4–24 个函数，中位数 14 个），既让 SIP 学会通读候选 schema，又消除「靠唯一陌生 schema 排除法猜答案」的捷径。

针对需要拒答的 Out-of-Scope 请求，基准显式拆成两类：全局无对应功能的请求（1,156 条，且同一底层需求的全部改写划入同一分区以防模板泄露），以及**车辆规范中存在但从当前样本可用集中刻意移除的函数**（999 条）。后者让几乎相同的句子（如「锁上后备箱」）在函数可用时必须执行、在函数缺失时必须拒答，直接检验模型是否真正依据当前函数界面做决策。

**3. 任务级输出支集与推理开销建模：从理论上解释泛化鸿沟与延迟代价**

令 $T \subseteq \mathcal{F}$ 表示训练期分配了专属词表 token 的已见函数集合，$O_i \subseteq \mathcal{F}$ 表示样本 $i$ 当前提供的函数集合，$\bot$ 表示拒答。在任务级解码后，FT 与 SIP 的合法输出支集存在本质差异：

$$\mathcal{Y}_{\mathrm{FT}} = T \cup \{\bot\}, \qquad \mathcal{Y}_{\mathrm{SIP},i} = O_i \cup \{\bot\}$$

由于未见函数 $f_u \notin T$ 根本不在 $\mathcal{Y}_{\mathrm{FT}}$ 内，FT 在结构上必然满足 $p_{\mathrm{FT}}(f_u \mid x_i) = 0$，因此未见函数准确率为 0 是表示本身的必然结果，即便增加更多训练样本也无法改变支集。相反，SIP 将合法输出动态绑定到当前上下文里的序列化 schema $\mathcal{S}(O_i)$，通过学习请求文本与 schema 描述之间的共享匹配关系 $s_\theta(x, f) = \phi_\theta(x)^\top \psi_\theta(S(f))$ 及拒答阈值 $\gamma_\theta(x, O)$，在测试时只要将 $S(f_u)$ 放入 $O_i$ 就能泛化到新函数；同时因为显式观测 $O_i$，SIP 能在 $\mathcal{C}(x_i) \cap O_i = \varnothing$ 时做出可用性感知拒答，而标准 FT 输入中不暴露 $O_i$，遇到「训练过但当前不可用」的函数时极易误触发。

代价同样可直接量化：FT 输入长度仅为 $L_{\mathrm{FT},i} = |x_i| + c_{\mathrm{FT}}$，而 SIP 需额外编码全部候选 schema，序列长度增至 $L_{\mathrm{SIP},i} = |x_i| + |\mathcal{S}(O_i)| + c_{\mathrm{SIP}}$。在稠密自注意力 Transformer 中，预填充（prefill）注意力计算随序列长度呈 $\mathcal{O}(L_{\mathrm{SIP},i}^2)$ 增长，KV 缓存随长度线性增长，从而带来显著的首调用延迟开销。附录 B.3 还进一步将分析推广到上下文少样本示例（in-context demonstrations），指出只有当潜在收益 $\Delta_{\mathrm{gain}}(k)$ 大于上下文偏差 $\Delta_{\mathrm{gap}}(\mathbf{E}_k)$ 与加权推理成本 $\lambda \Delta_{\mathrm{cost}}(\mathbf{E}_k)$ 之和时，增加示例才划算。

**4. 受控双表示微调与端侧代理评测：剥离训练差异并区分「不执行」与「错执行」**

实验选取 4 款开源小模型：同为 270M 的通用模型 `Gemma 3-270M` 与工具调用专用模型 `FunctionGemma-270M`（用于检验同规模下预训练专精的作用），以及同家族不同容量的 `Qwen3-0.6B` 与 `Qwen3-1.7B`。每种「模型 × 表示」组合都在完全相同的 6,597 条训练样本、相同超参下独立训练 3 个随机种子，并采用一致的贪婪解码与严格解析标准。

除精确匹配准确率外，作者引入两个贴合车载安全风险的行为指标：在 Unseen 集上报告**执行率（Execution）**，即模型输出任意合法可用函数调用的比例，它与准确率的差值直接衡量危险的「错误执行」；在 Out-of-Scope 集上报告**误触发率（Over-trigger）**，即本应拒答却输出调用的比例。效率评测则通过将微调后的权重转为 GGUF `Q4_K_M` 并在 `llama.cpp`（Xeon 8580 CPU 四线程、4,096 上下文窗口）上作为端侧代理，分别记录 prompt token 数、首调用延迟（Time to first call）与峰值常驻内存（Peak RSS）。

### 一个完整示例
基准中一对高度相似的真实样本直观展示了可用集如何决定正确输出：
- **Seen 样本**：用户说 `"Lock the boot."`，当前提供的 14 个函数中包含 `door_set_lock`，模型应输出 `door_set_lock(area="DOOR_REAR", on=true)`。
- **Out-of-Scope 样本**：用户说 `"Lock the trunk."`，语义几乎完全相同，但当前提供的 22 个函数中刻意移除了 `door_set_lock`，此时正确输出必须是 `decline`。由于 `door_set_lock` 在训练期拥有专属 FT token，FT 往往直接触发该不可用函数，而 SIP 读取当前 schema 列表后能识别其缺失并拒答。
- **Unseen 样本**：用户说 `"Turn on the rear demister."`，当前提供的 18 个函数中包含从未作为训练目标的 `hvac_set_defroster`，FT 无法产出该 token（准确率 0%），而 SIP 读懂 schema 后输出 `hvac_set_defroster(area="WINDOW_REAR_WINDSHIELD", on=true)`。

### 损失函数 / 训练策略
所有配置使用标准自回归语言建模微调，统一训练 3 个 epoch、学习率 $2 \times 10^{-5}$、batch size 16、最大序列长度 4,096、warmup 比例 0.03，每个配置跑 3 个独立种子并取均值。270M 和 0.6B 模型采用全量微调，`Qwen3-1.7B` 在主实验网格中采用 LoRA（$r=16$），并在消融实验中补充了 `Qwen3-1.7B` SIP 全量微调对照。推理统一采用贪婪解码，最大生成 128 token。

## 实验关键数据

### 主实验
下表汇总 4 款 SLM 在两种表示下的主实验准确率（3 种子均值，%）以及 Unseen 误执行与 Out-of-Scope 误触发行为（合并原文 Table 2 与 Table 3）：

| 表示方式 | 模型 | Seen 准确率 (%) | Unseen 准确率 (%) | Unseen 执行率 (%) | OOS 拒答准确率 (%) | OOS 误触发率 (%) |
|----------|------|----------------|------------------|------------------|-------------------|-----------------|
| Functional Token | Qwen3-1.7B (LoRA) | 95.5 | 0.0 | 6.0 | 82.6 | 17.4 |
| Functional Token | Qwen3-0.6B | 97.9 | 0.0 | 0.4 | 83.1 | 16.9 |
| Functional Token | FunctionGemma-270M | 97.1 | 0.0 | 1.5 | 81.4 | 18.4 |
| Functional Token | Gemma 3-270M | 97.5 | 0.0 | 1.5 | 81.6 | 18.4 |
| Schema-in-Prompt | Qwen3-1.7B (LoRA) | 98.1 | **84.1** | 87.9 | 95.7 | 4.3 |
| Schema-in-Prompt | Qwen3-0.6B | **98.7** | 59.3 | 61.7 | **98.4** | **1.6** |
| Schema-in-Prompt | FunctionGemma-270M | 97.2 | 18.6 | 21.6 | 97.3 | 2.7 |
| Schema-in-Prompt | Gemma 3-270M | 97.6 | 15.6 | 18.2 | 96.9 | 3.1 |

为拆解 Out-of-Scope 拒答差距的来源，原文 Table 5 将「功能存在但当前样本未提供」的样本按 FT 是否持有对应 token 分组统计拒答准确率（3 种子均值，%）：

| 不可用函数分组 | 模型 | FT 拒答率 (%) | SIP 拒答率 (%) |
|----------------|------|--------------|---------------|
| FT 持有该 token（$n=92$） | Gemma 3-270M | 2.9 | 85.5 |
| FT 持有该 token（$n=92$） | FunctionGemma-270M | 4.7 | 89.5 |
| FT 持有该 token（$n=92$） | Qwen3-0.6B | 4.7 | **93.5** |
| FT 持有该 token（$n=92$） | Qwen3-1.7B | 5.1 | 81.2 |
| FT 无该 token（$n=164$） | Gemma 3-270M | 99.2 | 99.8 |
| FT 无该 token（$n=164$） | FunctionGemma-270M | 98.8 | 99.0 |
| FT 无该 token（$n=164$） | Qwen3-0.6B | 99.6 | 99.6 |
| FT 无该 token（$n=164$） | Qwen3-1.7B | 97.6 | 97.8 |

### 消融实验
下表汇总微调方式与提示词格式消融（Table 6）以及端侧代理推理开销（Table 7，中位数，Xeon 8580 CPU 4 线程 Q4_K_M）：

| 模型 | SIP 消融配置 | Seen (%) | Unseen (%) | OOS (%) | 说明 |
|------|--------------|----------|------------|---------|------|
| Qwen3-1.7B | LoRA $r=16$（主网格） | 98.1 | **84.1** | 95.7 | Unseen 更高 |
| Qwen3-1.7B | 全量微调 | **99.0** | 75.4 | **98.6** | Seen 与 OOS 更高，但 Unseen 降 8.7% |
| FunctionGemma-270M | 统一 JSON Schema（主网格） | 97.2 | 18.6 | **97.3** | 与其他模型对齐格式 |
| FunctionGemma-270M | 原生工具调用格式 | **97.4** | **24.9** | 94.8 | Unseen 升 6.3%，但 OOS 降 2.5% |

| 表示方式 | 模型 | Prompt Tokens | 首调用延迟中位数 (ms) | 峰值 RSS 中位数 (MB) |
|----------|------|--------------|----------------------|---------------------|
| Functional Token | Qwen3-1.7B | 14 | 104 (91–360) | 2,683 |
| Functional Token | Qwen3-0.6B | 14 | 141 (124–143) | 1,216 |
| Functional Token | FunctionGemma-270M | 16 | 82 (77–90) | 408 |
| Functional Token | Gemma 3-270M | 16 | 87 (64–88) | 407 |
| Schema-in-Prompt | Qwen3-1.7B | 1,799 | 10,206 (10,039–10,319) | 6,514* |
| Schema-in-Prompt | Qwen3-0.6B | 1,799 | 5,593 (5,254–5,666) | 5,126* |
| Schema-in-Prompt | FunctionGemma-270M | 1,921 | 2,338 (2,290–2,349) | 1,208* |
| Schema-in-Prompt | Gemma 3-270M | 1,921 | 2,277 (2,248–2,341) | 1,208* |

> 注：带 `*` 的峰值 RSS 包含了 `llama-server` 在主机内存中缓存全部 20 条测试 prompt 状态的额外开销（例如 Qwen3 20 条 1,799-token prompt 的 FP16 KV 状态约占 3.9 GB）；关闭该主机缓存后，Qwen3-0.6B SIP 的峰值 RSS 接近 Qwen3-0.6B FT。

### 关键发现
- **已见函数已近饱和，盲目扩参收益有限**：所有 270M–1.7B 模型在 Seen 集上均达到 95.5%–98.7%，最高分出现在 `Qwen3-0.6B` SIP（98.7%）。精确 McNemar 检验显示，`FunctionGemma-270M` SIP 与 `Qwen3-1.7B` SIP 在三个种子上的 Seen 差异均不显著（$p=0.607, 0.267, 0.238$）。
- **未见函数泛化强依赖表示与容量双重加持**：FT 在 Unseen 集上结构性为 0%，且 `Qwen3-1.7B` FT 仍有 6.0% 的误执行率；SIP 则随模型容量显著攀升（15.6% → 18.6% → 59.3% → 84.1%）。同为 270M 时，经过工具调用专精预训练的 `FunctionGemma-270M` 在全部三个种子上均显著优于 `Gemma 3-270M`（$p \le 4.5 \times 10^{-4}$）。
- **拒答差距几乎完全集中在「已训练但当前不可用」的场景**：当缺失函数没有 FT token 时，FT 与 SIP 拒答率都在 97.6%–99.8%；一旦缺失函数有 FT token（$n=92$），FT 拒答率暴跌至 2.9%–5.1%，而 SIP 仍保持 81.2%–93.5%，直接坐实了「是否显式观测当前可用集」的理论解释。
- **延迟是 SIP 落地的最大瓶颈，而单次内存开销可控**：SIP 每条请求多出 1,785–1,905 个 prompt token，在不复用前缀 KV 时首调用延迟高达 FT 的 26–98 倍（2.3 秒至 10.2 秒，无法直接满足交互需求）；但因为双方共用 4,096 上下文窗口，剔除服务器多请求缓存假象后，单请求内存增量很小。
- **全量微调与 LoRA 在泛化/拟合上呈现权衡**：`Qwen3-1.7B` SIP 全量微调虽然把 Seen（99.0%）和 OOS（98.6%）推到最高，却使 Unseen 从 84.1% 降至 75.4%，说明更强的任务拟合可能削弱对未见 schema 的零样本泛化。

## 亮点与洞察
- **把「函数界面表示」从工程细节提升为决定能力边界的一等变量**：论文用简洁的输出支集建模和受控实验证明，在函数集静态时 270M 模型就足够胜任，而一旦面临 OTA 新增功能或配置差异，表示选择比参数规模更根本。
- **「缺失已见函数」的可用性拒答评测设计极为犀利**：通过让同一自然语言意图（如锁后备箱）随 offered set 变化而在调用与拒答间切换，精准暴露了 FT 在 92 条样本上拒答率不足 5.1% 的致命盲区，避免了常规 OOS 评测把「听不懂」和「不可用」混为一谈。
- **对部署现实的拆解克制且诚实**：作者没有夸大 SIP 的内存劣势，而是主动排查出 `llama-server` 主机 prompt 缓存导致的 3.9 GB RSS 偏差，并指出车载场景下「函数集只在 OTA 时变化」天然适合前缀 KV 缓存复用，或采用「高频固定函数走 FT + 长尾/新增与拒答回退走 SIP」的混合架构。
- **可迁移的基准构建与评估范式**：基于真实 API 文档的「标签优先生成 + 完整功能族留出 + 动态可用集混合 + Execution/Over-trigger 双安全指标」可直接迁移到智能家居、手机 OS 控制等任何带类型约束的端侧工具调用领域。

## 局限与展望
- **基准形态仍偏理想化**：作者明确承认语料为纯英文、纯文本、单轮且由 LLM 合成，未引入真实车载 ASR 语音识别噪声、多轮指代消解、状态依赖调用链以及真实驾驶员口语分布。
- **未评测受控解码掩码与量化后精度**：文中讨论了 FT 可通过解码期 token masking 阻止调用不可用函数、SIP 可通过前缀 KV 缓存消除大部分 prefill 延迟，但这两种工程方案及 `Q4_K_M` 量化后的实际精度变化均未纳入实验测量。
- **跨家族比较与硬件代理局限**：270M 与 0.6B/1.7B 分属 Gemma 与 Qwen3 不同家族，且主网格中 1.7B 使用 LoRA 而小模型用全量微调；延迟数据仅来自 Xeon CPU 代理环境而非真实车规级 SoC/NPU。
- **改进方向**：值得探索「FT 核心路由 + SIP 缓存回退」的混合端侧架构、结合前缀 KV 缓存与动态 schema 检索（如 TinyAgent）压缩 SIP 延迟，并在含 ASR 误差的多轮实车数据上验证安全确认机制。

## 相关工作与启发
- **vs Octopus v2 / ToolkenGPT / Sowti Khiabani et al. (2025)**：这些工作代表 Functional Token 路线，将工具编入词表以追求极致端侧速度（其中 Sowti Khiabani et al. 仅在私有 8 函数车载集上验证）；本文在 79 函数公开规范基准上量化了该路线在未见函数（0%）与动态不可用函数拒答（<5.1%）上的结构性短板。
- **vs xLAM / Hammer / TinyAgent**：这些工作采用 Schema-in-Prompt 路线并通过函数掩码、工具检索或动作微调提升泛化；本文以统一基准将其与 FT 放在完全对齐的 SLM 微调条件下正面交锋，清晰标定出 SIP 在 270M–1.7B 区间内的泛化收益曲线与未缓存延迟代价。
- **vs Talk2Car / DriveLM / Talk2Drive**：这些车载语言接口研究聚焦驾驶场景感知、视觉问答与行车规划控制；本文则切入座舱与车身功能控制（VehiclePropertyIds）的单轮函数调用与安全拒答，补齐了车载智能体工具执行层的评测空白。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 虽未提出新模型架构，但将端侧函数界面表示问题形式化并构建了设计严谨的 Android Automotive 基准与可用性拒答评测。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 4 款 SLM、3 种子、McNemar 显著性检验、拒答拆解、微调/格式消融与端侧代理测速，唯缺量化精度与前缀缓存实测。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、定义严谨、对统计显著性与实验局限（如峰值 RSS 缓存假象）的界定非常克制诚实。
- 价值: ⭐⭐⭐⭐☆ 对车载、手机与智能家居等端侧 SLM 工具调用系统的架构选型与混合部署具有直接工程参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Don't Adapt Small Language Models for Tools; Adapt Tool Schemas to the Models](../../ACL2026/llm_agent/don39t_adapt_small_language_models_for_tools_adapt_tool_schemas_to_the_models.md)
- [\[ICLR 2027\] Context Language Models](context_language_models.md)
- [\[ACL 2026\] Lightweight LLM Agent Memory with Small Language Models](../../ACL2026/llm_agent/lightweight_llm_agent_memory_with_small_language_models.md)
- [\[ACL 2026\] Polaris: A Gödel Agent Framework for Small Language Models through Experience-Abstracted Policy Repair](../../ACL2026/llm_agent/polaris_a_gödel_agent_framework_for_small_language_models_through_experience-abs.md)
- [\[ACL 2026\] Meta-Tool: Efficient Few-Shot Tool Adaptation for Small Language Models](../../ACL2026/llm_agent/meta-tool_efficient_few-shot_tool_adaptation_for_small_language_models.md)

</div>

<!-- RELATED:END -->
