---
title: >-
  [论文解读] VideoSeeker: Incentivizing Instance-level Video Understanding via Native Agentic Tool Invocation
description: >-
  [ICLR 2027][视频理解][实例级视频理解] VideoSeeker 提出面向视觉提示实例级视频理解的原生智能体工具调用范式，结合四阶段全自动数据合成流水线与 SFT+GRPO 两阶段训练，在 V2P-Bench 上使 8B 模型相对基线提升 +13.7% 并超越 GPT-4o 与 Gemini-2.5-Pro，同时有效迁移至通用长视频基准。
tags:
  - "ICLR 2027"
  - "视频理解"
  - "实例级视频理解"
  - "视觉提示"
  - "原生工具调用"
  - "智能体强化学习"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VideoSeeker: Incentivizing Instance-level Video Understanding via Native Agentic Tool Invocation

**会议**: ICLR 2027  
**arXiv**: [2605.16079](https://arxiv.org/abs/2605.16079)  
**OpenReview**: [https://openreview.net/forum?id=Xe8kWl4hQD](https://openreview.net/forum?id=Xe8kWl4hQD)  
**论文**: [Project Page](https://gaotiexinqu.github.io/VideoSeeker/)  
**领域**: 视频理解  
**关键词**: 实例级视频理解, 视觉提示, 原生工具调用, 智能体强化学习, GRPO  
**网页版**: [https://papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/](https://papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/)  

## 一句话总结
VideoSeeker 提出面向视觉提示实例级视频理解的原生智能体工具调用范式，结合四阶段全自动数据合成流水线与 SFT+GRPO 两阶段训练，在 V2P-Bench 上使 8B 模型相对基线提升 +13.7% 并超越 GPT-4o 与 Gemini-2.5-Pro，同时有效迁移至通用长视频基准。

## 研究背景与动机
大型视觉语言模型（LVLM）近年来在视频问答与时序定位上进展显著，Video-R1、VideoChat-R1、VideoRFT 等工作还进一步将强化学习引入视频推理。然而，现有方法大多聚焦于全局语义和粗粒度事件，在需要精准时空定位的实例级视频理解任务上仍存在两个核心瓶颈：一方面，主流方法将视觉感知与语言推理割裂，依赖单次均匀采帧的被动感知模式，把推理重心放在纯文本思维链上，导致长视频中的细粒度视觉证据极易遗漏并诱发幻觉；另一方面，人机交互完全依赖纯文本提问，在多目标复杂场景下用户不得不撰写冗长的指代描述，既难以精确指定时空目标，也严重损害交互效率。

这一困境背后的核心矛盾在于：视觉提示（如框、点、掩码）能让用户直观锚定视频帧中的特定实例，但直接要求现有开源 LVLM 在多轮交互中围绕视觉提示主动调用工具进行细粒度查证，往往会因基座指令遵循与工具规划能力不足而反而掉点（例如 Qwen3-VL-8B 直接开启 Agent 工具模式在 V2P-Bench 上从 60.8 降至 59.9）；与此同时，大规模高质量的视觉提示视频问答数据极度稀缺，人工标注成本高昂。

本文从数据供给与策略内化双管齐下：先通过全自动流水线把现有视频问答数据转化为多样化的视觉提示数据，再将原生工具调用与主动感知内化到模型权重之中。**核心 idea：构建四阶段全自动视觉提示数据合成流水线，并通过冷启动 SFT 与三元奖励智能体 GRPO，将「反复核对视觉提示 + 按需裁剪视频片段」的双工具主动感知循环内化进 LVLM，实现精准的实例级视频理解。**

## 方法详解

### 整体框架
VideoSeeker 的目标是在给定任意长度视频、视觉提示帧和问题时，先将视觉提示准确绑定到视频中的对应实例，再跨时间追踪该实例的动态并输出有据可依的回答。整体方法由数据合成、两阶段训练和推理时主动感知三部分首尾相连：先用四阶段流水线从原始视频问答中零人工标注地合成 40.9k 条视觉提示数据并采样出多轮工具轨迹；再通过冷启动 SFT 与三元奖励智能体 GRPO 将工具调用策略内化到 Qwen3-VL 基座中；最终模型在推理时围绕双感知工具开展多轮「全局浏览→局部细看→循证推理」交互直至输出答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始视频 QA 数据<br/>LLaVA-Video-178K"] --> B["四阶段视觉提示数据合成<br/>过滤→验证→SAM3分割→8类渲染"]
    B --> C["冷启动 SFT 与三元奖励 GRPO<br/>34.2k 轨迹 SFT → 4.1k 开放式 GRPO"]
    C --> D["双工具原生主动感知循环<br/>view_visual_prompt + crop_video"]
    D -->|"<tool_call> 继续取证"| D
    D -->|"<answer> 结束交互"| E["实例级精准回答"]
```

### 关键设计

**1. 四阶段视觉提示数据合成：零人工标注将通用视频 QA 转化为实例级视觉提示数据**

视觉提示视频理解缺乏大规模训练语料，直接对全部原始视频跑多模态大模型又会浪费大量视频 token 算力。为此，作者以 LLaVA-Video-178K 中的 147,245 条原始视频 QA 为起点，设计了由粗到细的四阶段自动化流水线，将文本过滤、视频级唯一性校验、像素级分割与视觉提示渲染串行衔接。

第一阶段用 GPT-4o 仅凭纯文本快速筛除不适合视觉提示的问题（如镜头运动、背景描述、计数与抽象问题），保留 44.5%（65,594 条）；第二阶段引入 Gemini-3.1-Pro 结合视频执行五步推理——提取目标并判定唯一性、生成供分割使用的唯一语义标签、定位时间窗口，并将原问题中的目标描述改写为统一占位符 `<vp>`，筛除多目标歧义样本后保留 32.9%（48,457 条）；第三阶段调用 SAM3 按 1 FPS 基于语义标签生成精确像素级掩码（保留 27.9%，41,083 条）；第四阶段均匀采样 8 种视觉提示类型（矩形框、掩码轮廓、椭圆、三角形、涂鸦、点、箭头、Set-of-Mark）渲染到视频帧上，再由 LLM 将 `<vp>` 替换为对应提示类型的自然语言表述，最终产出 40,929 条（27.8%）多样化训练样本。统一的 `<vp>` 中间表示使同一批样本无需改动下游接口即可无缝扩展新的提示形态。

**2. 冷启动 SFT 与三元奖励 GRPO：内化原生工具调用并抑制冗余调用与奖励投机**

直接让基座 VLM 做零样本工具调用会出现高频格式错误和低效探索，而直接对选择题做 RL 又极易诱发随机猜答案的奖励投机。作者因此采用「同源拒绝采样冷启动 + 开放式三元奖励 GRPO」的两阶段训练。在数据准备阶段，先用同族强教师模型 Qwen3-VL-235B-A22B-Thinking 与视频环境交互，经规则判别器保留答对的多轮工具轨迹得到 34.2k 条 SFT 数据；随后用 pass-k 指标进一步筛选出 4.1k 条高信息增益样本用于 RL。

冷启动 SFT 负责教会模型基本的多轮工具格式与多尺度感知模式；第二阶段采用 GRPO 在开放式问答（OE）上做轨迹级强化学习，联合优化回答准确性、格式合规性与工具精简度三项奖励：

$$R^{(k)} = \alpha \cdot R_{acc}^{(k)} + \beta \cdot R_{format}^{(k)} + \gamma \cdot R_{par}^{(k)}$$

其中 $R_{acc}^{(k)} \in \{1, 0.5, 0\}$ 由 Qwen3-VL-235B-A22B-Instruct 担任裁判评估开放式语义一致性，$R_{format}^{(k)} \in \{0, 1\}$ 检查输出是否严格符合工具调用与答案标签格式，而精简度奖励按总工具调用次数 $N^{(k)}$ 施加线性惩罚：

$$R_{par}^{(k)} = \max\{0,\; 1 - \lambda \cdot N^{(k)}\}$$

这一组合既通过开放式裁判避免了选择题上的盲猜坍塌，又借 $R_{par}$ 促使模型仅在确实需要补充视觉证据时才调用工具，在准确率与推理延迟之间取得平衡。

**3. 双工具原生主动感知循环：以认知锚点与局部变焦替代被动单次采帧**

传统视频模型一次均匀抽帧编码整段视频，面对长视频中短暂出现或外形相似的实例时既容易丢细节又容易在多轮推理中「忘掉目标长什么样」。VideoSeeker 将策略模型置于交互式视频环境中，赋予其两个互补的原生感知工具：`view_visual_prompt` 用于按需重新查看解码后的视觉提示帧，在整个推理过程中持续提供目标外观的「认知锚点」；`crop_video` 接收起止时间戳 $(\tau_s, \tau_e)$ 裁剪出指定时间窗口的视频片段，提供细粒度局部观测能力以过滤长视频冗余帧。

推理时，模型先接收初始编码的视频帧、问题与工具说明，在最多 $T_{\max}=5$ 轮的交互循环中自主采样输出。只要输出包含 `<tool_call>` 块，环境便解析并执行相应工具，把返回的新帧或提示图追加进上下文供下一轮推理；一旦模型收集到足够证据并输出 `<answer>` 块，交互即刻终止。这种「主动感知→局部放大→循证推理」的原生闭环复现了人类看长视频时先浏览全局、再盯紧目标回看关键片段的策略，无需额外检索器即可自适应分配视觉算力。

### 一个完整示例
面对「视觉提示帧中标出的人物在视频里第二次出现时做了什么」这类实例级问题，VideoSeeker 首先浏览初始均匀采样的带时间戳视频帧，在第一轮输出 `<tool_call>` 调用 `view_visual_prompt` 重新确认目标人物的衣着与局部特征；接着根据初步定位出的时间区间，在第二轮调用 `crop_video(path, tau_s, tau_e)` 对疑似第二次出现的窄窗口进行高密度局部回看，核实该实例的动作细节后在 `<answer>` 块中输出最终答案。如果问题仅凭提示帧本身即可作答（如附录 F 的 Case Study 2），模型则会在精简度奖励的约束下仅调用一次 `view_visual_prompt` 即直接作答，避免多余的视频裁剪开销。

### 损失函数 / 训练策略
- **冷启动 SFT**：基于 LLaMA-Factory 在 34.2k 条拒绝采样轨迹上采用标准自回归交叉熵损失做 1 个 epoch 训练；冻结视觉编码器，全量微调多模态投影层与语言模型，学习率 `1e-5`（余弦退火，warmup 0.1），上下文截断长度 16,384，视频采样 1.0 FPS、最多 256 帧、单帧最大像素 112,896。
- **智能体 GRPO**：基于 verl 在 4.1k 条 pass-k 筛选样本上训练 1 个 epoch，每条样本采样 $G=8$ 条多轮轨迹，最大工具轮数 $T_{\max}=5$，学习率 `1e-6`，KL 散度系数 `0.001`，熵系数 `0.0`，训练批大小 32、mini-batch 8，奖励权重设为 $\alpha=0.8, \beta=0.15, \gamma=0.05$。全部实验在 8 张 NVIDIA H800 GPU 上完成，评测温度统一设为 0。

## 实验关键数据

### 主实验
在实例级视频理解基准 V2P-Bench（12 个维度平均分）与三个通用视频理解基准上的对比如下（Agent 列标注是否开启原生工具调用）：

| 模型 | Agent | V2P-Bench Avg. | Video-MME | LongVideoBench | LongVT | 通用基准 Avg. |
|------|-------|----------------|-----------|----------------|--------|---------------|
| GPT-4o | ✗ | 65.4 | 77.2 | 81.3 | 17.4 | 58.6 |
| Gemini-2.5-Pro | ✗ | 69.8 | 84.8 | - | - | - |
| InternVL3-8B | ✗ | 61.7 | - | - | - | - |
| LLaVA-Video-72B | ✗ | 58.6 | - | - | - | - |
| LongVT-7B | ✗ | - | 66.1 | - | 31.0 | - |
| Qwen3-VL-4B | ✗ | 59.2 | 65.3 | 62.6 | 38.5 | 55.5 |
| Qwen3-VL-4B | ✓ | 57.6 | 61.5 | 50.4 | 36.9 | 49.6 |
| **VideoSeeker-4B** | ✓ | **70.6** (+11.4) | **66.1** (+0.8) | **64.2** (+1.6) | **45.7** (+7.2) | **58.7** (+3.2) |
| Qwen3-VL-8B | ✗ | 60.8 | 67.4 | 64.6 | 39.4 | 57.1 |
| Qwen3-VL-8B | ✓ | 59.9 | 58.3 | 42.9 | 11.7 | 37.6 |
| **VideoSeeker-8B** | ✓ | **74.5** (+13.7) | **68.1** (+0.7) | **66.5** (+1.9) | **46.5** (+7.1) | **60.4** (+3.3) |

### 消融实验
在 Qwen3-VL-8B 基座与 V2P-Bench 上的工具、训练阶段、奖励与数据形式消融结果：

| 消融维度 | 配置 | V2P-Bench Avg. | 说明 |
|----------|------|----------------|------|
| 基线 | Qwen3-VL-8B (无工具) | 60.8 | 原始基座性能 |
| 工具消融 | 仅 `view_visual_prompt` | 69.4 | +8.6，视觉认知锚点贡献最大 |
| 工具消融 | 仅 `crop_video` | 63.7 | +2.9，局部时序变焦有效 |
| 工具消融 | 双工具组合（完整模型） | **74.5** | +13.7，双工具协同收益超过各自之和 |
| 阶段消融 | 仅 SFT | 70.4 | +9.6，冷启动奠定稳定工具调用模式 |
| 阶段消融 | 零样本单轮 RL | 62.6 | +1.8，缺少交互难以提升实例定位 |
| 阶段消融 | 零样本智能体 RL | 65.9 | +5.1，显著优于单轮 RL（+3.3） |
| 阶段消融 | SFT + 智能体 RL（完整模型） | **74.5** | 两阶段级联达到最优 |
| 奖励消融 | 仅 $R_{acc}$ | 65.4 | 缺少格式约束导致解析与调用不稳定 |
| 奖励消融 | $R_{acc} + R_{format}$ | 73.1 | 格式奖励带来 +7.7 的关键跃升 |
| 奖励消融 | $R_{acc} + R_{par}$ | 68.7 | 精简奖励改善效率但仍需格式约束 |
| 奖励消融 | 三元完整奖励 | **74.5** | 三项奖励互补达到最高准确率 |
| 数据形式 | RL on 选择题（MC） | 43.8 | 相对 SFT（70.4）暴跌 26.6，严重奖励投机 |
| 数据形式 | RL on 开放式（OE） | **74.5** | 开放式 LLM 裁判彻底避免盲猜坍塌 |

### 关键发现
- **双工具存在明显协同效应，直接开工具反会掉点**：未训练的 Qwen3-VL-8B 开启 Agent 模式后在 V2P-Bench 与通用基准上分别掉点至 59.9 和 37.6；经训练后，单加 `view_visual_prompt` 提升 +8.6，单加 `crop_video` 提升 +2.9，二者叠加提升 +13.7，说明「先锚定实例外观、再精准裁剪片段」构成互补闭环。
- **异构蒸馏悖论（Heterogeneous Distillation Paradox）**：使用更强的异构教师 Gemini-3.1-Pro（拒绝采样集准确率 83.8%）蒸馏 Qwen3-VL-8B，SFT 学生模型在 V2P-Bench 上仅得 64.7%（落差 -19.1%）；而使用能力略低但同族的 Qwen3-VL-235B-A22B-Thinking（78.4%）蒸馏，学生可达 70.4%（落差仅 -8.0%），表明推理模式同构性比教师绝对分数更关键。
- **仅用实例级数据即可正向迁移至长视频大海捞针**：尽管训练数据全部来自实例级视觉提示任务，VideoSeeker-4B/8B 在通用视频基准上仍平均提升 +3.2% / +3.3%，尤其在强调窄时间窗取证的 LongVT 上分别大涨 +7.2% 与 +7.1%。
- **格式奖励与开放式裁判决定 RL 成败**：去掉 $R_{format}$ 会使准确率从 74.5 掉至 68.7；把 RL 数据换成选择题更会导致模型靠蒙答案刷分而使成绩崩盘至 43.8；同时精简度奖励显著减少了冗余工具调用与冗长思维链，降低了推理耗时。

## 亮点与洞察
- **用 `<vp>` 统一中间表示打通 8 类视觉提示**：在视频验证阶段先用 `<vp>` 占位符解耦语义与渲染，再统一采样 8 种几何提示并回写自然语言指代，这种解耦设计不仅降低提示扩展成本，也天然避免了模型对单一框/点形态的过拟合。
- **揭示「异构蒸馏悖论」与选择题 RL 奖励投机**：论文用清晰对照实验证明，对多轮工具调用这类强行为模式任务，同族教师远比异构超强教师更易吸收，且开放式 LLM 裁判是防止 RL 走捷径的必要前提，这对所有 Agentic VLM 后训练都有直接参考价值。
- **把视觉提示本身做成一个可反复调用的工具**：不同于只在首帧把提示图塞进 prompt 的静态做法，将 `view_visual_prompt` 纳入工具集让模型在长上下文推理中按需「回头确认目标」，该思路可直接迁移到多目标跟踪、具身导航和长文档跨页视觉核对任务中。

## 局限与展望
- **数据源偏置**：作者在附录中承认，四阶段数据流水线完全基于 LLaVA-Video-178K（其中 YouTube 视频占 72.1%，Ego4D 仅占 0.4%），会继承源数据集的领域分布不均与偏置，在第一人称或专业垂直场景的泛化有待验证。
- **数据过滤链路依赖闭源强模型**：虽然最终推理只需 4B/8B 开源模型，但数据构建高度依赖 GPT-4o、Gemini-3.1-Pro 与 SAM3 串联，且在文本过滤与多目标歧义过滤阶段直接丢弃了计数类和部分多实例交互类样本，限制了模型在群体计数与多目标协同推理上的覆盖。
- **工具空间仍较精简**：当前仅有全帧查看提示与时间裁剪两个工具，缺少空间局部裁剪放大（zoom-in）或跨帧目标跟踪器工具；未来可扩展空间-时间联合工具箱并引入多实例同时提示以支持更复杂的场景推理。

## 相关工作与启发
- **vs LongVT / VITAL**：二者均通过原生工具调用或视觉工具箱实现长视频按需重采样与时序检索，但均面向全局语义理解且只接受纯文本查询；VideoSeeker 将工具范式推进到实例级时空理解，引入视觉提示输入与 `view_visual_prompt` 认知锚点工具，并配套全自动视觉提示数据合成流水线。
- **vs Video-R1 / VideoChat-R1 / VideoRFT**：这类方法通过 GRPO 强化视频模型的纯文本思维链与时序定位，但仍受限于单次均匀采帧的被动视觉输入；VideoSeeker 把视觉取证本身纳入 RL 动作空间，在 LongVT 等细粒度长视频基准上显著领先（VideoSeeker-8B 46.5 vs Video-R1-7B 27.9）。
- **vs DeepEyes / Pixel Reasoner**：这些工作在图像领域用 RL 激励「看图思考」和像素级工具调用；VideoSeeker 将这一范式扩展到长视频的时空实例维度，并在消融中补齐了多轮视频工具训练中同源蒸馏与防奖励投机的关键工程规律。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将视觉提示实例级视频理解与原生双工具智能体 RL 结合，范式与数据流水线设计完整且契合痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖实例级与三大通用长视频基准，工具/阶段/奖励/数据规模/蒸馏悖论/奖励投机消融全面扎实。
- 写作质量: ⭐⭐⭐⭐☆ 动机清晰、方法与分析条理分明，但正文未交代精简度惩罚系数 $\lambda$ 的具体取值且部分细节放在附录。
- 价值: ⭐⭐⭐⭐⭐ 4B/8B 开源模型在 V2P-Bench 上超越闭源旗舰并正向迁移至通用长视频，同源蒸馏与开放式 RL 经验复用价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] VideoNSA: Native Sparse Attention Scales Video Understanding](../../ICLR2026/video_understanding/videonsa_native_sparse_attention_scales_video_understanding.md)
- [\[NeurIPS 2025\] INST-IT: Boosting Instance Understanding via Explicit Visual Prompt Instruction Tuning](../../NeurIPS2025/video_understanding/inst-it_boosting_instance_understanding_via_explicit_visual_prompt_instruction_t.md)
- [\[ICML 2026\] VideoSEAL: Mitigating Evidence Misalignment in Agentic Long Video Understanding by Decoupling Answer Authority](../../ICML2026/video_understanding/videoseal_mitigating_evidence_misalignment_in_agentic_long_video_understanding_b.md)
- [\[CVPR 2026\] META: Meta Evolution of Tool Trajectory Adaptation for Long-Video Understanding](../../CVPR2026/video_understanding/meta_meta_evolution_of_tool_trajectory_adaptation_for_long-video_understanding.md)
- [\[CVPR 2026\] LensWalk: Agentic Video Understanding by Planning How You See in Videos](../../CVPR2026/video_understanding/lenswalk_agentic_video_understanding_by_planning_how_you_see_in_videos.md)

</div>

<!-- RELATED:END -->
