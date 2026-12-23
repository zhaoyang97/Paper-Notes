---
title: >-
  [论文解读] OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization
description: >-
  [NeurIPS 2026][图像恢复][智能体系统] OPERA 突破了现有图像恢复智能体依赖启发式局部贪心规划与冻结工具的范式，通过强化学习（GRPO）全局端到端优化完整工具调用序列，并引入智能体引导的工具级联端到端协同微调，在复杂多退化场景下显著超越现有 All-in-One 模型与各类智能体系统。
tags:
  - "NeurIPS 2026"
  - "图像恢复"
  - "智能体系统"
  - "联合规划与执行优化"
  - "强化学习"
  - "复合退化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization

**会议**: NeurIPS 2026  
**arXiv**: [2605.22104](https://arxiv.org/abs/2605.22104)  
**代码**: [https://github.com/xsyshuishui/Opera](https://github.com/xsyshuishui/Opera)  
**领域**: 图像恢复  
**关键词**: 图像恢复, 智能体系统, 联合规划与执行优化, 强化学习, 复合退化  
**网页版**: [https://papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/](https://papernotes.org/NeurIPS2026/image_restoration/opera_an_agent_for_image_restoration_with_end-to-end_joint_planningexecution_opt/)  

## 一句话总结
OPERA 突破了现有图像恢复智能体依赖启发式局部贪心规划与冻结工具的范式，通过强化学习（GRPO）全局端到端优化完整工具调用序列，并引入智能体引导的工具级联端到端协同微调，在复杂多退化场景下显著超越现有 All-in-One 模型与各类智能体系统。

## 研究背景与动机
在真实场景中拍摄的图像往往同时受到多种相互交织的复杂退化影响，例如噪声、运动/散焦模糊、雨滴、雾霾以及 JPEG 压缩伪影并存。早期的一体化（All-in-One）图像恢复模型试图利用单一网络处理所有退化，但这不可避免地面临泛化性与专门化之间的尖锐权衡：单一网络在试图包容多样化退化模式时极易产生过度平滑现象，丢失高频纹理细节。为了克服这一缺陷，近年来的研究转向基于大语言模型（LLM）或多模态大模型（VLM）的智能体图像恢复系统（如 RestoreAgent、AgenticIR、Q-Agent 等），通过调度工具池中预训练的单一任务专有模型逐步完成恢复。

然而，实证分析表明现有智能体系统存在两个根本性瓶颈。第一，规划空间受到严重隐式约束。主流方法普遍预设退化类型与工具之间存在一对一硬匹配关系（即检测到雾就只调去雾工具），或者采用单步贪心搜索（每一步仅以当前中间图像指标的局部改善为导向）。本文通过穷举搜索分析发现，这一假设并不成立：在表现最好的复合恢复方案中，有 60% 包含了与显式退化无关的“非目标工具”（例如对未加噪的图像调用去噪工具反而能净化伪影），且有 77.6% 包含重复调用同一工具（如多轮去模糊细化）。第二，离散预训练工具缺乏协同能力。现有框架直接套用冻结的独立预训练模型，但前序工具的处理结果会改变剩余退化的分布，由此产生的严重分布偏移往往导致后续工具失效甚至引入二次损伤；单纯搜索工具调用顺序无法从根本上消除工具间未协同适配的缺陷。

针对上述两大约束，本文的核心切入点是打破启发式单步决策与冻结工具的割裂，将工具序列生成与工具底层执行进行端到端闭环联合优化。**核心 idea：构建联合规划与执行优化的图像恢复智能体 OPERA，在规划侧利用强化学习（GRPO）直接以最终图像恢复质量为奖励全局优化完整工具调用序列，在执行侧通过智能体规划轨迹端到端反向传播微调级联工具链，使离散工具学会协同自适应。**

## 方法详解

### 整体框架
OPERA 采用单阶段全局规划与级联端到端执行架构。给定退化图像 $I_{\text{LQ}}$，VLM 规划智能体在单次前向推理中完成视觉退化感知、思维链推理并一次性输出全局工具序列计划 $\mathcal{P}=[M_1, M_2, \dots, M_K]$，彻底避免了多轮迭代中局部贪心带来的次优解。随后，被选中的专有恢复工具按顺序级联执行：以 $x_0 = I_{\text{LQ}}$ 为起点，每一步计算 $x_k = M_k(x_{k-1})$，直至输出最终恢复图像 $I_{\text{pred}} = x_K$。在训练阶段，规划智能体通过 GRPO 强化学习探索庞大的组合规划空间；而底层工具则在智能体采样的规划路径下进行端到端联合反向传播，将最终图像与清晰真实图像（GT）的多维度目标直接回传至各工具参数，消除级联分布偏移。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["输入退化图像<br/>I_LQ"] --> B["单阶段全局规划智能体<br/>VLM 视觉感知与思维链推理"]
    subgraph SG1 ["规划优化：GRPO 强化学习"]
        direction TB
        B --> C["输出完整恢复计划<br/>P = [M_1, M_2, ..., M_K]"]
        C --> D["四元复合奖励计算<br/>R = R_q × R_d × R_f × R_c"]
        D -.->|组内优势归一化梯度更新| B
    end
    C --> E["级联工具执行链<br/>x_k = M_k(x_{k-1})"]
    subgraph SG2 ["执行优化：端到端协同微调"]
        direction TB
        E --> F["最终恢复图像<br/>I_pred = x_K"]
        F --> G["渐进式多维度退火损失<br/>L_L1 / L_VGG / L_LPIPS / L_NR"]
        G -.->|跨工具反向传播梯度| E
    end
    F --> H["最终高质量输出图像"]
```

### 关键设计

**1. 单阶段全局规划与四元复合强化学习奖励：摆脱局部贪心与硬编码匹配**

传统智能体采用“感知-单步动作-局部评价”的多轮交互或基于退化检测结果的硬匹配规则，不仅推理延迟随轮次倍增，更容易陷入局部最优。OPERA 基于在图像质量评估（IQA）上预训练的 VisualQualityR1（基于 Qwen2.5-VL-7B-Instruct）构建规划智能体，采用单阶段（single-shot）直接生成全局工具调用计划。由于组合规划空间极其庞大且缺乏人工标注的真值计划，OPERA 采用群组相对策略优化（GRPO）算法进行端到端强化学习，采样组大小设为 $G=8$。

为引导智能体在庞大离散空间中稳定探索并兼顾思维与决策一致性，OPERA 构建了乘积形式的四元复合奖励函数：
$$R = R_q \times R_d \times R_f \times R_c$$
其中恢复质量奖励 $R_q \in \mathbb{R}^+$ 是核心目标，由全参考（PSNR、SSIM、LPIPS）与无参考（CLIP-IQA、MUSIQ）指标加权得出；退化预测辅助奖励 $R_d \in [0, 1]$ 计算模型预测退化集合与真值退化集合的 F1 分数，作为引导初期探索的显式辅助监督；格式奖励 $R_f \in \{0, 1\}$ 严格约束 `<think>`、`<degradation>` 与 `<answer>` 的规范结构；一致性奖励 $R_c \in \{0, 1\}$ 则引入评判大模型（Pangu-Embedded-7B）对推理思维过程与最终输出工具序列的逻辑推导一致性进行判断。消融表明，乘积形式与一致性奖励有效遏制了强化学习中模型放弃思考（collapse into non-thinking）的长度坍缩缺陷。

**2. 智能体引导的工具级联端到端协同微调：化解级联分布偏移**

现有方法将各个图像恢复模型视作固定不可变的静态黑盒，但独立训练的单退化工具在处理前序工具遗留的中间伪影时，常常因输入分布改变而失效。OPERA 提出由智能体规划引导的端到端工具微调策略。在训练阶段，智能体充当高阶采样器，诱导生成多样化的工具调用链；梯度则从最终输出图像 $I_{\text{pred}}$ 直接通过可微计算链逆向传播至链路上的每一个参与工具：
$$x_0 = I_{\text{LQ}}, \quad x_k = M_k(x_{k-1}), \quad I_{\text{pred}} = x_K$$
这种端到端微调赋予了各个专有工具自适应协作能力。误用分析实验（Misuse Experiment）证明，当把独立预训练工具强制应用于没有任何退化的高质量清晰图像时，传统工具会引发高达 40.80 dB 的明显破坏（产生过度模糊或伪影）；而经过 OPERA 联合微调后的工具学会了自适应放行，在清晰图像上仍保持 48.11 dB 的保真度（PSNR 提升 +7.31 dB，LPIPS 降低 0.073），同时在单退化本职任务上未发生灾难性遗忘。

**3. 渐进式多维度退火损失设计：平滑从像素对齐到感知真实度的过渡**

级联多阶段工具在训练初期如果直接引入复杂的感知损失与无参考判别，容易因输出未对齐产生震荡甚至梯度爆炸。为此，OPERA 设计了基于余弦退火的渐进式损失调度策略（Progressive Loss Schedule），在前 30% 的训练周期（$T = \lfloor 0.3E \rfloor$）内实现从像素级保真度向感知与真实感的多维度平滑过渡：
$$\gamma(e) = \frac{1}{2} \left(1 - \cos\left(\pi \cdot \frac{e}{T}\right)\right), \quad e \in [1, T]$$
总损失函数由像素 L1 损失、VGG 感知损失、LPIPS 相似度损失以及无参考质量损失（MUSIQ、CLIP-IQA）加权构成：
$$\mathcal{L} = w_{\text{L1}}(e) \mathcal{L}_{\text{L1}} + w_{\text{VGG}}(e) \mathcal{L}_{\text{VGG}} + w_{\text{LPIPS}}(e) \mathcal{L}_{\text{LPIPS}} + w_{\text{MUSIQ}}(e) \mathcal{L}_{\text{MUSIQ}} + w_{\text{CLIPIQA}}(e) \mathcal{L}_{\text{CLIPIQA}}$$
在退火过渡期内，$w_{\text{L1}}$ 从 1.0 平滑衰减至目标值 0.4，其余感知与无参考项的权重从 0 渐进提升至预设目标值（VGG: 0.1, LPIPS: 0.15, MUSIQ: 0.1, CLIP-IQA: 0.1）。这种机制确保了级联网络先稳固建立基本几何与像素对齐，再精细优化高频纹理与真实视觉感官。

### 一个完整示例
以一张同时包含“运动模糊 + 散焦模糊 + 噪声”的复杂退化图像为例：
1. **视觉感知与思维**：VLM 接收图像输入，在 `<think>` 中分析图像受到双重模糊导致的高频严重缺失与高斯斑点噪声干扰，判定若先去模糊会放大噪声高频，因此决定先滤除噪声，并认识到单次去模糊不足以恢复极端扩散核。
2. **退化与计划生成**：模型在 `<degradation>` 输出 `['noise', 'motion_blur', 'defocus_blur']`，随后在 `<answer>` 中一次性输出包含 4 次工具调用的完整全局计划：`['restormer.gaussian_denoise_25', 'restormer.defocus_deblur', 'xrestormer.deblur', 'restormer.motion_deblur']`。
3. **协同级联执行**：首先由去噪工具平滑背景高斯噪声，接着散焦去模糊与专用运动去模糊交替执行细化边缘。由于工具经过端到端协同微调，去模糊网络不会被第一阶段去噪引入的微弱残差误导，最终生成边界清晰、无过度平滑伪影的高清图像。

### 损失函数 / 训练策略
- **智能体优化**：采用 verl 框架实现 GRPO 分布式训练，批大小为 32，采样组 $G=8$，学习率遵循轻量微调规范，奖励信号标准化为优势值 $A_i = (R_i - \text{mean}) / \text{std}$。
- **工具优化**：基于 2 张 NVIDIA H20 GPU（96 GiB）进行 PyTorch DDP 训练，加载涵盖 Restormer、X-Restormer、SwinIR 的 15 个模型权重（每个模型约 26M 参数，~100MB）。裁剪尺寸 $128 \times 128$，GPU 单卡批大小为 2，采用 Adam 优化器，学习率设为超低精细率 $1 \times 10^{-6}$，梯度裁剪范数设为 0.5。总训练数据采样 145 种复合退化共约 16,000 张图像，单/双/三退化采样比例设为 1:3:5。

## 实验关键数据

### 主实验
在 AgenticIR 构建的 Group A、Group B（双退化组合）以及最严苛的 Group C（三退化组合）基准测试集上（共 1,440 张测试图像），OPERA 与主流 All-in-One 模型及最新智能体方法进行系统性对比。

| 方法类型 | 方法 | Group A (PSNR / SSIM / LPIPS↓) | Group B (PSNR / SSIM / LPIPS↓) | Group C (PSNR / SSIM / LPIPS↓) |
|---|---|---|---|---|
| All-in-One | AirNet | 19.13 / 0.60 / 0.43 | 19.31 / 0.66 / 0.37 | 17.95 / 0.51 / 0.58 |
| All-in-One | PromptIR | 20.06 / 0.61 / 0.41 | 20.47 / 0.67 / 0.34 | 18.51 / 0.52 / 0.58 |
| All-in-One | MiOIR | 20.84 / 0.66 / 0.37 | 20.56 / 0.69 / 0.32 | 15.63 / 0.49 / 0.54 |
| All-in-One | DA-CLIP | 19.58 / 0.60 / 0.43 | 18.56 / 0.59 / 0.44 | 18.53 / 0.53 / 0.53 |
| All-in-One | InstructIR | 18.03 / 0.58 / 0.44 | 18.34 / 0.62 / 0.41 | 17.09 / 0.51 / 0.56 |
| All-in-One | AutoDIR | 19.64 / 0.63 / 0.40 | 19.90 / 0.66 / 0.35 | 18.61 / 0.54 / 0.50 |
| Agentic | AgenticIR | 21.04 / 0.68 / 0.31 | 20.55 / 0.70 / 0.31 | 18.82 / 0.55 / 0.45 |
| Agentic | MAIR | 21.02 / 0.67 / 0.30 | 20.92 / 0.70 / 0.28 | 19.42 / 0.55 / 0.41 |
| Agentic | 4KAgent | 21.48 / 0.67 / 0.30 | 20.95 / 0.67 / 0.30 | 19.77 / 0.56 / 0.43 |
| Ours | **Ours (Planning)** | 22.32 / 0.71 / 0.33 | 22.28 / 0.75 / 0.31 | 20.75 / 0.61 / 0.47 |
| Ours | **Ours (Full)** | **24.81 / 0.77 / 0.23** | **24.63 / 0.78 / 0.20** | **23.04 / 0.66 / 0.30** |

在感知质量指标上，Ours (Full) 的 CLIP-IQA 在 Group A/B/C 分别达到 0.72 / 0.71 / 0.72，大幅领先 4KAgent（0.55 / 0.55 / 0.52）与 AgenticIR（0.45 / 0.46 / 0.39）。

### 消融实验

**1. 退化采样比例与协同执行微调消融**

| 训练配置 (采样比 + 优化范围) | Group A (PSNR / LPIPS↓) | Group B (PSNR / LPIPS↓) | Group C (PSNR / LPIPS↓) | CLIP-IQA (A / B / C) |
|---|---|---|---|---|
| 1:1:1 均衡采样 + 仅规划优化 | 21.47 / 0.35 | 20.95 / 0.34 | 19.91 / 0.52 | 0.49 / 0.50 / 0.40 |
| 1:1:1 均衡采样 + 完整端到端联合 | 22.14 / 0.29 | 21.44 / 0.27 | 20.32 / 0.40 | 0.51 / 0.52 / 0.44 |
| 1:3:5 复杂采样 + 仅规划优化 | 21.53 / 0.32 | 21.22 / 0.31 | 20.27 / 0.46 | 0.46 / 0.46 / 0.37 |
| **1:3:5 复杂采样 + 完整端到端联合** | **23.26 / 0.22** | **22.81 / 0.20** | **21.85 / 0.30** | **0.72 / 0.70 / 0.72** |

**2. 强化学习一致性奖励（Consistency Reward）消融**

| 变体设置 | Group A (PSNR / SSIM / LPIPS↓) | Group B (PSNR / SSIM / LPIPS↓) | Group C (PSNR / SSIM / LPIPS↓) |
|---|---|---|---|
| 无一致性奖励 (Planning Only) | 21.83 / 0.70 / 0.33 | 22.03 / 0.76 / 0.31 | 19.91 / 0.62 / 0.45 |
| 无一致性奖励 (Full) | 23.26 / 0.76 / 0.24 | 24.61 / 0.79 / 0.22 | 22.67 / 0.67 / 0.32 |
| 带一致性奖励 (Planning Only) | 22.32 / 0.71 / 0.33 | 22.28 / 0.75 / 0.31 | 20.75 / 0.61 / 0.47 |
| **带一致性奖励 (Full 完整模型)** | **24.81 / 0.77 / 0.23** | **24.63 / 0.78 / 0.20** | **23.04 / 0.66 / 0.30** |

### 关键发现
- **工具协同微调带来质的飞跃**：在冻结工具的条件下，“仅规划”版本已取得全面优于现有智能体的指标（Group C 达 20.75 dB）；而当开启执行端工具微调后，Group C 的 PSNR 进一步激增 +2.29 dB（达 23.04 dB），LPIPS 从 0.47 骤降至 0.30，充分印证了独立工具无法胜任级联复合恢复的初始论断。
- **智能体学会领域直觉与差异化重复策略**：智能体在 89.5% 的噪声场景中优先调度去噪工具，在 75.1% 的雨雾并存场景中选择“去雨 $\to$ 去雾”顺序；尤其引人注目的是，智能体自发学会在 97.3% 的模糊场景中重复调用去模糊工具进行迭代提精，但在去噪任务中重复调用仅占 18.7%，与退化物理特性高度契合。
- **误用实验展示高自适应性**：将微调后工具应用于纯净高清图像，相较于原始预训练工具（PSNR 40.80 dB），微调工具的 PSNR 达到 48.11 dB（+7.31 dB，LPIPS 降低 0.073），大幅降低了误调用对无退化区域的过度平滑损伤。
- **单阶段单次调用效率极高**：相比多轮重规划智能体（如 RestoreAgent 或 AgenticIR 的 5 阶段循环），OPERA 仅需 1 次 VLM 推理加上平均 2.8~4.4 次轻量模型前向，单张图像推理开销高度可控。

## 亮点与洞察
- **全局组合探索超越局部贪心**：传统图像恢复智能体受困于“检测退化-匹配工具”或“贪心看当前一步指标”，OPERA 用实证与全局 RL 证明，最优策略往往反直觉地包含非目标工具与多次重复，单阶段全局优化是发掘复杂协作模式的关键。
- **规划-执行联合双向闭环**：不仅用智能体指挥工具，更让工具梯度在智能体规划的执行路径下端到端回传，将静态工具转变为具备级联容错能力的协同网络，构思非常精妙。
- **思维一致性奖励锚定推理深度**：在强化学习探索中引入 LLM 评判思维与动作的一致性，有效解决了长轨迹推理向空洞短路坍缩的问题，对多模态 Agent 训练有普适借鉴意义。

## 局限与展望
- **工具池覆盖边界约束**：OPERA 的最终恢复上限严格取决于底层模型库的多样性与上限；若遭遇工具库未覆盖的退化类型（如极端水下畸变或非高斯复杂噪点），系统恢复能力受限。
- **端到端训练显存开销**：由于梯度反向传播须穿透整条工具级联链，显存消耗与链条长度呈线性增长（每个工具模型增加 5~6 GiB），在超长工具调用链或高分辨率图像训练时受到 GPU 显存预算制约（当前设置下最大支持约 12~14 步）。
- **单退化专有性能轻微牺牲**：多工具协同微调注重鲁棒性与抑制误破坏，在单退化干净测试基准上单个工具的 PSNR 出现了约 0.12 dB 的轻微微弱浮动。

## 相关工作与启发
- **vs RestoreAgent / AgenticIR**: 早期智能体采用启发式一对一退化匹配与多轮反思重规划机制，推理开销大且被限制在局部搜索空间；OPERA 采用单阶段全局生成 + GRPO 全局端到端学习，直接以最终全图感知质量为导向。
- **vs All-in-One 模型 (PromptIR / MiOIR)**: 单网络模型在混合退化下严重牺牲高频纹理并趋于过平滑；OPERA 组合利用各细分专有工具的高保真能力，并通过端到端协同微调解决工具间分布偏移。
- **vs SimpleCall / Q-Agent**: SimpleCall 使用 PPO 训练轻量 policy 仍遵循逐步贪心动作反馈；OPERA 通过单次生成规避局部陷阱，并将工具本身纳入反向传播训练体系。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出将工具规划生成与工具底层执行进行端到端闭环联合优化的图像恢复智能体框架，打破了静态工具与启发式规划的假设。
- 实验充分度: ⭐⭐⭐⭐⭐ 穷举分析、主基准三组复合测试、真实数据集（RTTS/LHP）泛化验证、误用实验以及显存/训练动态剖析一应俱全。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑极为严密，实证驱动发现（Section 3）与方法设计（Section 4）前后高度呼应。
- 价值: ⭐⭐⭐⭐⭐ 为解决复合图像恢复提供了崭新且可拓展的 Agent 范式，对多工具协同与端到端联合训练具重要启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Blur-Robust Detection via Feature Restoration: An End-to-End Framework for Prior-Guided Infrared UAV Target Detection](../../AAAI2026/image_restoration/blur-robust_detection_via_feature_restoration_an_end-to-end_framework_for_prior-.md)
- [\[ECCV 2026\] Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution](https://papernotes.org/ECCV2026/image_restoration/self-evolving_agentic_image_restoration_via_deliberate_planning_and_intuitive_ex/)
- [\[CVPR 2026\] FAPE-IR: Frequency-Aware Planning and Execution Framework for All-in-One Image Restoration](../../CVPR2026/image_restoration/fape-ir_frequency-aware_planning_and_execution_framework_for_all-in-one_image_re.md)
- [\[NeurIPS 2026\] LucidNFT: LR-Anchored Multi-Reward Preference Optimization for Flow-Based Real-World Super-Resolution](https://papernotes.org/NeurIPS2026/image_restoration/lucidnft_lr-anchored_multi-reward_preference_optimization_for_flow-based_real-wo/)
- [\[NeurIPS 2026\] Q-Probe: Scaling Image Quality Assessment to High Resolution via Context-Aware Agentic Probing](https://papernotes.org/NeurIPS2026/image_restoration/q-probe_scaling_image_quality_assessment_to_high_resolution_via_context-aware_ag/)

</div>

<!-- RELATED:END -->
