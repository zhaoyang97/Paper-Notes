---
title: >-
  [论文解读] GazeVLM: Active Vision via Internal Attention Control for Multimodal Reasoning
description: >-
  [ICLR 2027][VLM Reasoning][主动视觉] GazeVLM 通过在训练阶段为模型自发生成的 `<LOOK>` 边界框施加可释放的连续注意力抑制偏置，并结合 SFT 与 GRPO 将这种自上而下的空间注意力路由内化到标准 VLM 权重中，在推理时完全关闭外部偏置且无需裁剪重编码即可在 4B 骨干上将 HRBench-4k/8k 提升约 4 个点，并以约 $5\times$ 更少的输出 token 显著超越 7B 缩放智能体。
tags:
  - "ICLR 2027"
  - "VLM Reasoning"
  - "主动视觉"
  - "内部注意力控制"
  - "多模态推理"
  - "高分辨率视觉问答"
  - "GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# GazeVLM: Active Vision via Internal Attention Control for Multimodal Reasoning

**会议**: ICLR 2027  
**arXiv**: [2605.07817](https://arxiv.org/abs/2605.07817)  
**OpenReview**: [https://openreview.net/forum?id=Mmqyvcl3j5](https://openreview.net/forum?id=Mmqyvcl3j5)  
**领域**: VLM Reasoning  
**关键词**: 主动视觉, 内部注意力控制, 多模态推理, 高分辨率视觉问答, GRPO  
**网页版**: [https://papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/](https://papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/)  

## 一句话总结
GazeVLM 通过在训练阶段为模型自发生成的 `<LOOK>` 边界框施加可释放的连续注意力抑制偏置，并结合 SFT 与 GRPO 将这种自上而下的空间注意力路由内化到标准 VLM 权重中，在推理时完全关闭外部偏置且无需裁剪重编码即可在 4B 骨干上将 HRBench-4k/8k 提升约 4 个点，并以约 $5\times$ 更少的输出 token 显著超越 7B 缩放智能体。

## 研究背景与动机
尽管视觉语言模型（VLM）结合思维链（CoT）在多模态推理上取得了显著进展，但现有模型处理视觉信息的方式本质上是被动的：图像被一次性编码为静态视觉 token 序列，随着自回归推理链不断拉长，新生成的文本 token 逐渐主导因果自注意力，原始视觉特征被持续稀释。模型因此过度依赖语言先验，在多步推理中频繁出现物体幻觉或偏离图像真实空间布局的逻辑跳跃。

现有改进路线并未真正解决这一「被动感知」瓶颈。以 Kosmos-2、Ferret、Argus 为代表的 grounded reasoning 方法要求模型在文本中输出边界框坐标，但这只在文本层面建立了浅层关联，并未改变解码器在生成时如何向预编码视觉特征分配注意力；另一类以 V*、Pixel-Reasoner、Ground-R1、DeepEyes 为代表的外部缩放工具方法通过反复裁剪并重新编码局部图像块来提取细节，虽然提升了局部感知，却会向高分辨率推理上下文额外注入近千个视觉 token，同时把完整场景割裂成缺乏全局空间定位的孤立切片。

反观人类视觉认知中的主动视觉（active vision），解决复杂视觉问题既不是被动堆叠像素，也不是机械裁剪视野，而是由元认知驱动的自上而下注意控制：在保持全局周边感知的前提下，动态决定下一步看哪里，将中央凹（foveal）焦点路由到目标区域提取细节并抑制背景噪声，完成后再切回全局视角继续推理。**核心 idea：让标准 VLM 在推理链中自发生成 `<LOOK>` 边界框动作，训练期以连续高斯注意力抑制偏置作为教学信号（先 SFT 热启动、再 GRPO 优化）把空间聚焦能力内化进模型权重，部署时彻底移除该偏置，仅凭未修改的原生前向传播实现「全局感知 ↔ 局部聚焦」的自主切换，无需外部裁剪工具或新增视觉 token。**

## 方法详解

### 整体框架
GazeVLM 不改动 Qwen3-VL 等标准 VLM 的任何网络结构（视觉编码器 + 投影器 + LLM 解码器），输入图像只编码一次。推理时，模型在 `<THINK>` 思维块与 `<LOOK>` 注视动作之间交替迭代，直到输出 `<ANSWER>`。训练阶段，每个 `<LOOK>` 块会在解码器注意力 logit 上触发连续空间抑制偏置，压低目标框外无关视觉 token 的权重，并在遇到 `</LOOK>` 时释放偏置以恢复全局视野；经过 SFT 与 GRPO 两阶段训练后，部署阶段将外部偏置完全关闭（$\beta \equiv 0$），模型直接运行原生前向传播即可沿 `<LOOK>` 指示区域自主聚焦。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：图像 + 问题<br/>视觉编码器一次性提取视觉 Token"] --> B["结构化注视动作接口<br/>交替生成 &lt;THINK&gt; 与 &lt;LOOK bbox&gt;"]
    B -->|"训练期进入 &lt;LOOK&gt; 块"| C["训练期高斯注意力抑制偏置<br/>按距框欧氏距离衰减外部视觉 Token<br/>多框取 max 累积，&lt;/LOOK&gt; 释放回全局"]
    C -->|"引导策略优化"| D["两阶段内化训练<br/>精选轨迹 SFT + 几何约束 GRPO"]
    D -->|"内化进权重后关闭偏置 (β=0)"| E["部署期原生前向传播<br/>自主路由注意力并输出 &lt;ANSWER&gt;"]
```

### 关键设计

**1. 结构化注视动作接口：在原生词表交互中显式分离全局推理与局部观测**

为了在不引入外部视觉工具或新增视觉编码器的前提下让模型具备「决定看哪里」的元认知控制，GazeVLM 定义了一套轻量化的标记语法：模型在 `<THINK>...</THINK>` 中基于全局视野进行规划与综合推理，在需要核查局部细节时输出 `<LOOK at="[target]" bbox=[x1, y1, x2, y2]> [observation] </LOOK>`，最终在 `<ANSWER>...</ANSWER>` 中给出答案。这种格式将「全局定位目标」与「局部细粒度读数」拆成交替的步骤，且全程复用预编码的视觉 token，不向上下文追加任何重编码图像块。

**2. 训练期高斯注意力抑制偏置：将空间聚焦作为教学信号而非推理期外挂**

仅在文本里输出边界框坐标并不能迫使解码器真正把注意力集中到该区域，这是传统 grounded reasoning 效果受限的根源。GazeVLM 为每个视觉 token 赋予其图像块的归一化二维坐标 $p_i=(c_i,r_i)\in[0,1]^2$，当模型在训练期生成目标框 $b=[x_1,y_1,x_2,y_2]$ 时，计算每个视觉 token 到该矩形框边界的欧氏距离 $D(p_i,b)=\sqrt{\max(x_1-c_i,c_i-x_2,0)^2+\max(y_1-r_i,r_i-y_2,0)^2}$，并据此构造平台形高斯抑制偏置：

$$\beta_i(b) = -\alpha_s \frac{D^2(p_i, b)}{2\sigma^2}$$

其中 $\alpha_s=4$ 控制抑制强度，$\sigma=0.25$ 控制空间衰减宽度。框内 token 的偏置严格为 $0$（完全保留细节），框外 token 则随距离呈高斯指数衰减。为了支持跨对象比较类问题，模型在推理链中累积多个注视框 $B=\{b_1,\dots,b_K\}$ 时，对所有已注视区域取逐元素最大值 $\beta_i(B)=\max_{b\in B}\beta_i(b)$，使先前查看过的区域保持激活；一旦生成闭合标签 `</LOOK>`，偏置立即归零以恢复全局上下文。该偏置以加性方式注入解码器全部层与全部注意力头的预 softmax 分数，但通过指示函数严格限定仅作用于文本到视觉的查询：

$$\tilde{s}(q_t, k_i) = s(q_t, k_i) + \mathbf{1}_{\text{text}}(q_t)\cdot \beta_i(B_t)$$

这样既能把语言生成时的注意力拉向目标区域，又不会破坏视觉 token 之间的全局表征。最关键的是，部署时设 $\beta \equiv 0$，方程退化为骨干 VLM 的标准注意力——抑制偏置只承担训练期教学信号与正则化角色，迫使模型学会在看到自己生成的 `<LOOK>` 坐标后通过自身权重完成注意路由。

**3. 两阶段内化训练：精选轨迹 SFT 与几何约束 GRPO**

单纯靠 SFT 模仿注视格式无法让模型学会自主导航（实验证明 SFT 阶段加不加偏置几乎无差别），而直接从零做 RL 又缺乏结构化探索先验。GazeVLM 因此采用「先 SFT 热启动、再 GRPO 策略优化」的两阶段范式。数据构建源自 GQA、ChartQA、PlotQA 和 InfoVQA，先用 Qwen3-VL-235B-A22B 过滤掉单步即可答出的简单题以及 GQA 中的歧义/多答案题，再在「无神谕（No Oracle）」约束下为每题生成 10 条候选轨迹，经两步严格筛选得到 11,080 条高质量 SFT 轨迹：第一步检查格式完整度与答案正确性，并对注视次数打分（鼓励 2–3 次跨区域 `<LOOK>`，惩罚超过 5 次的冗余注视）；第二步将预测框叠加回原图，让教师模型核查 `<LOOK>` 内描述是否与框内视觉证据一致，不符则修正坐标或丢弃。

进入 GRPO 阶段前，先用 SFT 模型对训练集采样 8 次 rollout，剔除接近 100% 正确的过易样本与 0% 正确的过难样本，保留 4,453 条中等难度样本。GRPO 在开启抑制偏置的条件下采样 $G=8$ 条补全轨迹，并用包含 6 项的复合奖励函数优化策略：

$$R(c) = R_{\text{correct}}(c) + R_{\text{format}}(c) + R_{\text{bbox}}(c) + R_{\text{overlap}}(c) + R_{\text{excess}}(c) + R_{\text{len}}(c)$$

其中正确性奖励 $R_{\text{correct}}$ 将答案准确度与有效注视指示器 $\mathbf{1}_{\text{gaze}}(c)$（至少含一个面积在 $[0.005,0.95]$ 且观测非空的 `<LOOK>`）耦合：答对且有效注视得 $+1.5$，答对但无注视仅得 $+0.7$，答错有注视 $-0.2$，答错无注视 $-0.5$，无 `<ANSWER>` 扣 $-1.0$，防止模型绕过视觉查证直接蒙猜。同时给予格式奖励 $R_{\text{format}}=0.15$ 与有效框比例奖励 $R_{\text{bbox}}=0.10\times N_{\text{valid}}/N_L$，并用平均成对交并比惩罚重复看同一区域（$R_{\text{overlap}}=-0.15\times\overline{\text{IoU}}$）、惩罚过度循环（$N_L\ge 11$ 时 $R_{\text{excess}}=-0.15$）以及超出 500 词的线性长度惩罚，从而驱动模型学会精简、精准的主动注视策略。

### 损失函数 / 训练策略
实验主要基于 `Qwen3-VL-4B-Instruct`（并验证了向 `Qwen3.5-4B-Think` 的迁移），采用 LoRA 微调（$r=64,\alpha=256,\text{dropout}=0.05$，覆盖全部线性投影层 `q/k/v/o/gate/up/down_proj`）。SFT 阶段使用标准交叉熵损失（前向开启抑制偏置），在 11,080 条轨迹上训练 3 个 epoch，学习率 $1\times 10^{-5}$。GRPO 阶段以冻结的 SFT 模型为参考策略 $\pi_{\text{ref}}$，在 4,453 条样本上训练 1 个 epoch，学习率 $5\times 10^{-6}$，每题采样 $G=8$ 条 rollout，KL 散度系数 $\beta$ 在前 50% 训练步中从 $0.04$ 线性衰减至 $0.01$，以便策略在正确性信号成熟后安全偏离 SFT 先验。抑制偏置超参固定为 $\alpha_s=4,\sigma=0.25$，全部训练在 $8\times\text{A100-80GB}$ GPU 上完成；评测采用贪心解码并由 `gpt-oss-120b` 裁判打分（在 1,600 条 HRBench 样本上与严格字符串匹配的一致率达 99.8%）。

## 实验关键数据

### 主实验
下表汇总了 GazeVLM 在图表/数学推理、通用视觉推理与高分辨率基准上的表现（所有 GazeVLM 结果均在**关闭外部抑制偏置**的原生前向传播下测得）：

| 模型 / 方法 | ChartQA | MathVista | MMBench | MMStar | CV-Bench | HRBench-4k | HRBench-8k |
|-------------|---------|-----------|---------|--------|----------|------------|------------|
| OpenAI-o1（闭源） | - | 73.9 | - | - | - | - | - |
| GPT-4o（闭源） | - | - | - | - | 66.0 | 59.0 | 55.5 |
| Qwen2.5-VL-7B | 83.3 | 67.9 | 83.8 | 57.9 | 73.7 | 68.5 | 59.5 |
| Pixel-Reasoner-7B（RL 缩放） | - | - | - | - | - | 74.0 | 66.9 |
| Ground-R1-7B（RL 缩放） | - | - | - | - | - | 75.0 | 71.1 |
| DeepEyes（RL 缩放） | - | 70.1 | - | - | - | 75.1 | 72.6 |
| Qwen3-VL-4B（基座） | 83.2 | 71.7 | 87.7 | 67.3 | 83.4 | 79.5 | 73.6 |
| GazeVLM (w/o gaze bias) | 85.5 | 68.1 | 88.7 | 67.1 | 84.5 | 79.0 | 74.4 |
| **GazeVLM (Ours, Qwen3-VL-4B)** | **85.8** | **73.3** | **89.2** | **69.0** | **85.4** | **83.4** | **78.0** |
| $\Delta$（vs Qwen3-VL-4B） | +2.6 | +1.6 | +1.5 | +1.7 | +2.0 | +3.9 | +4.4 |
| Qwen3.5-4B-Think（基座） | 83.1 | 68.8 | 88.0 | 65.4 | 84.5 | 83.0 | 78.4 |
| **GazeVLM-Qwen3.5 (Ours)** | **85.8** | **77.4** | **90.0** | **71.2** | **86.2** | **86.9** | **82.1** |
| $\Delta$（vs Qwen3.5-4B-Think） | +2.7 | +8.6 | +2.0 | +5.8 | +1.7 | +3.9 | +3.7 |

### 消融实验
**表 1：训练阶段（SFT vs GRPO）与训练期注意力抑制偏置的消融（推理期均关闭偏置）**

| 配置 | 训练期启用 Gaze Bias | MathVista | MMStar | ChartQA | HRBench-4k | HRBench-8k |
|------|----------------------|-----------|--------|---------|------------|------------|
| Qwen3-VL-4B（基座） | ✗ | 71.7 | 67.3 | 83.2 | 79.5 | 73.6 |
| 仅 SFT | ✗ | 68.7 | 65.9 | 83.7 | 79.8 | 76.0 |
| 仅 SFT | ✓ | 68.4 | 65.7 | 83.8 | 80.0 | 73.5 |
| SFT + GRPO（被动定位基线） | ✗ | 68.1 | 67.1 | 85.5 | 79.0 | 74.4 |
| **SFT + GRPO（完整 GazeVLM）** | ✓ | **73.3** | **69.0** | **85.8** | **83.4** | **78.0** |

**表 2：计算效率与主动视觉行为对比（HRBench-4k / 8k，对比外部裁剪智能体 DeepEyes）**

| 方法 | 4k Tokens/Trace ↓ | 4k Calls/Trace ↓ | 4k 准确率 ↑ | 8k Tokens/Trace ↓ | 8k Calls/Trace ↓ | 8k 准确率 ↑ |
|------|-------------------|------------------|------------|-------------------|------------------|------------|
| Qwen3-VL-4B-Instruct | 113.5 | 0.0 | 79.5 | 125.2 | 0.0 | 73.6 |
| DeepEyes（外部 ZOOM 裁剪） | 1325.0 | 1.81 | 75.1 | 1268.0 | 1.71 | 72.6 |
| **GazeVLM（内部 `<LOOK>`）** | **265.9** | **1.19** | **83.4** | **292.9** | **1.19** | **78.0** |
| 相对 DeepEyes 收益 | 4.98× 更少 | 1.52× 更少 | +8.3% | 4.33× 更少 | 1.43× 更少 | +5.4% |

### 关键发现
- **增益来自「GRPO + 注意力偏置」的协同，而非单纯数据或 SFT**：与共享完全相同数据、提示词与奖励的被动定位基线 `GazeVLM (w/o gaze bias)` 相比，启用训练期抑制偏置在 MathVista 上高出 5.2 分、HRBench-4k 高出 4.4 分、HRBench-8k 高出 3.6 分；而在仅 SFT 阶段加偏置并无优势（甚至 HRBench-8k 略低），说明 SFT 只教会了语法格式，真正让模型学会把注意力路由到目标区域的是带偏置的 GRPO 探索。
- **教学信号已被成功内化，推理期无需保留偏置**：在 200 条 HRBench 样本上，测量 `<LOOK>` 块内文本最关注的 top-$k$ 视觉 token 与框内 $k$ 个视觉 token 的 IoU，基座模型在相同轨迹下仅为 $0.130\pm 0.009$，关闭偏置的 GazeVLM 跃升至 $0.360\pm 0.018$，而推理期强行再叠加偏置也只略升至 $0.440\pm 0.018$，且端到端准确率反而略降（MathVista 69.4 vs 73.3，HRBench-4k 82.5 vs 83.4，HRBench-8k 76.5 vs 78.0）。
- **`<LOOK>` 动作对细节提取具有因果作用**：在 200 条 HRBench 子集上推理期禁用 `<LOOK>` 块（仅允许 `<THINK>` 与 `<ANSWER>`），准确率在 HRBench-4k 上从 82.0 跌至 76.0（-6.0），在 HRBench-8k 上从 76.0 跌至 71.0（-5.0），错误分析显示新增失误主要集中在细粒度视觉细节漏读。
- **极高的推理效率优势**：相较通过裁剪重编码实现「用图像思考」的 DeepEyes，GazeVLM 图像只编码一次，输出 token 减少 $4.33\times\text{–}4.98\times$，视觉调用次数更少（1.19 vs 1.71–1.81），同时在 4B 参数量下反超 7B 缩放智能体 5–12 个点。

## 亮点与洞察
- **「训练期注意力偏置、部署期零改动」的内化范式**：将外部注意力调制当作脚手架式的教学信号（teaching signal），训练结束后直接撤掉，既避免了推理期自定义内核或显式解析坐标的工程负担，又证实 VLM 权重本身足以习得自上而下的空间注意路由。
- **仅调制 text-to-vision 查询且多框取 max 累积**：用指示函数 $\mathbf{1}_{\text{text}}(q_t)$ 保护视觉内部全局表征不被破坏，同时通过 $\max_{b\in B}\beta_i(b)$ 跨步保留历史注视区域并在 `</LOOK>` 后一键释放，优雅地复现了「全局定位 → 局部细读 → 多区对比 → 回归全局」的主动视觉闭环。
- **可迁移的元认知计算控制思路**：这种「生成控制标记 → 训练期施加内部计算偏置 → GRPO 内化 → 推理期原生执行」的思路不局限于二维图像空间，同样可迁移至长视频的关键帧时间聚焦、长文档的段落注意力路由，甚至多模态智能体的记忆检索控制。

## 局限与展望
- **原生分辨率信息瓶颈（作者承认）**：由于 GazeVLM 从不重新裁剪或以更高分辨率重编码局部图像块，当目标在原生编码分辨率下仅占极少数像素（如 V* 中的极端小目标）时，信息在初始 tokenization 阶段即已丢失，仅靠注意力重加权无法恢复；未来可探索「内部注视优先、信心不足时回退至局部重编码」的混合策略。
- **过度注视倾向（作者承认）**：训练轨迹筛选只保留了包含成功 `<LOOK>` 的样本，且 GRPO 奖励对含注视的正确答案给予更高分（+1.5 vs +0.7），导致模型即使在全局一眼可见答案的简单问题上也倾向于发起 `<LOOK>`；混入合理的无注视样本并按需奖励全局直答可进一步降低冗余推理成本。
- **模型规模与跨任务边界待验证**：实验目前集中在 4B 级别的 Qwen3-VL / Qwen3.5 骨干上，尚未验证该内化机制在更大参数量（如 32B/72B）或视频、多图、GUI 操作等动态场景下的扩展规律与泛化上限。

## 相关工作与启发
- **vs DeepEyes / Pixel-Reasoner / Ground-R1（外部缩放工具类 RL VLM）**：它们通过生成裁剪动作调用外部工具，将局部图像块重新送入视觉编码器并追加大量视觉 token；GazeVLM 完全在预编码特征上做内部注意力路由，不增加视觉 token、输出短近 $5\times$ 且保持全局空间连贯性，但面对原生分辨率已丢失像素的极端微小物标时不如物理放大。
- **vs Kosmos-2 / Ferret / Argus（被动 Grounded Reasoning）**：它们让模型在文本中输出边界框坐标，但解码器注意力不受坐标约束，本质仍是被动感知；GazeVLM 的消融实验（`w/o gaze bias`）直接证明，只有将坐标与训练期注意力抑制偏置绑定并经 GRPO 内化，才能在 MathVista 与 HRBench 上带来质的飞跃。
- **vs VCD / ASCD（推理期注意力引导与对比解码）**：它们在测试时通过对比解码或手动调节注意力头来抑制单步问答幻觉，引入额外推理开销且难以适应多步动态推理；GazeVLM 将注意力调控前移到训练阶段并交由模型自主通过 `<LOOK>` 触发，部署期零额外前向开销。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将人类主动视觉转化为「训练期可释放注意力抑制偏置 + 部署期权重内化」的思路非常干净且反直觉有效。
- 实验充分度: ⭐⭐⭐⭐⭐ 不仅覆盖 7 个多模态基准和两个 4B 骨干，还设计了同数据被动定位基线、注意力 IoU 内化验证、禁用 `<LOOK>` 因果干预、推理期开关偏置对比与裁判一致性检验。
- 写作质量: ⭐⭐⭐⭐⭐ 动机紧扣认知科学与 VLM 痛点，公式简洁克制，机制分析层层递进，可读性极高。
- 价值: ⭐⭐⭐⭐⭐ 为高分辨率多模态推理提供了免外部工具、零架构改动、高能效的新范式，对 VLM 后训练与测试时扩展极具启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Progressive Multimodal Reasoning via Active Retrieval](../../ACL2025/vlm_reasoning/progressive_multimodal_reasoning_via_active_retrieval.md)
- [\[ICLR 2026\] CompoDistill: Attention Distillation for Compositional Reasoning in Multimodal LLMs](../../ICLR2026/vlm_reasoning/compodistill_attention_distillation_for_compositional_reasoning_in_multimodal_ll.md)
- [\[NeurIPS 2025\] FlexAC: Towards Flexible Control of Associative Reasoning in Multimodal Large Language Models](../../NeurIPS2025/vlm_reasoning/flexac_towards_flexible_control_of_associative_reasoning_in_multimodal_large_lan.md)
- [\[AAAI 2027\] Harnessing MLLMs through Stateful Active Perception for 3D Fine-Grained Embodied Reasoning](../../AAAI2027/vlm_reasoning/harnessing_mllms_through_stateful_active_perception_for_3d_fine-grained_embodied.md)
- [\[ECCV 2026\] ScAle: Attention Head Scaling as a Minimal Adapter for Spatial Reasoning in Vision–Language Models](../../ECCV2026/vlm_reasoning/scale_attention_head_scaling_as_a_minimal_adapter_for_spatial_reasoning_in_visio.md)

</div>

<!-- RELATED:END -->
