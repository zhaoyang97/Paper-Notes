---
title: >-
  [论文解读] AdaCodec: A Predictive Visual Code for Video MLLMs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][多模态VLM][视频多模态大模型] AdaCodec 将预测编码思想引入视频 MLLM 视觉接口，仅对高预测成本帧分配完整 ViT token，而对可预测帧提取紧凑的运动与残差 P-token，在节约超 84% 视觉 token 的同时大幅降低首字时延并全面超越独立逐帧 RGB 基线。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "视频多模态大模型"
  - "预测视觉编码"
  - "运动残差表征"
  - "自适应GOP"
  - "高效视频理解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AdaCodec: A Predictive Visual Code for Video MLLMs

**会议**: NeurIPS 2026  
**arXiv**: [2606.02569](https://arxiv.org/abs/2606.02569)  
**论文**: [https://arxiv.org/abs/2606.02569](https://arxiv.org/abs/2606.02569)  
**代码**: [https://HaowenHou.github.io/AdaCodec-Page/](https://HaowenHou.github.io/AdaCodec-Page/)  
**领域**: 多模态VLM  
**关键词**: 视频多模态大模型, 预测视觉编码, 运动残差表征, 自适应GOP, 高效视频理解  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/](https://papernotes.org/NeurIPS2026/multimodal_vlm/adacodec_a_predictive_visual_code_for_video_mllms/)  

## 一句话总结
AdaCodec 用完整 ViT token 表示参考帧，用紧凑的运动残差 P-token 表示可预测帧：在五个通用视频基准的效率实验中节省 84.7% 的视觉 token 并降低首 token 时延，在可比 token 预算下则在 11 项基准上均优于逐帧 RGB 基线。

## 研究背景与动机
随着视频多模态大语言模型（Video MLLMs）从短片段理解迈向长视频分析、细粒度时序推理和低时延交互，模型对长时序覆盖与高帧率密集事件捕捉的需求急剧上升。然而，现有视频 MLLM 的视觉接口几乎停留在「逐帧独立 RGB 编码」的原始范式：将采样视频拆分为离散帧，每帧独立通过 ViT 提取数百个视觉 token，再顺序拼接入大语言模型上下文中。由于自然视频在时间维度具有极强的局部相关性，相邻帧之间绝大部分背景、静态物体和宏观布局完全重合，这种独立编码方式不断向 LLM 上下文注入海量重复信息，导致 token 数量随采样帧数线性膨胀，使模型深陷覆盖范围与计算开销不可调和的矛盾之中。

以往的高效视频 MLLM 方案多通过关键帧抽样选择、帧内/跨帧 token 动态剪枝聚类，或引入流式稀疏记忆机制来缓解上下文压力。但这些方案不论在何处压缩，其保留的视觉证据底层依然脱胎于独立 RGB 帧，未曾触碰「逐帧重复表达」这一核心冗余根源。另一类工作尝试引入传统视频编解码器（如 H.264/HEVC）生成的运动矢量与残差，但此类方法直接受制于面向人类视听与比特率优化的标准化码流格式，其非规则分块与特定语法并不匹配现代 ViT patch 结构与 LLM 的多模态表征空间。

受认知神经科学中人脑视觉皮层「仅对预期外偏差进行前馈传递」的预测编码理论启发，本文提出直接革新视频 MLLM 的视觉输入接口：在时序强相关的视频序列中，模型真正需要传输的是「前序上下文未能解释的动态变化」。**核心 idea：构建面向 MLLM 的自适应预测视觉编码接口 AdaCodec，依据帧级预测成本自适应划分 GOP，仅在预测成本突增的关键帧投入完整 ViT token，而在中间过渡帧提取仅含运动与残差的极紧凑 P-token，在视觉进入大模型前彻底消除时序冗余。**

## 方法详解

### 整体框架
AdaCodec 不为每个采样帧都生成一套完整的 RGB token，而是先用运动残差编码估计「上一采样帧能解释当前帧多少」，再复用预测成本做自适应 GOP 划分（GOP，即图像组）。每组以独立编码的 I 帧开头，之后的 P 帧只记录相对上一采样帧的运动和残差；双分支视觉词元化分别生成完整的 I 帧 token 和紧凑的 P-token，再按时间顺序送入大语言模型（LLM）。两阶段对齐只在训练时使用，推理不需要教师或辅助预测器。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["采样 RGB 帧"] --> B["运动残差编码<br/>匹配相邻帧的宏块"]
    A -->|原始 RGB| C["自适应 GOP 划分"]
    B -->|运动、残差与预测成本| C
    C -->|I 帧 RGB / P 帧五通道张量| D["双分支视觉词元化<br/>主 ViT / P-tokenizer"]
    D -->|按时序组装 token| F["LLM 生成回答"]
    D -.->|仅训练| E["两阶段对齐<br/>教师特征对齐与指令微调"]
```

### 关键设计

**1. 运动残差编码：用上一采样帧解释当前画面的变化**

播放器需要生成可传输、可重建的码流，AdaCodec 则要给 ViT 提供规则的输入，因此用与 patch 网格对齐的 $16\times 16$ 宏块。对当前帧的宏块 $b$，它在上一采样帧的扩大局部窗口内做六边形搜索和局部细化，而不是每次都回到 GOP 的首帧。搜索比较的成本是像素绝对差和（SAD）加上位移惩罚：

$$\ell_t^b(d) = \mathrm{SAD}(x_t^b, x_{t-1}^{b+d}) + \lambda \|d\|_1$$

扩大窗口是为了容纳低帧率采样下更大的位移；匹配质量接近时，惩罚项偏向较小的位移。选出的位移 $m_t^b$ 从当前块指向匹配的参考块。当前块减去匹配块，得到三通道有符号 RGB 残差；再把二维位移广播到块内每个像素，与残差拼成五通道张量 $u_t=[r_t,M_t]$。输出直接供 P-tokenizer 使用，不必生成或解析播放码流。

**2. 自适应 GOP 划分：复用匹配成本决定何时刷新参考帧**

固定间隔会在静态片段反复重发相似画面，也可能在切镜头后仍把新画面当成小幅变化。AdaCodec 直接把选中位移对应的块成本相加，得到帧级预测成本（pcost）$\ell_t = \sum_b \ell_t^b(m_t^b)$，不用再跑一遍场景分析。首帧总是 I 帧；之后若 $\ell_t>\gamma$，或当前组已经有 $K_{\max}=16$ 个 P 帧，就把当前帧用作下一组的 I 帧，否则保留它的五通道张量作为 P 帧。阈值在训练集上以每组 P 帧数的中位数为 8 来校准，评测沿用同一阈值。上限是 16 个 P 帧，算上 I 帧后整组最多 17 帧。

**3. 双分支视觉词元化：全量保留参考画面，压缩帧间变化**

冻结的主 ViT 把 I 帧 RGB 编为 $N_I=256$ 个 token。P-tokenizer 从预训练 ViT 初始化：五通道输入层沿用 RGB 卷积核，将新增的两路运动通道权重置零。它在 patch 序列后追加 $N_L$ 个可学习的潜在 token；块注意力掩码让潜在 token 读取所有 patch，但不让 patch 反向读取潜在 token，最终只取潜在 token 的输出。Qwen3-VL 实现把单帧输入复制为一对以适配 Conv3D，并保留 DeepStack 的中间层注入；两路都使用原有的 $2\times 2$ 空间合并层，P 帧得到 $N_P=N_L/4=16$ 个 P-token。

P-token 加上时间位置编码后，与 I 帧 token 按时间顺序插入多模态提示。含 $K$ 个 P 帧的一组只需 $N_I+KN_P$ 个 token，而逐帧 RGB 编码需要 $(K+1)N_I$ 个。论文表 3 报告：在 17 帧上限处节省 88.2%，按全评测视频的平均 GOP 长度计算则节省 84.6%。

### 一个完整示例

假设首帧之后，连续 8 帧的预测成本都低于阈值。首帧用 256 个 token，后 8 帧各用 16 个 P-token，一组共 384 个 token，而逐帧 RGB 编码需要 2,304 个。第 10 帧若切换场景、预测成本超过阈值，就不作为第 9 帧的增量送入模型，而是用完整 RGB 开启下一组；下一帧再与这张新画面做块匹配。这里的帧序列是示意，token 数按论文配置计算。

### 损失函数 / 训练策略

两阶段对齐先让 P-token 保留足以解释变化的视觉信息，再让 LLM 学会读取这种输入。第一阶段冻结共享权重的参考帧编码器和目标帧教师编码器。只训练 P-tokenizer 与辅助 Transformer：后者根据 I 帧特征和中间的 P-token 预测目标帧的 RGB 教师特征 $z^T$，并最小化预测误差与余弦距离之和：

$$\mathcal{L}_{\text{stage1}} = \|\hat{z}^T - z^T\|_1 + \big(1 - \cos(\hat{z}^T, z^T)\big)$$

第二阶段移除辅助预测器，冻结所有视觉模块，在固定视觉 token 预算内沿视频时间轴均匀抽取多个 GOP 并维持原顺序。只更新 LLM，用混合视觉 token 和文本指令作条件，按标准自回归损失预测答案的下一个 token。

## 实验关键数据

### 主实验
以 Qwen3-VL-8B 为基座，论文在 11 个基准上比较两种设置。两边均以 2 FPS 采样时，长视频的预算上限为 32k 对 224k，时序和通用任务的实际 token 用量约为基线的 1/7；AdaCodec 在 9 项上得分更高，但在 Video-MME 和 NExT-QA 上分别低 0.2 和 0.3 分。在可比视觉 token 预算下，长视频均设 224k 上限，时序和通用任务则将 AdaCodec 从 2 FPS 提至 16 FPS，使总用量在统计上接近基线；此时 11 项均优于逐帧 RGB 基线。

| 评测基准类别 | 评测数据集 | 指标 | Qwen3-VL-8B 基线 (224k) | AdaCodec (1/7 预算) | AdaCodec (同等预算) | 同预算提升 |
|-------------|-----------|------|------------------------|-------------------|-------------------|-----------|
| 长视频理解 | MLVU (test) | Macro Avg | 62.2 | 62.7 | **65.3** | +3.1 |
| 长视频理解 | LongVideoBench (val) | Accuracy | 62.4 | 63.2 | **67.8** | +5.4 |
| 长视频理解 | LVBench (test) | Accuracy | 58.0 | 58.2 | **58.4** | +0.4 |
| 时序动作推理 | TempCompass (test) | MCQ Acc | 74.3 | 75.8 | **75.9** | +1.6 |
| 时序动作推理 | MotionBench (val) | Accuracy | 56.9 | 58.8 | **59.9** | +3.0 |
| 时序动作推理 | TOMATO (test) | Accuracy | 35.7 | 39.8 | **40.0** | +4.3 |
| 通用视频理解 | Video-MME (test) | Accuracy | 75.2 | 75.0 | **75.5** | +0.3 |
| 通用视频理解 | MVBench (test) | Accuracy | 68.7 | 75.3 | **76.6** | +7.9 |
| 通用视频理解 | NExT-QA (test) | Accuracy | 83.4 | 83.1 | **84.2** | +0.8 |
| 通用视频理解 | PerceptionTest (val) | Accuracy | 72.7 | 75.1 | **80.5** | +7.8 |
| 通用视频理解 | EgoSchema (test) | Accuracy | 69.8 | 70.2 | **70.4** | +0.6 |

论文表 4 在 5 个通用基准的 11,347 个不同视频上报告：每个视频的平均视觉 token 数从 55,893.2 降至 8,550.4（减少 84.7%），平均得分从 74.0 升至 75.7。首 token 时延（TTFT）从 9.26 秒降至 1.62 秒；计入 CPU 构建预测码的 0.12 秒后为 1.74 秒，仍快 5.3 倍。表中端到端时延从 11.18 秒降至 3.20 秒，但峰值 GPU 显存从 34.6 GB 升至 36.5 GB；附录 E 将额外显存归因于约 576M 参数的 P-tokenizer 分支。

### 消融实验
表征消融固定 GOP 覆盖范围和 I 帧的 RGB 表征，只替换 P 帧输入；机制消融各配置则统一在三分之一的训练数据上训练（附录 G），应在第二张表内比较，不宜与第一张表的绝对分数直接比较。

| 表征消融配置 | P-frame 输入模式 | 长视频平均 (Long) | 时序平均 (Temporal) | 通用平均 (General) | 说明 |
|-------------|-----------------|------------------|-------------------|-------------------|------|
| I-only | 仅保留 I 帧 (丢弃 P 帧) | 52.7 | 48.5 | 68.2 | 丢失中间运动细节，大幅掉点 |
| Per-frame RGB | 全量独立 RGB (YaRN外推) | 58.6 | 55.6 | 74.0 | 受到长序列注意力稀释影响 |
| Thumbnail P (untrained) | 低分辨率 RGB 缩略图 (16 tokens) | 58.2 | 53.8 | 73.6 | 损失细粒度几何与纹理信息 |
| Thumbnail P (trained) | 缩略图并经对齐微调 (16 tokens) | 61.4 | 54.4 | 73.2 | 未显式建模运动与残差，依然受限 |
| **AdaCodec** | **紧凑运动+残差 P-tokens** | **63.8** | **58.2** | **75.7** | 显著超越所有对比方案 |

| 机制消融配置 | 变动说明 | 长视频平均 (Long) | 时序平均 (Temporal) | 通用平均 (General) |
|-------------|---------|------------------|-------------------|-------------------|
| **AdaCodec (默认)** | $16\times 16$ 宏块 + 自适应 GOP | **60.3** | **56.2** | **74.1** |
| 动态宏块划分 | H.264 风格非规则可变尺寸宏块 | 58.4 (-1.9) | 54.8 (-1.4) | 72.6 (-1.5) |
| 固定 GOP ($n_P=8$) | 固定每 8 个 P 帧插入 1 个 I 帧 | 58.2 (-2.1) | 56.0 (-0.2) | 73.7 (-0.4) |
| 固定 GOP ($n_P=16$) | 固定每 16 个 P 帧插入 1 个 I 帧 | 59.7 (-0.6) | 55.4 (-0.8) | 72.3 (-1.8) |

### 关键发现
- **表征本质优于简单分辨率压缩**：对比相同 token 预算下的低分辨率 RGB 缩略图（Thumbnail P），AdaCodec 在时序推理任务上大幅领先 3.8 个点。证明将帧间物理位移与残差解耦编码，远比强制模糊全画面的做法保留了更高保真度的时序动态特征。
- **自适应 GOP 机制天然适配视频内容复杂度**：在监控安防等慢变场景（如 MLVU 异常检测），自适应 GOP 长度可自动拉长至平均 16.69 帧，使模型在固定上下文窗口内覆盖的时间跨度提升数倍，准确率暴涨 +20.6（71.8 vs 51.2）；而在第一人称等剧烈运动场景下，GOP 自动收缩至 9.07 帧以频繁刷新参考帧，防止误差发散。
- **Patch 对齐宏块是与视觉 Transformer 协作的关键**：传统 H.264 的动态宏块虽然在图像压缩领域有助于节省比特，但破坏了与 ViT Patch Embedding 的规则空间网格对齐，导致各维度性能全面下跌 1.4 至 1.9 分。

## 亮点与洞察
- **预测编码在 MLLM 视觉接口的成功具象化**：借鉴生物视觉神经系统的预测误差传递机制，打破了以往视频模型把每一帧都当作静态独立相片输入的固有思维，使得视频理解在 token 层面上真正实现了按「信息增量」付费。
- **免二次计算的内容敏感型 GOP 分割 Trick**：利用运动估计阶段产生的 block-matching SAD 代价直接累加成整帧预测成本 $\ell_t$，完全无需调用外部场景切换检测模型或进行第二遍前处理，做到了几乎零开销的自适应控制。
- **低成本架构平滑兼容现有生态**：P-tokenizer 复用主干视觉 ViT 架构并轻量增加 2 通道与 Latent Queries，输出能严密适配 Qwen3-VL 的 Conv3D 步幅、DeepStack 注入层和空间 Merger，工程可落地性极强。

## 局限与展望
- **输入分辨率尚处固定尺寸**：当前实验基于固定的 $512\times 512$ 分辨率展开，尚未探索结合 AnyRes/动态多分辨率切片机制的自适应扩展。
- **P-frame token 预算目前仍属均匀分配**：当前模型对所有 P-frame 均固定输出 $N_P=16$ 个 token，未根据每帧实际残差能量和运动剧烈程度动态增减 token 数，未来可进一步引入自适应 token 剪枝。
- **流式实时推断尚未做系统端到端测试**：尽管因果单向参考的 I/P 结构理论上天然契合流式视频理解，但本文目前主要在离线批量测试集上评估，端到端在线流式延迟仍待验证。

## 相关工作与启发
- **vs CoPE-VideoLM & ReMoRa (编解码器感知型 MLLM)**：此类工作直接拿通用解码器解出的现成 H.264 码流向量做后处理学习，受制于非规则宏块与固定高帧率语法；AdaCodec 则是重构了面向 MLLM 的专用视觉编码器（Patch 对齐宏块、扩大搜索窗口、去除熵编码），直接生成大模型最优的 Token 序列。
- **vs LLaMA-VID & LongVU (Token 剪枝与压缩模型)**：此类方法通过重采样或注意力注意力剪枝减少 token，但其保留的 token 依旧来自孤立 RGB 编码，时序上的语义重复并未在底层解除；AdaCodec 在 Tokenizer 接收端即用运动与残差替代了绝对图像，二者正交且可叠加。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从 MLLM 消费端全面重构针对大模型的预测编码视觉接口，立意极其深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 11 个跨领域基准，兼具超大范围的表征消融与底层编解码器机制参数分析，数据扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机阐述自然流畅，逻辑严密，图表与数学定义表达精确规范。
- 价值: ⭐⭐⭐⭐⭐ 为长视频与实时视频 MLLM 在突破上下文长度瓶颈与大幅降低计算推理时延上提供了极具潜力的工程新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Animation2Code: Evaluating Temporal Visual Reasoning in Video-to-Code Generation](animation2code_evaluating_temporal_visual_reasoning_in_video-to-code_generation.md)
- [\[CVPR 2026\] CodePercept: Code-Grounded Visual STEM Perception for MLLMs](../../CVPR2026/multimodal_vlm/codepercept_code-grounded_visual_stem_perception_for_mllms.md)
- [\[NeurIPS 2026\] Triggering Generalist Reasoning via Predictive Uncertainty for Dual-System VLA](https://papernotes.org/NeurIPS2026/multimodal_vlm/triggering_generalist_reasoning_via_predictive_uncertai/)
- [\[NeurIPS 2026\] Behavior Pack Optimization for Video MLLM Post-Training](https://papernotes.org/NeurIPS2026/multimodal_vlm/behavior_pack_optimization_for_video_mllm_post-training/)
- [\[NeurIPS 2026\] Not Another Text Benchmark: Putting the “Visual” Back in Visual Question Answering for Large Video Models](https://papernotes.org/NeurIPS2026/multimodal_vlm/not_another_text_benchmark_putting_the_visual_back_in_visual_question_ans/)

</div>

<!-- RELATED:END -->
