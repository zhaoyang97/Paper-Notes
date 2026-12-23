---
title: >-
  [论文解读] IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection
description: >-
  [ICLR 2027][AIGC检测][AIGC 检测] 本文构建了覆盖图像、视频与文本三大模态的 152K 多粒度思维链数据集 IVT-Set，并提出采用三阶段训练范式（AAP → A2E-SFT → EVC-GRPO）的统一推理检测模型 IVT-Guard，在图像、视频与文本检测上分别达到 92.66%、86.82% 和 97.29% 的综合准确率，同时输出与结论一致的可解释取证推理。
tags:
  - "ICLR 2027"
  - "AIGC检测"
  - "AIGC 检测"
  - "多模态大语言模型"
  - "思维链推理"
  - "伪影感知注入"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection

**会议**: ICLR 2027  
**arXiv**: [2609.33585](https://arxiv.org/abs/2609.33585)  
**OpenReview**: [https://openreview.net/forum?id=RafiZ0ikvb](https://openreview.net/forum?id=RafiZ0ikvb)  
**领域**: AIGC检测  
**关键词**: AIGC 检测, 多模态大语言模型, 思维链推理, 伪影感知注入, 强化学习  
**网页版**: [https://papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/](https://papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/)  

## 一句话总结
本文构建了覆盖图像、视频与文本三大模态的 152K 多粒度思维链数据集 IVT-Set，并提出采用三阶段训练范式（AAP → A2E-SFT → EVC-GRPO）的统一推理检测模型 IVT-Guard，在图像、视频与文本检测上分别达到 92.66%、86.82% 和 97.29% 的综合准确率，同时输出与结论一致的可解释取证推理。

## 研究背景与动机
现代图像生成、视频生成和大语言模型已能合成高度逼真的多媒体内容，但现有 AIGC 检测器大多局限于单一模态，且只输出黑盒式的二分类真假标签，既难以跨模态泛化，也缺乏可供人工复核的取证依据。多模态大语言模型（MLLM）天然具备跨模态理解与推理潜力，但在落地为统一、可解释的检测器时受制于两大瓶颈：一方面，现有数据集高度割裂——如 FakeClue（100K 图像）、ViF-CoT-4K（4.4K 视频）和 DetectRL-X（3.45M 文本）仅覆盖单一模态，而 CommGen15、GenBuster-Bench++ 和 LOKI 等跨模态数据集要么规模与生成器覆盖不足，要么缺乏多粒度思维链（CoT）标注。

更棘手的问题在于「推理-检测优化困境」：作者在 GLM-4.6V-Flash、InternVL3.5-8B 和 Qwen3-VL-8B-Instruct 三个 MLLM 上对比了六种 SFT 策略，发现仅监督最终答案（answer-only）在图像、视频和文本的域外（OOD）测试中始终优于标准 CoT 监督；即便采用答案前置、提高答案 token 权重或缩短 CoT 等补救措施，检测准确率仍明显落后。原因在于自回归 token 级监督下，冗长的推理文本占据了绝大多数语言建模目标，稀释了最终真假判决的梯度信号，使模型优化偏向生成流畅文本，反而忽略了细微的模态专属生成伪影。

为打破数据割裂与优化困境，本文一方面构建了配对严格、带多粒度 CoT 标注的大规模跨模态数据集 IVT-Set，另一方面将「底层伪影感知」「证据驱动推理」与「推理-结论一致性」解耦后再对齐。**核心 idea：先通过独立预训练的空间与时间感知放大器提取细粒度生成伪影，再经由双粒度伪影感知注入机制将其融入 MLLM 视觉流进行多粒度 CoT 微调，最后利用外部裁判驱动的证据-结论一致性强化学习（EVC-GRPO）消除推理与判决之间的自相矛盾，实现图像、视频、文本三位一体的高精度可解释 AIGC 检测。**

## 方法详解

### 整体框架
IVT-Guard 基于 Qwen3-VL-8B-Instruct 构建，面向图像、视频与文本三种输入，统一输出包含 `<thinking>`、`<key_features>`、`<explanation>` 与 `<answer>` 的结构化取证推理及最终真假判定。整个系统由数据构建与三阶段训练串联：首先依托严格配对过滤与三阶段标注管线构建 152K 规模的 IVT-Set；接着在第一阶段（AAP）用二分类真假监督分别训练图像与视频的伪影感知放大器；第二阶段（A2E-SFT）冻结放大器，通过伪影感知注入机制将全局/局部与时间/空间伪影特征融合进 MLLM 视觉 token，并在三模态 CoT 数据上联合微调；第三阶段（EVC-GRPO）引入外部 LLM 裁判评估推理过程与最终结论的一致性，结合准确率与格式奖励完成策略优化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始真实/合成多模态样本<br/>图像 · 视频 · 文本"] --> B["多粒度推理数据集构建（IVT-Set）<br/>严格配对过滤 + 生成/评审/精炼三阶段 CoT"]
    B --> C["伪影感知预训练（AAP）<br/>SPA（CLIP+LoRA）与 TPA（PE）二分类监督"]
    C --> D["伪影感知注入与证据微调（A2E-SFT）<br/>图像全局-局部 / 视频时间-空间注入 + 三模态 CoT SFT"]
    B --> D
    D --> E["证据-结论一致性强化学习（EVC-GRPO）<br/>8 路采样 + 外部裁判一致性奖励 + 无 KL GRPO"]
    E --> F["结构化取证推理 + 真假判定<br/>thinking / key_features / explanation / answer"]
```

### 关键设计

**1. 多粒度推理数据集构建（IVT-Set）：消除浅层分布捷径并建立可追溯证据链**

针对现有数据集模态割裂与真假样本存在质量、长度等浅层捷径的问题，IVT-Set 共收集 152K+ 样本，覆盖 44 个现代生成器，包括 54,054 张图像（20 个生成器，横跨 GAN、扩散/流模型、闭源 Midjourney V6 及全部划归 OOD 的自回归生成器）、49,470 段视频（14 个开源与商业生成器）和 48,672 段文本（10 个开源与闭源 LLM）。在配对过滤上，图像要求 CLIP 语义相似度大于 0.8 且 DINOv2 结构相似度大于 0.85，并按分辨率、类别与 Q-Insight 质量分对齐（各类别真假均值质量差不超过 0.18/5）；视频以真实首帧与字幕驱动图生视频，经空间等比缩放并统一编码为 YUV420p x265 HEVC，使真假视频的美学与时序一致性分布高度重叠；文本通过 INSTRUCTOR 向量筛选高相似且字数匹配的对（真假长度比 0.98–1.09），防止检测器依赖长度捷径。

在标注阶段，作者设计了「生成—多裁判质量评审—批评精炼循环」三阶段管线：先以真实标签为引导，用 Qwen3-VL-235B-A22B-Instruct 生成包含思考过程、关键特征、证据解释和最终答案的四段式多粒度 CoT；再由多个 MLLM/LLM 裁判独立打分，低于复核阈值的交由人工按标准修订；其余样本进入由 Qwen3-VL-235B-A22B-Thinking 执行的批评-精炼循环，经同一裁判组复评直至达标或满三轮，从而确保推理链条忠实于具体取证线索。

**2. 伪影感知预训练（AAP）：为视觉编码器注入底层的空间与时间伪影敏感度**

通用 MLLM 的视觉编码器主要面向高层语义理解预训练，对细微的纹理畸变、频域异常或帧间动力学失真不敏感，直接用 CoT 微调难以从零学出底层取证特征。为此，AAP 阶段构建了两个模态专属的感知放大器并分别用二分类交叉熵（BCE）监督训练：图像侧的**空间感知放大器（SPA）**以 CLIP ViT-L/14@336px 为骨干，仅用 rank-8 的 LoRA 适配，取 `[CLS]` token 作为全局空间伪影表示；视频侧的**时间感知放大器（TPA）**以 Perception Encoder（PE-Core-L14-336）为骨干，均匀采样 8 帧并微调最后 6 层，经 PE 注意力池化提取每帧伪影表征后再沿时间维均值池化，得到视频级时序伪影表示。二分类监督迫使两个放大器专注于区分真假生成痕迹，避免高层语义与语言建模目标的干扰。

**3. 伪影感知注入与证据微调（A2E-SFT）：双粒度融合取证线索并转化为自然语言证据**

若仅在推理时拼接辅助分类分数，MLLM 仍无法将底层伪影与具体局部区域关联起来生成可靠解释。A2E-SFT 阶段冻结已训练好的 CLIP 与 PE 编码器，通过**伪影感知注入**机制将互补粒度的伪影特征直接注入 MLLM（Qwen3-VL-8B-Instruct）的原生视觉 token。对图像模态，采用**全局-局部注入**：将全局空间伪影特征 $\mathbf{f}_i$ 经 MLP 投影后广播加到所有原生视觉 token $\mathbf{V}_i^{\mathrm{mllm}}$ 上以提供整体上下文，同时通过交叉注意力把局部 patch 伪影特征 $\mathbf{F}_i[1:,:]$ 选择性融入视觉流：

$$\widetilde{\mathbf{V}}_i^{\mathrm{img}} = \mathbf{V}_i^{\mathrm{mllm}} + \phi_{\mathrm{g}}^{\mathrm{img}}(\mathbf{f}_i) + \operatorname{CrossAttn}\!\left(\mathbf{V}_i^{\mathrm{mllm}},\,\phi_{\mathrm{l}}^{\mathrm{img}}\!\left(\mathbf{F}_i[1:,:]\right)\right)$$

对视频模态，采用结构对称的**时间-空间注入**：将跨帧聚合的视频级时序伪影特征 $\mathbf{h}_i$ 投影后共享广播至每一帧的原生视觉 token $\mathbf{V}_{i,t}^{\mathrm{mllm}}$，并用交叉注意力注入该帧独有的空间局部伪影 $\mathbf{H}_{i,t}[1:,:]$，最后将各帧增强后的视觉 token 拼接为完整视频表示：

$$\widetilde{\mathbf{V}}_{i,t}^{\mathrm{vid}} = \mathbf{V}_{i,t}^{\mathrm{mllm}} + \phi_{\mathrm{t}}^{\mathrm{vid}}(\mathbf{h}_i) + \operatorname{CrossAttn}\!\left(\mathbf{V}_{i,t}^{\mathrm{mllm}},\,\phi_{\mathrm{s}}^{\mathrm{vid}}\!\left(\mathbf{H}_{i,t}[1:,:]\right)\right)$$

文本模态则直接复用 MLLM 原生文本表征。随后，模型在图像、视频与文本三模态的 CoT 数据上使用自回归交叉熵联合微调投影层、交叉注意力与 MLLM 的全线性层 LoRA，让语言模型学会把注入的底层伪影信号翻译为可解释的取证证据。

**4. 证据-结论一致性强化学习（EVC-GRPO）：用外部裁判奖励消除推理与判决自相矛盾**

A2E-SFT 之后模型已具备较强的伪影感知能力，但普通 SFT 或仅看最终对错的 vanilla GRPO 仍可能出现「分析出明显伪影却误判为真」或「胡乱推理却蒙对答案」的忠实度缺陷。EVC-GRPO 对每个输入采样 $G=8$ 条包含推理与结论 $a_{i,j}$ 的响应，除准确率奖励 $R_{\mathrm{acc}}$ 和检查四标签顺序的格式奖励 $R_{\mathrm{fmt}}$ 外，还设计了**证据-结论一致性奖励**：剥离模型输出的最终 `<answer>`，仅将前面的推理内容连同验证提示送入外部轻量裁判 Qwen3-4B-Instruct-2507，判断该推理实际指向的结论 $\hat{a}_{i,j}\in\{\mathrm{real},\mathrm{fake},\mathrm{uncertain}\}$。结合真实标签 $c_i$，一致性奖励定义为：

$$R_{\mathrm{con}}(o_{i,j}, c_i) = \begin{cases} 1, & \hat{a}_{i,j} = a_{i,j} = c_i, \\ -1, & \hat{a}_{i,j} = c_i \neq a_{i,j}, \\ -0.5, & \hat{a}_{i,j} \neq c_i = a_{i,j},\ \hat{a}_{i,j}\in\{\mathrm{real},\mathrm{fake}\}, \\ 0, & \text{otherwise}. \end{cases}$$

只有当裁判推断、模型结论与真实标签三者完全一致时才给予正奖励；若推理已指向正确方向但结论翻车，施加重罚（$-1$）；若结论侥幸蒙对但推理与之矛盾，施加轻罚（$-0.5$）；裁判不确定则为 $0$。最终复合奖励为 $R_{i,j} = 0.9\,R_{\mathrm{acc}} + 0.1\,R_{\mathrm{fmt}} + 0.2\,R_{\mathrm{con}}$，并在裁剪参数 $\epsilon=0.2$、省略 KL 正则项的 GRPO 目标下联合优化策略与注入模块。

### 损失函数 / 训练策略
全流程共使用 45K 训练样本（每模态 15K，其中 10K 用于 A2E-SFT，5K 用于 EVC-GRPO）。AAP 阶段 SPA 用 rank-8 LoRA（$\alpha=16$，dropout 0.05）训练 20 轮（lr $1\times 10^{-4}$，bs 32），TPA 微调 PE 最后 6 层训练 3 轮（PE lr $5\times 10^{-6}$，分类头 $5\times 10^{-5}$，bs 16），均配余弦退火。A2E-SFT 阶段冻结 CLIP/PE，以 rank-128 LoRA（$\alpha=256$）联合微调投影层、交叉注意力与 Qwen3-VL-8B-Instruct 共 3 轮（lr $1\times 10^{-5}$，全局 bs 128）。EVC-GRPO 阶段从合并后的 A2E-SFT 权重出发，仍冻结 CLIP/PE，使用 AdamW 训练 1 轮（lr $1\times 10^{-6}$，全局 bs 128，PPO mini-batch 32，每提示 8 rollouts）。推理部署于 vLLM，采用贪婪解码（temperature 0，最大长度 4,096 tokens）。

## 实验关键数据

### 主实验
实验在 IVT-Set 的域内（ID）、域外未见生成器（OOD）及多个跨数据集（CD）基准上全面评估准确率（%），所有单模态专用检测器均按原配置在 IVT-Set 上重训。下表汇总了图像（Table 2）、视频（Table 3）与文本（Appendix Table 6）三大模态的主结果对比（Avg. 为 ID、CD 均值与 OOD 均值的平均）：

| 模态 | 代表方法 | 类别 | ID (%) | 跨数据集 (CD) 表现 | OOD 均/范围 (%) | Avg. (%) |
|------|----------|------|--------|-------------------|-----------------|----------|
| 图像 | PGC | 单模态专用 | 93.12 | Chameleon 67.60 / GenImage 92.54 | 61.88–94.75 | 83.09 |
| 图像 | Qwen3-VL-235B-A22B | 通用 MLLM | 67.63 | Chameleon 79.17 / LOKI 69.77 | 54.75–97.00 | 70.06 |
| 图像 | UniGenDet | MLLM 检测器 | 80.25 | Chameleon 63.74 / GenImage 95.36 | 68.62–93.25 | 78.03 |
| 图像 | **IVT-Guard (本文)** | **统一推理模型** | **98.75** | **Chameleon 93.32 / LOKI 87.02 / GenImage 93.37 / GenBuster++ 66.30** | **93.48 (均值)** | **92.66** |
| 视频 | DeMamba | 单模态专用 | 87.62 | LOKI 79.25 / AIGVDBench† 44.22 / GenBuster++ 62.45 | 55.88–88.25 | 73.50 |
| 视频 | Qwen3-VL-235B-A22B | 通用 MLLM | 52.75 | LOKI 55.30 / AIGVDBench† 52.18 / GenBuster++ 61.95 | 48.38–87.25 | 55.01 |
| 视频 | Skyra-RL | MLLM 检测器 | 60.00 | LOKI 56.66 / AIGVDBench† 80.76 / GenBuster++ 51.40 | 49.12–97.25 | 62.72 |
| 视频 | **IVT-Guard (本文)** | **统一推理模型** | **92.00** | **LOKI 89.25 / AIGVDBench† 88.64 / GenBuster++ 77.60** | **82.80 (均值)** | **86.82** |
| 文本 | WaveDetect | LLM 文本检测器 | 94.25 | LOKI 93.07 / BiScope 95.18 / DetectRL-X 95.26 / AIDetBench 87.00 | 92.25–96.00 | 93.79 |
| 文本 | DeepSeek-V4-Flash | 通用 LLM | 48.75 | LOKI 50.83 / BiScope 57.63 / DetectRL-X 58.90 / AIDetBench 60.00 | 61.16–76.00 | 57.08 |
| 文本 | **IVT-Guard (本文)** | **统一推理模型** | **98.38** | **CD 均值 95.67 (AIDetBench 98.90)** | **97.82 (均值)** | **97.29** |

在解释可靠性评估（Appendix Table 7，OOD 测试集）中，IVT-Guard 在 Qwen3.5-122B-A10B 自动评分与人工两两 Elo 评分（初始 1000）上全面领先：图像 4.70 / 1676（最强基线 Qwen3-VL-8B 为 3.91 / 1364），视频 4.34 / 1564（最强基线 Qwen3-VL-235B 为 3.06 / 1024），文本 4.28 / 1712（最强基线 Qwen3-VL-235B 为 3.68 / 1294），人工 Elo 分别高出 312、540 和 418 分。

### 消融实验

表 4 验证了三阶段训练范式的逐步贡献（ID / OOD 准确率，%）：

| 配置 | 图像 (ID/OOD) | 视频 (ID/OOD) | 文本 (ID/OOD) | 说明 |
|------|---------------|---------------|---------------|------|
| Base (Qwen3-VL-8B-Instruct) | 65.25 / 65.71 | 52.12 / 48.70 | 43.25 / 45.75 | 未微调基座 |
| + SFT (w/o AAP) | 91.00 / 85.96 | 57.50 / 54.18 | 98.38 / 97.46 | 视频提升极有限 |
| + SFT + GRPO (w/o AAP) | 89.75 / 87.15 | 69.13 / 63.00 | 98.88 / 97.71 | 缺乏底层伪影仍受限 |
| + A2E-SFT (w/ AAP) | 99.00 / 92.27 | 91.88 / 78.40 | 98.75 / 97.63 | 图像/视频 OOD 暴涨 +6.31/+24.22 pp |
| + A2E-SFT + GRPO | 98.63 / 92.00 | 91.25 / 81.88 | 98.75 / 97.87 | 图像 OOD 反降 0.27 pp |
| **+ A2E-SFT + EVC-GRPO** | **98.75 / 93.48** | **92.00 / 82.80** | **98.38 / 98.00** | **三模态 OOD 全线达到最优** |

表 5 进一步剖析了感知放大器与伪影感知注入方式（A2E-SFT 阶段，ID / OOD 准确率，%）：

| SPA | TPA | 注入方式 | 图像 (ID/OOD) | 视频 (ID/OOD) | 文本 (ID/OOD) | 说明 |
|-----|-----|----------|---------------|---------------|---------------|------|
| ✗ | ✗ | None | 91.00 / 85.96 | 57.50 / 54.18 | 98.38 / 97.46 | 无伪影注入基线 |
| ✓ | ✗ | Global+Patch | 98.00 / 91.79 | 59.13 / 53.25 | 97.25 / 97.21 | SPA 主攻图像 (+5.83 pp OOD) |
| ✗ | ✓ | Global+Patch | 91.38 / 85.75 | 92.88 / 77.43 | 98.13 / 97.42 | TPA 主攻视频 (+23.25 pp OOD) |
| ✓ | ✓ | Global-only | 98.50 / 91.71 | 92.38 / 78.38 | 98.13 / 97.83 | 全局特征承担主要取证上下文 |
| ✓ | ✓ | Patch-only | 93.13 / 85.98 | 91.38 / 77.40 | 98.25 / 97.71 | 缺全局上下文导致图像 OOD 骤降 6.29 pp |
| ✓ | ✓ | Probe-attention | 98.63 / 91.29 | 92.25 / 78.18 | 98.25 / 97.67 | 探针融合弱于直接双路注入 |
| **✓** | **✓** | **Global+Patch** | **99.00 / 92.27** | **91.88 / 78.40** | **98.75 / 97.63** | **双放大器+双粒度注入最优** |

### 关键发现
- **AAP + A2E-SFT 是视觉检测跃升的核心引擎**：去掉 AAP 后，仅靠 CoT SFT 在视频 ID/OOD 上仅有 57.50%/54.18%，加上 AAP 与伪影注入后跃升至 91.88%/78.40%（+34.38/+24.22 pp），证明 MLLM 原生视觉编码器确实是时空伪影感知的决定性瓶颈。
- **全局特征定基调、局部特征补细节**：Global-only 已接近最优，而仅用 Patch 特征会使图像 OOD 掉点 6.29 pp；将全局/时序广播特征与局部/空间交叉注意力结合（Global+Patch）同时优于 Probe-attention 融合。
- **EVC-GRPO 解锁推理忠实度与 OOD 泛化**：在 A2E-SFT 基础上，普通 GRPO 会令图像 OOD 从 92.27% 微降至 92.00%，而加入证据-结论一致性奖励的 EVC-GRPO 在图像（93.48%）、视频（82.80%）与文本（98.00%）上全部实现 OOD 净提升。
- **跨模态联合训练正向互补且骨干泛化强**：三模态联合训练比单模态训练在图像、视频、文本 OOD 上分别高出 1.14、2.67 和 9.30 pp（尤为有趣的是引入图像数据能将文本 OOD 从 88.33% 推升至 96.96%）；在 InternVL3.5-8B 等三种不同 MLLM 骨干上，三阶段训练后图像和视频 OOD 差距分别收敛到仅 1.08 pp 和 1.17 pp；面对 JPEG 压缩、高斯模糊、帧打乱、0.7 倍缩放与对抗提示等扰动，掉点均控制在 3 pp 以内。

## 亮点与洞察
- **精准诊断并量化「推理-检测优化困境」**：作者没有停留在直觉层面，而是跨三个 MLLM、六种 SFT 变体系统验证了 CoT 监督反而伤害 OOD 检测精度，为后续三阶段解耦设计提供了扎实的实证依据。
- **用「特征流双粒度注入」替代粗暴的文本拼接或分类头外挂**：把独立预训练的 CLIP/PE 伪影表征通过「全局广播 + 局部交叉注意力」直接注入 MLLM 视觉 token，既保留了底层取证敏感度，又让语言模型能自然对齐视觉局部细节来生成解释。这种将专用感知专家注入通用 MLLM token 流的范式可直接迁移至医学异常诊断、工业质检等依赖细微底层特征的推理任务。
- **非对称惩罚的证据-结论一致性奖励**：EVC-GRPO 将「推理对但结论错（$-1$）」和「结论对但推理矛盾（$-0.5$）」区分惩罚，有效抑制了 RL 中常见的“蒙答案”与“自圆其说”，对所有需要高忠实度解释的判定类推理任务都有直接借鉴价值。

## 局限与展望
- **依赖外部 LLM 裁判与多编码器推理开销**：EVC-GRPO 训练期需调用 Qwen3-4B-Instruct-2507 评审全部 8 路采样推理，且推理期图像和视频分别需额外运行冻结的 CLIP 与 PE 编码器并生成长 CoT（上限 4,096 tokens），实时高吞吐审核场景下的延迟与显存成本未在文中量化分析。
- **视频固定 8 帧采样与未覆盖音频/图文混排**：视频侧无论时长（0.8–10 秒）均均匀采样 8 帧，可能漏掉短时局部篡改或高频运动异常；同时模型虽统一了图像、视频、文本三类单模态输入，但尚未涵盖音频伪造以及多模态组合伪造（如真图配假文、音画不同步）。
- **跨数据集个别子集仍有提升空间**：例如图像在 GenBuster++ 上的准确率为 66.30%、视频在最新闭源模型 Veo 3 上为 73.88%，未来可结合动态关键帧采样、测试时计算缩放或自进化伪影放大器进一步提升对前沿闭源生成器的泛化。

## 相关工作与启发
- **vs 单模态专用检测器（PGC / DeMamba / WaveDetect）**：它们针对单一模态设计频域、局部 patch 或时空状态空间特征，只输出黑盒二分类结果；IVT-Guard 在统一模型中把专用视觉编码器作为感知放大器接入 MLLM，不仅跨三模态分别领先最强单模态基线 9.57、13.32 和 3.50 pp，还能给出可审计的文字证据。
- **vs 现有 MLLM 检测器（FakeVLM / UniGenDet / BusterX++ / Skyra-RL）**：既有工作多局限于单模态或图像-视频双模态，且依赖直接 SFT 或仅以结果准确率为目标的 RL，容易陷入推理与精度互斥；IVT-Guard 通过 AAP 补齐底层伪影感知，再用 EVC-GRPO 显式约束证据与结论一致，在图像与视频上分别领先 UniGenDet 和 Skyra-RL 达 14.63 和 24.10 pp。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 精准切中 MLLM 检测中的推理-精度矛盾，双粒度伪影注入与一致性奖励设计简洁有效
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖三模态 ID/OOD/CD、解释人工 Elo、跨模态互补、多骨干泛化与扰动鲁棒性，验证极为扎实
- 写作质量: ⭐⭐⭐⭐⭐ 问题诊断、数据构建与三阶段方法逻辑严密，图表与附录统计详尽清晰
- 价值: ⭐⭐⭐⭐⭐ 152K 多粒度 CoT 数据集 IVT-Set 与可复用的感知注入+一致性 RL 范式对 AIGC 取证领域实用价值很高

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)
- [\[NeurIPS 2025\] Reasoning Compiler: LLM-Guided Optimizations for Efficient Model Serving](../../NeurIPS2025/aigc_detection/reasoning_compiler_llm-guided_optimizations_for_efficient_model_serving.md)
- [\[ICLR 2026\] Semantic Visual Anomaly Detection and Reasoning in AI-Generated Images](../../ICLR2026/aigc_detection/semantic_visual_anomaly_detection_and_reasoning_in_ai-generated_images.md)
- [\[ICLR 2026\] FakeXplain: AI-Generated Image Detection via Human-Aligned Grounded Reasoning](../../ICLR2026/aigc_detection/fakexplain_ai-generated_image_detection_via_human-aligned_grounded_reasoning.md)
- [\[ICLR 2027\] Relative Patch Response Learning for Generalizable AI-Generated Image Detection](relative_patch_response_learning_for_generalizable_ai-generated_image_detection.md)

</div>

<!-- RELATED:END -->
