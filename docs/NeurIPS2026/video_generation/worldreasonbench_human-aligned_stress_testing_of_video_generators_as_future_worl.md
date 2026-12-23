---
title: >-
  [论文解读] WorldReasonBench: Human-Aligned Stress Testing of Video Generators as Future World-State Predictors
description: >-
  [NeurIPS 2026][视频生成评测] 将视频生成评测重新形式化为「给定初始状态与动作的世界状态演化预测」，构建覆盖4大维度22个子类的双语/多模态基准 WorldReasonBench 与约6K专家偏好对的 WorldRewardBench，揭示出现有模型在视觉逼真度与物理/因果真实推理之间的巨大断层。
tags:
  - "NeurIPS 2026"
  - "视频生成评测"
  - "世界模型"
  - "状态演化推理"
  - "过程感知验证"
  - "人类偏好对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_generation/worldreasonbench_human-aligned_stress_testing_of_video_generators_as_future_worl/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_generation/worldreasonbench_human-aligned_stress_testing_of_video_generators_as_future_worl/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WorldReasonBench: Human-Aligned Stress Testing of Video Generators as Future World-State Predictors

**会议**: NeurIPS 2026  
**arXiv**: [2605.10434](https://arxiv.org/abs/2605.10434)  
**OpenReview**: [https://openreview.net/forum?id=x1JYbqADOo](https://openreview.net/forum?id=x1JYbqADOo)  
**代码**: [https://github.com/UniX-AI-Lab/WorldReasonBench/](https://github.com/UniX-AI-Lab/WorldReasonBench/)  
**领域**: 视频生成  
**关键词**: 视频生成评测, 世界模型, 状态演化推理, 过程感知验证, 人类偏好对齐  
**网页版**: [https://papernotes.org/NeurIPS2026/video_generation/worldreasonbench_human-aligned_stress_testing_of_video_generators_as_future_worl/](https://papernotes.org/NeurIPS2026/video_generation/worldreasonbench_human-aligned_stress_testing_of_video_generators_as_future_worl/)  

## 一句话总结
将视频生成评测重新形式化为「给定初始状态与动作的世界状态演化预测」，构建覆盖4大维度22个子类的双语/多模态基准 WorldReasonBench 与约6K专家偏好对的 WorldRewardBench，揭示出现有模型在视觉逼真度与物理/因果真实推理之间的巨大断层。

## 研究背景与动机
商业级视频生成系统（如 Seedance2.0、Veo3.1 和 Sora 系列）在画面逼真度、长时序连贯性及可控性上取得了飞跃，促使学术界和工业界逐渐将视频生成模型视作潜在的「世界模拟器（World Simulators）」。然而，现有的视频生成评测基准主要关注感知质量、运动平滑度或文本提示词对齐（如 FID、FVD 以及基于美学评分的自动化套件）。近期出现的推理型基准虽有所涉足，但也仅局限于小规模可验证谜题、离散规则遵循、单一因果事件或具身控制环境，无法在开放域场景下全面检验：模型在观察到初始视觉状态并施加动作后，能否正确推演物理、社会、逻辑与信息保持一致的未来演化。

这种评测缺失的核心矛盾在于：标准的视频质量指标极易被表面的视觉光影和运动平滑度所迷惑，产生「结果作弊（Outcome Hacking）」。例如，在苹果从树枝掉落的生成任务中，模型可能生成光影真实、质感细腻的高清视频，但苹果却呈现向上加速、中途分裂或匀速平移等反物理轨迹。现有的自动化单次判定（VLM-as-Judge）倾向于给出高分，从而严重掩盖了生成模型在动力学、因果律及信息守恒层面的过程性崩溃。

为了打破视觉光泽对真实世界推理能力的掩盖，本文将视频生成评测重新形式化为端到端的世界状态预测任务，并在隐式意图和显式提示双重指令机制下探测模型的自发演化推理能力。**核心 idea：将视频生成重构为「初始世界状态+动作」的未来时空推演，提出结合细粒度阶段性问答验证（Process-aware Reasoning Verification）与多维度连续质量评估（Multi-dimensional Quality Assessment）的人类偏好对齐评测范式，并发布含 6K 专家标注对的奖励校准基准 WorldRewardBench。**

## 方法详解

### 整体框架
WorldReasonBench 的评测框架由基准数据构建与双重评估验证机制构成。系统以初始图像 $x_0$ 和目标动作/指令 $a$ 作为输入条件，驱动视频生成器 $\mathcal{G}$ 生成未来演化视频 $\hat{V}=\mathcal{G}(x_0, a)$。针对生成的视频，评估框架从离散的结构化诊断与连续的偏好打分两个互补路径展开：一方面通过细粒度视觉问答（VQA）将演化过程映射至四大时空推理阶段，剥离静态外观与动态过程；另一方面利用多模态大模型裁判结合专家偏好标准，从推理质量、时序连贯性及美学表现三个维度进行打分与排序。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["初始世界状态与动作输入<br/>图像 x₀ + 指令 a (隐式/显式)"] --> B["视频生成模型推演<br/>11款前沿商业及开源模型"]
    B --> C["四维度时空演化评测基准构建<br/>436个用例 / 22个子领域 / 结构化GT QA"]
    C --> D["过程感知推理验证<br/>两阶段VQA + 四阶段动态差距诊断"]
    C --> E["多维度质量评估与奖励建模<br/>逐点连续评分 + 成对偏好裁判"]
    D --> F["过程感知综合评分 ScorePR<br/>惩罚静态作弊，拟合人类真实Elo"]
    E --> F
    F --> G["WorldRewardBench 专家偏好基准<br/>6K偏好对 / 校准奖励模型与评估器"]
```

### 关键设计

**1. 四维世界推理分类体系与三阶段数据构建管线：精准覆盖复杂物理与逻辑演化**
为了系统化探测世界模型的预测边界，本文建立了包含 4 大推理维度与 22 个细分领域的分类体系：包含世界常识（World Knowledge，涵盖材料相变、公共系统、力学与碰撞、地球循环等 127 例）、以人为中心推理（Human-Centric，涵盖物体交互、社交场景、精细技巧动作等 78 例）、逻辑推理（Logic Reasoning，涵盖定量数学、空间几何、受控实验科学等 131 例）以及基于信息的推理（Information-Based，涵盖图表数据读取、流程时间线、视觉编辑等 100 例），总计 436 个经过精心策划的测试用例。数据构建采用三阶段级联管线：首先由 Qwen3.5 提取初始帧的多层次结构化细节与潜在动力学；随后由 Qwen3.5-27B 结合特定子类和指令控制（隐式 $a_{\mathrm{implicit}}$ 与显式 $a_{\mathrm{hinted}}$）生成提示词；最后由 Gemini3.1-Pro 生成每例 5–7 个覆盖事实验证、时序因果、细节保真和运行机制的基准 QA 对，并通过两名受训专家双盲审计剔除歧义问题。

**2. 过程感知推理验证机制与动态作弊惩罚：分离表观保真度与过程因果性**
传统二值问答容易受到模型静态帧特征表现良好的欺骗，导致生成视频「画面对但过程错」。为此，本文将每组结构化问答划分为静态状态（$s_{\mathrm{state}}$）、细粒度保真度（$s_{\mathrm{fidel}}$）、演化过程（$s_{\mathrm{proc}}$）和因果机制（$s_{\mathrm{mech}}$）四个阶段，并定义静态结果分 $s_{\mathrm{out}}=(s_{\mathrm{state}}+s_{\mathrm{fidel}})/2$ 与动态演化分 $s_{\mathrm{dyn}}=(s_{\mathrm{proc}}+s_{\mathrm{mech}})/2$。为了显式捕捉由于动态机制崩溃带来的推理漏洞，本文提出推理差距指标 $\Delta_{\mathrm{RG}} = s_{\mathrm{out}} - s_{\mathrm{dyn}}$ 以及过程感知综合得分 $\mathrm{Score}_{\mathrm{PR}}$：

$$\mathrm{Score}_{\mathrm{PR}} = \mathrm{Acc}_{\mathrm{QA}}^{0.8} \cdot s_{\mathrm{dyn}}^{0.2}$$

该指标将整体问答准确率 $\mathrm{Acc}_{\mathrm{QA}}$ 作为主干，同时引入动态过程项 $s_{\mathrm{dyn}}^{0.2}$ 作为二阶惩罚项。当视频仅凭静态帧取得高准确率而在动态演化中失效时，$\mathrm{Score}_{\mathrm{PR}}$ 将受到显著抑制。配合过程完整度比值 $s_{\mathrm{dyn}}/\mathrm{Acc}_{\mathrm{QA}}$，能够高保真地对齐人类专家对时空演化合理性的判断。

**3. 多维度质量打分与 WorldRewardBench 奖励校准：建立人类对齐的偏好锚点**
针对连续质量打分与奖励模型训练需求，本文设计了包含推理质量 $s_r$（权重 0.4）、时序连贯性 $s_c$（权重 0.3）和视觉美学 $s_a$（权重 0.3）的加权评估协议 $S(v) = 0.4s_r(v) + 0.3s_c(v) + 0.3s_a(v)$，其中推理质量占据主导。为了解决自动化评估器自身的偏好校准问题，团队收集了 11 款生成模型产出的 1,432 支视频，由 15 位人类专家进行多轮独立评审与置信度过滤，构建了含 5,969 对高质量视频比较的 WorldRewardBench 偏好基准。该基准不仅严格平衡了胜负与平局（平局占比 9.3%），更通过 Davidson 扩展的 Bradley-Terry 模型拟合出稳定的人类 Elo 等级分，为多模态裁判的成对（Pair-wise）与逐点（Point-wise）评估提供了可审计的基准标尺。

## 实验关键数据

### 主实验
评测涵盖 5 款闭源商业模型（Sora2、Kling、Wan2.6、Seedance2.0、Veo3.1-Fast）和 6 款主流开源模型（LTX2.3、Wan2.2-14B、UniVideo、HunyuanVideo-1.5、Cosmos-Predict2.5、LongCat-Video）。以下为各模型在四大推理维度及总评下的过程感知推理得分（$\mathrm{Score}_{\mathrm{PR}}$）和多维度综合质量分（$S(v)$）对比：

| 模型 | 模型类型 | 世界常识 (ScorePR / S) | 人类中心 (ScorePR / S) | 逻辑推理 (ScorePR / S) | 信息基础 (ScorePR / S) | 总评 ScorePR (%) | 总评 S(v) (0-100) |
|---|---|---|---|---|---|---|---|
| Seedance2.0 | 闭源商业 | 43.2 / 70.4 | 35.9 / 83.9 | **31.7** / **56.7** | **47.6** / 42.5 | **39.8** | **59.4** |
| Veo3.1-Fast | 闭源商业 | **55.0** / **80.1** | 35.1 / 77.2 | 25.7 / 31.5 | 28.6 / 47.2 | 35.3 | 54.8 |
| Sora2-8s | 闭源商业 | 36.9 / 62.6 | **44.7** / 76.7 | 25.9 / 43.0 | 37.3 / **58.0** | 34.3 | 56.9 |
| Kling (快手可灵) | 闭源商业 | 42.2 / 72.0 | 32.5 / **87.2** | 22.4 / 37.3 | 35.7 / 48.8 | 32.7 | 55.4 |
| Wan2.6 (阿里万相) | 闭源商业 | 35.2 / 61.8 | 34.5 / 64.2 | 26.2 / 42.3 | 35.5 / 42.6 | 32.4 | 50.3 |
| HunyuanVideo-1.5 | 开源模型 | 21.6 / 37.7 | 8.1 / 35.3 | 12.7 / 19.8 | 24.2 / 22.5 | 17.9 | 27.0 |
| Wan2.2-14B | 开源模型 | 22.9 / 39.4 | 14.5 / 38.1 | 16.4 / 19.5 | 15.0 / 30.5 | 17.5 | 30.0 |
| LongCat-Video | 开源模型 | 13.3 / 35.1 | 22.8 / 42.8 | 12.6 / 16.3 | 22.8 / 20.2 | 17.4 | 25.3 |
| Cosmos-Predict2.5 | 开源模型 | 15.2 / 40.8 | 22.2 / 30.8 | 7.1 / 26.7 | 24.7 / 26.1 | 16.9 | 30.5 |
| LTX2.3 | 开源模型 | 15.6 / 35.1 | 19.3 / 27.8 | 11.9 / 24.7 | 22.7 / 25.8 | 16.8 | 28.1 |
| UniVideo | 开源模型 | 13.8 / 29.4 | 15.8 / 37.2 | 11.2 / 14.4 | 17.3 / 16.0 | 14.4 | 21.3 |

### 消融与人类对齐验证
在人类偏好对齐层面，评估指标与人类专家真实 Elo 排名的相关性对比展现出过程感知指标的优越性；同时，提示词显式引导增益（Hint Gain）也揭示了不同模型对外部线索的依赖度差异：

| 指标 / 评估机制 | 人类 Elo Spearman ρ | 排名平均位移 \|Δr\| | 关键诊断说明 |
|---|---|---|---|
| 过程感知评分 ScorePR (本文) | **0.955** | **0.36** | 综合问答与动态惩罚，与专家排名仅有1处微小位置交换 |
| 整体问答准确率 AccQA | 0.927 | 0.82 | 未引入二阶动态惩罚时，抗静态作弊能力略微弱化 |
| 成对大模型裁判 Judge Elo | 0.804 | 1.82 | 受固定帧采样和表面视觉美学误导，将Sora排在首位 |
| 显式提示词引导增益 (开源平均) | — | — | 提示词补充具体演化机制后，问答绝对值平均提升 **+12.3 pt** (+64.2% 相对增益) |
| 显式提示词引导增益 (Sora2-8s) | — | — | 仅提升 **+10.3 pt** (+29.2% 相对增益)，自发世界推演韧性显著强于开源 |

### 关键发现
- **闭源商业模型与开源模型存在近两倍的不可跨越断层**：闭源模型的综合 $\mathrm{Score}_{\mathrm{PR}}$ 集中在 32.4–39.8，而开源模型最高仅为 17.9（HunyuanVideo-1.5）。Bootstrap 检验表明两类模型的 95% 置信区间完全无重叠。
- **逻辑推理与信息保持是全行业的普遍瓶颈**：逻辑推理是全场最难维度，即使排名第一的 Seedance2.0 在该项的 $\mathrm{Score}_{\mathrm{PR}}$ 也仅有 31.7，大部分开源模型低于 14；信息推理中的精准数据读取和精确文本/图形编辑同样令绝大部分模型失效。
- **动态过程失败而非表观纹理是开源落后的主因**：过程完整度比值 $s_{\mathrm{dyn}}/\mathrm{Acc}_{\mathrm{QA}}$ 在闭源模型中保持在 0.71–0.91（Veo3.1 达 0.91），而在开源模型中仅为 0.54–0.63，证实开源系统主要在运动演化和因果规律的动态阶段崩溃。
- **过程感知指标超越通用大模型裁判**：$\mathrm{Score}_{\mathrm{PR}}$ 与人类真实 Elo 的 Spearman 相关系数高达 0.955，显著优于仅使用 8 帧采样的通用 VLM 裁判（$\rho=0.804$），有效避免了由于时长或静态光影差异导致的评审偏差。

## 亮点与洞察
- **将视频生成评测升维为世界状态演化预测**：不再局限于模糊的视觉美学指标，而是以「初始帧+动作输入」为契机，利用结构化问答精确拷问世界模型内部的状态转移机制，范式极具前瞻性。
- **首创二阶动态惩罚机制阻断表观作弊**：通过显式分离静态结果问题与动态过程/机制问题，构建出能够精准惩罚「画风精美但轨迹荒谬」的数学度量工具，大幅提升了自动化裁判与人类专家的共识度。
- **开源双重评测套件赋能视频生成社区**：同时公开问答诊断基准 WorldReasonBench 与约 6K 偏好对的 WorldRewardBench，既可用于模型能力诊断，也可直接作为视频扩散模型后训练（RLHF / DPO）的奖励模型基准。

## 局限与展望
- **作者承认的局限**：目前评测依赖先进多模态大模型（Qwen3.5-27B/Gemini3.1）进行 VQA 问答打分，极接近的样本对之间仍存在一定误判率（分差 $\le 0.5$ 时准确率为 47.5%）；暂未涵盖反事实假设（What-if）推理及连续多事件复合长链推演。
- **深入洞察**：基准目前主要采用 5 秒单镜头推演，真实物理世界中涉及复杂刚体动力学微分方程或流体仿真时，离散 QA 的粒度仍显粗糙，未来可结合 3D 轨迹真值（Trajectory MSE）或物理仿真引擎进行跨模态互校。
- **改进方向**：可进一步将 WorldRewardBench 的专家偏好数据用于直接训练轻量级端到端视频奖励模型（Reward Model），并探索将过程感知评分反馈到视频扩散模型的测试时计算（Test-Time Compute）中。

## 相关工作与启发
- **vs VBench / VBench-2.0**: VBench 侧重于文本提示词对齐度、画质清晰度与基础动作流畅度评测；WorldReasonBench 专注于因果、物理、社会及逻辑的时序演化预测，直指世界模型的深层推演本领。
- **vs WorldSimBench / VIPER**: WorldSimBench 局限于特定具身控制场景，VIPER 专注于简单规则与程序性任务；WorldReasonBench 覆盖开放域世界知识与细粒度信息保持，且额外提供了 6K 专家标注偏好对用于奖励模型校准。
- **vs 传统单次 VLM-as-Judge**: 传统单次评分易受长视频采样密度和局部光影欺骗；本文的双阶段阶段性问答验证（Process-aware Verification）实现了与人类专家高达 0.955 的排序对齐度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 重新定义视频生成评测为世界状态演化预测任务，构建首个开放域细粒度时序演化基准。
- 实验充分度: ⭐⭐⭐⭐⭐ 深度评测 11 款前沿闭源与开源模型，标注约 6K 专家偏好对，包含完整的消融与统计显著性检验。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨连贯，数学形式化清晰，实验分析深入透彻。
- 价值: ⭐⭐⭐⭐⭐ 为视频生成迈向真实世界模拟器提供了关键的评测基础设施与人类对齐校准工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Prediction-Powered Active Testing](../learning_theory/prediction-powered_active_testing.md)
- [\[CVPR 2025\] FIction: 4D Future Interaction Prediction from Video](../../CVPR2025/others/fiction_4d_future_interaction_prediction_from_video.md)
- [\[NeurIPS 2026\] The Future of Facts: Tracing the Factual Generation-Verification Gap](https://papernotes.org/NeurIPS2026/llm_evaluation/the_future_of_facts_tracing_the_factual_generation-verification_gap/)
- [\[NeurIPS 2026\] Stealthy World Model Manipulation via Data Poisoning](https://papernotes.org/NeurIPS2026/reinforcement_learning/stealthy_world_model_manipulation_via_data_poisoning/)
- [\[NeurIPS 2026\] When Does LeJEPA Learn a World Model?](../learning_theory/when_does_lejepa_learn_a_world_model.md)

</div>

<!-- RELATED:END -->
