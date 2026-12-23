---
title: >-
  [论文解读] QUANTIPHY: A Quantitative Benchmark Evaluating Physical Reasoning Abilities of Vision-Language Models
description: >-
  [CVPR 2026][VLM Reasoning][物理推理] QUANTIPHY 是首个**定量**评测 VLM 物理推理能力的基准：给定一段视频和某个物体的单一物理先验（尺寸 / 速度 / 加速度，真实世界单位），要求模型推断目标物体的运动学量的**数值**，用 3.3K+ 视频-文本实例和数值真值，揭示出当前 VLM「语言上听起来合理、数值上系统性错误」的鸿沟——它们更多依赖预训练世界知识而非忠实使用给定的视觉与文本输入。
tags:
  - "CVPR 2026"
  - "VLM Reasoning"
  - "物理推理"
  - "运动学推断"
  - "定量评测"
  - "VLM 基准"
  - "视频理解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2026/vlm_reasoning/quantiphy_a_quantitative_benchmark_evaluating_physical_reasoning_abilities_of_vi/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2026/vlm_reasoning/quantiphy_a_quantitative_benchmark_evaluating_physical_reasoning_abilities_of_vi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# QUANTIPHY: A Quantitative Benchmark Evaluating Physical Reasoning Abilities of Vision-Language Models

**会议**: CVPR 2026  
**论文**: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Puyin_QUANTIPHY_A_Quantitative_Benchmark_Evaluating_Physical_Reasoning_Abilities_of_Vision-Language_CVPR_2026_paper.html)  
**代码**: 无  
**领域**: 多模态VLM  
**关键词**: 物理推理、运动学推断、定量评测、VLM 基准、视频理解  
**网页版**: [https://papernotes.org/CVPR2026/vlm_reasoning/quantiphy_a_quantitative_benchmark_evaluating_physical_reasoning_abilities_of_vi/](https://papernotes.org/CVPR2026/vlm_reasoning/quantiphy_a_quantitative_benchmark_evaluating_physical_reasoning_abilities_of_vi/)  

## 一句话总结
QUANTIPHY 是首个**定量**评测 VLM 物理推理能力的基准：给定一段视频和某个物体的单一物理先验（尺寸 / 速度 / 加速度，真实世界单位），要求模型推断目标物体的运动学量的**数值**，用 3.3K+ 视频-文本实例和数值真值，揭示出当前 VLM「语言上听起来合理、数值上系统性错误」的鸿沟——它们更多依赖预训练世界知识而非忠实使用给定的视觉与文本输入。

## 研究背景与动机

**领域现状**：让 AI 理解物理世界一直是核心挑战。围绕 VLM 物理理解已有一批基准，覆盖运动学、动力学、物体关系、场景理解（如 PhysBench、STAR、VSI-Bench 等）。

**现有痛点**：绝大多数现有基准是 **VQA 式的、定性的**——用多选题或描述性问答评测。这种设置无法做细粒度评估。论文举了一个尖锐的例子：若问「视频里这辆车多大」（真值 3 米），回答 3.1 米和 31 米在多选评测里**都算错**，可后者在数值上要差 10 倍。把这种「数值上差多远」的信息丢掉，就无法推动 VLM 走向真实世界部署（具身 AI、AR/VR、自动驾驶都需要定量物理量）。

**核心矛盾**：VLM 的训练方式与人类截然不同——它们在海量数据上拟合，隐式吸收了物理规律。但「隐式吸收」到底有没有变成**可靠的数值推理能力**，此前没人能定量回答。传统精确方法（如 FoundationPose）又需要颜色、深度、网格、相机参数等大量先验，这些在 in-the-wild 视频里基本拿不到。

**本文目标**：建立一个能**数值化、可扩展、标准化**评测 VLM 运动学推断能力的测试床，并进一步剖析影响其推理的因素（场景复杂度、视频可得性、反事实先验、思维链提示）。

**切入角度**：作者抓住一个物理事实——同一物体的尺寸、速度、加速度通过一个**未知的像素↔世界尺度因子 $\omega$** 相互关联。只要给定其中任一个真实世界量作为先验，配上视频里能测出的像素空间对应量，就能解出 $\omega$，从而把其余量都还原到真实世界。于是「定量运动学推断」成了一个有唯一数值真值、可严格打分的任务。

**核心 idea**：用「给单一物理先验、求其他运动学量的数值」这一定量范式，替代定性的多选 VQA，逼出 VLM「言之有理但算不准」的真实水平。

## 方法详解

### 整体框架
QUANTIPHY 不是一个模型，而是一套**任务定义 + 数据构建 + 评测协议**。整体可以理解为三步：① 把「物理推理」形式化成一个有数值真值的运动学推断任务（靠像素↔世界尺度因子 $\omega$）；② 从三种来源（Blender 仿真 / 实验室 4D 重建 / 互联网爬取）采集并标注 560 个独特视频、3391 个问题，按「维度 × 物理先验」分成四类任务；③ 用 Mean Relative Accuracy（MRA）做标准化打分，并配套场景复杂度、反事实先验、思维链三类诊断探针。

任务的数学骨架：对固定相机视频，物体在像素空间的位置 $X^{pixel}_t$ 可逐帧读出，再用有限差分得到像素速度与加速度：

$$V^{pixel}_t \approx \frac{X^{pixel}_{t+dt}-X^{pixel}_t}{dt},\quad A^{pixel}_t \approx \frac{X^{pixel}_{t+2dt}-2X^{pixel}_{t+dt}+X^{pixel}_t}{dt^2}.$$

视频只给出像素单位的运动学。引入未知标量尺度 $\omega>0$（单位 [世界长度/像素]），沿运动方向有 $S^{world}=\omega S^{pixel}$、$V^{world}_t=\omega V^{pixel}_t$、$A^{world}_t=\omega A^{pixel}_t$。给定一个真实世界先验（尺寸、某时刻速度或加速度之一）加上视频里对应的像素量，就能解出 $\omega$，其余世界量随之换算得到。

### 关键设计

**1. 运动学推断任务：用尺度因子 $\omega$ 把物理推理变成有唯一数值真值的题**

定性 VQA 的根本问题是没有连续数值真值、无法度量「差多远」。QUANTIPHY 用上面那套 $\omega$ 把问题闭合：模型拿到一个源物体的世界先验（属于 $\{S^{world}, V^{world}_t, A^{world}_t\}$），需要输出目标物体（可与源相同或不同）在世界空间的运动学量数值。因为同一物体的各运动学量被 $\omega$ 线性绑定，理想 agent 只要从视频里精确读出像素坐标，就能解出 $\omega$ 并精确算出目标量——这意味着任务**理论上有精确解**，VLM 本应能超越只能靠粗略目测的人类。任务聚焦平移运动，旋转运动留作未来工作 ⚠️。

**2. 三轴任务分类：维度 × 物理先验 × 场景难度**

为了系统化覆盖，基准沿三个轴组织。前两轴定义核心推理任务：**维度** $\{2D, 3D\}$——2D 假设物体只在 xy 平面动、无相对相机的深度变化；3D 含 z 轴运动，因透视投影像素位移不唯一对应物理运动，需提供深度先验来消歧。**物理先验** $\{Static, Dynamic\}$——Static 指给出全程不变的物体尺寸 $S^{world}$；Dynamic 指给出某时刻的速度 $V^{world}_t$ 或加速度 $A^{world}_t$。两轴交叉出四类任务：2D-Static、2D-Dynamic、3D-Static、3D-Dynamic（表里缩写 2S/2D/3S/3D）。第三轴 **场景难度** $\{SX, MX, SS, MS, SC, MC\}$ 用于诊断：首字母表单个(S)/多个(M)运动物体，次字母表背景为纯色(X)/简单纹理(S)/复杂场景(C)，专门用来分析背景与物体数量对难度的调制。

**3. 三源数据构建 + SAM 分割扩增：兼顾可控性与真实分布**

数据非平凡，按来源用不同标注法。**Blender 仿真**：可渲染既逼真又物理可信的 2D/3D 运动场景，自动化脚本直接抽取任意物体在任意时刻的尺寸/速度/加速度真值；还能合成现实难以拍摄的极端尺度（血管里的红细胞到星系运动），并通过固定运动、只变背景与视觉噪声来探针式测鲁棒性。**实验室采集**：用多视立体 + 深度相机做场景的 4D（3D 空间 + 时间）重建，对自由落体、滑坡、摆动、弹跳等真实运动逐像素分割并在世界坐标系算运动；选一个主相机的物体度量深度作为深度先验。**互联网爬取**：为扩展到 OOD 场景，只挑相机相对静止、含已知尺寸参照物（如标准硬币）的高质量单目视频并人工筛选，先在像素空间标注尺寸/位移、再用参照物先验映射到世界尺度。此外对纯色背景视频用 **SAM** 分割移动物体，无需额外标注即可把数据翻倍，并支持对「背景复杂度」做受控分析。最终得 560 个独特视频、3391 个问题，每段约 2–3 秒、总计约 120MB ⚠️。

**4. MRA 度量 + 三类诊断探针：既给「准到什么程度」也给「为什么不准」**

精确匹配对连续、带噪的物理测量太脆。沿用 VSI-Bench，QUANTIPHY 用 **Mean Relative Accuracy（MRA）** 作主指标：取一组置信阈值 $C=\{0.1,0.2,\dots,0.9,0.95\}$，对预测 $\hat y$ 与真值 $y$ 定义

$$\mathrm{MRA}=\frac{1}{10}\sum_{\varepsilon\in C}\mathbb{1}\!\left(\frac{|\hat y - y|}{|y|}<1-\varepsilon\right),$$

即「相对误差是否低于一系列容差」再平均，比单阈值准确率更标定、更鲁棒。打分时每类任务取该类所有有效作答问题的 MRA 均值，总分为四类的非加权平均；每题最多查询模型 5 次，只要任一回复含可解析数值就早停，5 次都没有数值则记为该题失败。配套三类探针：场景上下文（背景/物体数）、视频与先验的忠实度（video+prior vs prior-only vs 反事实缩放先验）、结构化思维链（把题拆成「像素源属性→尺度→像素目标属性→世界目标属性」四步）。

## 实验关键数据

### 主实验
在 21 个 SOTA VLM（6 个闭源 + 15 个开源）上评测，报告四类任务的 MRA(%) 及平均。核心结论：定量运动学推断对当前 VLM 仍很难，最强系统也够不到人类。

| 模型 | 规模 | 2S | 2D | 3S | 3D | Avg |
|------|------|----|----|----|----|-----|
| 人类基线 | – | 50.0 | 59.1 | 55.2 | 57.9 | **55.6** |
| ChatGPT-5.1 | – | 46.3 | 56.2 | 51.5 | 58.3 | **53.1**（最佳） |
| Gemini-2.5 Pro | – | 44.8 | 57.5 | 42.4 | 53.7 | 49.6 |
| Gemini-2.5 Flash | – | 40.3 | 53.2 | 43.6 | 57.4 | 48.6 |
| Qwen3-VL-Instruct-32B | 32B | 35.8 | 51.6 | 43.2 | 53.4 | 46.0（最佳开源） |
| ChatGPT-5 | – | 36.6 | 35.0 | 25.9 | 33.1 | 32.6 |
| Claude Sonnet 4.5 | – | 19.6 | 23.0 | 19.6 | 29.1 | 22.8 |
| LLaVA-13B | 13B | 14.4 | 22.1 | 8.0 | 16.5 | 15.2 |
| Fuyu-8B | 8B | 9.5 | 14.7 | 9.5 | 16.2 | 12.5 |

- ChatGPT-5.1 仅在 2D-Dynamic 略超人类，但**没有任何模型的平均分超过人类的 55.6**。
- 最强系统集中在 ~50% MRA，说明它们仍系统性地低效利用视觉精度与物理先验。

### 诊断分析（161 个 2D 子集上的探针）
作者在受控子集上把 video+prior 与 prior-only、反事实、CoT 对比（节选，单位 MRA %）：

| 设置 | 含义 | 代表性观察 |
|------|------|-----------|
| Video + Prior | 完整输入 | 默认，约 56.1（首行模型）⚠️ |
| Prior only | 去掉视频、保留先验与问题 | 与完整设置**差距很小**（如 39.0 vs 56.1，多数模型只小幅下降） |
| Counterfactual | 把先验乘以 $\zeta\in\{0.001,\dots,700\}$ | 分数**暴跌**：多数模型掉约 80%，最强模型也掉约 70% |
| CoT | 四步思维链分解 | 21 个模型里**仅 3 个**有提升 |

### 关键发现
- **VLM 更靠记忆而非视觉测量**：去掉视频（prior-only）后掉分很小，说明模型靠「典型物体尺寸/速度」的内部先验就能拿不错的分，视频帧加值有限——它们更像「被文本提示条件化的强力猜测者」。
- **VLM 不真正推理**：反事实地把数值先验放大/缩小，正确推理本应让预测按比例缩放（$y_{cf}=\zeta\cdot y$），可输出仍贴近现实经验的原始量级，MRA 普遍暴跌 ~80%——证明它们没忠实使用给定的精确先验。
- **CoT 帮助有限**：把题拆成像素→尺度→像素目标→世界目标四步后，仅 ChatGPT-5、Fuyu-8B 等少数模型明显受益，多数反而无改善。
- **场景上下文反直觉**：背景复杂度影响轻微，复杂场景(C)反而常比简单纹理略好（提供瓷砖/窗户/路标等隐式参照）；**物体更多**时（MX/MS/MC）一致优于单物体，多出的物体充当了隐式比较标尺。

## 亮点与洞察
- **把「物理推理」从定性拉成定量**：用一个尺度因子 $\omega$ 把尺寸/速度/加速度线性绑定，使任务有唯一数值真值、有理论精确解，从而能用 MRA 度量「差多远」而非只判对错——这是从 VQA 范式跳出来的关键一招。
- **反事实探针设计很巧**：通过乘以离谱的标量先验，直接把「模型是按先验推理还是按记忆猜」分离出来；MRA 暴跌 80% 这一数字非常有说服力，是判断 VLM 是否 input-faithful 的可迁移诊断范式。
- **三源数据的互补性可复用**：Blender 给完美真值与极端尺度、实验室 4D 给真实物理、互联网给 OOD 分布，加上 SAM 分割零成本翻倍——这套「仿真+实采+爬取+分割扩增」的配方可迁移到其他需要精确物理真值的视频基准。
- **「人类不是天花板」的论点**：理想 agent 凭精确像素本应超越只能粗估的人类，当前模型却聚在人类水平之下，把改进空间量化了出来。

## 局限与展望
- **只覆盖平移运动**：旋转运动被明确推迟到未来工作 ⚠️，因此对完整刚体动力学的评测尚不全面。
- **诊断子集偏小**：5.2/5.3 节的忠实度与 CoT 分析受资源所限只在 161 个 2D 实例上跑，MRA 与主表略有差异，结论的统计稳健性需更大规模验证。
- **依赖固定/相对静止相机假设**：尺度因子推断建立在相机相对静止之上，移动相机、强透视或剧烈运动场景的适用性未充分覆盖。
- **改进思路**：可加入旋转与更复杂多体交互；引入显式几何/深度模块对比端到端 VLM；探索能强制模型按先验缩放的训练目标（如反事实一致性损失），把基准从「评测」推向「改进」。

## 相关工作与启发
- **vs PhysBench / STAR（定性物理基准）**: 它们用多选/描述题覆盖关系、场景、动力学；QUANTIPHY 改为输出数值并用 MRA 打分，能捕捉「3.1 米 vs 31 米」这种多选评测抹平的数量级差异。
- **vs VSI-Bench / Super-VSI（数值空间理解）**: VSI-Bench 提供了基础空间理解的数值指标但限于静态物体、偏感知；QUANTIPHY 聚焦**运动物体**的尺寸/速度/加速度推断，更强调涌现的定量推理而非纯感知。
- **vs FoundationPose 等精确位姿方法**: 它们需要颜色/深度/网格/相机参数等大量先验才能精确定位，in-the-wild 拿不到；本文反过来问 VLM 能否凭隐式先验端到端推出精确运动学，定位的是「评测+诊断」而非「求解器」。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个定量运动学推断基准，用尺度因子把物理推理闭合成有数值真值的任务，反事实探针设计尤其漂亮
- 实验充分度: ⭐⭐⭐⭐⭐ 21 个 VLM + 人类基线 + 三类诊断探针，结论层层递进
- 写作质量: ⭐⭐⭐⭐ 任务形式化与发现叙述清晰；部分关键统计（缓存中数值表格 OCR 较乱）需以原文为准
- 价值: ⭐⭐⭐⭐⭐ 揭示「VLM 言之有理却算不准、靠记忆不靠输入」的系统性缺陷，为具身/AR/自动驾驶的定量物理推理立了标尺

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] SpatiaLQA: A Benchmark for Evaluating Spatial Logical Reasoning in Vision-Language Models](spatialqa_a_benchmark_for_evaluating_spatial_logical_reasoning_in_vision-languag.md)
- [\[ICLR 2026\] Spatial-DISE: A Unified Benchmark for Evaluating Spatial Reasoning in Vision-Language Models](../../ICLR2026/vlm_reasoning/spatial-dise_a_unified_benchmark_for_evaluating_spatial_reasoning_in_vision-lang.md)
- [\[CVPR 2026\] IPR-1: Interactive Physical Reasoner](ipr-1_interactive_physical_reasoner.md)
- [\[CVPR 2026\] Thinking in Dynamics: How Multimodal Large Language Models Perceive, Track, and Reason Dynamics in Physical 4D World](thinking_in_dynamics_how_multimodal_large_language_models_perceive_track_and_rea.md)
- [\[CVPR 2026\] Improving Vision-language Models with Perception-centric Process Reward Models](improving_vision-language_models_with_perception-centric_process_reward_models.md)

</div>

<!-- RELATED:END -->
