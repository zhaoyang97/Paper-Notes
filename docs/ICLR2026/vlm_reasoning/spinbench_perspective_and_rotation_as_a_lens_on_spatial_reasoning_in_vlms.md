---
title: >-
  [论文解读] SpinBench: Perspective and Rotation as a Lens on Spatial Reasoning in VLMs
description: >-
  [ICLR 2026][VLM Reasoning][空间推理] 提出 SpinBench，一个以认知科学为基础的诊断性基准测试，通过 7 类渐进式空间推理任务（从物体识别到视角转换）系统评估 37 个 VLMs 的空间理解能力，揭示了模型存在的自我中心偏差、旋转理解薄弱等系统性缺陷。 空间推理是人类认知的基本组成部分…
tags:
  - "ICLR 2026"
  - "VLM Reasoning"
  - "空间推理"
  - "视角转换"
  - "心理旋转"
  - "视觉语言模型"
  - "benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/vlm_reasoning/spinbench_perspective_and_rotation_as_a_lens_on_spatial_reasoning_in_vlms/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/vlm_reasoning/spinbench_perspective_and_rotation_as_a_lens_on_spatial_reasoning_in_vlms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SpinBench: Perspective and Rotation as a Lens on Spatial Reasoning in VLMs

**会议**: ICLR 2026  
**arXiv**: [2509.25390](https://arxiv.org/abs/2509.25390)  
**代码**: [https://spinbench25.github.io/](https://spinbench25.github.io/)  
**领域**: 多模态视觉语言模型 (Multimodal VLM)  
**关键词**: 空间推理, 视角转换, 心理旋转, 视觉语言模型, benchmark  
**网页版**: [https://papernotes.org/ICLR2026/vlm_reasoning/spinbench_perspective_and_rotation_as_a_lens_on_spatial_reasoning_in_vlms/](https://papernotes.org/ICLR2026/vlm_reasoning/spinbench_perspective_and_rotation_as_a_lens_on_spatial_reasoning_in_vlms/)  

## 一句话总结

提出 SpinBench，一个以认知科学为基础的诊断性基准测试，通过 7 类渐进式空间推理任务（从物体识别到视角转换）系统评估 37 个 VLMs 的空间理解能力，揭示了模型存在的自我中心偏差、旋转理解薄弱等系统性缺陷。

## 研究背景与动机

空间推理是人类认知的基本组成部分，也是具身智能体在物理世界中操作的关键能力。虽然视觉语言模型（VLMs）在视觉理解方面取得了令人瞩目的进展，但它们的空间推理能力仍然知之甚少且诊断不足。

现有方法的几个关键问题：

**评估纠缠问题**：现有应用（导航、操纵、自动驾驶等）主要反映端到端性能，空间推理与高层语言和规划目标纠缠在一起，无法直接测试模型是否真正理解旋转、平移、物体相对位姿和视角变化等几何基元。

**数据集偏差依赖**：不清楚 VLMs 是否真正具有空间推理能力，还是依赖数据集偏差和浅层模式匹配。

**现有基准不足**：已有的空间推理基准（如 CLEVR、BLINK、SpaCE-10 等）在以下方面存在不足：缺乏对视角的控制变化、缺少参考框架变化的测试、不支持多帧推理、将空间推理与功能和物理常识纠缠在一起。

本文的核心研究问题源自认知科学的基础洞察——经典的心理旋转实验（Shepard & Metzler, 1971）证明空间认知通常依赖于模拟的、基于意象的过程。由此引出核心问题：**VLMs 能否进行这种基于意象的空间推理，还是仅限于符号和语言关联？**

## 方法详解

### 整体框架

SpinBench 以认知科学中的**视角转换（perspective taking）**为核心挑战——即推理"场景与物体关系在视角变换下如何改变"的能力。由于视角转换是高度整合的能力，论文把它拆成一组**渐进式诊断类别**：从最基础的跨视角识别，逐级递进到完整场景下的心理变换；为剥离与功能、物理常识等无关因素的纠缠，所有任务都被约束在**水平 2D 平面**内（排除上/下这类垂直关系，视角变化限制为绕场景的水平轨道运动），从而让评测真正聚焦于旋转、平移、相对位姿等几何基元。

整个基准由四块拼成、对应下面四个设计点：用**七类渐进式任务**把视角转换拆成可单独诊断的认知子技能；用**四大数据域**保证考的是空间能力而非记忆特定外观；在每个样本上叠加一组**受控变量与逻辑等价增强**，把"视觉看错"和"语言推理错"分开归因；最后用 **$\kappa$ 校正与成对一致性**两个指标，让不同选项基数的任务可公平横比、并直接度量空间逻辑。

### 关键设计

**1. 七类渐进式任务：把视角转换拆成可单独诊断的认知子技能**

现有基准把空间推理与高层规划混在一起打总分，无法定位模型究竟卡在哪一环。SpinBench 沿能力难度排成一条递进链，共 2,599 个样本。最底层是**身份匹配**（405 样本），考察模型能否在不同视角下一致识别同一物体，这是跨视图推理的前提；其上是**物体关系定位**（636 样本，最大类别），在单张静态图中判断方向（左/右、前/后）与距离（近/远）关系。再往上进入动态推理：**动态平移**（156 样本）给两帧时序图像、判断物体相对观察者的位移方向，**动态旋转**（353 样本）判断旋转方向（顺时针 vs 逆时针）。更高阶的是**规范视角选择**（358 样本，给正面图选左/右/后视图）与**心理旋转**（78 样本，给定旋转角度/方向后选出变换结果），最顶层则是 SpinBench 的核心任务**视角转换**（613 样本），要在视角改变下推理整个场景，又细分为从新视角选择正确场景图（S 型）与预测物体关系如何随视角变换（T 型）两个子类型。这条由识别到模拟的阶梯，让"模型在哪一级认知能力上失效"变得可观测。

**2. 四大数据域：用多样化来源验证空间能力而非记忆特定外观**

为避免模型靠数据集偏差和浅层模式蒙混过关，样本横跨四类来源。**Infinigen 合成场景**占比 54.1%，是在 Isaac Sim 中用 Infinigen 程序化生成的室内桌面多物体场景，物体取自 YCB 数据集，可精确控制位姿与视角；**ABO 物体**占 23.7%，来自 Amazon Berkeley Objects 的日用品，提供完整 360° 视图；**汽车**占 9.2%，取 Multi-View Car Dataset 的车辆旋转序列；**人脸**占 13.0%，取 Stereo Face Database 的 8 种姿态。从合成到真实、从刚体到面部的覆盖，使诊断结论不依赖某一类视觉外观。

**3. 受控变量与逻辑等价增强：把"视觉看错"和"语言推理错"分开归因**

SpinBench 在每个样本上叠加一组精细控制项，使失败原因可被定位。**参考框架变化**显式切换自我中心（egocentric）与物体中心（allocentric）两种坐标系，暴露模型是否被第一人称视角绑架；**对称增强**通过翻转关系与答案构造逻辑等价变体（如"A 在 B 左边"⇔"B 在 A 右边"），检验模型是否维持基本空间逻辑；**句法增强**在保持语义不变的前提下改写问句，剥离纯措辞干扰；**前提条件变体**则提供或抽走视觉前提，从而区分"视觉定位失败"与"语言推理失败"——若模型在拿到正确前提的纯语言推理中仍系统性出错，问题就出在推理而非感知。

**4. κ 校正与成对一致性：让不同选项基数的任务可公平横比、并直接度量空间逻辑**

由于七类任务的选项数量不同，原始准确率会因偶然命中率不一而失真。SpinBench 除报告原始准确率外，主用 **Cohen's kappa（$\kappa$）** 作为核心指标：它扣除按选项基数计算的偶然命中后再衡量真实正确率，使跨任务比较公平。此外引入**成对一致性**，专门统计模型在逻辑等价问题对（如对称翻转后的两问）上是否给出自洽答案——一个无法保证"左/右"互逆的模型，无论准确率多高都谈不上真正理解空间，这一指标因此直接刻画空间逻辑的可靠性。

## 实验关键数据

### 主实验

评估了 37 个 VLMs，包括 4 个商业模型和 33 个开源模型。

| 模型 | 总体准确率 | 一致性 | 完美率 |
|------|-----------|--------|--------|
| InternVL3-38B | 73.8% | 95.7% | 71.1% |
| InternVL3.5-38B | 71.9% | 95.3% | 75.1% |
| InternVL3-14B | 70.3% | 91.4% | 63.7% |
| GPT-4.1 | 69.8% | 85.9% | 59.5% |
| GPT-4o | 67.8% | 79.6% | 51.2% |
| Claude Sonnet 4 | 64.8% | 71.7% | 42.8% |
| 人类 | 91.2% | - | - |

### 关键分类任务表现

| 任务类别 | 最佳模型κ | 一般模型表现 |
|---------|----------|------------|
| 物体关系定位 | >0.6 | 表现最佳，多数模型可靠 |
| 身份匹配 | 双模分布 | 小模型接近随机，大模型接近完美 |
| 动态旋转 | 困难 | 大多数模型表现较差 |
| 心理旋转 | 接近随机 | 大多数模型在或低于随机水平 |
| 视角转换 | 接近随机 | 最具挑战性 |

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| 自我中心 vs 物体中心 | κ 差异可达 1.6 | Molmo-7B：自我中心 0.94，物体中心 -0.66 |
| CoT 推理（Cosmos-Reason1） | 平均 +0.221 κ | 视角转换任务最大提升 +0.650 |
| CoT 推理（SpaceOm） | 平均 +0.118 κ | 物体关系定位获益最多 |
| 有前提 vs 无前提 | 41% 模型低于随机 | 即使在纯语言推理时仍有系统性失败 |

### 关键发现

1. **系统性自我中心偏差**：模型在动态旋转任务中表现出强烈的观察者视角偏差。自我中心任务上表现最好的模型，在物体中心变体上表现最差，表明训练数据中第一人称视觉描述主导了归纳偏差。

2. **旋转理解严重不足**：心理旋转和视角转换任务中，大多数模型在或低于随机水平，表明缺乏用于旋转变换的鲁棒内部表示。

3. **涌现能力**：身份匹配展现出明确的涌现特性——小模型停留在随机水平，而大模型（7B-8B+）达到接近完美的准确率，表明跨图像 3D 抽象只有在模型达到足够容量时才可能。

4. **准确率-一致性强相关**：整体准确率和一致性之间存在强正相关（Pearson r=0.874, p<0.05），表明不能维持"A 在 B 左边"等于"B 在 A 右边"等价性的模型缺乏真正的空间理解。

5. **人类-VLM 难度对齐**：人类响应时间与 VLM 准确率之间存在显著负相关（r=-0.54, p<0.05），验证了 SpinBench 捕捉了人类和 VLMs 共享的空间推理困难。

## 亮点与洞察

1. **认知科学驱动的基准设计**：灵感来自 Shepard & Metzler 的心理旋转实验，将空间推理分解为渐进式的认知子技能，这种分层结构在之前的基准中是缺失的。

2. **诊断价值超越排行榜**：SpinBench 不仅提供分数排名，更重要的是提供一个诊断性框架，精确识别 VLMs 在空间推理中哪里成功、哪里失败，以及这些技能如何在视角转换中组合。

3. **与其他基准的互补性**：与 MindCube、ViewSpatial-Bench、OmniSpatial 和 SpaCE-10 的整体相关性较弱且不显著，验证了 SpinBench 捕捉了独特的基础能力，而非一般空间智能。

4. **实用价值**：对具身 AI 的直接指导——参考框架推理或旋转理解的失败可能导致导航、操纵和其他安全关键任务中的崩溃。

## 局限与展望

1. **空间概念覆盖不全**：尚未覆盖其他重要空间概念，如包含关系（in）、支撑关系（on）、垂直关系（above/below）。

2. **任务限于水平平面**：所有任务定义在 2D 水平平面中，排除了高度差异和垂直关系，限制了评估的全面性。

3. **规模相对较小**：总共 2,599 个样本，某些类别（如心理旋转仅 78 个）样本量较小。

4. **缺少训练集引导**：当前主要是评估基准，未探索如何利用基准数据来训练改进空间推理能力。

5. **合成数据偏重**：Infinigen 合成场景占比超过 54%，可能与真实世界场景存在分布差异。

## 相关工作与启发

- **CLEVR**：早期合成诊断数据集，仅使用简单 3D 形状
- **MindCube**：强调认知映射，关注模型如何跨场景跟踪空间信息
- **ViewSpatial-Bench**：聚焦视点依赖的定位
- **OmniSpatial**：基于认知心理学的空间任务，但将空间推理与功能和物理常识纠缠
- **SpatialReasoner / SSR / APC**：通过显式 3D 表示增强空间推理
- **MetaSpatial / SpatialVLM**：通过强化学习或大规模预训练增强空间理解
- 启发方向：现有纯语言方法在空间推理上存在根本性限制，需要**超越语言的结构化推理**

## 评分

- 新颖性: ⭐⭐⭐⭐ （认知科学驱动的渐进式诊断设计很有创意，但基准测试这一形式已较常见）
- 实验充分度: ⭐⭐⭐⭐⭐ （37 个模型、人类对照、一致性分析、缩放规律、相关性分析，非常全面）
- 写作质量: ⭐⭐⭐⭐⭐ （结构清晰，分析深入，展示方式专业）
- 价值: ⭐⭐⭐⭐ （对 VLM 空间推理的系统诊断具有重要指导意义，尤其对具身 AI 方向）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Through the Lens of Contrast: Self-Improving Visual Reasoning in VLMs](through_the_lens_of_contrast_self-improving_visual_reasoning_in_vlms.md)
- [\[ICLR 2026\] MetaSpatial: Reinforcing 3D Spatial Reasoning in VLMs for the Metaverse](metaspatial_reinforcing_3d_spatial_reasoning_in_vlms_for_the_metaverse.md)
- [\[ICLR 2026\] Spatial CAPTCHA: Generatively Benchmarking Spatial Reasoning for Human-Machine Differentiation](spatial_captcha_generatively_benchmarking_spatial_reasoning_for_human-machine_di.md)
- [\[ICLR 2026\] LENS: Multi-level Evaluation of Multimodal Reasoning with Large Language Models](lens_multi-level_evaluation_of_multimodal_reasoning_with_large_language_models.md)
- [\[ICLR 2026\] Pursuing Minimal Sufficiency in Spatial Reasoning](pursuing_minimal_sufficiency_in_spatial_reasoning.md)

</div>

<!-- RELATED:END -->
