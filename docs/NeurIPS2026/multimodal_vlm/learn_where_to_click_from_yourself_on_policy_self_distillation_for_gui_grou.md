---
title: >-
  [论文解读] Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding
description: >-
  [NeurIPS 2026][多模态VLM][GUI 定位] 针对基于强化学习的 GUI 定位依赖多重采样且易遭遇奖励稀疏的瓶颈，GUI-SD 提出首个面向 GUI 定位的在线自蒸馏框架，通过引入带高斯软掩码的视觉特权上下文与熵引导 token 级自适应加权，在单次生成下提供稠密监督，实现了大幅超越 GRPO 基线与近 4 倍的训练加速。
tags:
  - "NeurIPS 2026"
  - "多模态VLM"
  - "GUI 定位"
  - "在线自蒸馏"
  - "强化学习"
  - "特权视觉上下文"
  - "熵引导优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learn where to Click from Yourself: On-Policy Self-Distillation for GUI Grounding

**会议**: NeurIPS 2026  
**arXiv**: [2605.00642](https://arxiv.org/abs/2605.00642)  
**代码**: [https://zhangyan-ucas.github.io/GUI-SD/](https://zhangyan-ucas.github.io/GUI-SD/)  
**领域**: 多模态VLM  
**关键词**: GUI 定位, 在线自蒸馏, 强化学习, 特权视觉上下文, 熵引导优化  
**网页版**: [https://papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/](https://papernotes.org/NeurIPS2026/multimodal_vlm/learn_where_to_click_from_yourself_on_policy_self_distillation_for_gui_grou/)  

## 一句话总结
针对基于强化学习的 GUI 定位依赖多重采样且易遭遇奖励稀疏的瓶颈，GUI-SD 提出首个面向 GUI 定位的在线自蒸馏框架，通过引入带高斯软掩码的视觉特权上下文与熵引导 token 级自适应加权，在单次生成下提供稠密监督，实现了大幅超越 GRPO 基线与近 4 倍的训练加速。

## 研究背景与动机
图形用户界面定位（GUI Grounding）旨在将自然语言指令精确映射为屏幕目标元素的视觉坐标，是构建自主 GUI Agent 与计算机自动化操作的基石能力。近期主流工作普遍采用带可验证奖励的强化学习（RLVR，如以 GRPO 为代表的群组相对策略优化），通过让模型在单条指令下探索多条生成轨迹并计算离散奖励（如二值包围框命中或高斯距离奖励），以组内优势函数引导策略优化。然而，在真实高分辨率界面与复杂多层级任务中，GRPO 高度依赖昂贵的多重 rollout（采样 8 次以上），且在模型全部尝试均告失败的困难样本上陷入全零奖励困境，导致优化信号极度稀疏。

这种困境催生了对具有更高采样效率与细粒度反馈的在线自蒸馏（On-Policy Self-Distillation, OPSD）的探索。OPSD 通过非对称上下文让同一模型兼任教师与学生，仅需单次 rollout 即可提供稠密的 token 级反向 KL 散度监督。然而，直接将通用文本领域的 OPSD 迁移到 GUI 视觉定位任务时会遭遇严重的退化瓶颈：若像传统方法那样直接将真实坐标作为文本追加到教师输入中，教师分布会迅速坍塌为几乎零熵的近 one-hot 确定性分布，使自蒸馏退化为标准硬标签有监督微调（SFT），彻底丧失了软标签分布中的暗知识（Dark Knowledge）；同时，传统方法对所有生成 token 进行均匀加权蒸馏，忽略了高阶坐标数字（如百位、十位）在几何空间中远大于低阶数字的引导作用，且无差别地放大了教师在不确定位置上的噪声预测。

本文的切入角度是打破文本特权的退化假设，在视觉空间构建既富含指导意义又受约束的特权线索，并依据坐标数字的物理层级与置信度动态重构优化预算。**核心 idea：通过在图像端施加红框标注与距离自适应高斯软掩码构建视觉特权教师，在保留丰富暗知识的同时，结合按高阶数字衰减的位置信用分配与教师熵门控权重，对学生策略实施自适应在线自蒸馏优化。**

## 方法详解

### 整体框架
GUI-SD 的整体架构基于同一策略模型 $\pi_\theta$ 的双向展开，仅在训练阶段利用非对称上下文解耦出学生分支与教师分支。在单次交互中，学生分支接收由截图与自然语言指令构成的原始输入，在线采样生成目标点击坐标的文本序列；教师分支则接收视觉增强的特权上下文，其在输入图像上叠加目标真实包围框、平滑衰减背景的高斯软掩码以及轻量提示指令。教师基于学生生成的同一轨迹输出逐 token 的条件预测分布，并通过融入位置信用衰减与熵门控的加权反向 KL 散度损失，将教师高置信度与高阶数字上的精准空间感知回传并更新策略模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["原始输入<br/>(GUI 截图 + 自然语言指令)"] --> Stud["学生策略分支<br/>单次采样生成点击坐标轨迹"]
    In --> TeachCtx["视觉特权上下文构建<br/>红框标注 + 高斯软掩码 + 文本提示"]
    TeachCtx --> Teach["教师分布估计<br/>EMA 策略平滑预测逐 token 目标分布"]
    Stud --> WeightedLoss["加权反向 KL 散度优化<br/>逆向蒸馏损失更新策略参数"]
    Teach --> WeightedLoss
    subgraph AdaptWeight ["自适应 token 权重计算"]
        direction TB
        PosWeight["位置信用分配<br/>高阶数字几何指数衰减"]
        EntGate["熵门控置信度调节<br/>动态抑制不确定 token 噪声"]
        PosWeight --> Combine["权重融合: w(t) = w_pos(t) × w_ent(t)"]
        EntGate --> Combine
    end
    Combine --> WeightedLoss
```

### 关键设计

**1. 视觉特权引导：消除文本特权导致的蒸馏退化**
针对文本追加真实坐标导致教师预测分布熵骤降至 0.17、蒸馏退化为硬标签 SFT 的致命缺陷，GUI-SD 创新性地将特权信息从文本通道转移至视觉通道。教师端输入图像保留真实包围框标注（绘制醒目红色矩形框），并配合轻量指令提示（如提示目标位于红框内）。为了防止在高分辨率密集排布的界面中无关控件干扰定位，进一步引入距离敏感的高斯软掩码（Gaussian Soft Mask），对目标区域之外的像素按距真实框最小边缘的距离 $d$ 进行渐进式平滑衰减：
$$\alpha(x,y)=\exp\left(-\frac{d^{2}}{2\sigma^{2}}\right)$$
其中目标框内部 $d=0$（保持完全可见 $\alpha=1$），掩码衰减方差 $\sigma$ 依目标尺寸自适应缩放并设定最小下限以防过度平滑。该机制迫使教师基于视觉几何关系理解目标而无法直接抄袭坐标文本，将教师输出分布熵维持在 0.50 的健康水平，既确保了高达 99.6% 的教师准确率，又完整保留了表达局部空间几何不确定性的暗知识。

**2. 位置信用分配：匹配坐标数值的几何阶次敏感度**
针对传统反向 KL 散度在所有生成 token 上均等施加梯度的无差别优化弊端，GUI-SD 刻画了多位十进制坐标在屏幕物理像素空间中的空间敏感性差异。在多位数坐标解码中，高阶数字（如百位或千位）的微小错误会导致上百甚至上千像素的剧烈空间漂移，而个位数的波动仅带来微小的邻域偏差。因此，GUI-SD 引入位置信用加权因子 $w^{\text{pos}}(t)$，依解码数字的阶次赋予指数衰减权重：
$$w^{\text{pos}}(t)=\alpha\cdot k_{t}$$
其中 $k_t \in \{1, 2, 3, 4\}$ 分别指示当前生成 token 为个位、十位、百位或千位，$t$ 为序列位置索引，$\alpha > 0$ 为缩放常数（非数字符号默认设为 1.0）。该设计将梯度优化预算显著倾斜至决定大局走向的高阶数字预测，使模型快速建立准确的粗粒度视线落点。

**3. 熵门控置信度调节：过滤不确定性噪声梯度**
针对教师模型在难样本或歧义特征位置上置信度下降、均等蒸馏容易强制学生拟合错误偏好的问题，GUI-SD 提出了基于教师分布熵的动态门控机制。通过计算教师在当前解码步输出概率分布的香农熵 $H(p_T(\cdot \mid x_{\text{pri}}, y_{<t}))$，构建非线性平滑门控权重：
$$w^{\text{ent}}(t)=\exp\left(-\frac{H(p_{T}(\cdot\mid x_{\text{pri}},y_{<t}))}{\tau}\right)$$
其中 $\tau$ 为温度调节常数。当教师输出分布尖锐、确定性高（低熵）时，$w^{\text{ent}}(t)$ 趋近于 1，提供充沛的梯度推进信号；一旦教师在模糊目标处产生犹豫（高熵），门控因子迅速衰减，自适应削弱其在反向 KL 损失中的权重。最终 token 级蒸馏权重由位置权重与熵门控相乘得出 $w(t)=w^{\text{pos}}(t)\cdot w^{\text{ent}}(t)$，构成了抗噪且聚焦核心的损失函数。

### 损失函数 / 训练策略
GUI-SD 的最终训练损失通过对学生策略采样轨迹 $y \sim P_S$ 上的每个 token 加权计算反向 KL 散度构成：
$$\mathcal{L}(\theta)=\mathbb{E}_{y\sim P_{S}}\!\left[\frac{1}{|y|}\sum_{t=1}^{|y|}w(t)\cdot D_{\mathrm{KL}}\!\big(P_{S}(y_{t})\ \big\|\ P_{T}(y_{t})\big)\right]$$
在训练策略与架构更新上，GUI-SD 采用指数移动平均（EMA，衰减系数设为 0.95）动态更新教师模型参数，而非完全冻结或步步实时硬同步，从而兼顾了策略自适应吸收与教师分布平滑稳定。底层分布式训练中，学生模型采用 DeepSpeed ZeRO-2，教师模型采用 ZeRO-3 优化显存占用；学习率设置采用 $2.5\times 10^{-6}$ 的线性衰减策略，在 ScaleCUA 精选的 7K 样本上仅需微调 1 个 epoch。

## 实验关键数据

### 主实验
在 Qwen3-VL-Instruct-8B 基础上，GUI-SD 在六大多元 GUI 定位基准（ScreenSpot-v2、ScreenSpot-Pro、UI-Vision、OSWorld-G、OSWorld-G-Refine、MMBench-GUI L2）上全面超越了主流 GRPO 强化学习方案与开源 SOTA 模型。

| 数据集 / 基准 | 指标 | Qwen3-VL 基座 | GRPO-Gaussian | GUI-SD (本文) | 相对基座提升 |
|---|---|---|---|---|---|
| ScreenSpot-Pro (SSP) | 准确率 (%) | 53.6 | 57.4 | **60.7** | +7.1 |
| ScreenSpot-v2 (SS2) | 准确率 (%) | 93.2 | 94.0 | **95.1** | +1.9 |
| UI-Vision (UIV) | 准确率 (%) | 25.2 | 28.2 | **33.3** | +8.1 |
| OSWorld-G (OSW-G) | 准确率 (%) | 58.7 | 61.9 | **64.0** | +5.3 |
| OSWorld-G-Refine (OSW-GR) | 准确率 (%) | 67.4 | 70.0 | **70.9** | +3.5 |
| MMBench GUI L2 (MMG) | 准确率 (%) | 83.0 | 83.7 | **86.7** | +3.7 |
| **全基准平均 (Avg.)** | 准确率 (%) | 63.5 | 65.9 | **68.4** | **+4.9** |
| **单 Epoch 训练用时** | 小时 (8×A800) | - | 16.8 h | **4.2 h** | **~4× 加速** |

### 消融实验
消融实验深入验证了视觉特权形式设计（Table 3/12）以及熵引导优化中各项组件（Table 4）的不可或缺性。

| 模块配置 / 变体 | SSP 总准确率 (%) | 百位数预测准确率 (%) | 困难样本子集准确率 (%) | 说明 |
|---|---|---|---|---|
| 纯反向 KL 蒸馏基线 (无自适应加权) | 58.3 | 77.0 | 17.5 | 均匀赋权下的初始状态 |
| + 仅引入位置信用分配 ($w^{\text{pos}}$) | 59.6 | 78.7 | 19.2 | 强化高阶位大幅提振百位精度 (+1.7%) |
| + 仅引入熵门控置信度调节 ($w^{\text{ent}}$) | 59.2 | 78.0 | 19.9 | 难样本鲁棒性显著增强 (+2.4%) |
| **完整 GUI-SD (位置分配 + 熵门控)** | **60.7** | **79.7** | **21.1** | 双轮驱动，难样本突破 21% |
| *对比：朴素 OPSD (文本坐标特权)* | 55.6 | - | - | 熵坍塌至 0.17，退化严重 |
| *对比：无特权对称自蒸馏* | 53.0 | - | - | 无非对称信息差，效果低于基座 |

### 关键发现
- **打破蒸馏坍塌的本质是信息形态解耦**：当特权以文本形式提供时，教师分布严重硬化；改为视觉包围框配合高斯衰减软掩码后，教师准确率飙升至 99.6%，同时分布熵维持在 0.50，证明空间先验能够促使模型输出高质量的连续概率梯度。
- **高阶数字是 GUI 定位的胜负手**：消融显示加入位置权重直接使百位数字预测精度跃升至 79.7%，直接带动全局坐标命中率；训练动态曲线进一步证明 GUI-SD 在首个 epoch 的极少步数内即锁定了精准粗定位。
- **训练效率实现跨代飞跃**：相比于 GRPO 系列需要反复采集 8 条 rollout 进行优势归一化（单 epoch 耗时 16.7~16.9 小时），GUI-SD 单次前向推演结合双向评估将训练耗时锐减至 4.2 小时，展现出 4 倍的吞吐与算力优势。

## 亮点与洞察
- **将特权信息投影到视觉感知维度**：巧妙避开了文本输入引发的自蒸馏退化陷阱，利用渐进高斯衰减软掩码构造连续注意力引流，既保留了教师模型的上下文感知能力，又杜绝了直接抄写标签。
- **几何物理先验与信息熵门控的正交解耦**：将坐标的物理空间重要性（高位主导大位移）与统计置信度（低熵代表可靠监督）以显式乘积形式约束逆向 KL，实现了极其干净且可解释的梯度重分配。
- **跨尺度的优异通用性**：实验覆盖 Qwen3-VL 2B、4B、8B 全尺寸模型，在所有规模下均取得显著涨点，表明该框架不依赖庞大参数涌现出的暗知识，在小型端侧 Agent 部署中具有高度迁移价值。

## 局限与展望
- **作者承认的局限**：目前验证主要集中于 Qwen3-VL 系列模型，尚未探索其他开源多模态大模型家族（如 InternVL 或 Llama-Vision）；此外，实验聚焦于单步 GUI 元素定位，未延伸到长时序、多轮规划的复杂系统交互流中。
- **客观存在的约束**：高斯软掩码依赖高质量的初始包围框真值标注，对于复杂多边形或非矩形 UI 控件（如异形浮窗、矢量路径）的遮罩构建仍需泛化适配。
- **改进方向**：可进一步将 GUI-SD 拓展至端到端的多轮 GUI Agent 任务，将中间视觉动作（如滑动、长按、多模态拖拽）纳入连续自蒸馏回路。

## 相关工作与启发
- **vs GRPO-Based GUI Methods (InfiGUI-R1, GUI-G2)**：传统 RLVR 方法通过离散命中奖励或手工设计的高斯连续奖励引导策略，但依赖每样本 8 次 rollout 且在困难样本上全无信号；GUI-SD 采用单次采样在线自蒸馏，提供致密的 token 级引导，训练提速 4 倍且难样本突破显著。
- **vs Naive OPSD (Shenfeld et al., Qu et al.)**：既有 OPSD 主要面向文本逻辑推理，以文字形式注入提示；GUI-SD 首次指出并攻克其在多模态定位场景下的 Distillation-to-SFT Collapse 与 Indiscriminate Optimization 两大退化缺陷。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性揭示 OPSD 在视觉定位领域的退化机理，并提出视觉特权与熵引导加权的创新解决方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 跨 6 大主流 GUI 评测基准，全面评测 6 种主流分辨率场景与系统生态，提供丰富的消融与动态训练分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑推导环环相扣，从问题分析到方法构建层层深入，实验支撑扎实。
- 价值: ⭐⭐⭐⭐⭐ 为轻量高效训练下一代 GUI Grounding 与计算机操作智能体开辟了超越强化学习的新范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-alignment via Black-box On-policy Distillation for Multimodal RL](beyond_sft-to-rl_pre-alignment_via_black-box_on-policy_distillation_for_multimod.md)
- [\[NeurIPS 2026\] Beyond SFT-to-RL: Pre-Alignment via Black-Box On-Policy Distillation for Multimodal LLMs](https://papernotes.org/NeurIPS2026/multimodal_vlm/beyond_sft_to_rl_pre_alignment_via_black_box_on_policy_distillation_for_multimod/)
- [\[NeurIPS 2026\] Visual-Advantage On-Policy Distillation for Vision-Language Models](visual-advantage_on-policy_distillation_for_vision-language_models.md)
- [\[ECCV 2026\] GUI-AIMA: Aligning Intrinsic Multimodal Attention with a Context Anchor for GUI Grounding](https://papernotes.org/ECCV2026/multimodal_vlm/gui-aima_aligning_intrinsic_multimodal_attention_with_a_context_anchor_for_gui_g/)
- [\[CVPR 2026\] GUI-SAGE: Enhancing GUI Automation with Self-Explanatory Learning](../../CVPR2026/multimodal_vlm/gui-sage_enhancing_gui_automation_with_self-explanatory_learning.md)

</div>

<!-- RELATED:END -->
