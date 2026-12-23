---
title: >-
  [论文解读] Self-correction Optimization for Interleaved Multimodal Generation
description: >-
  [ICLR 2027][多模态VLM][交错多模态生成] 本文提出一种无需训练的测试时自校正优化方法 SCO，通过构造互补的新事件约束与状态保持约束，在原始 CFG 更新空间中求解有界二维最小投影，从而在交错图文生成与长时程视频生成中同时提升事件实现度、主体一致性和物理合理性。 多模态大语言模型（MLLM）在视觉理解与生成上…
tags:
  - "ICLR 2027"
  - "多模态VLM"
  - "交错多模态生成"
  - "无分类器引导"
  - "测试时优化"
  - "自校正约束"
  - "时序一致性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/multimodal_vlm/self-correction_optimization_for_interleaved_multimodal_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/multimodal_vlm/self-correction_optimization_for_interleaved_multimodal_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Self-correction Optimization for Interleaved Multimodal Generation

**会议**: ICLR 2027  
**arXiv**: [2610.10400](https://arxiv.org/abs/2610.10400)  
**OpenReview**: [https://openreview.net/forum?id=MiA5ItRJ3E](https://openreview.net/forum?id=MiA5ItRJ3E)  
**领域**: 多模态 VLM  
**关键词**: 交错多模态生成, 无分类器引导, 测试时优化, 自校正约束, 时序一致性  
**网页版**: [https://papernotes.org/ICLR2027/multimodal_vlm/self-correction_optimization_for_interleaved_multimodal_generation/](https://papernotes.org/ICLR2027/multimodal_vlm/self-correction_optimization_for_interleaved_multimodal_generation/)  

## 一句话总结
本文提出一种无需训练的测试时自校正优化方法 SCO，通过构造互补的新事件约束与状态保持约束，在原始 CFG 更新空间中求解有界二维最小投影，从而在交错图文生成与长时程视频生成中同时提升事件实现度、主体一致性和物理合理性。

## 研究背景与动机
多模态大语言模型（MLLM）在视觉理解与生成上进展迅速，推动了图文任意交错生成这一新范式的发展，涵盖视觉教程、故事创作、多轮图像编辑、多模态规划与具身推理等任务。无论是早期的模块化架构（如 MiniGPT-5、MM-Interleaved），还是近年来的统一多模态模型（如 Chameleon、Emu3、BAGEL、SenseNova-U1、DuoGen），当前系统大多依赖额外的数据增强训练、复杂的多图上下文同步模块或专门的架构改造来维系跨模态和跨轮次一致性。这类做法不仅训练代价高昂，而且在长程多轮生成中依然难以避免主体漂移、场景布局突变或物理规律失真。

问题的根源在于条件耦合与单标量引导的局限。在生成第 $m$ 张图像时，模型接收的完整条件同时包含了历史多模态上下文与当前新指令，而标准的无分类器引导（CFG）仅用单一标量缩放全条件与无条件预测的差值，无法显式区分「当前应当发生变化的新事件」与「应当延续的历史视觉状态」。当两者在语义或视觉特征上产生冲突时，模型要么因视觉惯性而未能充分落实新指令，要么在强行执行新指令时破坏前序已确立的主体身份、背景构图与画风，且这类微小偏差会在多轮自回归式生成中不断累积放大。

本文选择绕开昂贵的后训练，直接在冻结预训练生成器的采样更新空间中做测试时纠偏：既然全条件把「变化」与「不变」揉在了一起，就可以通过反事实条件分支与仅事件条件分支分别把两个方向解耦出来，再只在原始 CFG 更新不满足要求时做最小幅度的修正。**核心 idea：将交错多模态生成形式化为对原始 CFG 更新的有界二维投影优化问题，在采样前中期联合施加互补的「新事件约束」与「状态保持约束」，以独立预算控制在冲突时实现受控松弛，从而在不增加任何参数或训练的前提下兼顾事件推进与视觉连贯。**

## 方法详解

### 整体框架
在交错图文生成中，每个图像槽位基于历史多模态上下文 $\mathcal{H}_m$ 与当前事件指令 $e_m$ 采样图像 $\hat{x}_m$，随后将结果并入历史供下一轮使用。SCO 完全工作在推理采样阶段，适用于噪声、分数或速度预测类型的扩散与流匹配生成器。在采样轨迹的前半段（归一化进度 $\tau \in [0, \tau_{\mathrm{end}}]$），SCO 在同一隐状态 $z_\tau$ 上并行评估无条件、全条件、反事实条件和仅事件条件四个分支，提取出「新事件方向」与「状态保持方向」，然后以原始 CFG 条件偏移 $\delta_{\mathrm{ref}} = v_{\mathrm{ref}} - v_{\mathrm{u}}$ 为参考，求解一个带独立上界约束的二维凸优化问题，得到最小修正后的采样更新 $v^* = v_{\mathrm{u}} + \delta^*$；同样的方法借助帧级事件规划也可直接扩展到视频生成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前隐状态 + 历史上下文 + 当前指令"] --> B["四分支前向评估<br/>无条件 / 全条件 / 反事实 / 仅事件"]
    B --> C["新事件约束<br/>提取新事件方向并设阈值"]
    B --> D["状态保持约束<br/>提取状态方向并设阈值"]
    C --> E["有界二维联合投影<br/>结合 Gram 交互与独立预算求解"]
    D --> E
    E -->|替换原始 CFG 更新| F["输出修正后的图像或视频帧"]
    F -.->|视频任务前置事件分帧| G["视频生成扩展"]
```

### 关键设计

**1. 新事件约束：消除视觉惯性并强制落实当前指令**

多轮交错生成中，模型往往过度依赖上一轮的视觉画面，导致新指令指定的动作或状态变化没有真正发生。为了把「当前事件带来的局部增量」从混合条件中剥离出来，SCO 在保留完整历史 $\mathcal{H}_m$ 的前提下构造一个反事实条件 $c_{\mathrm{counter}} = (\mathcal{H}_m, e_\varnothing)$，其中 $e_\varnothing$ 描述当前事件发生前的瞬间状态（通过提示词改写去掉当前动作、仅保留前序主体与场景）。在同一隐状态 $z_\tau$ 下对比全条件预测与反事实预测，即可得到新事件方向 $a_{\mathrm{new}} = v_{\mathrm{f}} - v_{\mathrm{counter}}$。

SCO 要求候选更新偏移 $\delta$ 在该方向上的投影不低于随采样进度调度的阈值：

$$
a_{\mathrm{new}}^\top \delta \ge c_{\mathrm{new}}, \qquad c_{\mathrm{new}} = \lambda_{\mathrm{new}}(\tau)\lVert a_{\mathrm{new}} \rVert
$$

当原始 CFG 偏移 $\delta_{\mathrm{ref}}$ 投影不足时，该半空间约束被激活，沿着 $a_{\mathrm{new}}$ 方向补充推动力，促使生成画面准确体现新事件及其直接视觉后果。

**2. 状态保持约束：在更新空间中锚定主体身份与场景布局**

仅强化新事件容易导致画面「变过头」，使人物外貌、物体属性、空间布局或渲染风格发生漂移。为此，SCO 构造了另一路互补分支——仅事件条件 $c_{\mathrm{event}} = (\varnothing, e_m)$，它保留当前指令但剥离所有历史视觉与文本细节。全条件与仅事件条件在同一隐状态下的差值 $a_{\mathrm{state}} = v_{\mathrm{f}} - v_{\mathrm{event}}$ 刻画了历史上下文对当前更新的净贡献。

相应地，状态保持约束要求更新偏移在 $a_{\mathrm{state}}$ 上维持足够的投影支撑：

$$
a_{\mathrm{state}}^\top \delta \ge c_{\mathrm{state}}, \qquad c_{\mathrm{state}} = \lambda_{\mathrm{state}}(\tau)\lVert a_{\mathrm{state}} \rVert
$$

与直接做像素级拷贝或强参考图粘贴不同，该约束作用在生成器的更新空间内，能够在不要求像素严格对齐的前提下保留高层语义与外观一致性，从而兼顾合理运动变化与跨轮次连贯性。

**3. 有界二维联合投影：处理双约束非正交交互与冲突松弛**

新事件方向与状态保持方向处于同一更新空间且通常不正交；若按顺序独立修正，第二个方向往往会抵消第一个方向刚刚满足的约束。SCO 将修正后的更新参数化为 $\delta^* = \delta_{\mathrm{ref}} + \mu_{\mathrm{new}} a_{\mathrm{new}} + \mu_{\mathrm{state}} a_{\mathrm{state}}$（$\mu_{\mathrm{new}}, \mu_{\mathrm{state}} \ge 0$），并寻找离原始 CFG 更新最近的满足双半空间约束的点：

$$
\min_{\delta} \frac{1}{2}\lVert \delta - \delta_{\mathrm{ref}} \rVert^2 \quad \text{s.t.} \quad a_i^\top \delta \ge c_i, \; i \in \{\mathrm{new}, \mathrm{state}\}
$$

两个方向的局部协同或竞争关系由 Gram 矩阵的非对角项 $G_{\mathrm{new},\mathrm{state}} = a_{\mathrm{new}}^\top a_{\mathrm{state}}$ 显式刻画（余弦为正表示协同，为负表示竞争）。同时，为避免大幅偏离预训练模型的 CFG 流形，SCO 对两个修正系数分别施加独立预算上限 $0 \le \mu_{\mathrm{new}} \le M_{\mathrm{new}}$ 与 $0 \le \mu_{\mathrm{state}} \le M_{\mathrm{state}}$。由于优化变量仅有二维，直接枚举可行有效集即可闭式求解，几乎不引入额外求解开销。该有界优化在数学上等价于带松弛变量 $\xi_{\mathrm{new}}, \xi_{\mathrm{state}} \ge 0$ 的软约束形式（惩罚权重即 $M_{\mathrm{new}}, M_{\mathrm{state}}$），当双约束真正冲突或预算不足时，通过残差 $s_i = [c_i - a_i^\top \delta^*]_+$ 实现受控退让，而非暴力破坏画质。

**4. 视频生成扩展：事件分帧规划与帧索引联合自校正**

SCO 的双约束框架可自然迁移到长时程视频生成。预处理阶段先由基于 GPT-5 的规划器将文本提示与目标总帧数 $F$ 拆解为 $K$ 个按时间排序的子事件，并为每个事件分配帧数 $n_k$（满足 $\sum_{k=1}^K n_k = F$），从而确定每一帧 $t$ 所属的事件阶段 $\kappa(t)$ 及其继承的时序上下文 $\mathcal{H}_t^{\mathrm{v}}$。

在联合生成多帧的扩散或流匹配视频模型中，SCO 将每个分支拼成帧对齐的条件序列输入同一时空隐状态 $z_\tau$，并在输出端按帧索引切片得到各自的 $a_{\mathrm{new}}^{(t)}$（刻画动作与物理状态转移）与 $a_{\mathrm{state}}^{(t)}$（维持前序时序上下文），再对每帧独立套用上述有界二维投影。由于共享同一时空前向过程，该扩展在提升帧间一致性与物理动作准确性的同时，完整保留了视频生成器原有的跨帧注意力交互。

### 损失函数 / 训练策略
SCO 全程在测试时执行，预训练生成器参数完全冻结，不涉及任何损失函数反向传播或额外训练。约束强度在归一化采样区间 $[0, \tau_{\mathrm{end}}]$ 内采用阶跃调度：$\lambda_{\mathrm{new}}(\tau) = \alpha_0 \mathbf{1}\{0 \le \tau \le \tau_{\mathrm{end}}\}$，$\lambda_{\mathrm{state}}(\tau) = s_{\mathrm{state}} \lambda_{\mathrm{new}}(\tau)$，在 $\tau > \tau_{\mathrm{end}}$ 后自动退回原始 CFG 以保护高频纹理细节。在 OpenING 上基于 SenseNova-U1 的敏感性分析表明，默认推荐配置为 $\alpha_0 = 1.0$、$M_{\mathrm{new}} = 6$、$s_{\mathrm{state}} \in [0.7, 0.9]$、$M_{\mathrm{state}} \approx 10$、$\tau_{\mathrm{end}} = 0.5$。实验环境为 PyTorch 搭配 2 张 NVIDIA H100 GPU。

## 实验关键数据

### 主实验
作者在交错图文生成基准 **ISG-Bench**（1,150 样本）与 **OpenING**（5,400 样本）上将 SCO 即插即用到 7 个模块化与统一多模态开源模型中，同时在 OpenING 上与主流 CFG 改进方法横向对比，并在 **Video-CraftBench**（长时程手工制作）与 **Interleaved-VLA**（机械臂交互）上验证了视频生成泛化能力。

**表 1：交错图文生成主结果（代表性模型，ISG-Bench 与 OpenING）**

| 基准 | 模型（类型） | FID ↓ | CLIP-I ↑ | CLIP-T ↑ | GPT-J1 ↑ | $C_s$ ↑ | $C_b$ ↑ | GPT-J2 ↑ |
|---|---|---|---|---|---|---|---|---|
| ISG-Bench | MM-Interleaved（模块化） | 76.2 → **73.6** | 0.201 → **0.227** | 0.329 → **0.337** | 0.397 → **0.419** | 0.18 → **0.20** | 0.22 → **0.23** | 0.351 → **0.384** |
| ISG-Bench | BAGEL（统一） | 83.2 → **78.3** | 0.195 → **0.211** | 0.257 → **0.281** | 0.306 → **0.329** | 0.14 → **0.16** | 0.19 → **0.20** | 0.237 → **0.255** |
| ISG-Bench | SenseNova-U1（统一） | 52.1 → **49.7** | 0.385 → **0.409** | 0.497 → **0.513** | 0.677 → **0.695** | 0.36 → **0.38** | 0.39 → **0.41** | 0.591 → **0.624** |
| ISG-Bench | DuoGen（统一） | 45.7 → **41.4** | 0.413 → **0.445** | 0.531 → **0.560** | 0.692 → **0.735** | 0.39 → **0.41** | 0.43 → **0.47** | 0.621 → **0.659** |
| OpenING | MM-Interleaved（模块化） | 94.1 → **81.3** | 0.140 → **0.164** | 0.269 → **0.293** | 0.432 → **0.450** | 0.15 → **0.17** | 0.19 → **0.22** | 0.327 → **0.369** |
| OpenING | SenseNova-U1（统一） | 67.2 → **55.9** | 0.325 → **0.376** | 0.471 → **0.507** | 0.658 → **0.694** | 0.29 → **0.35** | 0.37 → **0.40** | 0.574 → **0.602** |
| OpenING | DuoGen（统一） | 53.6 → **50.1** | 0.382 → **0.405** | 0.505 → **0.539** | 0.683 → **0.701** | 0.34 → **0.36** | 0.40 → **0.42** | 0.603 → **0.637** |

**表 2：OpenING 上与 CFG 类测试时引导方法对比（基线为 SenseNova-U1）**

| 方法 | FID ↓ | CLIP-I ↑ | CLIP-T ↑ | GPT-J2 ↑ |
|---|---|---|---|---|
| Baseline (SenseNova-U1) | 67.2 | 0.325 | 0.471 | 0.574 |
| + Interleaved CFG | 62.7 | 0.343 | 0.485 | 0.589 |
| + CFG++ | 60.4 | 0.358 | 0.481 | 0.577 |
| + TCFG | 59.2 | 0.349 | 0.484 | 0.583 |
| **+ SCO (Ours)** | **55.9** | **0.376** | **0.507** | **0.602** |

**表 3：视频生成泛化实验（手工制作 Video-CraftBench 与机械臂操作 Interleaved-VLA）**

| 数据集 | 模型 | FVD ↓ | LPIPS ↓ | $C_s$ ↑ | $C_b$ ↑ | GPT-J2 ↑ |
|---|---|---|---|---|---|---|
| Handcrafting | VideoWorld2 | 178.0 → **146.3** | 2.487 → **1.708** | 0.26 → **0.30** | 0.38 → **0.41** | 0.527 → **0.562** |
| Interleaved-VLA | Cosmos-2.5 | 167.2 → **142.3** | 1.729 → **1.337** | 0.37 → **0.41** | 0.48 → **0.52** | 0.583 → **0.640** |
| Interleaved-VLA | Cosmos-3 | 138.9 → **119.3** | 1.174 → **1.026** | 0.49 → **0.53** | 0.56 → **0.59** | 0.651 → **0.705** |

### 消融实验
在 OpenING（MM-Interleaved）与 ISG-Bench（SenseNova-U1）上分别验证单约束与联合优化的效果：

| 配置 | MM-Interleaved FID ↓ | CLIP-I ↑ | GPT-J1 ↑ | $C_s$ ↑ | GPT-J2 ↑ | SenseNova-U1 FID ↓ | CLIP-I ↑ | GPT-J1 ↑ | $C_s$ ↑ | GPT-J2 ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 94.1 | 0.140 | 0.432 | 0.15 | 0.327 | 52.1 | 0.385 | 0.677 | 0.36 | 0.591 |
| $+a_{\mathrm{state}}$ | 85.6 | 0.149 | 0.445 | **0.18** | 0.320 | 51.1 | 0.393 | 0.689 | **0.39** | 0.620 |
| $+a_{\mathrm{new}}$ | 89.4 | 0.153 | 0.440 | 0.13 | 0.362 | 50.6 | 0.397 | 0.686 | 0.34 | 0.563 |
| **+ Both (SCO)** | **81.3** | **0.164** | **0.450** | 0.17 | **0.369** | **49.7** | **0.409** | **0.695** | 0.38 | **0.624** |

### 关键发现
- **双约束互补且存在真实权衡**：单独加入 $a_{\mathrm{state}}$ 能把主体一致性 $C_s$ 推到最高（MM-Interleaved 0.18、SenseNova-U1 0.39），但在 MM-Interleaved 上会因画面过于保守导致事实/动作合理性 GPT-J2 略降（0.327 → 0.320）；单独加入 $a_{\mathrm{new}}$ 能推进事件执行，却拉低了 $C_s$（0.15 → 0.13，0.36 → 0.34）。联合优化后 FID、CLIP-I、GPT-J1 和 GPT-J2 均达到最优，同时 $C_s$ 维持在接近单状态约束的水平。
- **对比 CFG 变体优势显著**：在 SenseNova-U1 上，SCO 相比基线降低 FID 16.8%（67.2 → 55.9），相比 CFG++ 进一步降低 7.5%（60.4 → 55.9），并在 CLIP-T（+0.026）与 GPT-J2（+0.025）上全面领先，说明显式解耦「变化」与「不变」比仅调整全局引导流形更契合多轮交错任务。
- **早中期介入最有效**：$\tau_{\mathrm{end}} = 0.5$ 效果最佳；过小则约束来不及生效，过大（如延展到采样末段）反而会损伤局部图像细节并抑制合法的时序变化。
- **对基座条件可分性的依赖**：在 ISG-Bench 上全部 7 个模型（含 Show-o2、LLaDA2.0-Uni、MiniGPT-5）均获全面提升，其中 DuoGen 的 FID 相对降幅达 9.4%；但在 OpenING 上 MiniGPT-5 出现例外（FID 微降 90.4 → 89.9，其余指标下降），表明 SCO 的增益前提是基座模型对全条件、反事实和仅事件三个条件分支具有足够的区分度。

## 亮点与洞察
- **条件差分构造「变化 vs 不变」双基向量**：不需要训练额外分类器、奖励模型或外部检测器，仅靠 $v_{\mathrm{f}} - v_{\mathrm{counter}}$ 与 $v_{\mathrm{f}} - v_{\mathrm{event}}$ 两次条件差分就能在任意冻结生成器的更新空间内提取出语义清晰的互补方向，结构非常干净。
- **二维有界投影兼顾几何交互与冲突退让**：用 Gram 矩阵显式建模两方向的非正交耦合，并用独立预算上界将其等价转化为带松弛变量的软约束；由于只有 2 个标量变量，有效集法即可精确求解，既避免了顺序修正互相拆台，又无需引入昂贵的数值求解器。
- **从交错图文无缝泛化到物理世界模型**：将「图像槽位」替换为「按事件分段的视频帧」，同一套公式在 VideoWorld2 与 Cosmos-2.5/3 上同步降低了 FVD/LPIPS 并提升了物理合理性评分，这一思路可直接迁移到多轮图像编辑、一致性故事板绘制以及具身世界模型的长程推演中。

## 局限与展望
- **推理开销显著增加**：在启用 SCO 的前半段采样步（$\tau \le 0.5$）中，每步需要评估无条件、全条件、反事实、仅事件 4 个分支（比标准 CFG 的 2 次前向翻倍），论文未给出具体推理时延与显存开销统计；未来可结合跳步缓存或蒸馏分支方向来压缩耗时。
- **依赖高质量提示词改写与事件规划**：反事实与仅事件提示词需要准确剥离动作或历史信息，视频扩展更是将基于 GPT-5 的事件分帧规划作为必需预处理步骤；若改写或分帧出现偏差，差分方向会混入噪声。
- **受限于弱基座的条件分离能力**：MiniGPT-5 在 OpenING 上的退化说明，当底层生成器本身对长上下文条件响应迟钝时，差分向量信噪比不足。引入自适应置信度门控（依据分支余弦夹角或范数动态衰减预算）是值得探索的改进方向。
- **评测指标对专有大模型裁判的依赖**：核心指标 GPT-J1 和 GPT-J2 依赖 GPT-5.6-sol 打分（且作者注明绝对分数仅在同一评测批次内可比），补充人工盲评与开源可复现裁判将增强结论稳健性。

## 相关工作与启发
- **vs 模块化/统一交错模型（MM-Interleaved、BAGEL、SenseNova-U1、DuoGen）**：这些工作主要通过多图特征同步或大规模统一预训练/后训练来提升交错生成能力，但训练成本高且推理期仍沿用单一标量 CFG；SCO 作为即插即用的测试时纠偏层，与上述架构完全正交并能持续叠加增益。
- **vs 训练无关引导方法（Interleaved CFG、CFG++、TCFG、Universal Guidance）**：现有无训练引导大多关注单次生成的流形约束、加速或外部损失引导，并未专门解耦多轮序列中的「新事件推进」与「历史状态延续」；SCO 通过双互补条件差分与有界二维投影填补了这一空白，在 OpenING 上显著优于三种 CFG 变体。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将交错生成拆解为条件差分双方向上的有界二维投影，数学形式简洁且直击多轮漂移与视觉惯性痛点。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 7 个开源多模态模型、2 个主流交错基准、3 个 CFG 变体及 3 个视频世界模型，消融与超参分析完整，但缺少推理耗时与显存实测。
- 写作质量: ⭐⭐⭐⭐ 动机到公式推导层层递进，附录对视频扩展与提示词改写交代清晰，仅正文对 Table 1/2 对应基准的引用顺序有一处笔误。
- 价值: ⭐⭐⭐⭐ 无需重新训练即可给强基座（DuoGen、SenseNova-U1、Cosmos-3）带来稳定提升，对多轮编辑与物理视频生成具备较高实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] MM-ReCoder: Advancing Chart-to-Code Generation with Reinforcement Learning and Self-Correction](../../CVPR2026/multimodal_vlm/mm-recoder_advancing_chart-to-code_generation_with_reinforcement_learning_and_se.md)
- [\[CVPR 2026\] DuoGen: Towards Autonomous Interleaved Multimodal Generation](../../CVPR2026/multimodal_vlm/duogen_towards_autonomous_interleaved_multimodal_generation.md)
- [\[ICCV 2025\] SC-Captioner: Improving Image Captioning with Self-Correction by Reinforcement Learning](../../ICCV2025/multimodal_vlm/sc-captioner_improving_image_captioning_with_self-correction_by_reinforcement_le.md)
- [\[ICLR 2027\] Vision as Unified Multimodal Generation](vision_as_unified_multimodal_generation.md)
- [\[ICLR 2027\] Confidence Falls Short: Asymmetric Certainty Gains from Optimization Hinder Multimodal Classification](confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi.md)

</div>

<!-- RELATED:END -->
