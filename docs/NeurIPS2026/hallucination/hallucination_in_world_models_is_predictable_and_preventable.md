---
title: >-
  [论文解读] Hallucination in World Models is Predictable and Preventable
description: >-
  [NeurIPS 2026][幻觉检测][世界模型] 论文揭示了生成式世界模型中的幻觉本质上是数据覆盖度缺失问题，系统剖析了感知、动作边缘化和场景发散三种幻觉模式，并提出基于内部表征的无监督预测指标与覆盖感知重采样及好奇心驱动的主动数据采集防御策略。 现代生成式世界模型能够渲染出惊人逼真且支持动作控制的未来轨迹…
tags:
  - "NeurIPS 2026"
  - "幻觉检测"
  - "世界模型"
  - "幻觉预测"
  - "数据覆盖度"
  - "目标导向数据采集"
  - "流匹配"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/hallucination/hallucination_in_world_models_is_predictable_and_preventable/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/hallucination/hallucination_in_world_models_is_predictable_and_preventable/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Hallucination in World Models is Predictable and Preventable

**会议**: NeurIPS 2026  
**arXiv**: [2606.27326](https://arxiv.org/abs/2606.27326)  
**代码**: [https://nicklashansen.com/mmbench2](https://nicklashansen.com/mmbench2)  
**领域**: 幻觉  
**关键词**: 世界模型, 幻觉预测, 数据覆盖度, 目标导向数据采集, 流匹配  
**网页版**: [https://papernotes.org/NeurIPS2026/hallucination/hallucination_in_world_models_is_predictable_and_preventable/](https://papernotes.org/NeurIPS2026/hallucination/hallucination_in_world_models_is_predictable_and_preventable/)  

## 一句话总结
论文揭示了生成式世界模型中的幻觉本质上是数据覆盖度缺失问题，系统剖析了感知、动作边缘化和场景发散三种幻觉模式，并提出基于内部表征的无监督预测指标与覆盖感知重采样及好奇心驱动的主动数据采集防御策略。

## 研究背景与动机
现代生成式世界模型能够渲染出惊人逼真且支持动作控制的未来轨迹，在机器人控制和序列决策中展现出作为通用模拟器的巨大潜力。然而，这些自回归展开的预测轨迹经常发生隐蔽的「幻觉」：在视觉上保持极高的流畅度与表面合理性，却悄然偏离真实物理规律与动态环境。在世界模型中，这种失真比在普通视频生成中更为致命，因为虚假轨迹会被直接输入下游模型预测控制（MPC）或强化学习策略中，静默的轨迹幻觉会瞬间转化为不可逆的控制决策灾难。

传统观点常将幻觉归咎于模型架构缺陷或容量不足，寄希望于堆叠更大规模的骨干网络与海量训练算力。但本文研究指出，世界模型的幻觉核心矛盾根植于状态-动作空间的低数据覆盖度（Data Coverage Gap）：模型并未掌握如何在外推区域保持保真度，导致编码器在词表边缘投影、动力学头忽略控制信号以及自回归多步复合误差的雪崩。过去缺乏能够同时提供精确控制训练语料、多样化行为分布、真值动作/奖励以及支持实时交互探查覆盖盲区的统一基准平台。

本文的切入角度是：如果幻觉本质上是数据覆盖度缺失的产物，那么在运行时通过模型内部状态不仅能够无监督地预判幻觉发生，还可以将这些预测信号反哺为好奇心奖励，驱动靶向在线交互来精准填补数据盲区。**核心 idea：将生成式世界模型幻觉解构为感知重构、动作边缘化和场景发散三层递进失效模式，利用动态归一化的分词器往返残差、流不稳定性与种间方差实现运行时无监督幻觉检测，并结合覆盖感知重平衡与主动数据采集闭环根治幻觉。**

## 方法详解

### 整体框架
本文基于包含 210 个连续控制任务的大规模多任务世界模型基准 MMBench2，构建了一个 350M 参数的生成式视觉世界模型（重现并拓展 Dreamer 4 架构）。模型流水线包含分词器（Tokenizer，对称编解码 Transformer，各 50M）、动作条件动力学模型（250M 参数的块因果 Transformer，基于快捷流匹配 Shortcut Flow Matching）以及下游奖励与行为克隆（BC）预测头。

面对该流水线，论文确立了三阶段失效机制与对应的检测、防御闭环：
1. **分词器阶段**：引入分词器往返残差 $u_r$，捕捉由于未见空间结构强行投影回已知词表导致的感知幻觉；
2. **动作条件单步流匹配阶段**：引入流不稳定性 $u_f$，通过欧拉子步预测漂移捕捉动作被边缘化忽略的幻觉；
3. **多步自回归展开阶段**：引入种间去噪方差 $u_s$，量化认识不确定性以预警长程场景发散。

在防御端，通过离线「覆盖感知重采样」平衡任务采样概率，以及在线将 $u_r^{\text{norm}}$ 作为好奇心奖励实施主动环境交互，精准补足盲区数据。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入观察帧 + 连续控制动作"] --> B["三阶幻觉解构诊断<br/>感知 / 动作边缘化 / 场景发散"]
    B --> C["内部信号动态归一化预测<br/>往返残差 / 流不稳定 / 种间方差"]
    C -->|离线优化| D["覆盖感知重采样<br/>任务级均匀平衡"]
    C -->|在线交互| E["好奇心靶向数据采集<br/>模型内部不确定性闭环规划"]
    D --> F["抗幻觉高保真世界模型<br/>闭环 MPC 控制验证"]
    E --> F
```

### 关键设计

**1. 三阶幻觉解构诊断：厘清级联架构中不同组件的独立失效源头**

生成式世界模型将观测帧编码为隐变量、执行条件动力学外推、再解码至像素空间。论文发现幻觉沿着这一级联管线呈现三个正交的失效表征：
- **感知幻觉（Perceptual Hallucination）**：根植于分词器编解码瓶颈。当输入超出分布（OOD）的环境布局时，编码器强行将其压缩投影到训练集中最近的已知原型上（例如将未见过的迷宫墙体直接重构成训练过的相似迷宫），在未展开动力学的 $H=0$ 步就已经完全失真；
- **动作边缘化幻觉（Action-marginalized Hallucination）**：动力学模型对输入控制动作脱敏，退化为无条件的无序视频生成器，视觉上极具欺骗性却完全不响应真实转向或加速操作；
- **场景发散幻觉（Scene-diverging Hallucination）**：自回归多步推演过程中，低覆盖区域状态触发物理不可能的异常瞬移或物体凭空重置（如打乒乓球得分瞬间球瞬间瞬移回球桌）。

**2. 内部信号动态归一化预测：免标签免额外训练的运行时幻觉量化**

为在运行时无需真实物理轨迹即可拦截幻觉，论文利用模型原生状态构建了三组计算廉价且机理正交的内部预测指标：
- **分词器往返残差 $u_r$**：针对动力学预测的下一个隐变量 $\hat{z}$，先解码至像素再重新编码，计算重编码隐变量与原隐变量的欧氏残差：
$$u_r = \|\hat{z} - \mathrm{Encode}(\mathrm{Decode}(\hat{z}))\|$$
脱离分词器流形的生成图像在重编码后无法复原，产生极高的残差；
- **流不稳定性 $u_f$**：衡量快捷流匹配（Shortcut Flow Matching）在数值积分时的收敛平稳度，计算去噪目标估计 $\hat{x}_1$ 在后半段欧拉积分步之间的平均变动量。若动力学条件信号弱，预测向量在子步间剧烈振荡；
- **种间去噪方差 $u_s$**：在固定上下文与动作下，使用 $N$ 个不同初始噪声种子执行去噪积分，计算输出隐变量的方差，直接量化认知不确定性（Epistemic Uncertainty）。

为防止高速运动场景天然带来的残差膨胀对预测造成误报扰动，引入环境动态归一化（Dynamism Normalization）：
$$u^{\text{norm}} \doteq \frac{u}{m}$$
其中 $m$ 为隐表征在单步上的均方根变动值（RMS change）。动态归一化后，指标能够真实反映超出场景天然变动之外的模型内部困惑度。

**3. 覆盖感知重平衡与好奇心主动数据闭环：从根源防御与修复盲区**

确立了「幻觉源于数据覆盖缺失」的结论后，论文设计了离线与在线双重修复手段：
- **覆盖感知重采样（Coverage-aware Sampling）**：MMBench2 原始数据分布呈现极端长尾（Top-20 任务占据 26% 帧数，Bottom-20 仅占 0.7%）。常规按帧均匀采样使短程、少样本任务陷入欠拟合覆盖盲区。通过改为任务级均匀采样（Uniform across tasks），在不增加任何额外数据与算力成本的前提下，同时压低 $u_r^{\text{norm}}$、$u_f^{\text{norm}}$ 和 $u_s^{\text{norm}}$；
- **好奇心驱动的主动数据采集（Targeted Data Collection）**：在迁移至全新未见环境时，以归一化往返残差 $u_r^{\text{norm}}$ 作为内部好奇心内在奖励，在世界模型中展开候选轨迹并借助交叉熵方法（CEM）进行闭环规划，选出最能触发模型困惑的动作序列在真实环境中执行。仅采集 50 条靶向轨迹，即可高效消除全新未见任务的覆盖盲区，性能媲美耗时耗力的人类交互数据。

### 一个完整示例
在一个全新未见过的机械臂推香蕉任务（`ms-push-banana`）中：
1. **预训练零样本检验**：基础世界模型因从未见过香蕉几何形态与物理摩擦力，输入动作后，分词器往返残差飙升至 $u_r^{\text{norm}} = 3.86$（未见几何体在解码-重编码中被扭曲为几何方块，发生感知幻觉）；随后动作随机置换检验显示 Flow MSE 比值仅为 1.12（动作严重边缘化，预测轨迹完全忽略推挤动作），开环展开 24 步后的 $\Delta\text{PSNR}$ 坍塌至 $-12.44\text{ dB}$，直接导致 CEM 控制规划完全失效；
2. **好奇心探索与在线采集**：启动闭环主动交互，规划器以 $u_r^{\text{norm}}$ 为奖励驱动机械臂尝试多样化触碰，诱导模型暴露关于香蕉旋转滚动的感知与动态盲区，连续记录 50 条靶向交互视频轨迹；
3. **轻量微调后**：微调后分词器残差骤降至 $1.144$，开环多步 $\Delta\text{PSNR}$ 翻转提升至 $+3.00\text{ dB}$，动作敏感度比值攀升至 $2.00$，下游闭环 MPC 得分从 0.118（随机基线）跃升至 0.325，接近人类交互采集微调的 0.362。

### 损失函数 / 训练策略
分词器训练采用随机掩码重构目标（掩码比例 $\mathcal{U}(0, 0.9)$），结合像素级 MSE 损失与 LPIPS 感知损失，各项损失通过其运行 RMS 进行自适应自标定。动力学模型采用快捷流匹配目标，在离散噪声等级 $\sigma$ 与步长 $d$ 下，以 $\rho_{\text{self}} = 0.25$ 比例应用自一致性引导（Self-consistency Bootstrap），其余批次执行单步回归。总训练时长覆盖 8 卡 H100 上的 58 GPU 天，推理阶段采用 8 个快捷欧拉积分步生成新帧。

## 实验关键数据

### 主实验
论文在包含 200 个预训练任务与 10 个完全未见任务（跨越 DMControl、Meta-World、ManiSkill3、OGBench、MiniArcade 等 10 大领域）的 MMBench2 数据集上进行了系统评估。

下表为主实验中在 10 个完全未见迁移任务上，不同在线数据采集策略对世界模型微调与下游 CEM 闭环规划性能的评测对比（每种策略固定仅补充 50 条轨迹）：

| 数据采集方法 | 分词器微调 | 动力学微调 | 重构 PSNR (dB) ↑ | 展开 ΔPSNR (dB) ↑ | 动作敏感比 ↑ | $u_r^{\text{norm}}$ ↓ | 下游 MPC 得分 ↑ |
|-------------|-----------|-----------|------------------|-------------------|--------------|---------------------|-----------------|
| 随机策略基线 | — | — | — | — | — | — | 0.118 |
| 基础模型 (Base) | ✗ | ✗ | 17.37 | -12.44 | 1.12 | 3.860 | — |
| 覆盖感知重平衡预训练 | ✗ | ✗ | 17.21 | -12.52 | 1.29 | 3.769 | 0.276 |
| 静止动作 (No-op) | ✓ | ✓ | 34.74 | +0.66 | 1.55 | 1.486 | 0.163 |
| 随机动作策略 | ✓ | ✓ | 35.81 | +2.66 | 2.00 | 1.201 | 0.228 |
| 专家策略 (Expert) | ✓ | ✓ | 35.86 | +2.84 | 2.04 | 1.131 | 0.362 |
| 人类键盘操作 (Human) | ✓ | ✓ | 37.11 | +3.89 | **2.42** | 1.002 | 0.362 |
| 好奇心驱动 (Ours $u_r^{\text{norm}}$) | ✓ | ✓ | 36.05 | +3.00 | 2.00 | 1.144 | 0.325 |
| 全部混合采集 (Combined) | ✓ | ✓ | **37.91** | **+4.02** | 2.34 | **0.975** | **0.390** |

### 消融实验
针对预训练阶段引入的「覆盖感知重采样」策略，论文在 200 个预训练任务的保留测试集上对比了针对不同模块微调 30k 步的效果：

| 训练配置 | 重构 PSNR (dB) ↑ | 动作敏感比 ↑ | 展开 ΔPSNR (dB) ↑ | $u_r^{\text{norm}}$ ↓ | $u_f^{\text{norm}}$ ↓ | $u_s^{\text{norm}}$ ↓ |
|---------|------------------|--------------|-------------------|-----------------------|-----------------------|-----------------------|
| 仅微调分词器 (Tok ft) | **+0.46** | +0.02 | +0.42 | -0.07 | -0.03 | -0.06 |
| 仅微调动力学模型 (Dyn ft) | -0.01 | +0.27 | +0.68 | -0.16 | -0.06 | -0.13 |
| 双模块协同重采样 (Both) | +0.44 | **+0.29** | **+0.88** | **-0.20** | **-0.07** | **-0.14** |

### 关键发现
- **指标高度自洽与强相关性**：三个无监督幻觉预测指标与实际自回归展开误差 $\Delta\text{PSNR}$ 之间呈现极高的负斯皮尔曼相关性（$\rho \approx -0.80$），且在辨识「动作忽略」与「场景发散」二值标签上的 AUROC 分别高达 0.887 与 0.939，显著超越未归一化指标与全局特征空间距离基线；
- **分词器是泛化瓶颈的首要关口**：未微调分词器时（PSNR 仅 17.21 dB），即使动力学头接收新数据微调，展开误差依然严重失真（$\Delta\text{PSNR} = -11.29\text{ dB}$），证明前期分词器感知幻觉会无情阻断下游动力学表征学习；
- **主动好奇心逼近人类采集效率**：仅依靠基于 $u_r^{\text{norm}}$ 的好奇心采集 50 条样本，下游 MPC 得分即达到 0.325，达到特权专家或人工采集上限（0.362）的 90%，摆脱了对高质量任务专家标注的依赖。

## 亮点与洞察
- **将幻觉归因从「算力/架构荒」锚定回「数据覆盖度」**：有力地打破了盲目扩大世界模型参数规模的路径依赖，通过清晰严密的实验论证了覆盖缺失才是贯穿分词器、控制响应及自回归积分的核心诱因。
- **动态归一化（Dynamism Normalization）设计巧妙**：消除了由于画面剧烈运动导致的固有表征残差漂移噪声，使内部不确定性度量能够真正聚焦于超出动力学预期的模型困惑度。
- **预测信号向探索奖励的无缝转化**：将原本用于被动安全监控的异常指标直接作为主动强化学习的内在好奇心奖励，形成了「测算盲区 - 触碰盲区 - 填补盲区」的优雅闭环。

## 局限与展望
- **实验受限于仿真控制领域与 350M 参数量级**：验证主要在 MuJoCo、Atari 等仿真器中进行，其结论在数十亿甚至百亿参数的大型真实物理世界模型（含传感器噪声、严重遮挡与复杂自然光照）下的泛化性尚待进一步验证。
- **动作敏感性度量可能对高频扰动任务存在过度敏感**：当前动作洗牌比（Action-shuffle ratio）在特定近乎静止的平衡任务中信号变动较小，指标动态标定需进一步结合时序敏感性展开。

## 相关工作与启发
- **vs Dreamer 4 / Genie 3**: 现有顶会世界模型主要发力于扩大生成清晰度与交互流畅度，未系统探究隐式幻觉模式；本文在 Dreamer 4 架构基础上首创三层失效解构与无监督内生预测指标。
- **vs Plan2Explore / 基于集成的探索**: 传统探索依靠集成模型（Ensemble）的分歧度或外部 RND 网络计算好奇心，计算与参数开销极大；本文方法直接抽取流匹配积分过程中的单模型内生信号（往返残差与子步漂移），兼具轻量性与高精准度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从数据覆盖度角度对连续控制世界模型的幻觉进行三阶解构，并给出纯内生无监督防御闭环。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 210 个任务基准 MMBench2、2300 万帧数据、4 阶段渐进微调以及闭环 MPC 完整实验，论证详实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑推进极其严密，概念定义清晰，图表兼具直观性与洞察深度。
- 价值: ⭐⭐⭐⭐⭐ 为具身智能与基于模型的强化学习安全落地提供了极其关键的幻觉自省机制与低成本适应路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] HalluWorld: A Controlled Benchmark for Hallucination via Reference World Models](https://papernotes.org/NeurIPS2026/hallucination/halluworld_a_controlled_benchmark_for_hallucination_via_reference_world_models/)
- [\[NeurIPS 2026\] HalluWorld: A Controlled Benchmark for Hallucination via World-State Interventions](https://papernotes.org/NeurIPS2026/hallucination/halluworld_a_controlled_benchmark_for_hallucination_via_world-state_interventions/)
- [\[ICML 2026\] A Unified Definition of Hallucination: It's The World Model, Stupid!](../../ICML2026/hallucination/a_unified_definition_of_hallucination_its_the_world_model_stupid.md)
- [\[NeurIPS 2026\] Entropy Distribution as a Fingerprint for Hallucination Detection in Large Language Models](https://papernotes.org/NeurIPS2026/hallucination/entropy_distribution_as_a_fingerprint_for_hallucination_detection_in_large_lang/)
- [\[NeurIPS 2026\] Robustness of Internal Signals for Hallucination Detection in Vision-Language Models](https://papernotes.org/NeurIPS2026/hallucination/robustness_of_internal_signals_for_hallucination_detection_in_vision-language_mo/)

</div>

<!-- RELATED:END -->
