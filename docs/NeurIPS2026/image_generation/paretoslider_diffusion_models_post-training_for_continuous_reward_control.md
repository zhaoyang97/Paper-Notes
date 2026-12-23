---
title: >-
  [论文解读] ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control
distinctions: [Oral]
description: >-
  [NeurIPS 2026][图像生成][扩散模型] ParetoSlider 用连续偏好条件与逐奖励优势标准化训练单个流匹配模型，使其能在推理时沿学到的近似帕累托前沿调节奖励折中。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "扩散模型"
  - "强化学习后训练"
  - "多目标对齐"
  - "帕累托前沿"
  - "连续偏好控制"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control

**会议**: NeurIPS 2026  
**arXiv**: [2604.20816](https://arxiv.org/abs/2604.20816)  
**论文**: [https://arxiv.org/abs/2604.20816](https://arxiv.org/abs/2604.20816)  
**领域**: 图像生成  
**关键词**: 扩散模型, 强化学习后训练, 多目标对齐, 帕累托前沿, 连续偏好控制  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/](https://papernotes.org/NeurIPS2026/image_generation/paretoslider_diffusion_models_post-training_for_continuous_reward_control/)  

## 一句话总结
ParetoSlider 用连续偏好向量和逐奖励优势标准化对流匹配模型做多目标后训练，使单个模型无需重训就能在推理时沿学到的近似帕累托前沿调节奖励折中。

## 研究背景与动机
强化学习（RL）后训练已成为将生成模型与复杂人类偏好对齐的核心范式。在视觉生成领域，主流方法（如 FlowGRPO、DiffusionNFT）通常针对单一标量奖励进行策略梯度或流匹配后训练。然而在真实创作与视觉编辑场景中，生成质量往往由多个相互冲突的目标共同决定——例如在指令图像编辑中，模型必须在精准遵循编辑指令与严格保持源图身份背景之间权衡；在可控文生图中，真实感与特定艺术风格（如素描、水彩）天然排斥。

固定权重的早期标量化（early scalarization）先把原始奖励合成一个数，再估计优势；每个训练结果只针对一个预设折中。分别训练更多固定权重模型会增加训练和存储成本。推理时扫描 CFG 刻度也能改变编辑强度，但论文在较高刻度下观察到过饱和或伪影；逐步梯度引导则是另一类方法，额外开销来自采样时的优化。

ParetoSlider 把两个问题分开：怎样让模型在生成前知道用户偏好，以及怎样让训练不被原始分数波动最大的奖励主导。**核心 idea：把连续偏好作为去噪条件，各奖励先独立估计组内优势，再按偏好汇总 DiffusionNFT 损失，从而用单个模型在推理时调节学到的折中。**

## 方法详解

### 整体框架
ParetoSlider 要让同一个扩散模型随偏好变化而改变输出，而不是为每种折中训练一个模型。它把 $M$ 项奖励的相对权重写成偏好向量 $\boldsymbol{\omega}$，各项非负、总和为 1；使用这一向量控制学习到的折中，并不保证每个权重都对应真正的帕累托最优解。

训练时，经轻量级偏好注入完成偏好条件化分组生成：模型对同一个原始条件 $c$（提示词，或源图与编辑指令）和同一个采样偏好独立去噪 $K$ 次。奖励模型只对成品打分；逐奖励优势估计给出各样本的组内相对表现，再由偏好加权策略更新把这些信号写回模型。推理时只向训练好的模型传入用户给定的偏好，沿标准去噪流程生成，不再执行奖励评分或策略更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["训练：原始条件<br/>与采样偏好"] --> B["轻量级偏好注入<br/>调制去噪主干"]
    B --> C["偏好条件化分组生成<br/>同条件独立去噪"]
    C --> D["逐奖励优势估计<br/>评分并独立归一化"]
    C -->|生成样本| E["偏好加权策略更新<br/>前向加噪与损失聚合"]
    D -->|分通道优势| E
    A -->|偏好权重| E
    E --> F["训练好的条件模型"]
    G["推理：原始条件<br/>与用户偏好"] --> F
    F --> H["标准去噪输出"]
```

### 关键设计

**1. 轻量级偏好注入：让去噪网络看到用户的选择**

偏好不能只出现在损失里，否则去噪网络在推理时收不到用户的选择。模型冻结预训练主干权重，只训练注意力层的低秩适配器（LoRA）和轻量级偏好模块；后者的初始输出接近零，让模型从接近基座的行为起步。

SD3.5 Medium 用两层 MLP 将偏好加到共享时间步嵌入，让 18 个联合 Transformer 块都能看到偏好；另一条路径经正弦编码和四层 MLP 生成共享的 1152 维残差，在各块图像流前馈层后，由块自身的自适应层归一化（AdaLN）门控调节。FluxKontext 将正弦编码后的偏好投影与池化文本特征拼接，经三层 MLP（隐藏宽度 2048）产生缩放和平移增量，只加到 19 个双流块的文本侧 AdaLN。LTX-2 19B 复用共享残差路径，在 3840 维的视频流上用各块原生前馈门控注入。三者改变的是偏好进入主干的位置，后续奖励处理相同。LTX-2 的附录表 3 在「可训练参数」一栏写了 preference tokens，但同表的「条件注入方法」与 §4.2 都写的是共享块残差；这里按后两处描述，不将它等同于图 7 的 Token 消融。

**2. 偏好条件化分组生成：同组比较固定一个偏好**

连续的均匀狄利克雷分布 $\mathrm{Dir}(1,\ldots,1)$ 不会恰好采中单纯形顶点。训练时因此以固定概率将内部样本换成单目标顶点；当 $M>2$ 时，也显式采样只含两个目标的边，用 $\mathrm{Dir}(1,1)$ 混合两者。每组固定同一个 $(c,\boldsymbol{\omega})$，由当前策略从独立噪声出发去噪得到 $K$ 个成品。所有成品都用同一组 $M$ 项奖励打分，这样组内比较反映的是同一偏好条件下的样本差异，而不是两个偏好本身的差异。

**3. 逐奖励优势估计：先比较组内表现，不先加权原始分数**

如果真实感奖励在组内波动更大，先加权求和再归一化，较大的波动就可能主导样本排序。后验标量化（late scalarization）先对每个奖励通道 $m$ 分别计算组内均值 $\mu_m$ 和标准差 $\sigma_m$。样本 $i$ 的原始分数记为 $r_m^{(i)}$，则其组相对优势为：

$$A_m^{(i)} = \frac{r_m^{(i)} - \mu_m}{\sigma_m + \epsilon}$$

$\epsilon$ 防止除零。偏好决定这组样本如何生成，但不作为权重参与这一步；同一个样本可以在真实感通道得正优势，在素描通道得负优势。这样的标准化减轻了量纲与方差差异的影响，但并不保证不同奖励对梯度的影响完全相等。

**4. 偏好加权策略更新：分目标构造 DiffusionNFT 损失，再按偏好汇总**

更新时不用对整条反向去噪轨迹计算似然比。DiffusionNFT 取成品潜变量 $x_0$，在训练时间步 $t$ 按 $x_t=(1-t)x_0+t\xi$ 重新加高斯噪声，以 $v=\xi-x_0$ 为流匹配目标。隐式速度的正、负分支分别从旧策略速度 $v_{\mathrm{old}}$ 沿着和逆着当前策略的变化方向移动，即 $v_{\pm}=v_{\mathrm{old}}\pm\beta(v_\theta-v_{\mathrm{old}})$。旧策略不等于负责 KL 正则的冻结参考模型。

每个优势经裁剪后映射到 $[0,1]$：$\rho_m^{(i)}=0.5+0.5\,\mathrm{clip}(A_m^{(i)}/\epsilon_{\mathrm{clip}},-1,1)$。正优势让损失更重视正分支与目标速度的误差，负优势则更重视负分支。同一样本的正、负分支由各奖励共享，变化的是两者的混合权重。省略速度的样本下标，训练目标为：

$$
\mathcal{L} = \frac{1}{K}\sum_{i=1}^K \sum_{m=1}^M \omega_m
\left[\rho_m^{(i)}\|v_+-v\|_2^2+(1-\rho_m^{(i)})\|v_--v\|_2^2\right]
+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}.
$$

只有到这里才用 $\omega_m$ 对奖励通道加权。算法 1 将 $\mathcal{L}_{\mathrm{KL}}$ 实现为当前模型与冻结参考模型速度预测的平方距离；即使偏好是单目标顶点，这一项也仍然生效。

### 一个完整示例
图 5 的 LTX-2 实验以动画、真实感为权重顺序。同一个提示词、同一套模型，分别输入 $(1,0)$、$(0.5,0.5)$ 和 $(0,1)$，就得到偏动画、中间折中和偏真实感的输出。这里的 $(0.5,0.5)$ 是送进每次去噪的条件，不是把两个端点的视频帧或模型权重平均；推理时也不需要用奖励模型筛选输出。

### 损失函数 / 训练策略
主文 §3.3 与附录 A.1 用指数移动平均（EMA）描述旧策略；算法 1 另外写出了内循环前的快照步骤和循环末的 EMA 更新。附录表 1–3 中，SD3.5、FluxKontext、LTX-2 的 LoRA 秩分别为 32、64、32；隐式速度系数 $\beta$ 均为 0.1，KL 系数 $\lambda_{\mathrm{KL}}$ 分别为 0.01、0.01、0.1。

## 实验关键数据

### 主实验
附录表 6–7 量化比较文生图和指令图像编辑；LTX-2 的动画与真实感折中由图 5 定性展示，不在这两张量化表中。超体积（HV）是在同一任务内对所有方法的分数按指标做全局最小–最大归一化后，以 $(0,0)$ 为参考点计算的支配面积；它无量纲、越大越好，不是胜率，也不宜跨任务比较。非支配点数指被测点中按 §3.2 支配规则保留的点数，不是全局最优解的数量。

文生图主对照用 PickScore 和结构化素描奖励训练，用 CLIPScore 和 Qwen2.5-VL 评估；图像编辑训练用 Qwen2.5-VL 和 CLIP 图像相似度，另用 GPT-4o 驱动的 VIEScore 评估。文生图的 Fixed-Weights 对照共享初始化、超参数与 9 轮训练预算，每个固定权重独立训练。

| 任务与场景 | 评估指标体系 | 对比方法 | 超体积指标 (HV) $\uparrow$ | 非支配点数 / 评估点数 $\uparrow$ |
|---|---|---|---|---|
| **文生图 (T2I)**<br>SD3.5 真实感 vs 素描 | CLIPScore (真实感) +<br>Qwen2.5-VL (素描) | **ParetoSlider (单模型)**<br>Prompt Rewriting (Gemini 3)<br>FlowMulti (ckpt 300)<br>Fixed-Weights (5个独立模型) | **0.870**<br>0.827<br>0.683<br>0.435 | **5 / 5**<br>2 / 3<br>1 / 1<br>2 / 5 |
| **指令图像编辑 (I2I)**<br>FluxKontext 指令 vs 保留 | VIEScore (GPT-4o)<br>(指令遵循与保真度双维度) | **ParetoSlider (单模型)**<br>Text-CFG Scale Sweep<br>Fixed-Weights (5个独立模型)<br>Prompt Rewriting (Gemini 3)<br>Image-CFG Scale Sweep | **0.574**<br>0.561<br>0.516<br>0.459<br>0.395 | **5 / 5**<br>3 / 4<br>4 / 5<br>3 / 3<br>1 / 4 |

### 消融实验
SD3.5 的真实感–素描消融每次只改一个设计轴。图 7–8 给出前沿和样例对比；上表的 0.870 来自附录表 6 的主结果，不是逐变体消融的 HV。

| 实验维度 | 变体 | 原文观察 |
|---|---|---|
| 条件注入（图 7） | Shared、Per-block | 两者过渡较平滑，Shared 的前沿分布优于 Hybrid 和 Token |
| 条件注入（图 7） | Hybrid、Token | 控制较弱，折中向主导目标集中 |
| 标量化（图 8） | 后验标量化 | 操作点分布更均匀，视觉过渡更平滑 |
| 标量化（图 8） | 早期标量化、Smooth Tchebycheff (STCH) | 整体前沿覆盖相近，但中间偏好更容易偏向真实感 |

### 关键发现
- **单模型优于多个固定权重模型**：在文生图测试中，单模型的 HV 为 0.870，五个单独训练的固定权重模型为 0.435；图像编辑中，对最强基线 Text-CFG 的领先则较小（0.574 对 0.561）。附录 B 的定量评估使用 100 个测试提示，ParetoSlider 取 5 个偏好点；这不是对整个连续前沿的测量。视频过渡的证据来自定性样例（图 5）。
- **覆盖相近，不代表中间偏好同样可用**：图 8 在相同种子和训练轮次下比较样例，后验标量化的优势主要是改善中间区域的视觉过渡，而非显著扩大总体覆盖。
- **直接调制比偏好词元更有效**：图 7 支持这一经验结论，但没有验证注意力机制是否将连续权重离散化。正文 §5.5 与附录 A.1 对 Hybrid 的命名有重叠；表中沿用图 7 的变体标签，不把它们当成 §4.2 模块的一一映射。

## 亮点与洞察
- **共享速度分支，不等于提前混合奖励**：因权重之和为 1，式 (9)–(10) 等价于用 $\sum_m\omega_m\rho_m^{(i)}$ 混合同一对速度误差；但先混合原始奖励再做组内标准化和裁剪，一般不会得到这个系数。
- **控制留在标准去噪流程内**：调整偏好无须重训、插值模型权重或逐步运行梯度引导；这不等于测得零额外延迟或实时响应。
- **跨任务复用训练规则，而非同一套权重**：三种主干各自训练，偏好注入位置因架构而异，但分组评分、逐奖励优势估计与偏好加权更新保持一致。

## 局限与展望
- **对奖励模型质量的高度脆弱性**：ParetoSlider 的帕累托前沿完全由训练期采用的奖励模型定义。若某个奖励模型存在漏洞（Reward Hacking）或语义偏差（如素描奖励误将灰度图视作素描），模型不仅无法逼近真实的人类偏好前沿，还会在连续插值过程中放大视觉伪影。
- **维度扩展的样本复杂度瓶颈**：实验主要验证了 $M=2$ 及部分 $M=3$ 目标的凸组合。当目标数量扩展到高维（如同时权衡真实感、多样性、指令匹配、安全过滤、构图美学等多维度）时，高维单纯形边界与内部的采样密度需求将急剧上升，训练稳定性和组大小要求将面临挑战。
- **线性标量化不保证覆盖整条前沿**：对 §4 式 (8) 中的理想加权期望回报，若所有权重严格为正且精确求得全局最大值，支配该解的策略必有更高加权回报，故该解非支配；有零权重时则可能打平。非凸可达回报集中的某些非支撑点也可能无法通过改变线性权重选出。这是加权和的性质，不是对后验标量化训练的收敛证明：组内标准化、裁剪后的 DiffusionNFT 损失并非原始加权回报。图 8 仅比较了特定任务中的经验覆盖和过渡。

## 相关工作与启发
- **vs Flow-Multi & Parrot**：这两类方法在训练时按帕累托准则选择样本，但不以显式奖励权重为推理条件；ParetoSlider 直接输入偏好向量。
- **vs Rewarded Soups & Diffusion Blend**：这些插值方法依赖多个独立训练的模型；ParetoSlider 在同一个主干及其后训练权重内改变生成条件。
- **vs CFG / Prompt Rewriting**：CFG 尺度可连续变化，表 7 只评估有限的扫描点；论文的提示词重写基线只提供三种改写。两者都不直接输入训练过的奖励偏好权重。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将连续偏好向量条件化与后验标量化前向流匹配相结合，优雅解决了扩散模型多目标连续后训练难题。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 SD3.5、FluxKontext、LTX-2 三大前沿 DiT 主干与文生图、编辑、视频三大任务，量化超体积指标与正交评测模型验证兼备。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰，数学符号规范，框架设计动机充分，消融分析细致深刻。
- 价值: ⭐⭐⭐⭐⭐ 为生成式 AI 的人机交互与个性化对齐开辟了直接可用的工程路径，对多目标后训练社区具有广泛启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] PRECISE: SDE-Consistent Stochastic Sampling for RL Post-Training of Flow-Matching Models](https://papernotes.org/NeurIPS2026/image_generation/precise_sde-consistent_stochastic_sampling_for_rl_post-training_of_flow-matching/)
- [\[CVPR 2026\] GDRO: Group-level Reward Post-training Suitable for Diffusion Models](../../CVPR2026/image_generation/gdro_group-level_reward_post-training_suitable_for_diffusion_models.md)
- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)
- [\[NeurIPS 2026\] Towards More General Control of Diffusion Models Using Jeffrey Guidance](https://papernotes.org/NeurIPS2026/image_generation/towards_more_general_control_of_diffusion_models_using_jeffrey_guidance/)
- [\[NeurIPS 2026\] Expanding the Role of Diffusion Models for Robust Classifier Training](https://papernotes.org/NeurIPS2026/image_generation/expanding_the_role_of_diffusion_models_for_robust_classifier_training/)

</div>

<!-- RELATED:END -->
