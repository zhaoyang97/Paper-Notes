---
title: >-
  [论文解读] WorldVLN: Autoregressive World Action Model for Aerial Vision-Language Navigation
description: >-
  [NeurIPS 2026][遥感][空中视觉语言导航] 针对无人机空中视觉语言导航中视角变化剧烈、累积误差大以及传统 VLA 缺乏动态物理因果建模的难题，WorldVLN 首创潜空间自回归世界动作模型，结合两阶段训练与 Action-aware GRPO，实现闭环航路点动作预测并在真实无人机上实现零样本部署。
tags:
  - "NeurIPS 2026"
  - "遥感"
  - "空中视觉语言导航"
  - "自回归世界动作模型"
  - "无人机具身控制"
  - "强化学习"
  - "动作感知GRPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/remote_sensing/worldvln_autoregressive_world_action_model_for_aerial_vision-language_navigation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/remote_sensing/worldvln_autoregressive_world_action_model_for_aerial_vision-language_navigation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WorldVLN: Autoregressive World Action Model for Aerial Vision-Language Navigation

**会议**: NeurIPS 2026  
**arXiv**: [2605.15964](https://arxiv.org/abs/2605.15964)  
**OpenReview**: [https://openreview.net/forum?id=etFmM8ijdJ](https://openreview.net/forum?id=etFmM8ijdJ)  
**代码**: [https://embodiedcity.github.io/WorldVLN/](https://embodiedcity.github.io/WorldVLN/)  
**领域**: 遥感  
**关键词**: 空中视觉语言导航, 自回归世界动作模型, 无人机具身控制, 强化学习, 动作感知GRPO  
**网页版**: [https://papernotes.org/NeurIPS2026/remote_sensing/worldvln_autoregressive_world_action_model_for_aerial_vision-language_navigation/](https://papernotes.org/NeurIPS2026/remote_sensing/worldvln_autoregressive_world_action_model_for_aerial_vision-language_navigation/)  

## 一句话总结
针对无人机空中视觉语言导航中视角变化剧烈、累积误差大以及传统 VLA 缺乏动态物理因果建模的难题，WorldVLN 首创潜空间自回归世界动作模型，结合两阶段训练与 Action-aware GRPO，实现闭环航路点动作预测并在真实无人机上实现零样本部署。

## 研究背景与动机
空中视觉语言导航（Aerial VLN）要求无人机在三维空间中根据自然语言指令自主感知并规划航迹，是空间智能的重要组成部分。随着通用大模型的发展，视觉-语言-动作（Vision-Language-Action, VLA）模型逐渐被引入具身控制领域，通过直接将观测图像与文本映射为控制命令来执行任务。然而，现有的 VLA 模型主要依赖通用图文预训练带来的语义理解与物体识别先验，本质上执行的是从当前观测和语言到动作的静态条件映射，缺乏对动作在物理世界中所引发动态演变的因果建模。在视角变化剧烈、三维连续运动且极易产生状态漂移的无人机飞行场景下，缺乏预测能力的智能体极易在多步执行中累积误差而导致任务失败。

人类与生物在空间导航中天然具备预测前瞻能力，即在移动前隐式预判自身动作对未来状态的影响，并选择预期结果最符合目标的动作。近年来视频生成大模型展现出强大的时空演变与物理先验，启发研究者将视频模型转化为世界动作模型（WAM）。但现有视频世界模型多采用双向扩散或全序列渲染生成整段视频，这与具身导航所需的因果闭环“观测-动作-更新”循环存在严重结构失配；同时通用视频生成以视觉逼真度为优化目标，无法保证生成的表征能够准确解码为几何一致且目标导向的动作轨迹。

为了解决这一系列结构与优化层面的失配问题，本文提出将空中视觉语言导航显式建模为以预测为驱动的世界动作决策问题。**核心 idea：重构潜空间自回归视频骨干网络以预测短时域世界状态转移，直接将其解码为无人机航路点动作，并在执行后将真实环境观测替换回自回归上下文构成闭环反馈，配合面向世界动作模型的 Action-aware GRPO 实现端到端长程目标对齐。**

## 方法详解

### 整体框架
WorldVLN 将空中视觉语言导航构建为一个部分可观测的序列决策任务。在每个决策步，无人机结合指令文本与历史观测潜变量，自回归预测下一个短时域潜在世界状态转移，由专门的动作解码器直接将其解码为包含三维相对位移与偏航角变化的四自由度航路点动作序列；在模拟器或物理世界中执行该动作片段后，机载相机采集真实的新观测，经过视频 VAE 编码后替换模型生成的潜在表示并送入上下文，实现真正的闭环推演与误差自纠正。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["导航指令与历史观测<br/>文本与多尺度时空金字塔"] --> B["潜空间时空自回归骨干<br/>粗到细预测短时域世界转移"]
    B --> C["分步动作解码器<br/>时空注意力解耦回归航路点"]
    C --> D["执行航路点控制飞行<br/>相对位移与偏航角变化"]
    D --> E["采集真实新视野观测<br/>视频VAE编码为真实潜变量"]
    E -->|闭环反馈替换潜变量上下文| B
```

### 关键设计

**1. 潜空间时空自回归骨干：摆脱全画幅视频渲染并对齐因果决策**
传统基于视频生成的导航方法往往尝试直接生成高分辨率未来视频帧，计算开销巨大且容易累积视觉失真。WorldVLN 采用潜空间时空自回归架构（基于 InfinityStar 与 Wan VAE），将高维时空演化直接约束在紧凑的潜变量空间中。在每个时间窗口内，模型沿空间维度采用粗到细的尺度预测结构以捕捉场景全局布局与局部细节，沿时间维度则采用严格的自回归转移：
$$
\hat{z}_{t+1:t+K} \sim p_{\theta}(\cdot \mid e_{\ell}, z_{\leq t})
$$
其中 $e_{\ell}$ 为指令文本表征，$z_{\leq t}$ 为历史真实观测编码的潜变量，$K=16$ 帧为一个决策段。更重要的是，在推演过程中模型不将生成的潜变量永久作为后续生成的假想历史，而是在执行动作后通过机载相机获取真实观测 $o_{t+1:t+K}$ 并将其编码为真实潜变量 $z_{t+1:t+K} = \mathcal{E}_{\mathrm{vid}}(o_{t+1:t+K})$ 替换进上下文窗口。这种因果闭环交互既利用了大规模视频预训练的时空转移先验，又彻底阻断了长程推演带来的虚假幻觉累积。

**2. 解耦时空动作解码器：从潜在演变直接映射连续控制动作**
从潜在世界演化中恢复动作需要捕捉相机外参变化与场景几何对应关系。WorldVLN 设计了专属的动作解码器 $D_{\phi}$，直接接收预测的潜在世界转移 $\hat{z}_{t+1:t+K}$ 并将其映射为连续航路点动作 $a_{t:t+K-1} = (\Delta x, \Delta y, \Delta z, \Delta \psi) \in \mathbb{R}^4$。解码器由视觉嵌入模块、时空 Transformer 主干与 MLP 动作头组成。视觉嵌入模块将潜变量重塑并映射为统一的时空 embedding tokens；时空 Transformer 则通过解耦的时间注意力和空间注意力分别建模不同潜帧之间的运动演化、视点变化与单帧内的空间几何关系。在初始化阶段，解码器融合视频解码器先验与视觉里程计（TSformer-VO）先验进行蒸馏对齐，使得潜在状态转移在监督训练中能够快速且精确地还原为专家飞行动作。

**3. Action-aware GRPO：基于闭环长程后果的多奖励协同优化**
仅靠第一阶段监督微调学习模仿专家行为容易面临复合误差与分布偏移（covariate shift）问题，且视频预训练目标是视觉逼真度而非任务成功率。为此，WorldVLN 提出了首个针对自回归世界动作模型的 Action-aware GRPO 强化学习算法。在在线交互中，策略对同一案例采样 $G=4$ 条闭环 rollout 轨迹，并根据每个决策段 $j$ 的实际推演效果计算复合奖励：
$$
r_j^{(i)} = \gamma^{j-1} \left( \lambda_{\mathrm{traj}} r_{\mathrm{traj},j}^{(i)} + \lambda_{\mathrm{task}} r_{\mathrm{task},j}^{(i)} + \lambda_{\mathrm{ref}} r_{\mathrm{ref},j}^{(i)} \right)
$$
其中局部轨迹奖励 $r_{\mathrm{traj}}$ 衡量预测动作与专家位移及偏航角的几何偏差（因偏航角决定未来视场而赋予 $0.45$ 高权重），全局任务奖励 $r_{\mathrm{task}}$ 基于终端位置到目标的欧氏距离评估终态到达情况，参考策略正则奖励 $r_{\mathrm{ref}}$ 约束策略不偏离监督模型分布以保护潜在想象能力不退化。引入衰减因子 $\gamma=0.9$ 强化早期关键决策的权重，通过组内优势归一化计算优势函数 $A_j^{(i)}$ 并利用 PPO 截断目标更新模型，使智能体学会从下游长远反馈中纠正当前动作。

### 损失函数 / 训练策略
系统采用分步两阶段训练策略：
- **第一阶段（监督预热）**：分别微调骨干网络与动作解码器。骨干网络采用配对导航视频与文本在短时域（1 初始帧 + 3 个 16 帧片段，时间压缩比为 4）以对数似然损失 $\mathcal{L}_{\mathrm{wm}} = -\sum \log p_{\theta}(z_{t+1:t+K} \mid e_{\ell}, z_{\leq t})$ 训练；动作解码器则利用配对视频与专家动作轨迹通过 $\mathcal{L}_{\mathrm{act}} = \sum \|D_{\phi}(\mathcal{E}_{\mathrm{vid}}(o_{t+1:t+K})) - a_{t:t+K-1}^*\|$ 优化，并利用 TSformer-VO 进行特征蒸馏。
- **第二阶段（Action-aware GRPO）**：在模拟器中进行在线交互，超参数设置为权重 $\lambda_{\mathrm{traj}}=0.2, \lambda_{\mathrm{task}}=0.7, \lambda_{\mathrm{ref}}=0.1$，折扣率 $\gamma=0.9$，学习率 $8\times 10^{-7}$，截断阈值 $\epsilon_{\mathrm{clip}}=0.02$。为保证 8B 骨干网络训练的显存效率，冻结前 5 个模型块，其余参数进行端到端微调。

## 实验关键数据

### 主实验
在室外细粒度无人机导航基准 UAV-Flow-Sim 以及连续三维室内导航基准 IndoorUAV-VLA 上，WorldVLN 与各类代表性 VLA 及导航基线进行了系统性评测。

| 基准 / 评估设置 | 评估指标 | WorldVLN (本文) | 最佳基线 (模型名) | 提升幅度 |
|---|---|---|---|---|
| UAV-Flow-Sim (Fixed 指令) | 平均成功率 SR (%) | **79.12** | 65.61 (OpenVLA-UAV) | +13.51% |
| UAV-Flow-Sim (Open 指令) | 平均成功率 SR (%) | **78.02** | 65.78 ($\pi_0$-UAV) | +12.24% |
| IndoorUAV-VLA (Easy 难度) | 成功率 SR (%) | **49.43** | 46.58 ($\pi_0$) | +2.85% |
| IndoorUAV-VLA (Medium 难度) | 成功率 SR (%) | **37.72** | 21.64 ($\pi_0$) | +16.08% |
| IndoorUAV-VLA (Hard 难度) | 成功率 SR (%) | **41.19** | 7.55 ($\pi_0$) | +33.64% |
| IndoorUAV-VLA (Full 全集平均) | 成功率 SR (%) | **41.76** | 27.16 ($\pi_0$) | +14.60% |
| IndoorUAV-VLA (Full 全集平均) | 归一化动态时间规整 NDTW (%) | **13.48** | 9.44 ($\pi_0$) | +4.04% |

在细粒度飞行技能上，WorldVLN 展现出极其突出的空间控制精度：在 Approach（接近目标）任务中达到 97.62%（Fixed）和 95.24%（Open）；在 Land（精准降落）任务中达到 92.59%（Fixed）和 98.15%（Open）；在 Move（基础平移）中达成 100.00% 成功率；在 A/D（升降控制）中达到 94.74%。

### 消融实验
研究团队系统剥离了自回归因果闭环结构与 Action-aware GRPO 训练框架，在两大基准上检验各关键设计的贡献。

| 配置 | UAV-Flow 平均 SR (%) | IndoorUAV-VLA 平均 SR (%) | 说明与表现分析 |
|---|---|---|---|
| **WorldVLN (完整两阶段模型)** | **79.12** | **41.76** | 包含自回归闭环与 Action-aware GRPO 全量优化 |
| Stage-1 SFT (仅监督微调) | 68.80 | 31.50 | 缺少强化学习对长程后果的针对性对齐，掉点约 10% |
| 全序列非自回归 (Full-sequence SFT) | 62.30 | 25.80 | 双向一次性生成导致长程潜在空间漂移与场景塌陷，掉点显著 |
| OpenVLA-SFT (传统 VLA 基准) | 65.61 | 7.81 | 静态观测-动作映射，难以应对复杂多步 3D 动作组合 |

### 关键发现
- **复杂场景下优势更为显著**：在 IndoorUAV-VLA 评测中，随着动作复合复杂度从 Easy 提升至 Hard，传统基线（如 OpenVLA、$\pi_0$）的成功率出现断崖式下跌（$\pi_0$ 从 46.58% 骤降至 7.55%，OpenVLA 在 Hard 分支为 0.00%），而 WorldVLN 在 Hard 任务上仍保持 41.19% 的成功率，超出最强基准 33.64 个百分点，充分印证了因果世界模型在复合动作协调中的抗误差累积能力。
- **自回归闭环对表示稳定性的决定性作用**：潜变量探针实验表明，若采用双向全序列生成，深层潜变量在反向解码渲染时会出现明显的语义漂移与几何崩塌；而引入机载真实观测实时更新自回归上下文后，模型生成的潜变量在整个视线轨迹中均能清晰保留目标地标的空间几何特征。
- **Action-aware GRPO 带来质变动作优化**：强化学习阶段在监督训练性能已近饱和的基础上带来了超过 10% 的额外收益，轨迹可视化证实 RL 能有效纠正环绕盘旋等复杂几何轨迹的偏差，使动作从“视觉合理”真正跃升至“物理精确”。

## 亮点与洞察
- **从视觉渲染向控制导向世界模型的范式转变**：跳出了传统视频世界模型生成完整 RGB 像素帧并套用外部视觉里程计的笨重路线，将自回归视频骨干视为隐式时空动力学模拟器，直接在紧凑潜空间中完成状态转移推演与动作回归。
- **观测回填构建的轻量闭环自校正**：通过“预测假想状态 $\rightarrow$ 解码并执行动作 $\rightarrow$ 真实观测编码潜变量回填”机制，以近乎零额外通信开销的方式解决了世界模型长程多步累积漂移的顽疾。
- **面向具身 WAM 的针对性强化学习范式**：首次将 GRPO 扩展至自回归世界动作模型，结合局部航迹误差、终端任务目标与参考策略正则化，配合时间衰减因子对早期航路点加权，为长程时序信度分配提供了优雅解法。

## 局限与展望
- **长时域任务拓展受限**：当前实验主要针对短程飞行任务与 16 帧短时域航路点规划，面对包含多阶段子目标的大规模超长距离户外探索任务，上下文窗口与长程规划机制仍需进一步拓展。
- **算力开销制约机载全自主运行**：底层骨干网络包含 8B 级参数量，当前真机部署需依赖高速局域网连接地面工作站进行远程推理，尚未实现边缘端低功耗板载自闭环。未来需结合模型剪枝、量化与推测解码等加速技术推进轻量化部署。

## 相关工作与启发
- **vs OpenVLA / $\pi_0$ 等 VLA 范式**：VLA 模型直接学习观测图像到离散或连续动作的静态回归，忽略了环境在动作作用下的状态演化，在航向大幅变动或长时间飞行中容易累积漂移；WorldVLN 引入隐式时空世界演化先验，通过先预测未来世界转移再解码动作，赋予无人机前瞻性空间几何推理能力。
- **vs 导航世界模型（如 Navigation World Models / Aerial World Model）**：此前研究多采用“生成多条候选视频轨迹 $\rightarrow$ 评估排序打分”的外置规划路径，推演延迟极高且依赖庞大的视频扩散渲染；WorldVLN 采用单流自回归潜变量推演直接输出控制航路点，并无缝集成强化学习在线微调，决策效率大幅提升。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首创面向空中导航的潜空间自回归世界动作模型与闭环观测回填机制]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖室内外两大权威飞控基准，包含详尽消融与真机四旋翼零样本跨域验证]
- 写作质量: ⭐⭐⭐⭐⭐ [数学表述严谨清晰，系统架构与训练流程层次分明]
- 价值: ⭐⭐⭐⭐⭐ [为空间智能与无人机具身决策开辟了可落地的世界动作模型新路径]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] LookasideVLN: Direction-Aware Aerial Vision-and-Language Navigation](../../CVPR2026/remote_sensing/lookasidevln_direction-aware_aerial_vision-and-language_navigation.md)
- [\[NeurIPS 2026\] SatNav: A Scalable Benchmark for Long-Horizon UAV Vision-Language Navigation from Satellite Imagery](https://papernotes.org/NeurIPS2026/remote_sensing/satnav_a_scalable_benchmark_for_long-horizon_uav_vision-language_navigation_from/)
- [\[CVPR 2026\] GeoDiT: A Diffusion-based Vision-Language Model for Geospatial Understanding](../../CVPR2026/remote_sensing/geodit_a_diffusion-based_vision-language_model_for_geospatial_understanding.md)
- [\[ICCV 2025\] CityNav: A Large-Scale Dataset for Real-World Aerial Navigation](../../ICCV2025/remote_sensing/citynav_a_large-scale_dataset_for_real-world_aerial_navigation.md)
- [\[CVPR 2026\] AVION: Aerial Vision-Language Instruction from Offline Teacher to Prompt-Tuned Network](../../CVPR2026/remote_sensing/avion_aerial_visionlanguage_instruction_from_offli.md)

</div>

<!-- RELATED:END -->
