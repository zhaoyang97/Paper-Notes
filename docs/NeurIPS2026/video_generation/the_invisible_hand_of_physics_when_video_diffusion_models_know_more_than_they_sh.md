---
title: >-
  [论文解读] The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][视频生成][视频扩散模型] 论文用近似逆向采样探测冻结的视频扩散模型：WAN-1.3B 的单视频物理合理性准确率在 IntPhys 与 InfLevel 合并评估中达到 81.27%，但内部可解码性不等于生成结果遵循物理规律。
tags:
  - "NeurIPS 2026"
  - "视频生成"
  - "视频扩散模型"
  - "物理常识理解"
  - "逆向采样轨迹"
  - "线性探测"
  - "世界模拟器"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show

**会议**: NeurIPS 2026  
**arXiv**: [2606.05328](https://arxiv.org/abs/2606.05328)  
**论文**: [https://arxiv.org/abs/2606.05328](https://arxiv.org/abs/2606.05328)  
**代码**: [https://github.com/parsa-esmati/video-diffusion-physics](https://github.com/parsa-esmati/video-diffusion-physics)  
**领域**: 视频生成  
**关键词**: 视频扩散模型, 物理常识理解, 逆向采样轨迹, 线性探测, 世界模拟器  
**网页版**: [https://papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/](https://papernotes.org/NeurIPS2026/video_generation/the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh/)  

## 一句话总结
对给定视频近似逆向采样后，线性探测器能从冻结的视频扩散 Transformer 中读出物理合理性和部分运动初值，其中 WAN-1.3B 在 IntPhys 与 InfLevel 合并评估中的单视频分类准确率为 81.27%。

## 研究背景与动机
Sora、Veo 和 Cosmos 等视频生成模型能生成视觉连贯的运动，但画面看起来真实，并不代表遮挡后的物体仍存在、碰撞遵循约束，或模型能把熟悉的运动规律外推到新场景。与以表征预测为目标的 V-JEPA 不同，本文考察的生成模型在重建型变分自编码器（VAE）的潜空间中去噪，训练时并未直接监督这些物理判断。

困难在于如何针对一段已知合理或不合理的视频获取模型内部状态。给干净潜变量直接加随机噪声可以得到指定噪声强度下的输入，却不保证它对应这个视频在确定性采样中的轨迹，尤其在高噪声下。**核心 idea：沿冻结模型自己的速度场倒走，再分别测试哪些状态能读出物理信息，以及扰动哪些层会改变生成视频的探测分数。**

## 方法详解

### 整体框架
给定一段带标签的视频，先用模型自带的 VAE 编码，再用显式逆向采样找回一条近似潜空间轨迹。沿途的块激活供线性探测使用；恢复的噪声则用于另一条实验支路：从同一起点生成基准和扰动视频，做块干预与探测惊讶度评估。生成模型在两条支路中均保持冻结。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["带标签视频<br/>VAE 编码"] --> B["显式逆向采样"]
    B -->|各步各块激活| C["线性探测"]
    B -->|恢复的噪声| D["块干预与<br/>探测惊讶度评估"]
    C -->|已训练的分类探测器| D
    C --> E["留出集准确率与 R²"]
    D --> F["相对基准的分数变化"]
```

### 关键设计

**1. 显式逆向采样：从已知视频找回可探测的轨迹**

正向流从噪声端 $t=0$ 沿学习到的速度场走到干净视频端 $t=1$。若要精确撤销一次正向欧拉更新，必须在未知的上一状态求速度，形成隐式方程。本文改在已知端点求速度，向时间反方向走一步（式 4）：

$$
\mathbf{Z}_{t_k}=\mathbf{Z}_{t_{k+1}}-\Delta t_k\,v_\theta(\mathbf{Z}_{t_{k+1}},t_{k+1}).
$$

显式欧拉每步只需一次网络求值；另用 Heun 的预测–校正做对照，不能把欧拉的单次求值成本套给 Heun。附录 A 比较的是同一干净端点、同一均匀网格上显式欧拉与正向欧拉的隐式逆步。在速度场对状态和时间连续可微、对状态满足 Lipschitz 条件、相关轨迹上的速度沿流变化率有界的条件下，局部差异为 $O(h^2)$，累积差异为 $O(h)$。这不是对探测准确率或物理性的证明；正向重采样能恢复相似画面，也是端点经验检查，不保证中间状态精确。

**2. 线性探测：区分何时、何处能读出物理信息**

把每个反演步、每个 Transformer 块的输出在 token 维求均值，再为每个块与步的组合单独拟合线性分类器。单视频协议要求独立判断一个片段是否合理；配对协议在共享场景的两段视频中选择较不合理的一段，两者不是同一准确率。作者还在受控抛物运动数据上，从 $t=0.5$ 的单块输出分别线性回归初始位置 $x_0$ 和初始速度 $v_0$，并报告各目标的最佳块结果。探测说明变量对线性读出有用，不说明模型显式计算了运动方程。

**3. 块干预与探测惊讶度评估：比较同起点的生成结果**

对同一恢复噪声，先无干预生成基准，再在每个去噪步扰动同一个待测块的输出。高斯噪声按每个 token 的特征标准差缩放，干预强度为 $\alpha=0.5$。对两条生成视频都做逆向采样，用已训练的探测器评分：单步惊讶度是“不合理”logit 减“合理”logit；多步定义对步取均值，位移 $\Delta_b$ 为扰动视频均值减基准视频均值。正值表示探测器认为扰动视频更不合理，不是人类物理评分，也不证明该块对任何物理机制都不可或缺。图 5 和附录 F 指明主实验使用第 50 步探测器。

### 损失函数 / 训练策略
默认反演 100 步，CFG 比例为 1.0。附录 F 说明，在数据集原有验证或开发集的场景特征上，以固定种子 42 划分 60% 训练和 40% 留出数据；分类探测器用 Adam 和交叉熵训练 50 个 epoch，学习率 $10^{-3}$、批量大小 4。默认视频缩放到 $256\times256$；WAN 与 CogVideoX 使用 81 帧，LTX 使用 97 帧。每个任务使用一张 NVIDIA GH200（96 GB）。

## 实验关键数据

### 主实验
图 2 比较 $t=0.5$ 时跨块平均的单视频探测准确率；下表的主结果汇总 IntPhys 和 InfLevel 的全部类别，不是 IntPhys 单独分数。图 2 的误差棒为 5 个种子的均值标准误。三款扩散模型的合并平均均超过四款表征编码器；图 3 的同场景配对协议下，扩散模型达到或超过这些编码器。更难的 IntPhys 2 则没有维持同样的领先格局。

| 对照 | 单视频准确率（%） | 范围 |
|---|---:|---|
| WAN-1.3B | 81.27 | IntPhys 与 InfLevel 合并 |
| V-JEPA 2 ViT-L | 71.36 | 同一合并口径 |
| 三款模型的 VAE 输入潜变量 | 约 50 | 同一合并口径，接近随机 |
| IntPhys 2 上的扩散模型与表征编码器 | 约 55–68 | 附录 D 按条件报告；两类模型大体相当 |

### 消融实验
图 8–9 改变 WAN-1.3B 的逆向积分步数或求解器；图 8 的准确率是比例，表中转为百分数。它与图 2 的双基准平均 81.27% 不是同一统计量。

| 逆向配置 | 图 8–9 单视频探测结果 | 如何解读 |
|---|---|---|
| Euler，20 步 | 57% | 视觉重建仅轻度退化，探测已接近随机 |
| Euler，40 步 | 已恢复大部分损失 | 此后曲线趋平；正文未给精确点值 |
| Euler，100 步 | 82% | 图 8 的高步数参考点 |
| Heun，20 步 | 优于同为 20 步的 Euler | 部分恢复；同一步数不等于同一网络求值预算 |

图 6 的运动参数回归是另一项实验，不是上述步数消融的一部分。图注将初始位置结果写为 1.00，§4.4 正文只给出 ≥0.99；下表采用两处均支持的下限。$R^2$ 无单位，不是准确率。

| 模型 | 初始位置 $x_0$（$R^2$） | 初始速度 $v_0$（$R^2$） |
|---|---:|---:|
| WAN-1.3B | ≥0.99 | 0.88 |
| CogVideoX-2B | ≥0.99 | ≥0.99 |
| LTX-2B | ≥0.99 | ≥0.99 |

### 关键发现
- **可读性与干预敏感性不同。** 图 4 中，除零噪声点外，每个模型在各噪声级的最佳块都超过 76%；WAN 的最佳值为 88.90%，不同于图 2 的跨块均值。最佳块主要位于中后部，代表块为 WAN 22、CogVideoX 21、LTX 17。图 5 中 WAN 浅层最敏感（0–8 块，峰值约在 3–5 块），CogVideoX 也偏浅层，LTX 则在浅层和后层都有峰。正文明确报告 WAN 的逐块实验覆盖 180 个合理场景。
- **重建质量不能替代轨迹检查。** 粗步长可以保留视觉上相似的端点，但显著抹弱线性可读信号。Heun 对照支持轨迹精度影响探测结果的解释，但没有单独排除其他因素，也不证明只有精确的连续轨迹才携带信息。

## 亮点与洞察
- **区分输入信息与读出形式。** VAE 的线性探测接近随机，附录 C 的 t-SNE 也未见清晰分离；证据支持 DiT 让相关线索更容易线性读出，不能推出 VAE 不含任何相关信息。
- **宽度趋势不是受控消融。** WAN、CogVideoX、LTX 的隐层宽度分别为 1536、1920、2048。WAN 的二分类信号较易读，但初速度回归较弱；三款模型的架构和训练不只在宽度上不同，不能据此断言窄模型更懂物理或宽模型把容量花在纹理上。

## 局限与展望
- 反演是数值近似，细粒度结论对步长有依赖；输入重建良好不能认证中间激活正确。
- 探测与扰动都依赖分类器这一替代指标。扰动也可能改变一般视频质量，不能把分数变化等同于某条规律被破坏，也不能从受控数据外推到开放世界生成。
- 将读出的信号用于物理引导是论文提出的后续方向，不是本文已经验证的生成改进。

## 相关工作与启发
- **vs V-JEPA / V-JEPA 2**: V-JEPA 通过潜空间预测训练表征；本文比较的是冻结生成模型的线性读出，不是比较模型生成物理合理视频的能力。VideoMAE 的训练范式则是掩码重建。
- **vs Tang et al. (2026) 扩散噪声探测**: 并发工作对干净潜变量直接加噪；本文用学习到的速度场近似恢复与指定视频关联的轨迹。附录 A 不保证每个恢复的状态精确落在连续轨迹上。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [以逆向轨迹探测冻结视频扩散模型内的物理合理性信号]
- 实验充分度: ⭐⭐⭐⭐⭐ [横跨三大主流开源视频 DiT、多套认知物理基准与定量物理模拟，结合了探测与因果扰动]
- 写作质量: ⭐⭐⭐⭐⭐ [数值误差分析与实验诊断相互呼应]
- 价值: ⭐⭐⭐⭐⭐ [为区分视频生成模型的内部表征与输出行为提供分析工具]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction](the_surprising_effectiveness_of_video_diffusion_models_for_hand_motion_reconstru.md)
- [\[NeurIPS 2026\] Do Joint Audio-Video Generation Models Understand Physics?](do_joint_audio_video_generation_models_understand_physics.md)
- [\[ICLR 2026\] LikePhys: Evaluating Intuitive Physics Understanding in Video Diffusion Models via Likelihood Preference](../../ICLR2026/video_generation/likephys_evaluating_intuitive_physics_understanding_in_video_diffusion_models_vi.md)
- [\[CVPR 2026\] When Numbers Speak: Aligning Textual Numerals and Visual Instances in Text-to-Video Diffusion Models](../../CVPR2026/video_generation/when_numbers_speak_aligning_textual_numerals_and_visual_instances_in_text-to-vid.md)
- [\[NeurIPS 2026\] Q-ARVD: Quantizing Autoregressive Video Diffusion Models](https://papernotes.org/NeurIPS2026/video_generation/q-arvd_quantizing_autoregressive_video_diffusion_models/)

</div>

<!-- RELATED:END -->
