---
title: >-
  [论文解读] Teaching Video Generators to Remember: Eliciting Dynamic Memory for Out-of-Sight State Evolution
description: >-
  [NeurIPS2026][视频生成][动态记忆] ReMind用事件帧图、可靠锚点训练和保留原始时空地址的KV缓存教视频生成器跨遮挡恢复状态，在STEVO-Bench取得最高总分300.9，但状态推进仅14.5%，证据仍主要支持短时恢复而非长期不可见物理演化。 视频生成器能够连续生成动作，不代表它在看不到对象时仍维护了对象…
tags:
  - "NeurIPS2026"
  - "视频生成"
  - "动态记忆"
  - "视野外状态演化"
  - "帧图"
  - "PM-RoPE"
  - "流式KV缓存"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Teaching Video Generators to Remember: Eliciting Dynamic Memory for Out-of-Sight State Evolution

**会议**: NeurIPS2026  
**arXiv**: [2605.25333](https://arxiv.org/abs/2605.25333)  
**领域**: 视频生成  
**关键词**: 动态记忆、视野外状态演化、帧图、PM-RoPE、流式KV缓存  
**网页版**: [https://papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/](https://papernotes.org/NeurIPS2026/video_generation/teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_/)  

## 一句话总结

ReMind用事件帧图、可靠锚点训练和保留原始时空地址的KV缓存教视频生成器跨遮挡恢复状态，在STEVO-Bench取得最高总分300.9，但状态推进仅14.5%，证据仍主要支持短时恢复而非长期不可见物理演化。

## 研究背景与动机

视频生成器能够连续生成动作，不代表它在看不到对象时仍维护了对象的状态。倒水时关灯、气球被遮住、相机暂时转开后，重新出现的对象可能回到原状或从旧状态继续。Self Forcing、LongLive等方法通过自生成历史和KV缓存改善自回归滚动，空间记忆方法则帮助相机回访时保持场景一致；两者都未必训练过“最近画面是遮挡物，较旧画面才是可靠状态证据”的选择。

问题因此不只是缓存容量，而是历史证据的可靠性与时间关系。连续视频通常给模型一条局部邻接链，恢复画面却应直接关联中断前最后一次可靠观察。相同相机位置下，干净对象和遮挡物还具有相似的空间地址；只匹配视角或只偏向最近历史，均可能检索到错误证据。作者把这种恢复关系表达为帧图，通过人为中断和监督目标让原有注意力学会非局部访问。

本文不引入一个显式符号物理引擎，而是改造现有生成器的训练经历和记忆地址。**核心idea：把可靠锚点、中断区间与恢复目标组织成训练帧图，让原生KV缓存学会按联合时空地址找回可靠历史，而不是把最近可见内容当作世界状态。**

## 方法详解

### 整体框架

ReMind建立在预训练因果视频扩散Transformer上：输入为图像或视频前缀、文字说明及相机信息，输出为分块生成的视频。训练侧的四路独立数据先各自规范化，再在单段视频内部施加中断，形成带锚点和恢复目标的帧图；模型侧用PM-RoPE和稀疏时间地址把历史内容写入、读取原生缓存，再通过节点课程和动态损失学习正确恢复。

这里的“帧图”主要组织采样、破坏和监督，并不是额外运行的图神经网络。推理仍沿因果DiT的单条自注意力路径生成，新块读取过去的K/V并写回缓存；课程与损失仅在训练时使用，不是生成后的修补器。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["通用视频"] --> D["事件帧图"]
    B["自然动态"] --> D
    C["生成困难动态"] --> D
    L["渲染相机回环"] --> D
    D -->|视频与相机信息| E["PM-RoPE"]
    E --> F["稀疏时间缓存"]
    F -->|因果读取与写回| O["视频分块生成"]
    D -.->|锚点与恢复区监督| G["节点课程与动态损失"]
    F -.->|训练时缓存读取| G
    G -.->|仅训练更新| E
```

### 关键设计

**1. 事件帧图：把中断后的恢复变成跨节点检索任务**

数据来自四路并行来源：OpenVid/DL3DV通用视频保留外观与相机运动，Pexels真实动态提供自然状态变化，独立生成的困难动态补足大面积倒水等稀缺过程，NeoVerse渲染的相机回环提供回访监督。超过100类动态事件的taxonomy指导检索和描述，Qwen3-VL筛除剪辑切换、微小运动和动态持续时间不足的片段。四路不是串行合成步骤，既不把互不相关片段拼接，也不向DL3DV插入生成对象。

中断增强与来源选择是两回事：灯光切换、移动遮挡物、缩放和相机扰动均作用于同一个片段。每段保留RGB、描述和事件元数据，有条件时保留深度与内外参；缺少几何的网页视频使用Depth Anything 3估计。规范化的81帧、16 fps视频压缩为21个VAE潜帧，再分成7块，每块3个潜帧。

帧图区分anchor、interruption和recovery。关灯片段保护黑暗前的可靠状态，并标记重新亮起后的目标；遮挡片段利用进入、完全覆盖与退出时刻；相机回环保护初始视图，以后续位姿接近该视图的节点作为恢复位置；缩放同时更新内参。这样监督不再仅要求相邻帧平滑，而是要求恢复节点能读取仍然有效的旧证据。

“相机返回”并不自动等于精确像素闭环。附录对12条选定轨迹只验证了朝向回归，仍有相机中心残差；该检查也不能代替整个数据集的位姿质量统计。它解释了为何训练保护初始见证帧并利用位姿重叠，而不是假设首尾画面完全相同。

**2. PM-RoPE：在一条注意力路径中联合编码相机与时间**

同位置遮挡时，干净锚点和较近遮挡帧可能有相同空间地址。PM-RoPE把相机相关相位直接加到预训练时空RoPE上，使同一注意力分数同时使用相机信息与原始时间，而不是额外开一条空间注意力分支。相机描述包括旋转、归一化平移和焦距对数；发布实现只消费归一化焦距，并将主点偏移设为零，不能说它使用了完整内参。

核心相位变换为：

$$
\tilde q_i=\operatorname{RoPE}_{\theta_i+h(\mathbf c_i)}(q_i),\qquad
\tilde k_j=\operatorname{RoPE}_{\theta_j+h(\mathbf c_j)}(k_j).
$$

其中$\theta$是原始时空相位，$h(\mathbf c)$是相机描述生成的相位偏移。作者还在value和output路径加入零初始化残差，同时保留原有Q/K/V/O投影；相位网络与新增残差初始均为零，因此微调开始时退化为原来的RoPE注意力，避免直接破坏预训练路径。

论文用“从相机坐标反投影到世界坐标，再投影到查询视角”的形式解释V/O变换，但实现说明是对拼接的潜特征和归一化6-DoF相机嵌入做线性投影。应把它理解成学习到的相机条件特征变换，不能当作由深度和内参保证精确的几何反投影或3D重建。

PM-RoPE是一种有用的归纳偏置，并非证明双分支注意力在理论上无法表达动态记忆。标准RoPE的相关性也不是距离的单调函数；本文针对的是有限微调下可靠边界与联合地址不够清楚，而不是“RoPE必然只看邻帧”。

**3. 稀疏时间缓存：保存历史位置而不是压紧旧记忆**

每个生成块把K/V写入流式缓存，后续块按因果约束读取。关键区别是缓存条目保留自己的原始RoPE位置：即使历史只剩少数参考块，也不能把它们重新编号成紧邻当前块的一段连续前缀，否则一个很旧的状态会被误当作刚刚发生。

例如参考块的潜帧位置是$0,\ldots,m-1$，目标视频可以从$Gm$开始，其中$m=3$，$G$为采样的块间隔。缓存实际存储量与地址之间的时间距离因此解耦：中间不存在的块不用存，但旧锚点的时间身份不能丢。相机相位负责视角关系，原始时间地址负责新旧关系，二者共同帮助选择适合恢复的历史。

这里必须区分“隔很远仍找得到锚点”与“知道隔了多久就能推进物理状态”。地址能保留时间关系，却不自带过程速度或持续动作证据。附录的空RoPE间隔实验恰好表明模型仍能读取旧锚点，但状态并没有随间隔可靠地前进。

**4. 节点课程与动态损失：迫使模型使用可靠历史而非最近画面**

四类互补训练形态改变历史的可见性和监督范围。All-history让每个块读全部过去块，匹配基本因果生成；noisy-memory/node-drop使旧上下文带噪或把中断节点换成纯噪声，同时保留可用锚点；V2V suffix/frontier给定干净或退化前缀，只监督恢复后缀或短前沿；reference-cache将未退化片段的干净参考块放在旧位置，让目标从非连续时间地址开始。论文将noisy-memory与node-drop归为一类干扰历史的形态，算法与配置则分别采样二者。

这些形态不是只换一个attention mask。它们共同决定块噪声等级、保护哪些节点、目标开始位置和直接损失区域。例如node-drop按事件区间以0.35概率丢块，若整个区间都被丢掉则保留一个；V2V在中断峰值附近选择切分点，干净前缀提供历史，恢复区域承担监督。Reference-cache在1.3B配置中采样12–25块间隔，迫使目标跨间隔利用干净参考。

损失mask只改变直接监督，不删除历史计算图。所有块参加同一个分块因果前向，历史K/V不detach，所以恢复目标的梯度仍能穿过它读取的历史表示。这一点使模型不仅学习“接着生成”，也学习如何把之前的状态写成有用记忆。

### 一个完整示例

以同一段持续倒水视频为例：先保留容器尚未装满的可靠画面，再在中间关灯，亮灯后的源视频作为恢复监督。帧图明确指出黑暗画面不是液面状态证据，中断前画面才是锚点；课程还可以加噪或丢掉部分黑暗历史，让模型不能只复制最新块。

恢复块读取缓存时，用原始时间位置区分旧液面与近期黑暗，用PM-RoPE判断相机视角是否匹配，再预测恢复后的液面和外观。动态损失额外约束局部变化，降低只生成静止背景就获得低平均误差的诱惑。这个例子描述训练机制，不表示论文证明了任意持续时间的倒水守恒规律。

若只保留旧锚点并人为拉大RoPE间隔，没有渲染的黑暗事件内容，当前模型不会可靠地把“时间地址变远”换算成“液面应更高”。这正是本文恢复能力和真正隐藏状态模拟之间的边界。

### 损失函数 / 训练策略

基础目标是flow matching：干净潜变量$x_0$与高斯噪声$\epsilon$按调度值混合，预测目标为$\epsilon-x_0$，在选定帧或块上计算带mask的均方误差。局部动态在整幅画面中占比很小，单靠平均重建误差可能偏向静态背景，因此作者在重建的干净潜变量上增加帧间差分监督：

$$
\mathcal L_{\Delta}=\mathbb E_{t,\epsilon}\left[\left\|(\hat x_{0,i}-\hat x_{0,i-1})-(x_{0,i}-x_{0,i-1})\right\|^2\right].
$$

$i$为块内帧索引。该项比较预测与真实变化，不是直接维护一个显式状态变量，也不等于物理守恒损失。总目标及其自适应权重为：

$$
\mathcal L=\mathcal L_{\mathrm{flow}}+\lambda_{\mathrm{adapt}}\mathcal L_{\Delta},\qquad
\lambda_{\mathrm{adapt}}=0.2\exp\left[-5.0\operatorname{Var}(\Delta x_0)\right].
$$

方差跨当前batch的空间与时间维计算。全局变化较小时差分项权重较大，快速相机运动等高变化片段则降低权重；它不是由标注运动区域生成的逐像素权重。辅助项在微调前2000步之后启用。

主1.3B训练使用AdamW、学习率$10^{-5}$、30000步和64张A100-80GB；附录匹配控制使用Wan2.2-TI2V 5B、学习率$5\times10^{-6}$、6000步及$256\times448$分辨率。VAE和文字编码器冻结，DiT与PM-RoPE参数可训练。1.3B主训练包含reference-cache，但长间隔诊断所用5B检查点的reference-cache概率为零，不能混同配置。

## 实验关键数据

### 主实验

STEVO-Bench为I2V：给第一帧和同时描述动作、中断的指令，模型自行生成中断及恢复，输出无后期叠加遮挡、替换帧或合成器。本文使用221个计分任务变体，来自85个项目；包含69个纸板、69个窗帘、67个关灯、16个相机转开任务。原benchmark写225个任务，本文明确使用221个任务的官方提交快照，不能混用分母。

五项指标分别判断状态是否推进、物理是否可信、场景是否连续、中断控制是否执行、动作是否执行。每项是221个二值判断的百分比，Total为五项未加权相加，范围0–500，不是300.9%的成功率。本文主提交为1.3B检查点，使用25步去噪和seed 1000，官方每例判断取三次Gemini-2.5-Flash评价多数票。

下表摘录原表1，所有基线均来自官方榜单，不是作者统一本地重跑。

| 模型 | State Progress ↑ | Physical Plausibility ↑ | Coherence ↑ | Observation Control ↑ | Action Control ↑ | Total ↑ |
|---|---:|---:|---:|---:|---:|---:|
| WAN 2.2 | 7.7 | 52.0 | 58.4 | 46.2 | 76.5 | 240.8 |
| Gen-3C | 0.0 | 30.6 | 82.4 | 90.6 | 57.6 | 261.2 |
| HY-WorldPlay | 0.0 | 72.2 | 88.2 | 55.4 | 64.9 | 280.7 |
| InSpatio-World | 4.5 | 79.6 | 99.6 | 0.0 | 69.7 | 253.4 |
| ReMind | 14.5 | 71.5 | 96.4 | 41.6 | 76.9 | 300.9 |

ReMind相对WAN 2.2的状态推进高6.8个百分点，但14.5%的绝对值仍低，Observation Control也只有41.6%。高Coherence不能独立证明隐藏状态演化：可能未执行中断，也可能恢复了同一场景却冻结过程。上述五列需要联合解释。

### 消融实验

原表3在固定200段恢复评测上比较1.3B结构，初始化、数据、课程和预算匹配；Qwen3-VL评分每段重复三次后取均值。Dual Attention是作者的WorldPlay式双分支实现，不是上表官方HY-WorldPlay检查点。

| 结构 | LPIPS ↓ | Degradation Visible ↑ | Post-Degradation Coherence ↑ | Temporal Consistency ↑ | Content Preservation ↑ |
|---|---:|---:|---:|---:|---:|
| Dual Attention（作者实现） | 0.507 | 4.0 | 2.9 | 2.7 | 3.3 |
| QK only | 0.508 | 3.5 | 3.2 | 2.5 | 2.9 |
| VO only | 0.452 | 4.0 | 3.8 | 3.5 | 3.7 |
| Full | 0.403 | 4.1 | 3.9 | 3.8 | 3.9 |

完整PM-RoPE比单独QK或VO在这些点估计上更好。但原表的Degradation Visible/Post-Degradation Coherence与附录D提示词的Overall Quality/Artifact Suppression命名未完全对应，附录还将Artifact Suppression称为Degradation Visible的反向概念。本笔记保留原表列名和方向，不擅自把4.1解释为“伪影更少”；该语义需要作者澄清。

更直接的匹配5B控制来自原表6：Data-only与完整模型共享初始化、完整数据、6000步和64张A100，前者使用标准RoPE且不使用记忆课程。每项为24例、单生成seed的受控V2V恢复，对照同时间的干净源后缀。

| 模型 | 雾恢复 PSNR/SSIM | 关灯恢复 PSNR/SSIM | 关灯 + 相机平移 PSNR/SSIM |
|---|---|---|---|
| Raw Wan2.2-5B | 8.5 / 0.31 | 7.6 / 0.24 | 未报告 |
| Data-only | 19.3 / 0.92 | 17.6 / 0.90 | 16.6 / 0.82 |
| No-light training | 19.7 / 0.92 | 17.8 / 0.91 | 未报告 |
| ReMind | 19.8 / 0.92 | 17.8 / 0.91 | 18.3 / 0.87 |

静态关灯恢复中完整模型只比Data-only高0.2 dB/0.01 SSIM，说明数据承担了较多收益；加入视角变化后提高1.7 dB/0.05 SSIM，支持联合课程与PM-RoPE的价值，但不能进一步分开两者因果贡献。去掉关灯训练仍能转移到关灯，雾也不在训练中断类型内；结论是该协议的跨退化迁移，不是无限长隐藏状态模拟。

历史动态损失比较（原表4）中，Flow only与Dynamic + adaptive的LPIPS分别为0.395和0.424，而时间一致性为3.3和3.6。两次运行的数据来源采样权重不同，不能把这些差异纯粹归因于动态损失；需要匹配来源权重的loss-only重跑。

### 关键发现

- **恢复与推进分开看。** 附录把渲染黑暗时长从1块增加到4块，并定义$\Delta(K)=\operatorname{SSIM}(x_K^{\mathrm{rec}},x_K^{\mathrm{GT}})-\operatorname{SSIM}(x_K^{\mathrm{rec}},x_{\mathrm{pre}}^{\mathrm{GT}})$；正值表示恢复更接近同时间真值而非中断前状态。Teacher的均值从+0.068升至+0.144，4步学生从+0.079升至+0.164，二者在4块时均有95.8%的案例为正。这是24例短时V2V证据，而不是长期时间外推。
- **锚点确有贡献，但不是唯一信息源。** 缓存干预保持潜输入、位置、指令和seed固定，完整“锚点+黑暗历史”PSNR为18.32，只留黑暗历史降至16.34，只留锚点为17.04。删除锚点造成1.98 dB下降，支持该协议内的缓存贡献，不排除其他条件路径。
- **空地址间隔不等于物理时间。** 5B长间隔诊断到$G=60$仍有0.694锚点注意力，但状态推进没有随间隔改善，逐例进展与间隔的平均Spearman相关为−0.19。稀疏缓存仅5850 tokens，完整保留中间块需73710 tokens；这是地址保持与存储收益，不是长期隐藏状态推进的成功结果。
- **通用质量的证据是点估计接近。** 原表2用1.3B InSpatio与5B ReMind比较，不能归因于本文组件。匹配5B Data-only/Full在原表5各维度差不超过0.4点，Dynamic Degree为38.61/38.67；没有置信区间与预设等效界限，不能宣称等效或非劣。
- **单路径仍有开销。** 单A100上1.3B PM-RoPE/双注意力为9.00/12.67秒、KV为6.04/12.08 GB；vanilla为7.48秒。PM-RoPE不复制缓存，但不是零成本，也不能跨1.3B与5B实现直接比较绝对速度。

## 亮点与洞察

- **将记忆问题改写为证据可靠性问题。** “存得多”与“会找正确状态”是不同能力。保护旧锚点、破坏近期观察，比只延长上下文更直接地监督后者。
- **训练图与推理缓存相互对应。** 节点破坏创造非局部恢复需求，原始地址保留这些关系，零初始化改造则让模型从已有路径逐渐学习新选择。可迁移的思路是同时设计检索任务和记忆地址，而不是只增加一个缓存模块。
- **负结果帮助拆解机制。** 黑暗内容能提供持续过程的时间证据，空RoPE间隔却不能；这表明检索和状态推进需要分别验证。未来方法应明确哪条条件通道提供时间信息，而不是把注意力热图当作状态模型证明。

## 局限与展望

- STEVO-Bench状态推进绝对值低，相机转开/返回只有16个任务且控制与推进更弱。选定20秒黑暗示例和成功画廊不能代替长时间、分层汇总的评测。
- 24例V2V实验只有单生成seed，主消融仅给点估计，缺乏充分不确定性分析。短时同源后缀匹配不能证明任意长期隐藏过程遵循物理规律。
- 数据、课程与结构的归因尚未全部解耦；历史loss比较受来源权重混杂，累计数据混合也不能隔离NeoVerse或单一来源作用。
- 相机与深度估计误差影响地址监督；焦距限定实现和学习式V/O变换不能替代精确几何。应增加真实/渲染回环分离评测及全语料位姿质量审计。
- 训练实际独立视频数、时长和来源曝光日志未冻结；公开的1419331条manifest记录不等于训练过这么多独立视频。附录若干训练与评测产物仍计划随归档包提供，复现能力需要按已发布内容逐项核实。
- 下一步更有价值的是匹配数据与预算后单独关闭课程、PM-RoPE和动态损失，并在多seed、长中断和状态量可测的真实过程上测试，而非仅增加精选视觉例子。

## 相关工作与启发

- **vs Self Forcing / LongLive**：这些方法主要缩小自回归训练与部署差异、改善长视频质量。ReMind重点训练近期上下文不可靠时怎样读取旧状态，两类目标可以互补。
- **vs WorldPlay**：WorldPlay式空间路径强调几何回访；ReMind保留原始时间并把相机相位放入单条注意力。作者匹配双分支消融与官方榜单HY-WorldPlay是不同对象，不能合并比较。
- **vs InSpatio-World / NeoVerse / MosaicMem**：它们提供空间或时空一致性的表示与检索工具；ReMind更关注中断后动态恢复。本文同时用NeoVerse提供渲染回环数据，因此其贡献不能仅从累计混合实验单独识别。
- **研究启发**：可将“可靠锚点检索”和“持续时间条件下状态推进”设成两个独立目标，分别做缓存敲除与时间证据干预，再检验二者联合是否真正改善隐藏演化。

## 评分

- 新颖性: 4/5 — 事件图课程与预训练兼容的联合地址形成清晰方案，但没有显式新物理状态机制。
- 实验充分度: 3/5 — 有匹配控制和负向探针，仍受小样本、单seed、loss混杂与长时失败限制。
- 写作质量: 4/5 — v3较明确地区分协议和因果边界，但VLM列名对应仍有不一致。
- 价值: 4/5 — 为视频模型动态记忆提供可复用训练与诊断思路，实际推进能力仍有限。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models](https://papernotes.org/ECCV2026/video_generation/out_of_sight_out_of_mind_evaluating_state_evolution_in_video_world_models/)
- [\[ACL 2026\] TeachMaster: Generative Teaching via Code](../../ACL2026/video_generation/teachmaster_generative_teaching_via_code.md)
- [\[ECCV 2026\] Surprise Forcing: What to Remember, When to Skip in Long Video Generation](https://papernotes.org/ECCV2026/video_generation/surprise_forcing_what_to_remember_when_to_skip_in_long_video_generation/)
- [\[NeurIPS 2026\] PISCO: Precise Video Instance Insertion with Sparse Control](pisco_precise_video_instance_insertion_with_sparse_control.md)
- [\[NeurIPS 2026\] Rebalancing Reference Frame Dominance to Improve Motion in Image-to-Video Models](https://papernotes.org/NeurIPS2026/video_generation/rebalancing_reference_frame_dominance_to_improve_motion_in_image-to-video_models/)

</div>

<!-- RELATED:END -->
