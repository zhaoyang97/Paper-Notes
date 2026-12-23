---
title: >-
  [论文解读] 4DCodeBench: Benchmarking Agents on Inverse Graphics of Dynamic Scenes
description: >-
  [ICLR 2027][代码智能][4D 逆图形学] 本文提出面向动态场景代码化逆图形学的基准 4DCodeBench（100 个真实视频 + 100 个带 4D 真值的合成场景），要求多模态代码智能体将视频重建为可执行 4D 图形程序，对 18 个前沿模型的评测表明，即使外观与静态几何重建已相当成熟，动态物理演化仍是普遍短板（最强模型 GPT-6 Astra [Max] 静态得分 0.91、动态仅 0.67）。
tags:
  - "ICLR 2027"
  - "代码智能"
  - "4D 逆图形学"
  - "代码生成智能体"
  - "动态场景重建"
  - "物理仿真"
  - "基准评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# 4DCodeBench: Benchmarking Agents on Inverse Graphics of Dynamic Scenes

**会议**: ICLR 2027  
**arXiv**: [2610.03715](https://arxiv.org/abs/2610.03715)  
**代码**: [https://github.com/4DCodeBench/4DCodeBench](https://github.com/4DCodeBench/4DCodeBench)  
**领域**: 代码智能  
**关键词**: 4D 逆图形学, 代码生成智能体, 动态场景重建, 物理仿真, 基准评测  
**网页版**: [https://papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/](https://papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/)  

## 一句话总结
本文提出面向动态场景代码化逆图形学的基准 4DCodeBench（100 个真实视频 + 100 个带 4D 真值的合成场景），要求多模态代码智能体将视频重建为可执行 4D 图形程序，对 18 个前沿模型的评测表明，即使外观与静态几何重建已相当成熟，动态物理演化仍是普遍短板（最强模型 GPT-6 Astra [Max] 静态得分 0.91、动态仅 0.67）。

## 研究背景与动机
传统逆图形学（inverse graphics）通常预先固定几何与动力学模型，再通过优化将参数拟合到视觉观测上；而将逆图形学转化为「生成可执行图形程序」后，模型结构本身的选择也进入了推理过程——程序不仅要说明构建哪些 3D 几何体，还要决定如何表达它们的物理交互。这一挑战在动态场景中尤为突出：流体流动、固体形变、布料折皱与材料断裂往往伴随剧烈的形状乃至拓扑变化，多材质之间的耦合作用更远超静态物体摆放或相机运动恢复的范畴。

现有评测基准却未能真正检验这一能力。一类工作（如 PhysBench、IntPhys 2、QuantiPhy）通过问答、结果预测或生成视频的物理合理性来间接探测物理理解，无法迫使模型给出可检查、可仿真的显式状态表示；另一类代码化场景基准要么只做从文本出发的前向生成（PhysCodeBench、Code2Worlds），回避了匹配具体视觉观测的逆问题，要么局限于静态 3D 物体或室内漫游（3DCodeBench、BVB），要么仅覆盖合成刚体或 2D 仿真（VisPhyWorld、MPMWorlds、SceneActBench）。之所以此前缺乏统一的 4D 逆图形学基准，是因为真实视频缺乏 3D/4D 真值、而单一仿真器又难以覆盖刚体到流体的多物理现象，同时缺乏能够直接对齐人类感知且穿透表层像素、检验底层几何与运动的评测体系。

随着多模态代码智能体具备了在隔离环境中反复「编写代码—运行渲染—视觉对比—迭代修改」的能力，直接以可执行程序为载体评测 4D 世界理解成为可能。本文据此构建了兼顾真实复杂度与合成 4D 真值的评测套件，并不限制动力学实现方式，使智能体自身选择的建模抽象（解析运动、物理仿真器或自定义求解器）也成为研究对象。**核心 idea：将动态场景的 4D 逆图形学形式化为仿真器无关的可执行代码生成任务，依托 200 个横跨四大物质家族的真实与合成场景，以及涵盖外观、2.5D/3D 几何、2D/3D 动力学与双门控 VLM/人工偏好的分层评测体系，系统诊断多模态代码智能体的动态世界建模能力。**

## 方法详解

### 整体框架
4DCodeBench 的端到端流程围绕「视频输入—代码生成与 4D 世界导出—多维度自动与人工评测」展开。给定一段不含任何文本描述或物体清单的参考 RGB 视频，运行在隔离 GPU 容器中的代码智能体必须编写独立可执行的图形程序，在无权再次访问原视频的前提下从头生成场景每帧的显式 3D 几何、动态物质追踪状态与 Blender 渲染视频。随后，评测管线根据场景来源（真实视频或带 4D 真值的合成场景）并行计算五大类指标、双门控 VLM 问答得分、两两对比 Elo 排名及网格质量诊断。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["双源 4D 动态场景构建<br/>100 真实视频 + 100 合成场景"] --> B["仿真器无关的 4D 代码任务<br/>容器执行 + world/ 显式交付"]
    B -->|视频与 4D 世界校验| C["五维分层自动评测<br/>外观 / 2D·3D 动力学 / 2.5D·3D 几何"]
    B -->|16 帧渲染 + 成对视频| D["双门控 VLM 问答与 Elo 排序<br/>1,251 题 VQA + 人工对齐 Elo"]
    C --> E["综合榜单与失败模式诊断"]
    D --> E
```

### 关键设计

**1. 双源 4D 动态场景构建：兼顾真实视觉复杂度与精确 4D 真值**

仅靠真实视频无法直接度量 3D 表面误差与粒子轨迹，而仅靠合成视频又会受限于仿真器的物理近似与渲染风格。为此，4DCodeBench 均衡配置了 100 个真实视频与 100 个合成场景。真实子集汇聚自物理视频基准（51 段，如 WISA-80K、Physics-IQ）、机器人操作数据集（21 段，如 ABC-130K、T-Rex、Robo360）及网络实拍素材（28 段），筛选时优先保留固定机位、少遮挡、无剪辑跳变的连续片段，并剔除人物与动物以聚焦物体与材质动力学；所有视频帧率上限设为 60 fps，真实片段上限为 300 帧。合成子集则由 13 种物理仿真器生成并统一在 Blender 中渲染，其中超过三分之二采用比 Blender 内置求解器更复杂的专用求解器（包括 libuipc、PPF、SPlisHSPlasH、Genesis 以及 MLS-MPM、CK-MPM、AnisoMPM、CD-MPM 等多种 MPM 变体），作者还为 Genesis 扩展了粘塑性流体、Stomakhin 雪模型与 Drucker-Prager 沙模型三种 MPM 本构。

在物理本体组织上，基准按主要动态物体的物质属性划分为四大类：刚体与铰接体（rigid & articulated）、可变形固体（超弹性、粘弹性、弹塑性）、余维结构（co-dimensional，如布料、薄壳与绳索）以及流动介质（颗粒、牛顿流体与粘塑性流体）。全库 83% 的场景包含多个动态物体，66% 包含多材质耦合（如刚体-流体、刚体-可变形体、可变形体-余维结构交互），并显式区分由初始条件自然演化的被动动力学（passive）与由机械臂或预设轨迹施加的外部驱动动力学（driven）。

**2. 仿真器无关的 4D 代码任务：强制显式状态导出而非纯像素拟合**

为了检验智能体是否真正构建了 4D 场景结构，而非借助像素级拷贝或黑盒视频生成蒙混过关，任务形式化定义为：智能体 $\mathcal{A}$ 仅根据参考视频 $x_{\mathrm{ref}}$ 生成可执行程序集 $\Gamma$，运行 $\Gamma$ 必须在每个评测时间步显式暴露 3D 几何状态 $s_\Gamma(t)$ 并通过 Blender 渲染流程 $\mathcal{R}_\Gamma$ 输出与原视频同分辨率、同帧数、同帧率的渲染视频，且程序复现时严禁读取 $x_{\mathrm{ref}}$。实现层面完全开放，容器内预装 Blender 5.2、Taichi、Warp、PyTorch、Trimesh 及离线 Blender API 文档，智能体可自由选择解析公式、关键帧、Blender 物理或自定义 GPU 求解器。

交付规范要求提交 `solution/`（含确定性重现脚本 `build.sh`）与 `world/`（含固定针孔相机参数 `camera.json`、Blender 渲染 `render.mp4`、每帧允许拓扑变化的网格 `meshes/<id>.npz`、记录持久化物理点三维轨迹的 `dynamics/<name>.npz`，以及针对 Mantaflow 等欧拉流体的 `solver/` 烘焙文件）。为排除低级语法或格式噪音干扰，容器提供离线检查器 `python -m checker`；实测在通过视频校验的提交中，仅 5.4% 在 4D 世界格式校验阶段失败（闭源模型 $\le 2.5\%$），说明评测差异主要反映 4D 推理与物理建模能力。

**3. 五维分层自动评测：从像素外观穿透到底层 3D 几何与双视角动力学**

由于真实视频只有单目像素而合成场景具备完整 4D 真值，评测套件设计了五大指标族（均映射到 $[0,1]$，未通过可执行校验则赋最差值，取五族均值作为 Overall 总分）：在全部场景上用 DINOv3 类标记余弦相似度衡量外观与语义一致性（Perceptual），用忽略边界带的动态前景交并比（Dynamic IoU）衡量运动覆盖；在真实视频上，利用 Video Depth Anything、RAFT 和 CoTracker3 从原视频提取参考深度、光流与 2D 点轨迹，而重建侧则直接从 4D 网格解析光栅化出深度、光流与 3D-to-2D 投影轨迹（避免被表面渲染欺骗），分别计算归一化视差误差（Depth error）、基于切片 Wasserstein 距离的光流分布匹配（Flow）与基于动态时间规整的长程轨迹一致性（Track2D）。

在合成场景上，为避免模型因 Blender 相机导出坐标系小失误导致 3D 指标整体崩盘，评测先分别基于第 0 帧可见表面和动态物体轨迹做两次 trimmed ICP 相似变换配准，择优对齐后再计算第 0 帧对称 Chamfer 距离（Scene 3D）。最具特色的是 3D 动力学采用拉格朗日与欧拉双视角互补评测：拉格朗日视角的 Trajectory DTW 对采样物质的 3D 轨迹做匈牙利最优一对一匹配后计算饱和 DTW 距离，检验「特定物质是否沿着正确 3D 路径运动」：

$$\mathrm{TrajDTW} = 1 - \frac{1}{n}\sum_{i}\frac{\min\big(\mathrm{DTW}(\tau_i, \hat{\tau}_{\pi(i)}), \kappa\big)}{\kappa}$$

欧拉视角的 EMD step 则不要求粒子身份持久化，直接用切片 Wasserstein 距离比较每帧 3D 位移场的瞬时分布并按总运动量归一化，检验「整体速度与方向分布是否合理」。此外，评测还将水密性、流形性、无自相交与无物体穿插等网格结构检查作为独立诊断指标，不计入总分。

**4. 双门控 VLM 问答与人工对齐的 Elo 排序：建立贴近人类感知的细粒度判据**

连续几何指标难以直接回答「关键物理事件是否发生、接触结果是否正确」等语义问题。为此，作者为 200 个场景人工编写了 1,251 道二元 VQA 题目，覆盖初始状态（371 题）、最终状态（354 题）、关键事件（308 题）与接触交互（218 题），由 Gemini 3.8 Flash 在不看参考视频的条件下观看 16 帧重建画面作答。为防止空白画面或完全画错物体的模型靠瞎猜拉高分数，VQA 引入两级门控：先检测渲染是否近乎纯色或无边缘，再询问画面中是否存在场景主动态物体；任一门控失败或未生成视频，该场景所有题目一律判错，确保所有模型在全部 1,251 题上公平比较。

在模型整体排序上，评测同时开展了 VLM 两两对比与大规模人工偏好研究：向裁判同时展示参考视频与两个匿名模型的渲染结果，用 Bradley-Terry 模型拟合 Elo 分数。人工研究覆盖 17 个模型、收集 76 名参与者的 3,587 次判断，并通过按置信区间收缩期望自适应采样模型对，将标注预算集中在排序尚存歧义的对手组合上。

## 实验关键数据

### 主实验
论文在全部 200 个场景上评测了 18 个多模态代码模型（10 个闭源配置与 8 个开源权重模型，共 3,600 次运行、耗时 5,983 小时、算力开销 $16,495），全部提交的完全可执行率为 90.1%（闭源模型均 $\ge 96.5\%$，开源模型介于 29.0%–95.5%）。下表汇总文中明确报告的核心指标、静动态差距与真合成分裂表现：

| 评测维度 / 代表模型 | 核心指标与数值 | 说明 |
|---|---|---|
| Overall 综合前五 | GPT-6 Astra [Max] (0.791) > Opus 5.5 [High] > Astra [High] (0.77) > Fable 5.1 [High] > Astra [Low] (0.726) | 闭源模型整体明显领先开源权重模型 |
| 静态 vs 动态差距（Astra [Max]） | 静态族 0.91 vs 动态族 0.67 | 全部 18 个模型均呈现外观/3D 几何显著高于 2D/3D 动力学 |
| VQA 场景平均准确率 | Astra [Max] 87.6% / Astra [High] 85.0% / Fable [High] 78.8% / Astra [Low] 78.2% / GLM [Max] 29.5% | Astra [Max] 在 59% 场景全对；Mistral 在 94% 场景全错 |
| 真实 vs 合成泛化（VQA） | Astra [Max]: 合成 0.90 → 真实 0.85；Opus 5.5 [High]: 合成 0.88 → 真实 0.78 | 多数模型在真实视频上掉点明显，Astra [Max] 真实泛化最强 |
| 自动指标与人工偏好一致性 | VLM Elo vs Human Elo $\rho = 0.980$；Overall vs Human Elo $\rho = 0.96$ | 916 组共享对比人机一致率 89.3%（$\kappa=0.761$），逼近人人一致率 92.1%（$\kappa=0.816$） |

### 消融实验
论文围绕「推理时计算量（reasoning effort）」与「智能体动力学建模策略及算力成本」进行了细粒度分析。表一展示固定架构下提升 GPT-6 Astra 推理强度带来的单调收益，表二汇总代表性模型的运动建模方式分布（Table A4）与单任务 Token 消耗（Table A5）：

| 配置（GPT-6 Astra） | Overall | 2D Dynamics | 3D Dynamics | VQA 准确率 | 输出 Token（单任务） | 单任务成本 |
|---|---|---|---|---|---|---|
| Low | 0.726 | 0.48 | 0.63 | 78.2% | 13K（0.01M） | $3.5 |
| High | 0.77 | 0.55 | 0.69 | 85.0% | 29K（0.03M） | — |
| Max | 0.791 | 0.60 | 0.73 | 87.6% | 67K（0.07M） | $11.3 |

| 代表模型 | Blender 物理 | 自定义仿真 | 解析运动 | 关键帧 | Cache Read（M） | Output（M） |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 [High] | 15% | 61% | 22% | 2% | 12.05 | 0.11 |
| Claude Fable 5.1 [High] | 22% | 44% | 27% | 7% | 11.58 | 0.14 |
| GPT-6 Astra [Max] | 8% | 24% | 63% | 5% | 5.96 | 0.07 |
| Qwen3.8 Flash [XHigh] | 6% | 45% | 45% | 4% | 65.70 | 1.51 |
| DeepSeek v4.1 Flash [High] | 10% | 25% | 56% | 7% | 31.69 | 0.13 |
| GPT-5.6 Terra [High] | 0% | 0% | 100% | 0% | 1.36 | 0.02 |
| 全部 18 模型汇总（Pooled） | 10% | 19% | 67% | 3% | — | — |

### 关键发现
- **静态强、动态弱是跨模型共性瓶颈**：全部 18 个模型的 Perceptual 与 3D Geometry 得分均显著高于 2D/3D Dynamics；在 VQA 中，关于首帧的问题准确率也普遍高于末帧与关键事件，说明模型能看清「场景里有什么」，却难以准确推断「它们如何随时间相互作用」。
- **模型内推理扩展有效，但跨模型堆 Token 无效**：在 Astra 内部，推理强度从 Low 提到 Max 使 2D/3D 动力学分别提升 +0.12 和 +0.10；然而横向比较不同模型时，智能体步数与总 Token 量与 Overall 得分几乎无关（$|\rho| \le 0.10$），例如 Qwen3.8 Flash [XHigh] 平均耗费 752 步和 1.51M 输出 Token，最终仅排第 11 位。由于多轮渲染对比反复重传上下文，97% 的 Token 消耗来自缓存读取。
- **顶尖模型的动力学抽象路径高度分化**：总体上 67% 的提交采用解析运动（如样条插值、顶点位移函数、抛体公式），仅 19% 编写自定义物理仿真（其中 318 例明确使用 PBD/XPBD、MPM/MLS-MPM 等方法，155 例跑在 Taichi、102 例跑在 Warp）。但领跑者策略截然不同：Opus 5.5 [High] 在 61% 的任务中编写自定义仿真，而排名第一的 Astra [Max] 有 63% 采用解析运动，例如面对「掰开面包」场景时直接解析推进断裂前缘而非写 MPM 求解器。
- **场景属性显著暴露特定短板**：相比合成场景，真实视频使 VQA 和 Perceptual 标准化得分分别下降 $-0.73$ 和 $-0.88$，且模型在更难的真实视频上平均反而少花了 17% 的 Token；多材质耦合场景同样明显拉低 VQA（$-0.57$）和 Perceptual（$-0.39$）；余维结构（布料/绳索）在 2D 动力学（$-0.35$）与 2.5D 几何（$-0.76$）上最吃亏；外部驱动场景虽然静态 3D 几何更高（$+0.46$），但 VQA 更低（$-0.30$）。
- **网格拓扑完美度与重建质量呈反直觉背离**：较弱模型（如 Muse Glimmer [High]）常通过堆砌简单几何基元轻松拿下水密性与流形检查第一，而最强模型 Astra [Max] 因尝试构建碎裂块、薄壳与流体表面，水密率反而只有 0.830。

## 亮点与洞察
- **直接从 4D 几何解析计算 2D 评测信号**：在缺乏 3D 真值的真实视频上，重建侧的深度、光流与点轨迹并非从渲染像素再跑一遍视觉模型，而是直接由提交的 4D 网格与相机参数解析光栅化得出。这一设计堵死了「靠贴图、打光或过拟合 2D 外观骗取高分」的漏洞，迫使模型构建真实的底层几何与运动。
- **拉格朗日 + 欧拉双视角 3D 动力学指标**：仅靠帧间位移分布（EMD step）无法区分物质身份是否错乱，仅靠粒子轨迹（Trajectory DTW）又难以兼容无持久化身份的流体。两者结合既捕捉了瞬时速度场合理性，又在指标相关性分析中证明 Trajectory DTW 是最具独立性的信号（与其他指标相关性仅 0.39–0.50）。
- **双门控 VQA 与网格诊断解耦**：两级门控阻止了空渲染或错物体提交在二元问答上蹭取 50% 基准分，而将水密性/无自相交移出总分则避免了「奖励简单几何体、惩罚复杂碎裂与流体网格」的指标扭曲——这两条评测工程经验可直接迁移到任何 3D/4D 生成与代码化世界建模基准中。
- **「解析近似 vs 物理仿真」的策略揭示**：排名第一的模型并未最频繁地编写物理求解器，反而在许多场景下用高度精巧的解析运动赢得了重建保真度评测。这一发现把社区的注意力从「能否写出代码」推进到更深层的问题：代码化世界模型究竟何时需要第一性原理物理仿真，何时解析近似更具性价比。

## 局限与展望
- **仅测重建保真度，未测物理反事实泛化**：作者明确指出，当前评测只验证对给定观测视频的复现，因此预设轨迹或解析拟合也能拿高分，无法检验智能体写出的程序在改变初始条件、施加外力干预或更长时域外推时是否依然成立。未来引入反事实干预评测（intervention evaluation）将更直接地拉开真物理仿真与运动拟合的差距。
- **缺乏多轮渲染对比的过程级剖析**：评测目前只看最终提交，未记录智能体在「渲染—观察—改代码」循环中的中间轨迹，因此尚不清楚质量提升在多少轮后饱和、以及不同模型利用视觉反馈纠错的效率差异。
- **真实视频仍受限于固定机位与单目估计误差**：基准主动排除了人物、动物、大幅相机运动以及 6 个含透明主物体的真实场景（因光栅化无法捕获透明体后的背景），且真实视频的 2D/2.5D 参考信号依赖 RAFT、CoTracker3 与 Video Depth Anything 的估计精度，在极端高速或遮挡场景下仍可能引入参考噪声。
- **单次运行评测与 VLM 裁判的区分度边界**：每个模型在每场景仅运行一次，未量化随机采样方差；同时当两个模型实力接近（Elo 差在 50 分以内）时，单次 VLM 成对判断接近随机，需要足够大的样本量聚合才能获得可靠排序。

## 相关工作与启发
- **vs 3DCodeBench & BVB**：3DCodeBench 评测从文本或图像生成静态 3D 物体代码，BVB 侧重移动相机下的静态室内场景 Blender 重建；4DCodeBench 反而控制相机基本静止，将核心难度完全聚焦于物体形变、碰撞、流动与断裂等真实物理动力学，并在合成集上提供直接的 3D/4D 真值监督。
- **vs PhysCodeBench & Code2Worlds**：两者均属于从文本描述出发的前向物理仿真生成，代码只需自洽地满足开放式文本即可；4DCodeBench 要求从具体视频反推场景几何、材质与运动，属于约束严格得多的逆图形学问题。
- **vs VisPhyWorld, MPMWorlds & $\Delta$ynamics**：VisPhyWorld 与 MPMWorlds 均局限在合成仿真场景（后者仅限 2D），$\Delta$ynamics 与 SceneActBench 主要覆盖刚体与铰接体；4DCodeBench 首次将真实视频与合成 4D 真值统一在同一代码逆图形学基准下，覆盖刚体、可变形体、余维结构与流动介质四大类多材质耦合场景。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将动态场景 4D 逆图形学定义为仿真器无关的可执行代码生成任务，兼顾真实视频与多求解器合成 4D 真值，问题定义与评测范式均具开创性。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 18 个闭源与开源前沿模型、3,600 次隔离容器运行、3,587 次人工偏好标注及运动建模策略深度解剖，实证极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、指标数学定义与工程细节透明（含完整门控、配准与容器规范），图表与失败模式分析信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 精准暴露了当前多模态代码智能体「静态重建强、动态物理弱」的根本短板，为具身智能、世界模型与代码智能体提供了高质量长期试金石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] InnoGym: Benchmarking the Innovation Potential of AI Agents](../../ICLR2026/code_intelligence/innogym_benchmarking_the_innovation_potential_of_ai_agents.md)
- [\[NeurIPS 2026\] SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades](../../NeurIPS2026/code_intelligence/swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades.md)
- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](../../NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)
- [\[ICCV 2025\] TikZero: Zero-Shot Text-Guided Graphics Program Synthesis](../../ICCV2025/code_intelligence/tikzero_zero-shot_text-guided_graphics_program_synthesis.md)
- [\[AAAI 2026\] TAPA: Training-Free Adaptation of Programmatic Agents via LLM-Guided Program Synthesis in Dynamic Environments](../../AAAI2026/code_intelligence/tapas_are_free_training-free_adaptation_of_programmatic_agen.md)

</div>

<!-- RELATED:END -->
