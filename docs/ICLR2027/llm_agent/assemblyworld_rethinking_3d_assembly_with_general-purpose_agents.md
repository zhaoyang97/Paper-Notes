---
title: >-
  [论文解读] AssemblyWorld: Rethinking 3D Assembly with General-Purpose Agents
description: >-
  [ICLR 2027][LLM Agent][3D 部件装配] 本文提出基于 MCP 的交互式 3D 装配环境 AssemblyWorld 与跨领域评测基准 AssemblyWorldBench（80 个物体、100 项任务），系统评估了 8 个未做装配专项微调的通用智能体，发现最强系统部件准确率达 80.9% 但整装成功率仅 59.4%，并揭示了视觉交互与专用几何模型互补的混合范式。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "3D 部件装配"
  - "通用智能体"
  - "模型上下文协议"
  - "交互式 3D 环境"
  - "跨领域评测基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AssemblyWorld: Rethinking 3D Assembly with General-Purpose Agents

**会议**: ICLR 2027  
**arXiv**: [2609.40353](https://arxiv.org/abs/2609.40353)  
**OpenReview**: [https://openreview.net/forum?id=UbWa5tcebQ](https://openreview.net/forum?id=UbWa5tcebQ)  
**论文**: [Project Page](https://assemblyworld.github.io)  
**领域**: LLM Agent  
**关键词**: 3D 部件装配、通用智能体、模型上下文协议、交互式 3D 环境、跨领域评测基准  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/](https://papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/)  

## 一句话总结
本文提出基于 MCP 的交互式 3D 装配环境 AssemblyWorld 与跨领域评测基准 AssemblyWorldBench（80 个物体、100 项任务），系统评估了 8 个未做装配专项微调的通用智能体，发现最强系统部件准确率达 80.9% 但整装成功率仅 59.4%，并揭示了视觉交互与专用几何模型互补的混合范式。

## 研究背景与动机
3D 部件装配不仅要求识别零部件语义或想象成品外观，还必须将空间关系推理转化为精确的三维刚体变换——哪怕椅腿全都在椅面下方，只要接口错位或朝向略有偏差，整件物体依然无法完成装配。过去的主流路线高度依赖领域专用模型：面向家具装配的 DGL、Manual-PA、Imagine、SPAFormer 和 Assembler 通常按类别训练位姿预测器，面向工业装配的 AssemblyDyno 依赖特定几何配合建模，而面向碎片重组（fracture reassembly）的 Jigsaw、GARF、RPF、TORA-CKA 与 SARe-Gen 则直接消费点云或网格顶点来做几何对应。这些方法各自深耕单一领域和固定输入条件，跨领域泛化与真实说明书理解成本高昂。

与此同时，以 GPT 和 Qwen 等大模型为底座的通用智能体（general-purpose agents）已经具备通过工具调用感知环境、执行动作并依据反馈自我修正的能力。然而，目前缺少一个将 2D 视觉观测与可执行 3D 刚体操作连通、同时覆盖多领域与多参考条件的统一交互平台，使得学界难以回答一个根本问题：不做任何装配专项微调，预训练通用智能体能否仅靠视觉交互完成精确的 3D 装配？而且通用智能体经常给出听起来合理的文字解释，却在空间位置上留下明显缝隙或穿插，必须依靠严格的几何指标而非语言描述来裁决成败。

为此，作者借鉴 OSWorld 式的执行评测范式，将家具装配、工业组件装配与真实碎片重组统一到同一套观测-操作工具接口下，屏蔽底层网格顶点与面片，迫使智能体像人类一样通过多视角观察和迭代调参来拼装刚体部件。**核心 idea：构建基于 Model Context Protocol (MCP) 的交互式 3D 装配环境 AssemblyWorld 与跨领域基准 AssemblyWorldBench，在不提供底层网格几何也不做专项微调的前提下，用统一几何指标系统刻画通用智能体在跨领域推理、视觉反馈纠错以及与专用几何模型协同上的能力边界。**

## 方法详解

### 整体框架
AssemblyWorld 将「给定一组散落刚体部件网格 $\mathcal{M}=\{M_i\}_{i=1}^n$ 与可选视觉参考 $r$（无参考、成品图或分步说明书），求各部件最终位姿 $\widehat{T}_i \in \mathrm{SE}(3)$」的 3D 装配任务，建模为一个多轮视觉-工具交互闭环。部件几何与相对尺度全程固定，智能体不能读取网格顶点、面片或点云，只能通过 MCP 接口查询部件标识与局部包围盒尺寸、操控相机渲染多视角 2D 图像，并执行单部件或成组刚体平移与旋转；所有中间状态和最终导出位姿都会被完整记录，并交由统一的全局对齐与等价部件匹配几何评测器打分。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["散落刚体部件 + 可选参考<br/>无参考 / 成品图 / 说明书"] --> B["标准化场景初始化<br/>PCA局部系 + 共享尺度 + 随机偏航"]
    B --> C["MCP 交互式 3D 环境<br/>渲染2D视角 + 状态查询 + 刚体位姿编辑"]
    C -->|多轮观察-操作-纠错闭环| C
    C --> D["统一几何评测协议<br/>全局ICP对齐 + 等价部件匈牙利匹配"]
    D --> E["SCD / PA / SR 评测与<br/>轨迹及失败模式诊断"]
```

### 关键设计

**1. 标准化场景初始化：消除跨数据集尺度与初始姿态偏差**

四个来源数据集（PartNet、IKEA-Manual、AssemblyBench、Fantastic Breaks）的原始坐标系、部件尺度与布局差异极大，若直接送入环境会泄露装配先验或破坏跨系统可比性。AssemblyWorld 对每个物体的所有部件采用统一的归一化尺度（所有部件中最大质心顶点半径的两倍），仅依赖单部件几何而不使用真值装配位姿，从而在不泄密的前提下严格保留部件间的相对尺寸比例。

每个部件被置入基于顶点主成分分析（PCA）构造的右手局部坐标系（最小主轴对齐局部 $+Z$ 轴），在 $[-\pi, \pi)$ 内随机采样偏航角，并以包围盒互不重叠、最小间距 $0.02$ 归一化单位的方式平铺在 $XY$ 平面上。更关键的是，初始摆放会直接烘焙进网格顶点，使得所有部件初始刚体变换均为单位矩阵、部件 ID 全部匿名化，且对所有待测智能体固定随机种子（seed 0），杜绝模型靠原始坐标原点或语义文件名「作弊」。

**2. MCP 交互式 3D 环境：纯视觉几何感知与结构化刚体操控**

为了检验通用智能体把视觉空间推理落到精确三维数值变换上的真实能力，环境通过 Model Context Protocol (MCP) 暴露 10 组共享工具，但刻意隐藏网格顶点与面片，使智能体必须从 2D 渲染图中推断接触面与装配结构。观测侧提供 `capture_scene`（返回 $1024\times 768$、垂直视场角 $38^\circ$ 的渲染图）、`move_camera`（支持偏航、俯仰、缩放和平移的轨道相机控制）以及结构化查询工具 `list_objects`、`get_object` / `get_scene` / `get_state`（返回部件 ID、物体位姿、局部包围盒尺寸与相机状态）。

操作侧支持 `translate_objects`、`rotate_objects`（在世界或相机坐标系下按 $X\text{-}Y\text{-}Z$ 欧拉角绕指定枢轴旋转）、`set_object_pose`（直接设定位置与四元数）以及 `group_objects` / `ungroup_objects`（建立或解除变换分组以保持子组件相对位姿，但不会自动吸附对齐）。每次位姿编辑仅返回执行状态而非新画面，智能体必须主动调用相机工具核验结果，自主决定观察与编辑顺序以及何时结束。

**3. 跨领域基准 AssemblyWorldBench：覆盖三类装配域与三种参考条件**

单一数据集只能反映局部能力（例如碎片重组重几何贴合，家具装配重语义与说明书理解）。AssemblyWorldBench 从四个数据集按部件数量分层随机采样各 20 个物体（Fantastic Breaks 仅含两块碎片，按类别采样），共 80 个独立物体：PartNet 与 IKEA-Manual 覆盖家具装配，AssemblyBench 覆盖部件尺寸悬殊（中位最大/最小部件对角线比达 4.39，而 PartNet 仅 1.79）的工业组件装配，Fantastic Breaks 覆盖无参考的真实物理断裂重组。

在参考信息设计上，IKEA-Manual 提供真实宜家说明书原图，AssemblyBench 提供固定视角的分步渲染图，Fantastic Breaks 无参考，而 PartNet 的 20 个物体同时在「无参考（NR）」和「成品图参考（IR）」下各测一遍，构成 100 项通用基准任务。这种配对设置既支持跨 8 个智能体系统的公平横向对比（统一 60 分钟执行上限），又能剥离几何难度，直接量化视觉参考带来的净增益。

**4. 统一几何评测协议与双向协同机制：严谨衡量整装精度并诊断残余误差**

由于智能体在自由空间中拼装，整体平移或旋转并不影响装配正确性，且对称/相同部件（如四条椅腿）存在可互换性。评测器为每个部件从 4,096 个面积加权表面候选中做最远点采样取 1,000 个点，并将最大部件的 PCA 包围盒对角线归一化为 1。先通过 24 组规范 PCA 初始化与同 ID 部件初始化加最多 100 步对称 ICP 做单次全局刚体配准（不单独微调单个部件），再将两两刚体 Chamfer 距离 $\le 10^{-4}$ 的等价部件聚类并用匈牙利算法求最优匹配。

对点集 $X, Y$ 定义双向平方 Chamfer 距离 $d_{\mathrm{CD}}(X,Y)$ 后，给定匹配后的单部件误差 $e_i$，部件准确率（PA）与整装成功率（SR）定义为：

$$\mathrm{PA}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[e_i\le 0.01],\qquad \mathrm{SR}=\mathbf{1}\left[\max_i e_i\le 0.01\right]$$

基准总分按四个数据集等权平均（PartNet 的 NR 与 IR 先取均值）。此外，针对智能体常保留正确主体结构却在局部留有平移误差、而专用几何模型擅长局部精配准的现象，作者还在 Fantastic Breaks 上设计了双向串联测试（`Agent -> GARF` 与 `GARF -> Agent`），系统检验视觉交互推理与专用几何网络的不同组合顺序。

### 一个完整示例
以论文中工业组件（带孔板、压环与内部叶片）的装配轨迹为例，GPT-6 Astra 在开局集中调用 `list_objects` 与 `get_object` 获取全部部件尺寸与初始位姿，随后交替调用 `move_camera`、`capture_scene` 与刚体变换工具完成初步拼装。在怀疑内部叶片未对齐时，Astra 并没有盲目微调，而是主动将上方的带孔板与压环临时向上抬离目标位置，切换俯视/侧视角检查下方叶片的贴合情况，修正叶片位姿后再将上方两个部件准确放回原位。整条轨迹清晰体现了「初始探测 → 大幅度粗排 → 临时拆解检视 → 小幅度精修 → 多视角终检」的交互演化：在 Astra 的全部评测中，前期平移幅度中位数为 0.573（按最大部件对角线归一化）、旋转 81.7°，到后期分别收敛至 0.051 与 44.0°，且 81.7% 的编辑都在反复修正先前已动过的部件。

## 实验关键数据

### 主实验
论文在 AssemblyWorldBench（100 项任务）上对比了 8 个通用智能体系统（GPT 系列的 Astra / Sol / Terra、Claude 系列的 Fable / Opus / Sonnet，以及接入 Codex 适配器的 Qwen 与 DeepSeek），并在更大规模的源数据集子集上将最强系统 Astra 与领域专用 SOTA 进行对比（注：原文 arXiv 源文件中 Table 1–3 为 `nicematrix` 占位符，未直接渲染全部单元格，下表仅忠实列出正文与已展开表格中明确给出的精确数值）。

**表 1：AssemblyWorldBench 关键系统表现与资源开销（基于正文 §4.2、§4.4 与附录数据汇总）**

| 智能体系统 | 执行框架 | 整体 PA (%) | 整体 SR (%) | PartNet IR SR (%) | Fantastic Breaks SR (%) | 平均耗时 (min) | 平均工具调用 | 备注 |
|-----------|---------|------------|------------|------------------|------------------------|---------------|-------------|------|
| **GPT-6 Astra** | Codex | **80.9** | **59.4** | **40.0** | **90.0** | **5.8** | **94** | 100/100 正常结束；IR 较 NR 提升 +25 SR |
| Fable | Claude Code | — | 50.0 | 25.0 | **90.0** | >5.8 | — | 100/100 正常结束；IR 较 NR 提升 +20 SR |
| Opus | Claude Code | — | 44.4 | — | — | >5.8 | — | IR 较 NR 提升 +15 SR |
| Sol | Codex | — | — | — | — | 8.7 | 208 | 耗时与调用数均高于 Astra 但 SR 显著更低 |
| Qwen | Codex + 适配器 | — | 11.9 | — | 35.0 | — | — | 65 次超时 + 14 次执行失败 |
| Terra | Codex | — | 7.5 | — | — | <5.8 | — | 资源消耗低但装配成功率极低 |
| DeepSeek | Codex + 适配器 | — | 0.0 | 0.0 | 0.0 | — | — | 17 次超时 + 34 次失败；49 次正常结束全为几何失败 |

> ⚠️ 表中 `—` 对应原文 `nicematrix` 表格在纯文本缓存中未展开的单元格，以原文 PDF Table 1 为准。

**表 2：GPT-6 Astra 与各领域专用方法在大规模源数据集上的对比**

| 数据集（规模） | 方法 | SCD / CD ↓ (×1000) | PA (%) ↑ | SR (%) ↑ | 备注 |
|---------------|------|-------------------|----------|----------|------|
| **AssemblyBench** (280 / 279) | Manual-PA (ICCV'25) | 4.24 | 70.04 | 33.57 | 专用说明书装配模型 |
| AssemblyBench (280) | AssemblyDyno (CVPR'26) | **3.91** | 71.21 | 34.64 | 专用工业装配模型 |
| AssemblyBench (279) | **Astra (通用智能体)** | 8.54 | **78.32** | **55.91** | 无专项微调，排除 1 例安全拒答 |
| **PartNet Table** (533) | **Astra (IR 成品图)** | 20.95 (中位 0.49) | **85.35** | **63.60** | PA/SR 超越表中全部专用对比方法 |
| **PartNet Storage** (148) | **Astra (IR 成品图)** | 184.80 (中位 0.53) | **63.87** | **20.27** | 8 个失败样本贡献 99.3% 总 SCD |
| **IKEA-Manual** (Chair/Table) | **Astra (真实说明书)** | 0.9 (Full) | **93.27** | **75.44** | Full 与 Bench/Chair/Desk 上 $\mathrm{SR}^a=100\%$ |
| **Fantastic Breaks** (150) | GARF (ICCV'25) | 2.12 | 91.00 | — | 专用碎片重组，RE $10.62^\circ$ / TE 2.10 |
| Fantastic Breaks (150) | TORA-CKA (ECCV'26) | 0.26 | 97.28 | — | 专用碎片重组，RE $3.03^\circ$ / TE 0.80 |
| Fantastic Breaks (150) | SARe-Gen (arXiv'26) | **0.23** | **98.53** | — | 专用碎片重组，RE $7.78^\circ$ / TE 0.35 |
| Fantastic Breaks (150) | **Astra (无参考纯视觉)** | 6.98 | 91.67 | — | RE $11.45^\circ$ / TE 2.54，仅靠 2D 渲染图 |

### 消融实验
论文通过配对参考条件、双向协同精修（匹配点云样本与锚点对齐协议的 150 个 Fantastic Breaks 物体）以及任务扰动实验，拆解了视觉参考、几何精修顺序和任务鲁棒性的影响。

**表 3：通用智能体（Astra）与专用几何模型（GARF-mini）在 150 个 Fantastic Breaks 物体上的双向协同对比（统一匹配协议）**

| 配置 | 旋转误差 RE (°) ↓ | 平移误差 TE (×100) ↓ | 部件准确率 PA (%) ↑ | 形状 CD (×1000) ↓ | 说明 |
|------|------------------|---------------------|--------------------|-------------------|------|
| Agent (Astra 单独) | 11.45 | 2.54 | 91.67 | 6.98 | 纯 2D 渲染交互，无网格顶点访问 |
| GARF (单独重跑) | 14.78 | 5.16 | 83.67 | 8.82 | 随机初始化 + 1 步初始化 + 20 步精修 |
| `Agent -> GARF` | **9.34** | 4.24 | 87.00 | 6.94 | 降低旋转误差但增大平移误差，破坏了 29 个样本的 PA |
| `GARF -> Agent` | 10.35 | **1.84** | **93.00** | **4.35** | 四项均值指标全面优于单用 Agent 或单用 GARF |

**表 4：视觉参考与部件数量复杂度对 Astra 表现的影响（PartNet 大规模评测）**

| 类别 / 条件 | 2–5 部件 (样本数: PA/SR) | 6–10 部件 (样本数: PA/SR) | 11–20 部件 (样本数: PA/SR) | 参考图带来的整体 SR 增益 |
|------------|------------------------|-------------------------|--------------------------|------------------------|
| Table / 无参考 (NR) | 136: 85.80 / 79.40 | 237: 73.50 / 49.40 | 160: 55.90 / 22.50 | 基准 |
| Table / 成品图 (IR) | 136: 93.70 / 86.80 | 237: 85.30 / 66.70 | 160: 78.30 / 39.40 | **+14.6 个百分点** |
| Storage / 无参考 (NR) | 1: 60.00 / 0.00 | 42: 58.50 / 28.60 | 105: 46.60 / 6.70 | 基准 |
| Storage / 成品图 (IR) | 1: 100.0 / 100.0 | 42: 69.70 / 33.30 | 105: 61.20 / 14.30 | **+7.4 个百分点** |

### 关键发现
- **部分正确与整装完成之间存在显著鸿沟**：最强系统 Astra 在基准上部件准确率达 80.9%，但整装成功率仅 59.4%；在大规模 PartNet Storage 图像条件下，PA 为 63.87% 而 SR 仅 20.27%。深入诊断表明，Astra 和 Fable 的错误部件中分别有 67.4% 和 75.1% 属于「平移主导误差」（朝向已基本正确，只需质心对齐即可过阈），说明视觉交互擅长恢复宏观拓扑与朝向，却难以从 2D 投影中精确消除毫米级接缝或内部贴合偏差。
- **强闭源与开源模型-框架组合差距悬殊，且高准确率不靠堆耗时**：Astra、Fable、Opus 构成第一梯队（SR 59.4% / 50.0% / 44.4%），而 Qwen（11.9%）与 DeepSeek（0.0%）在工具调用稳定性（大量超时、不支持的工具错误、流中断）与几何推理上双双掉队。另一方面，Astra 平均仅用 5.8 分钟和 94 次调用就大幅领先耗时 8.7 分钟、调用 208 次的 Sol，说明有效的多视角策略比盲目试错更关键。
- **「几何先验 → 视觉智能体纠错」显著优于反向串联**：直接把未经针对性重训的 GARF 接在 Agent 后面（`Agent -> GARF`）会因分布失配引入平移漂移，反而拉低 PA（91.67% → 87.00%）；反过来让 Astra 观察 GARF 的渲染结果并手动微调（`GARF -> Agent`），则把 PA 推高至 93.00%，CD 从 8.82 砍半至 4.35（150 个物体中 125 个 CD 改善）。
- **自由空间评测下平均 SCD 极易被极端失败样本主导，且口头完成声明不可信**：在 PartNet Storage (IR) 上，仅 8 个失败物体（占 5.4%，其中 6 个几乎未移动初始部件）就贡献了 99.32% 的总 SCD，使均值高达 184.80 而中位数仅 0.53。此外，Astra 宣称完成的 74 次任务中仅 43 次真正满足几何 SR，Fable 为 39/88，印证了执行级几何评测的必要性。

## 亮点与洞察
- **用 MCP 屏蔽底层网格、纯靠 2D 渲染闭环评测 3D 空间智能**：作者刻意不向智能体暴露顶点或点云，迫使模型像人一样通过旋转相机、临时移开遮挡件（如抬起压环查看下方叶片）和读取有限包围盒信息来推理三维接触关系。这一设计把「语言能说通」和「空间真拼对」彻底剥离，为具身与 3D 智能体评测立下了清晰标尺。
- **同构跨领域评测与配对参考对照**：同一套工具和初始化同时覆盖家具、工业部件和真实断裂物体，并在 PartNet 上做同物体 NR/IR 配对，揭示了不同系统利用视觉参考的巨大分化——只有前三名强模型能从参考图中获得 +15 至 +25 个百分点的 SR 提升，弱系统甚至不升反降。
- **揭示「通用推理 + 专用几何」的分工方向**：实验证明通用智能体在真实宜家说明书和复杂工业装配上已能零微调超越专用模型，但在精细几何贴合上仍不及最新点云碎片重组模型（如 TORA-CKA、SARe-Gen）。`GARF -> Agent` 的成功说明，未来高价值迁移方向不是二选一，而是让专用几何模型与通用视觉智能体联合训练或设计面向智能体初值的可控精修器。

## 局限与展望
- **仅评测自由空间几何，未纳入物理约束**：当前环境与指标只评估刚体最终位姿的 Chamfer 距离，不检验装配过程中的碰撞干涉、无碰撞轨迹规划以及重力下的结构稳定性，也未考虑紧固件或真实力学配合。
- **样本规模与单次运行方差受限**：通用基准每数据源仅抽样 20 个物体，鲁棒性实验仅 5 样本单次运行，双向精修仅在两块碎片的 Fantastic Breaks 单随机种子下验证；且作者诚实指出，未知的预训练数据暴露（例如网上公开的宜家说明书或 3D 数据集）使人无法断言结果完全无数据污染。
- **可改进方向**：一是引入物理引擎与碰撞/稳定性检测（类似 AssemblyBench 的物理感知约束），二是在多部件复杂工业装配上训练适配智能体输出的专用局部接触精修模块，三是在工具层补充轻量级几何对齐原语（如表面法向对齐或接触点查询）以缩小 PA 与 SR 之间的平移误差鸿沟。

## 相关工作与启发
- **vs Manual-PA / AssemblyDyno / Manual2Skill**：这些方法面向特定领域的说明书或图像装配，依赖专门的图提取、合成步骤图或监督训练的位姿预测网络；本文不训练专用位姿头，证明预训练通用智能体仅凭原始真实说明书页面与多轮视觉交互就能在 IKEA-Manual 和 AssemblyBench 上取得更高 PA/SR，但代价是单样本推理耗时数分钟而非毫秒级前向。
- **vs GARF / TORA-CKA / SARe-Gen**：专用碎片重组模型直接处理 3D 点云表面几何，在 Fantastic Breaks 上能做到 97%–98.5% 的超高 PA 与极低平移误差；本文的通用智能体仅看 2D 渲染图也能达到 91.67% PA，但精细贴合明显不如前者，同时两者串联实验表明视觉智能体能有效修正几何模型的离散错配。
- **vs OSWorld / Thinking in Blender / VIGA**：OSWorld 建立了基于执行结果的通用计算机智能体评测范式，Thinking in Blender 与 VIGA 用渲染反馈迭代生成或重建 3D 场景；AssemblyWorld 将「渲染反馈 + 执行评测」引入固定刚体部件的精确装配问题，把自由生成转变为有严格几何真值的空间约束求解。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将多领域 3D 刚体装配统一到 MCP 视觉交互框架下系统评测预训练通用智能体，并给出极具启发性的双向混合精修分析。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 8 个主流闭源/开源系统、4 大数据集、源级大规模对比、统计显著性检验、轨迹动态与失败模式归因及鲁棒性测试，非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、论述克制诚实（主动剖析 SCD 尾部集中效应、单次运行局限与潜在预训练污染），图表信息密度高。
- 价值: ⭐⭐⭐⭐⭐ 为评估与推进通用多模态智能体的 3D 空间推理与工具使用能力提供了高辨识度基准，也为「通用推理 + 专用几何」架构指明了落地路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] General Agent Evaluation](../../NeurIPS2026/llm_agent/general_agent_evaluation.md)
- [\[ACL 2025\] OS Agents: A Survey on MLLM-based Agents for General Computing Devices Use](../../ACL2025/llm_agent/os_agents_a_survey_on_mllm-based_agents_for_general_computing_devices_use.md)
- [\[ECCV 2026\] NaLA: A 3D Native LLM Layout Agent for High-quality 3D Scene Generation](../../ECCV2026/llm_agent/nala_a_3d_native_llm_layout_agent_for_high-quality_3d_scene_generation.md)
- [\[ICLR 2026\] OmniActor: A Generalist GUI and Embodied Agent for 2D&3D Worlds](../../ICLR2026/llm_agent/omniactor_a_generalist_gui_and_embodied_agent_for_2d3d_worlds.md)
- [\[ICLR 2026\] SciNav: A General Agent Framework for Scientific Coding Tasks](../../ICLR2026/llm_agent/scinav_a_general_agent_framework_for_scientific_coding_tasks.md)

</div>

<!-- RELATED:END -->
