---
title: >-
  [论文解读] USDCraft: Geometrically Grounded Programmatic Modeling of Articulated 3D Assets for Simulation
description: >-
  [ICLR 2027][重建与渲染][铰接 3D 资产重建] USDCraft 将可交互铰接 3D 资产重建表述为基于局部几何证据的程序化建模任务，让预训练 LLM 借助轴向几何文本编码、迭代几何复核与视觉反馈直接编写并修订可编译为 Isaac Sim USD 资产的程序，在 USDCraft-bench 与 Lightwheel 上取得领先的部件与关节恢复精度，并显著缩小 real-to-sim-to-real 机器人操作迁移落差。
tags:
  - "ICLR 2027"
  - "重建与渲染"
  - "铰接 3D 资产重建"
  - "程序化建模"
  - "几何锚定"
  - "物理仿真"
  - "real-to-sim-to-real"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# USDCraft: Geometrically Grounded Programmatic Modeling of Articulated 3D Assets for Simulation

**会议**: ICLR 2027  
**arXiv**: [2610.11322](https://arxiv.org/abs/2610.11322)  
**OpenReview**: [https://openreview.net/forum?id=Pul541M80q](https://openreview.net/forum?id=Pul541M80q)  
**领域**: 重建与渲染  
**关键词**: 铰接 3D 资产重建, 程序化建模, 几何锚定, 物理仿真, real-to-sim-to-real  
**网页版**: [https://papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/](https://papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/)  

## 一句话总结
USDCraft 将可交互铰接 3D 资产重建表述为基于局部几何证据的程序化建模任务，让预训练 LLM 借助轴向几何文本编码、迭代几何复核与视觉反馈直接编写并修订可编译为 Isaac Sim USD 资产的程序，在 USDCraft-bench 与 Lightwheel 上取得领先的部件与关节恢复精度，并显著缩小 real-to-sim-to-real 机器人操作迁移落差。

## 研究背景与动机
机器人操作策略越来越依赖在物理仿真中大规模采集演示与训练，这要求仿真里的日常物体同时具备精确几何、可动铰接结构和显式物理参数。围绕这一需求，现有铰接资产建模主要分成两条路线：一类是基于网格的判别式或 3D 特征方法（如 Particulate、Instruct-Particulate、SIMART、ArtLLM），它们对输入静态网格做部件分割并预测关节轴与连接关系；另一类是基于智能体的程序化生成方法（如 Articraft、Procedura），依靠 LLM 的常识从零编写建模程序来覆盖广泛类别。

两条路线在真实物体 real-to-sim 部署时各自卡在硬伤上。网格分割方法只能切分已有表面，面对手机扫描或 AI 生成网格常见的表面残缺、孔洞和粘连部件时，既无法拆开融合区域，也无法补全缺失的腔体或把手，而且依赖任务特定训练，遇到分布外类别或机构容易失效。程序化智能体方法虽然能自由补全结构并跨越类别，但由于缺少真实物体的度量级几何约束，生成出的部件尺寸、开口位置和关节锚点常与目标实物偏差较大，即使资产能在仿真器里正常运动，策略迁移到真机时依然抓空或发生危险碰撞。

本文的核心切入点在于把程序化重建的灵活性与源网格的实测几何约束结合起来，同时不训练任何 3D 专用模型，而是把网格翻译成预训练 LLM 能直接读取、查询并做误差归因的度量文本表示。**核心 idea：将铰接 3D 资产重建形式化为基于局部几何证据的程序化建模，通过区分“已观测表面”与“未知空间”的源几何分析、同网格坐标系下的迭代几何复核以及渲染视觉反馈，让通用 LLM 在单个会话内自主编写、编译并修正带显式 PhysX 参数的仿真就绪 USD 程序。**

## 方法详解

### 整体框架
在重建模式下，USDCraft 接收单个静态源网格（无部件标签与关节元数据）、一张参考图像以及可选文本说明，输出一份可编辑的 Python 资产程序 `model.py`，经编译后直接导出包含刚体部件、关节参数、碰撞体和物理属性的 USD（支持 PhysX 与 Newton）及 URDF 资产。在生成模式下（无源网格输入），系统只需跳过源几何相关工具，直接基于文本或图像条件编写程序并依靠视觉反馈迭代完善。整个闭环由单个预训练 LLM 作为建模智能体自主调度工具执行：先结合参考图像规划部件与运动方式，再通过源几何分析获取度量锚点并写出初版程序；编译后利用迭代几何复核定位漏建、偏移或轮廓误差，配合多视角与多关节位姿的视觉反馈修复外观和运动干涉，直至输出可直接载入 Isaac Sim 的资产。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：源网格 + 参考图像<br/>(生成模式无源网格)"] --> B["源几何分析<br/>轴向切片编码 + 按需局部测量"]
    B --> C["程序化资产表示<br/>CadQuery / SDF + PhysX 物理参数"]
    C --> D["编译导出<br/>USD / URDF 候选资产"]
    D --> E["迭代几何复核<br/>覆盖率/差异集 + 偏移/轮廓分解"]
    D --> F["视觉反馈<br/>材质/分色多视角与多关节位姿渲染"]
    E -->|定位漏建与错位| C
    F -->|排查缺件与干涉| C
    D -->|验证通过| G["仿真就绪铰接 USD 资产<br/>(直接载入 Isaac Sim)"]
```

### 关键设计

**1. 源几何分析：让通用 LLM 读懂度量级三维网格并区分已知与未知空间**

预训练 LLM 无法直接读入原始网格，多视角渲染图又会丢失真实尺度并遮挡内部结构，直接塞入顶点列表则会撑爆上下文。USDCraft 因此设计了一套“全局轴向几何编码 + 按需局部网格查询”的双层表示：系统在统一的 Z-up 米制坐标系下，沿三轴光线求交并辅以顶点与三角面质心采样源网格表面支持集，在最长边 192 格的细网格上提取边界、凸起、开口和内部构件的局部度量摘要，再序列化为沿 Z 轴排列的 XY 切片字符图（在文本预算内取 32/24/16 格分辨率，重复切片去重）提供给 LLM。

这一编码最关键的约定是把未采样到的体素显式标记为 `unknown`（未知），而不是“空白”或“实心”。对残缺扫描而言，表面破洞不代表这里原本就是空的，封闭外壳内部也不代表实心材料；把未观测区域保留为未知，智能体就能依据参考图像和物体功能合理补全内腔、门缝与缺失部件。当全局切片分辨率不足以判断细节时，智能体可以主动调用局部测量与源网格重渲染工具，查询指定区域的局部包围盒、点分布和表面朝向，从而在不做 3D 微调的前提下获取毫米级尺寸与铰链位置锚点。

**2. 程序化资产表示：统一几何、外观与原生 PhysX 参数的可局部编辑代码**

相比直接分割或回归网格顶点，把资产表示为可执行 Python 程序（`model.py`）有两个直接好处：一是所有部件尺寸、关节原点/轴向/限位都由显式参数控制，后续发现偏差只需局部改几行代码而不用推倒重来；二是程序可以凭空创建源网格里完全缺失或粘连在一起的内部构件与开口。为此，USDCraft 的工具包融合了两种几何建模范式：面向尺寸敏感机械件的参数化实体建模（CadQuery）和面向有机曲面与平滑过渡的解析基元有向距离场（SDF，支持布尔与平滑融合并在编译时网格化）。

外观和物理属性也在同一份程序里统一编写：外观包含 PBR 材质、UV 贴图、程序化纹理（如木纹、织物）与表面贴花；物理参数则直接按 NVIDIA PhysX 的原生术语编写（质量、接触摩擦、关节限位、静/动干摩擦、粘性阻尼和驱动配置），消除了从通用预测值转换到仿真器参数的失配。作者还从大量 Isaac Sim 失败测试中提炼了物理编写指南（例如手动操作机构保持被动阻尼、避免目标位置驱动自动完成动作、校核常规使用路径上的运动间隙），使编译产物无需人工修调即可稳定仿真。

**3. 迭代几何复核：同坐标系差异归因与“错位 vs 变形”显式解耦**

初次写出的程序难免存在尺寸偏差、部件错位或漏建。USDCraft 在每次修订步 $t$ 将候选资产的参考位姿重新采样到与源网格完全相同的体素网格上，记源网格表面集合为 $S_M$、候选表面集合为 $S_t$，计算源覆盖率以及两类不对称差异集：

$$r_t = \frac{|S_M \cap S_t|}{|S_M|}, \qquad \mathcal{D}_t^- = S_M \setminus S_t, \qquad \mathcal{D}_t^+ = S_t \setminus S_M$$

两者在机制上被区别对待：$\mathcal{D}_t^-$ 是源网格明明观测到了但候选资产漏掉的区域，属于确凿的误差信号，必须修正；而 $\mathcal{D}_t^+$ 落在源网格未知区域，既可能是多余误建，也可能是扫描缺失处的合理补全（如内壁、背面或图像可见的隐藏连杆），因此不作一刀切惩罚，而是交由智能体结合参考图像与物体功能裁决。

仅靠体素覆盖率还分不清一个部件究竟是“摆歪了”还是“形状画错了”，而两者对应的代码修改完全不同。为此，系统补充了六向正交首表面图以及任意视角下的局部深度残差分解：在共同观测的 2D 投影区域 $\Omega$ 上计算候选与源网格首表面深度差 $\delta(u) = d_t(u) - d_M(u)$，再将其拆成平移偏移 $b$ 与去偏移后的 90 分位轮廓误差 $e_{\text{profile}}$：

$$b = \operatorname{median}_{u \in \Omega} \delta(u), \qquad e_{\text{profile}} = Q_{0.9}\!\left(\{|\delta(u) - b| : u \in \Omega\}\right)$$

当 $b$ 很小而 $e_{\text{profile}}$ 很大（例如文中示例里把手 $b = 0.64\text{ mm}$ 但 $e_{\text{profile}} = 3.41\text{ mm}$），智能体就知道问题在把手截面轮廓而非安装位置；反之若 $b$ 大而 $e_{\text{profile}}$ 小，则只需直接平移该部件坐标。

**4. 视觉反馈：跨关节位姿检验结构完整性、外观与运动间隙**

几何复核只比对静态参考位姿下的表面重合度，无法判断资产“看起来像不像”或“动起来会不会穿模”。视觉反馈模块允许智能体自选视角和关节状态（默认位姿或指定运动端点），同时渲染带原生 PBR 材质的外观图和按刚体部件着色的分色图。智能体把这些渲染图与参考图像或文本描述对照，集中排查三类几何指标抓不到的问题：参考图中可见但扫描缺失的部件遗漏、不合理的装配关系与外观材质错误，以及只有在开门、拉抽屉等运动过程中才暴露的穿插干涉与间隙不足。在没有源网格的纯生成场景下，视觉反馈则成为闭环修正的主要依据。

### 一个完整示例
以附录 G.6 中真机实验使用的扫描烤面包机为例：手机 LiDAR 扫描的源网格尺寸为 $0.1435 \times 0.2527 \times 0.1682\text{ m}$。源几何分析先在 $112 \times 192 \times 128$ 细网格（步长 $1.3\text{ mm}$）采样，并压缩为沿 Z 轴的 $20 \times 32 \times 24$ 字符切片栈——底层切片勾勒出机身外壳，顶层切片暴露出两个吐司槽的边界轮廓，而槽内与机壳内部全部标为 `.`（未知）。智能体结合参考图像确定需要建出可下压的滑槽拨杆、旋钮和外壳，用 CadQuery/SDF 写出 `model.py` 并编译出候选资产。随后迭代几何复核比对拨杆和把手区域，一旦发现某侧深度偏移 $b$ 偏大就调整安装坐标，若 $e_{\text{profile}}$ 偏大则修改轮廓曲线；最后视觉反馈渲染压杆下压和旋钮旋转后的多视角图像确认无穿模，导出带 PhysX 摩擦与限位参数的 USD 资产直接用于 Isaac Sim 采集演示。

## 实验关键数据

### 主实验
实验在两个基准上评测几何重建与关节恢复：包含 60 个智能体生成资产与 40 个 Hunyuan3D 2.1 / 真实扫描对象的 **USDCraft-bench**（48 类），以及包含 243 个人工建模铰接物体的 **Lightwheel**（14 类）。核心指标包括部件匹配 F1、静态与全关节运动端点下的 gIoU / mIoU / 部件 Chamfer 距离（PC）/ 整物 Chamfer 距离（OC），以及关节轴角度误差（AE，单位度）和旋转轴线位置误差（LE）。

表 1：USDCraft-bench 重建主结果对比（USDCraft–Astra 为 3 次运行均值；ArtLLM† 仅统计 72/100 个 P3-SAM 未失败样本）：

| 方法 | F1(%) ↑ | 静态 gIoU ↑ | 静态 PC ↓ | 静态 mIoU ↑ | 运动 gIoU ↑ | 运动 PC ↓ | OC ↓ | AE(°) ↓ | LE ↓ |
|---|---|---|---|---|---|---|---|---|---|
| ArtLLM† | 19.337 | 0.194 | 0.136 | 0.390 | 0.189 | 0.373 | 0.043 | 61.156 | 0.366 |
| SIMART | 35.957 | 0.282 | 0.124 | 0.483 | 0.273 | 0.216 | 0.020 | 46.656 | 0.262 |
| Particulate | 33.366 | 0.300 | 0.127 | 0.499 | 0.289 | 0.212 | 0.021 | 48.280 | 0.244 |
| Articraft–Astra | 64.041 | 0.204 | 0.098 | 0.422 | 0.196 | 0.173 | 0.019 | 15.106 | 0.092 |
| USDCraft–Sol | 79.835 | 0.586 | 0.062 | 0.699 | 0.568 | 0.118 | 0.014 | 9.155 | 0.068 |
| **USDCraft–Astra** | **84.830** | **0.694** | **0.052** | **0.784** | **0.670** | **0.093** | **0.010** | **6.833** | **0.044** |

表 2：Lightwheel 基准跨范式对比（+G 表示提供全部 14 类通用的纯文本关节惯例说明，不含类别标签或实例标注）：

| 方法 | 输入 | F1(%) ↑ | 静态 gIoU ↑ | 静态 PC ↓ | 静态 mIoU ↑ | 运动 gIoU ↑ | 运动 PC ↓ | OC ↓ | AE(°) ↓ | LE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| PhysX-Anything | 图 | 19.700 | -0.458 | 0.247 | 0.093 | -0.459 | 0.334 | 0.064 | 38.800 | 0.123 |
| URDF-Anything+ | 图 | 35.700 | -0.133 | 0.259 | 0.260 | -0.138 | 0.305 | 0.033 | 50.400 | 0.128 |
| Particulate | 网格 | 65.500 | 0.332 | 0.168 | 0.576 | 0.305 | 0.208 | 0.009 | 20.900 | 0.040 |
| Instruct-Particulate (Dataset) | 网格 | 83.400 | 0.583 | 0.091 | **0.724** | 0.542 | 0.108 | **0.004** | 13.900 | 0.018 |
| Articraft–Astra‡ | 图 | 67.037 | -0.091 | 0.109 | 0.264 | -0.097 | 0.141 | 0.012 | 7.657 | 0.042 |
| USDCraft–Astra | 图+网格 | 86.983 | 0.590 | 0.050 | 0.683 | 0.555 | 0.088 | 0.011 | 10.151 | **0.009** |
| **USDCraft–Astra +G** | 图+网格 | **89.765** | **0.631** | **0.047** | 0.708 | **0.595** | **0.088** | 0.010 | **4.463** | 0.010 |

表 3：真实机器人操作 real-to-sim-to-real 迁移成功率（%，UR7e + Diffusion Policy，每项 20 次仿真与 20 次真机评测）：

| 资产方法 | 输入 | 拉抽屉 (Sim / Real) | 按烤面包机压杆 (Sim / Real) | 旋烤面包机开关 (Sim / Real) |
|---|---|---|---|---|
| Articraft–Sol | 图 | 90% / 20% (↓70) | 90% / 10% (↓80) | 80% / 20% (↓60) |
| Particulate | 网格 | 0% / 0% | 50% / 10% (↓40) | 0% / 0% |
| Mini Workflow–Astra | 图+网格 | 100% / 0% (↓100) | 90% / 60% (↓30) | 85% / 70% (↓15) |
| USDCraft–Sol | 图+网格 | 95% / 85% (↓10) | 80% / 75% (↓5) | 85% / 80% (↓5) |
| **USDCraft–Astra** | 图+网格 | **100% / 90% (↓10)** | **90% / 85% (↓5)** | **85% / 85% (↓0)** |

### 消融实验
在 USDCraft-bench 上使用 Astra/low 进行了独立组件移除（表 7）与从 Mini Workflow 逐步累加（表 6）的双向消融：

| 配置 | F1(%) ↑ | 静态 gIoU ↑ | 静态 mIoU ↑ | 运动 gIoU ↑ | AE(°) ↓ | LE ↓ | 说明 |
|---|---|---|---|---|---|---|---|
| **USDCraft（完整模型）** | **84.830** | **0.694** | 0.784 | 0.670 | **6.833** | **0.044** | 完整框架 |
| w/o 源几何分析 | 81.975 | 0.616 | 0.717 | 0.596 | 10.226 | 0.064 | 掉点最大，缺少初始规划测量锚点 |
| w/o 迭代几何复核 | 82.936 | 0.676 | 0.769 | 0.652 | 7.748 | 0.054 | 几何重合度与关节定位明显退化 |
| w/o 视觉反馈 | 83.589 | 0.694 | **0.785** | **0.673** | 7.565 | 0.046 | 静态表面指标不变，但部件与关节精度下降 |
| + 独立观察智能体 | 82.556 | 0.664 | 0.765 | 0.640 | 7.849 | 0.055 | 仅看图的部件清单反而误导建模闭环 |
| Mini Workflow（通用基线） | 74.480 | 0.512 | 0.646 | 0.495 | 21.141 | 0.117 | 无专用建模框架与工具支持 |

### 关键发现
- **框架工具链的影响大于底座模型强弱**：在同为图+网格输入下，较弱底座上的 USDCraft–Sol（F1 79.835%，AE 9.155°）在全部 9 项指标上都超过更强底座上的通用基线 Mini Workflow–Astra（F1 74.480%，AE 21.141°）；同时该框架无需修改即可迁移到 Claude Opus 5（F1 82.014%，LE 0.035）和 Gemini 3.8 Flash（F1 80.940%）。
- **各模块分工清晰**：从 Mini Workflow 出发，引入专用编写工具链（Authoring harness）带来最大单步增益（AE 从 21.141° 降至 9.201°）；在完整系统中，移除源几何分析造成的退化最严重，因为后期复核无法替代初始建模时的度量锚点；视觉反馈几乎不影响静态表面重合度，却能抓住缺失部件和不合理运动，提升 F1 和关节准确度。
- **度量锚定决定真机迁移成败**：纯图像生成的 Articraft 虽然仿真成功率高达 80%–90%，但真机暴跌 60–80 个百分点；Mini Workflow–Astra 在拉抽屉任务上因把手错位触发危险碰撞而真机归零；USDCraft 三个任务的 sim-to-real 落差均不超过 10 个百分点，且单资产成本约 0.85 美元、耗时约 4.2 分钟（Astra）。
- **无网格纯生成同样领先**：在 50 文本 + 50 图像条件的生成评测中，USDCraft–Astra 在 5 个维度均高于 Articraft–Sol 与 Procedura–Sol，且平均耗时仅 5.6 分钟（Articraft 12.0 分钟，Procedura 58.8 分钟）；作者据此构建了覆盖 500+ 类别的 10,000 资产库 USDCraft-10k。

## 亮点与洞察
- **用“已观测表面 vs 未知空间”的三值直觉重构 3D 证据表示**：不强求把扫描网格补全成闭水体，而是把未采样体素显式标为未知，并让复核阶段的 $\mathcal{D}_t^-$ 与 $\mathcal{D}_t^+$ 承担不对称角色。这既阻止了扫描破洞误导模型，又保留了智能体借助图像先验补全内部结构的自由度。
- **把局部深度误差拆解为平移 $b$ 与轮廓 $e_{\text{profile}}$**：体素 IoU 或 Chamfer 距离只能告诉模型“差多少”，却无法指导代码怎么改；用中位数偏移和 90 分位去偏残差直接对应到“挪位置”和“改形状”两类编辑动作，非常契合程序化代码修订的工作流。
- **单智能体闭环优于拆分观察智能体**：消融证明额外引入只看图像的独立观察智能体会让所有 9 项指标齐跌，说明图像语义理解必须和三维局部度量查询在同一个上下文里交叉验证，避免早期错判锁定后续建构。
- **直接面向物理引擎原生参数编写**：跳过通用的 URDF/抽象物理属性预测再转换的环节，直接按 PhysX 术语编写静/动干摩擦、粘性阻尼和被动驱动，配合仿真失败经验沉淀的指南，大幅降低了实机可用的门槛。

## 局限与展望
- **细密网状与线框结构重建困难**：正如作者在附录 F 中展示的购物车铁丝网或球拍网线，密集排布的细长杆件超出轴向切片和常规参数化脚本的局部表达精度，虽然整体轮廓正确，但局部网格间距与连接关系仍有明显偏差。
- **柔性体与变形动力学尚未闭环**：目前对电源线、伞面等柔性构件仅支持注释与静止几何建模，刚柔耦合与形变接触动力学尚未在 Isaac Sim 中验证。
- **重建仍属测试时迭代，非实时管线**：即使采用最快的 Astra 底座，单个资产仍需约 4.2 分钟、16.7 轮交互与约 560K 输入 token（Claude 甚至需要 27.5 分钟和 4.51 美元），难以满足在线实时重建需求；此外在 Lightwheel 上整物表面贴合度（OC）仍略逊于直接切分原网格的 Instruct-Particulate。
- **改进方向**：可将细密重复结构封装为更高层的参数化原语（如规则网格/编织阵列 API），并结合稀疏关键点或可微几何优化在编译后做亚毫米级参数精修，减少 LLM 反复试错的轮次。

## 相关工作与启发
- **vs Particulate / Instruct-Particulate**：这类前馈网格分割方法直接沿用输入网格表面，因此在干净人工网格上整物 Chamfer 距离极低（Lightwheel OC 0.004），但无法拆开粘连部件或补全缺失内腔；USDCraft 选择完全程序化重建，牺牲极少量表面贴合度换取结构完整、可编辑与跨类别泛化，在残缺网格和真机操作中优势明显。
- **vs Articraft / Procedura**：同属 LLM 智能体程序化建模路线，但 Articraft 和 Procedura 面向纯生成、缺少源网格度量锚定，导致重建时尺寸和关节位置漂移严重（真机迁移暴跌 60–80%）；此外 Procedura 分部件独立调用智能体导致耗时随部件数激增（58.8 分钟），USDCraft 以单程序 + 几何锚定复核同时兼顾了精度与效率。
- **vs Real2Code / ArtLLM / SIMART**：这些方法依赖专门训练的 3D/多模态模型预测代码或稀疏 3D token，扩展到新物体机制需重新收集标注数据；USDCraft 证明只要把几何观测和误差归因设计成 LLM 友好的度量文本接口，零任务微调的通用大模型配合测试时迭代即可超越专用训练模型。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将残缺网格重建转化为带“已知/未知”区分和偏移-轮廓解耦反馈的程序化建模，思路清晰且切中 real-to-sim 痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖双基准（含排除自身来源与参考系评测）、跨模型家族迁移、双向消融、纯生成评测与真机操作闭环，证据扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机到方法层层递进，公式克制精准，附录完整公开了切片编码样例、提示词框架与失败案例。
- 价值: ⭐⭐⭐⭐⭐ 直接打通手机扫描到 Isaac Sim 可仿真资产的最后一公里，对具身智能数据合成与 real-to-sim-to-real 迁移具有很强实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer](../../NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)
- [\[ICLR 2027\] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)

</div>

<!-- RELATED:END -->
