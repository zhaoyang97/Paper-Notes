---
title: >-
  [论文解读] CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation
description: >-
  [ICLR 2027][3D生成与编辑][CAD程序生成] 本文提出面向多模态 CAD 程序生成的统一评测基准 CADBench，涵盖 6 个来源家族、18,000 个复杂度分层与多样性采样样本、5 种洁净/扰动 2D 与 3D 输入模态及 6 项互补指标，并在 11 个专用与通用模型上生成超 140 万份 CAD 程序，系统揭示了复杂度退化、模态偏移脆弱性与指标排序分歧三大核心失败模式。
tags:
  - "ICLR 2027"
  - "3D生成与编辑"
  - "CAD程序生成"
  - "多模态基准"
  - "B-rep复杂度分层"
  - "模态偏移鲁棒性"
  - "几何保真度评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation

**会议**: ICLR 2027  
**arXiv**: [2605.10873](https://arxiv.org/abs/2605.10873)  
**OpenReview**: [https://openreview.net/forum?id=sl18wlwHr6](https://openreview.net/forum?id=sl18wlwHr6)  
**代码**: [https://github.com/anniedoris/CADBench](https://github.com/anniedoris/CADBench)  
**领域**: 3D生成与编辑  
**关键词**: CAD程序生成, 多模态基准, B-rep复杂度分层, 模态偏移鲁棒性, 几何保真度评测  
**网页版**: [https://papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/](https://papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/)  

## 一句话总结
本文提出面向多模态 CAD 程序生成的统一评测基准 CADBench，涵盖 6 个来源家族、18,000 个复杂度分层与多样性采样样本、5 种洁净/扰动 2D 与 3D 输入模态及 6 项互补指标，并在 11 个专用与通用模型上生成超 140 万份 CAD 程序，系统揭示了复杂度退化、模态偏移脆弱性与指标排序分歧三大核心失败模式。

## 研究背景与动机
计算机辅助设计（CAD）通过参数化、可编辑的程序编码实体几何，是工程设计与制造流程的基础，但手工构建复杂零件（如航空航天部件）往往耗时数周。近年来，从图像或 3D 观测直接生成可执行 CAD 程序（如 CadQuery 脚本或特征树）成为 AI 辅助设计的热点，涌现出 CADFit、CADEvolve、CAD-Recode、Cadrille、CAD-Coder 等专用模型，以及直接编写 CAD 代码的通用视觉语言模型（VLM）。

然而，该领域的评测体系严重滞后且高度碎片化。现有工作大多在 DeepCAD、Fusion 360 Gallery 或 MCB 等单一数据集测试集上独立评测，不仅操作词表受限于草图拉伸（sketch-and-extrude）或固定机械类别，还缺乏对几何复杂度和形状多样性的显式控制，导致模型在简单、冗余样本上被高估。同时，已有评测主要使用理想化的洁净网格、点云或灰度渲染图，很少考察噪声网格、真实感渲染或视角布局变化等下游常见偏移；在指标层面，不同论文采用的点云采样数与几何对齐方式各不相同（如包围盒角点/质心对齐与连续 Procrustes 对齐混用），且仅依赖 IoU 或 Chamfer Distance 单一维度，难以同时衡量体素重叠、表面细节、代码可执行性与程序简洁度。

随着 DINOv3 等跨模态视觉表征可用于统一刻画多格式 3D 资产（STEP/STL/GLB/OBJ）的几何多样性，以及连续 Procrustes 惯性主轴对齐和公开多源 CAD 语料（DeepCAD、Fusion 360、ABC、MCB、Objaverse）的成熟，构建一个无需第三方机构许可、可完全复现的诊断型多模态 CAD 基准成为可能。**核心 idea：通过六大跨源家族构建、基于 B-rep 面数与 DINOv3 聚类的复杂度—多样性双控采样、洁净与偏移五模态输入构造以及连续 Procrustes 对齐下的三维六指标评测套件，打造兼顾排行榜与故障诊断能力的统一 CAD 程序生成基准 CADBench。**

## 方法详解

### 整体框架
CADBench 是一套端到端的数据筛选、多模态输入合成与统一评测管线：输入来自 DeepCAD、Fusion 360、ABC、MCB 和 Objaverse 五个公开数据源的原始 3D/CAD 资产，先经单实体过滤、伪 STEP 剔除与水密修复形成 6 个评测家族，再通过 B-rep 面数分层与 DINOv3 嵌入聚类采样得到总计 18,000 个代表样本；随后为每个样本合成 3 种 2D 图像模态和 2 种 3D 网格模态，统一送入待测模型生成可执行 CAD 程序，最后在 CAD 内核执行并经连续 Procrustes 对齐后，从几何保真度、可执行性与程序紧凑性三个维度输出 6 项核心指标。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["五大公开 3D/CAD 数据源<br/>DeepCAD / Fusion 360 / ABC / MCB / Objaverse"] --> B["六大跨源基准家族构建<br/>单实体过滤 / 伪STEP剔除 / 水密修复"]
    B --> C["复杂度分层与多样性采样<br/>B-rep面数分层 + DINOv3 8视角聚类"]
    C --> D["五模态洁净与偏移输入合成<br/>SV/MV/PBR图像 + 洁净/噪声网格"]
    D --> E["待测模型推理<br/>网格条件模型 / 图像条件VLM与专用模型"]
    E --> F["三维六指标统一评测套件<br/>Procrustes对齐 → IoU/SIoU/CD + VSR + Token/Op"]
```

### 关键设计

**1. 六大跨源基准家族构建：打通简单草图拉伸、全操作 CAD 与真实世界几何**

现有评测过度集中于单一来源且仅覆盖草图拉伸操作，无法区分模型在标准零件、复杂特征操作与分布外几何上的能力边界。CADBench 将五大公开数据源清洗并组织为 6 个互补家族（每族 3,000 样本，共 18,000 样本）：CAD-Base (B) 源自 DeepCAD 测试集（经去重与单实体过滤留 6,210 份），CAD-Fusion (F) 结合 Fusion 360 重建与分割数据集（单实体过滤留 37,184 份），二者延续与既有工作的可比性；CAD-Extrude (E) 与 CAD-All-Ops (A) 源自百万级 ABC 数据集，管线先剔除多体装配、零散曲面、含 `TRIANGULATED_FACE` 的伪 STEP 封装以及文本/图像草图实体，再按原始 FeatureScript 操作历史拆分为纯草图拉伸池（约 126K）与包含倒角、圆角、旋转、放样、扫掠及内外螺纹等丰富特征的全操作池（约 62K）；CAD-Mechanical (M) 取自 MCB 机械零件测试集（修复水密、去重留 7,106 份，最终覆盖 67/68 个机械类别）；CAD-Organic (O) 则从 Objaverse 中筛选家具、科技、建筑、车辆、电子五大类（226,865 份）并经 PyMeshLab 闭合流形修复与单实体过滤留 20,148 份。作者特意排除需要独立机构数据协议的 CC3D，以确保基准完全可复现。

**2. 复杂度分层与多样性采样：消除简单样本与冗余几何带来的性能虚高**

若直接随机抽样，测试集会被大量简单或外观雷同的几何体主导，难以暴露模型在高难度场景下的崩溃。针对提供真实解析曲面的 STEP 家族（B、F、E、A），CADBench 以 B-rep 面数作为几何复杂度代理指标（既有研究表明其与工程师主观建模难度强相关），先在面数对数区间三等分，再针对右偏分布迭代微调阈值，确保低（L）、中（M）、高（H）每层候选池不少于 1,000 个样本；对于仅有网格真值的 M 和 O 家族，由于三角面片数反映的是细分密度而非语义复杂度，故不做面数分层。

为提升几何多样性，所有物体均用 pythonOCC 渲染 8 个等轴测灰度视角，输入 `dinov3-vitb16-pretrain-lvd1689m` 提取 768 维视觉特征并取均值，得到跨 STEP/STL/GLB/OBJ 统一的物体嵌入。随后在 B/F/E/A 的每个复杂度层内执行 $k=1{,}000$ 的 $k$-means 聚类（在 M/O 整池内执行 $k=3{,}000$），取距每个质心最近的样本作为代表。这一双控管线使 CADBench 的平均面数达到 117.62（DeepCAD 为 12.94，Omni-CAD 为 25.97），平均两两余弦相似度降至 0.417–0.428（低于 DeepCAD 的 0.533 和 Omni-CAD 的 0.483），显著提升了复杂度跨度与形状多样性。

**3. 五模态洁净与偏移输入合成：系统刻画下游真实场景的输入脆弱性**

现有基准多停留在理想化渲染或精确网格上，无法衡量模型在扫描噪声、材质光照变化或视角组合切换时的鲁棒性。CADBench 为每个样本统一生成 5 种标准化输入：3D 侧先将 STEP（经 CadQuery 默认细分）或 OBJ/GLB（经 trimesh）统一导出为居中并归一化至 $[-1,1]^3$ 的洁净 STL 网格，再经 PyMeshLab 各向同性重网格化、注入顶点高斯噪声（$\sigma=0.005$）与拉普拉斯平滑构造噪声网格；2D 侧使用 PyVista 配合中性哑光材质（`#BFBEBA`）和 50 盏抖动柔光箱光源渲染 $1200\times 1200$ 的单视角等轴测灰度图（SV），并将四个不同等轴测视角拼接为多视角灰度图（MV），同时用 Pyrender 生成基于物理渲染的真实感图像（PBR），随机采样 RGB 颜色、金属度与粗糙度（$U(0.05,0.95)$）、沥青/草地/砖块/混凝土等真实地面纹理与三点布光，并在 $60^\circ$ 透视视场下按包围球直径自适应调距避免裁切。所有图像条件模型均直接评测于这组统一渲染，不针对特定模型定制训练期专属视图格式。

**4. 三维六指标统一评测套件：对齐口径并捕捉几何、可执行性与紧凑性权衡**

跨论文比较长期受困于对齐策略不统一与指标单一。在计算任何几何指标前，CADBench 先对生成实体 $\Omega_g$ 施加基于连续 Procrustes 分析的仿射对齐：平移质心、按惯性矩阵迹与体积比 $\sqrt{\operatorname{tr}(\mathbf{I})/(2\mathrm{Vol})}$ 缩放，并在 $SO(3)$ 中穷举主轴对齐的 4 种合法旋转以选取体素 IoU 最大的最优旋转 $\mathbf{R}^\star$；同时将真值网格最长边缩放到 1.0 以保持 Chamfer Distance 与既有文献可比。

在统一对齐之上，基准从三个维度定义 6 项核心指标：一是**几何保真度**，联合报告体素重叠度 Volumetric IoU（捕捉全局体积一致）、对称 Chamfer Distance（CD，捕捉局部点云误差）以及双向阈值表面覆盖率 Surface IoU（SIoU）：

$$\text{SIoU}=\frac{1}{2}\left(\frac{1}{|\hat{P}|}\sum_{x\in\hat{P}}\mathbb{I}\!\left[\min_{y\in P}\|x-y\|_{2}<\tau\right]+\frac{1}{|P|}\sum_{y\in P}\mathbb{I}\!\left[\min_{x\in\hat{P}}\|x-y\|_{2}<\tau\right]\right)$$

其中距离阈值 $\tau$ 设为目标包围盒对角线的 $1\%$，能敏锐暴露“体积对但丢失齿槽/孔洞等表面细节”或“表面贴近但壁厚错误”的互补失败模式；各分片报告中，执行失败记为 0 参与中位数 IoU 与 SIoU 统计，中位数 CD 则仅在成功执行样本上统计。二是**可执行性**，以 Valid Shape Rate（$\text{VSR}=1-\text{IR}$）衡量代码能在 CAD 内核无语法/建模错误地生成合法实体的比例。三是**程序紧凑性**，统计生成代码的 Token Count 与 CAD Operation Count，刻画模型是否通过冗余堆砌操作换取几何逼近。总榜按各分片样本数加权平均汇总。

## 实验关键数据

作者共评测 11 个模型（4 个网格条件专用模型：CADFit、CAD-Recode、CADEvolve、Cadrille；6 个通用 VLM：Claude Opus 4.7、Gemini 3.1 Pro、GPT-5.4、Kimi K2.6、Qwen 3.5 27B/9B；1 个图像条件 CAD 专用模型：CAD-Coder），总计生成超 140 万份 CAD 程序。除确定性的 CADFit 与 CAD-Coder 外，其余模型均跑 3 次独立实验取均值与标准差；通用 VLM 采用固定 CadQuery 生成提示词、关闭思维链（如 Qwen 3.5 / Kimi K2.6）与最大 4096 tokens。

### 主实验

表 1 汇总了理想输入条件（网格模型用洁净网格，图像模型用单视角灰度渲染 SV）下的 CADBench 全量加权汇总结果（源自原文 Table 2 与 Appendix C.1.2 Table 8）：

| 模型 | 输入类型 | IoU ↑ | SIoU ↑ | CD ↓ | VSR ↑ | Token Count | Op Count | 中位耗时 (s) |
|------|----------|-------|--------|------|-------|-------------|----------|--------------|
| CADFit | Clean Mesh | **0.859** | **0.679** | **0.038** | **0.981** | 552 | 42 | 291.8 |
| CADEvolve | Clean Mesh | 0.707 | 0.498 | 0.062 | 0.967 | 284 | 22 | 0.063 |
| Cadrille | Clean Mesh | 0.687 | 0.517 | 0.056 | 0.939 | 220 | 23 | 3.070 |
| CAD-Recode | Clean Mesh | 0.673 | 0.503 | 0.056 | 0.912 | 236 | 25 | 1.751 |
| Claude Opus 4.7 | SV Image | 0.412 | 0.108 | 0.101 | 0.798 | 186 | 14 | 5.743 |
| Gemini 3.1 Pro | SV Image | 0.382 | 0.106 | 0.087 | 0.729 | 182 | 13 | 21.264 |
| CAD-Coder | SV Image | 0.354 | 0.115 | 0.157 | 0.950* | 364 | 43 | 64.847 |
| Kimi K2.6 | SV Image | 0.224 | 0.042 | 0.111 | 0.616 | 219 | 18 | 17.620 |
| GPT-5.4 | SV Image | 0.158 | 0.029 | 0.109 | 0.513 | 216 | 15 | 6.006 |
| Qwen 3.5 27B | SV Image | 0.015 | 0.002 | 0.176 | 0.335 | 151 | 12 | 42.429 |
| Qwen 3.5 9B | SV Image | 0.000 | 0.000 | 0.195 | 0.099 | 141 | 13 | 19.067 |

（注：CAD-Coder 的汇总 VSR 在正文 Table 2 记为 `0.950`，在附录 Table 6 记为 `0.946`。）

### 消融实验

下表整合了模态偏移鲁棒性测试（原文 Appendix C.3 Table 10–13）与多样性采样消融（Table 9），展示输入退化、跨模态切换与 DINOv3 采样的量化影响：

| 测试维度 / 模型 | 基准条件 IoU | 偏移/对比条件 IoU | $\Delta$ IoU | 基准 VSR → 偏移 VSR | 说明 |
|----------------|--------------|-------------------|--------------|---------------------|------|
| **网格加噪**: CADFit | 0.859 | 0.808 | -0.051 | 0.981 → 0.998 | 混合优化抗噪最强 |
| **网格加噪**: Cadrille | 0.687 | 0.579 | -0.108 | 0.939 → 0.914 | 中度几何退化 |
| **网格加噪**: CAD-Recode | 0.673 | 0.511 | -0.162 | 0.912 → 0.868 | 点云编码受扰动明显 |
| **网格加噪**: CADEvolve | 0.707 | 0.130 | **-0.577** | 0.967 → 0.991 | 内部先渲染多视图导致噪声放大 |
| **图像偏移**: Claude Opus 4.7 | 0.412 (SV) | 0.409 (PBR) / 0.418 (MV) | -0.003 / +0.006 | 0.798 → 0.821 / 0.797 | 通用 VLM 对风格与视角最稳健 |
| **图像偏移**: Gemini 3.1 Pro | 0.382 (SV) | 0.388 (PBR) / 0.374 (MV) | +0.006 / -0.008 | 0.729 → 0.759 / 0.740 | 跨图像模态波动极小 |
| **图像偏移**: CAD-Coder | 0.354 (SV) | 0.265 (PBR) / 0.159 (MV) | -0.089 / **-0.195** | 0.946 → 0.948 / 0.903 | 视图排版变化比真实感材质更致命 |
| **跨模态切换**: Cadrille (Mesh→SV) | 0.687 | 0.039 | **-0.648** | 0.939 → 0.788 | 统一 SV 渲染偏离其训练视图格式 |
| **跨模态切换**: CADEvolve (Mesh→SV) | 0.707 | 0.097 | **-0.610** | 0.967 → 0.960 | 虽支持图像输入但格式极度脆弱 |
| **多样性采样**: CADEvolve (Extrude-M) | 0.618 (随机) | 0.548 (DINOv3) | **-11.33%** | — | 同面数区间内多样性采样显著增难 |

### 关键发现
- **网格专用模型大幅领先，但速度与紧凑性存在明显权衡**：在洁净输入下，CADFit 以 0.859 IoU、0.679 SIoU、0.038 CD 和 0.981 VSR 全面领跑，但中位推理耗时高达 291.8 秒（均值 453.1 秒），且生成程序最长（552 tokens、42 ops）；相比之下，CADEvolve 中位耗时仅 0.063 秒，IoU 达 0.707，而所有图像条件模型在单视角下最高 IoU 仅 0.412（Claude Opus 4.7），SIoU 普遍低于 0.12，距离可靠重建仍有巨大鸿沟。
- **几何复杂度升高引发系统性退化，且操作词表扩展打破单调性**：在纯草图拉伸家族（B、E）上，随分片中位面数增加，几乎所有模型的 IoU 都显著下滑，并在 Extrude 中高复杂度处出现饱和；例如 CAD-Recode 在 Base-Low 上 IoU 达 0.963，但在 Extrude-Medium 跌至 0.424。而在引入 F 与 A（全操作）家族后，面数与 IoU 不再严格单调，说明操作类型多样性带来了面数之外的独立难度。
- **专用模型脆弱 vs 通用 VLM 鲁棒的清晰权衡**：网格加噪使 CADEvolve 的 IoU 暴跌 0.577（尽管 VSR 反升至 0.991，说明输出合法但形状完全偏离），原因在于其先将输入网格渲染为多视图再生成代码，几何扰动经渲染被二次放大；同理，Cadrille 与 CADEvolve 切到 CADBench 统一单视角图像后 IoU 跌至 0.039 和 0.097，CAD-Coder 在多视图下也暴跌 0.195。反观 Claude Opus 4.7 与 Gemini 3.1 Pro 在 SV、PBR、MV 间 IoU 波动不足 0.01，显示出远强于专用模型的分布外鲁棒性。
- **通用代码能力不等于 CAD 可执行性，且开源 VLM 并非全面落后**：Qwen 3.5 9B/27B 的 VSR 分别只有 0.099 和 0.335，导致中位 IoU 近乎为 0；而开源权重模型 Kimi K2.6（IoU 0.224、SIoU 0.042、VSR 0.616）在两项几何保真度指标及可执行率上均反超闭源的 GPT-5.4（IoU 0.158、SIoU 0.029、VSR 0.513）。
- **几何指标确有互补性而非冗余**：在约 100 万份语法合法的生成程序上计算样本级 Spearman 秩相关，IoU 与 SIoU 仅呈中等相关（$\rho=0.57$），CD 与 IoU、SIoU 的相关性分别为 $\rho=-0.73$ 与 $\rho=-0.87$。榜单排序亦随之变化：图像条件模型中 Claude Opus 4.7 的 IoU 最高（0.412），Gemini 3.1 Pro 的 CD 最低（0.087），CAD-Coder 的 SIoU（0.115）与 VSR（0.950）最高。

## 亮点与洞察
- **以 DINOv3 8 视角嵌入统一跨格式 3D 多样性采样**：将 STEP、STL、GLB、OBJ 全部映射到统一的 8 视角灰度渲染再用 DINOv3 提取 768 维特征做聚类，避开了跨数据格式 3D 表征不兼容的难题。消融证实仅替换采样策略就在 Extrude-Medium 上使 CADEvolve 掉点 11.33%，这一“视觉嵌入 + $k$-means 质心近邻采样”范式可直接迁移到 3D 资产生成与具身物体评测集的去冗余构建中。
- **揭示“复合模态偏移”与“高 VSR 低几何保真”的隐蔽失效**：论文指出 CADEvolve 在噪声网格上出现 VSR 达 0.991 却 IoU 暴跌 0.577 的现象，并将其归因于“噪声网格 → 内部渲染 → 视觉编码”的误差放大链条。这一洞察对所有依赖中间渲染代理的 3D-to-Code 或多模态重建管线都具有直接警示意义。
- **引入连续 Procrustes 惯性主轴对齐与 SIoU 表面覆盖指标**：相比传统包围盒质心对齐，基于惯性矩阵和 $SO(3)$ 穷举的对齐解决了通用 VLM 自由选择建模坐标系导致的误判；配合 1% 对角线阈值的 SIoU，能够精准区分“大体块正确但丢细节”与“表面贴合但壁厚错误”，为 CAD 乃至通用 3D 重建评测提供了更可靠的度量工具。

## 局限与展望
- **“可编辑 CAD 程序”仅定义为可执行实体，未评测设计意图与参数约束**：作者坦承，由于部分来源家族（如 MCB、Objaverse）缺少人工特征树真值，CADBench 只检验生成代码能否执行出合法几何及代码长短，无法衡量操作级等价性、草图几何约束、参数化合理性或是否贴合工程师真实建模意图。
- **通用 VLM 仅评测单轮零样本直出，未覆盖智能体自修正闭环**：所有 VLM 均在固定提示词、无思维链（部分模型）、无执行反馈与视觉渲染回环的设定下评测，低估了结合 CAD 内核报错修复与多轮渲染对比的 Agentic CAD 系统上限。
- **B-rep 面数代理存在结构性偏差**：高面数分片容易被孔洞阵列等重复局部特征主导，且在引入全操作家族后，面数与难度的单调性减弱；未来需要结合特征操作类型、拓扑复杂度与设计约束度构建更细粒度的难度指标。
- **缺少真实传感器扫描与实拍照片子集**：尽管基准构造了高斯加噪网格与 PBR 渲染来模拟真实偏移，且因许可协议排除了 CC3D，但仍缺乏真实工业 3D 扫描点云与真实相机拍摄物体的子集验证。

## 相关工作与启发
- **vs DeepCAD / Fusion 360 Gallery**: 二者是最常用的单源测试集（样本量 8,052 / 1,725，平均面数仅 13 / 16），且局限于草图拉伸操作与理想化单一模态；CADBench 将样本扩展到六大跨源家族 18,000 例（平均面数 118），引入全操作特征与五种洁净/偏移模态，大幅提升了诊断分辨率，但在设计历史与特征树真值覆盖上不如单源人类历史数据集统一。
- **vs Omni-CAD**: Omni-CAD 规模更大（约 27K 测试样本）并包含文本、多视图与退化点云，但其平均面数仍较低（26）、相似度较高（0.483）且未做复杂度分层与多样性采样；CADBench 虽不含文本到 CAD 任务，但在复杂度跨度、DINOv3 去冗余采样以及对 11 个前沿 VLM 与专用模型的横向规模化评测（140 万+程序）上更具系统性与诊断价值。
- **vs CC3D / MCB**: CC3D 专注虚拟扫描到 CAD 但受限独立机构数据协议难以直接复现，MCB 仅含 68 类网格且缺乏原生重建指标；CADBench 在保持完全公开可复现的前提下吸收了 MCB 并补充了水密修复、五模态渲染与六维评测套件。

## 评分
- 新颖性: ⭐⭐⭐⭐ 作为首个同时控制复杂度与多样性、覆盖五模态偏移与六项互补指标的跨源 CAD 程序生成基准，框架设计系统且具针对性。
- 实验充分度: ⭐⭐⭐⭐⭐ 评测 11 个专用与通用前沿模型、生成超 140 万份程序，包含分片细表、推理耗时、跨模态退化与百万样本指标相关性分析，实证极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入清晰，方法与附录细节（筛选流程、渲染参数、公式定义、模型推理配置）完整透明，图表诊断故事性强。
- 价值: ⭐⭐⭐⭐⭐ 统一了碎片化的 CAD 生成评测口径，精准暴露出当前模型在复杂度扩展与模态偏移上的短板，对社区后续方法与 Agentic CAD 研究具有高参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2027\] TraceCAD: Trace-Guided Repair for Agentic CAD Generation](../../AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation.md)
- [\[ICLR 2027\] GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation](gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation.md)
- [\[ICLR 2027\] WorldSculpt: Generating Compositional Worlds from Grounded Videos](worldsculpt_generating_compositional_worlds_from_grounded_videos.md)
- [\[ICLR 2027\] Procedura: Agentic 3D Modeling with Procedural Control](procedura_agentic_3d_modeling_with_procedural_control.md)
- [\[NeurIPS 2026\] MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation](../../NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation.md)

</div>

<!-- RELATED:END -->
