---
title: >-
  [论文解读] LD-RSVIS: A Large-Scale and Diverse Benchmark for Referring Surgical Video Instrument Segmentation
description: >-
  [ICLR 2027][医学图像][指代手术视频器械分割] 针对现有指代手术视频器械分割（RSVIS）基准规模小且仅支持单目标指代的问题，本文构建了包含 3,536 段视频、109 万帧并覆盖无目标/单目标/多目标三种指代场景的大规模基准 LD-RSVIS，并提出基于 SAM 2 的两阶段基线 Cascade-RSVIS，在 LD-RSVIS 测试集上取得 37.4% 的 $\mathcal{J}\&\mathcal{F}$，领先次优方法 FlowRVS 4.3 个百分点。
tags:
  - "ICLR 2027"
  - "医学图像"
  - "指代手术视频器械分割"
  - "手术视频基准数据集"
  - "多目标与无目标指代"
  - "SAM 2"
  - "级联上下文挖掘"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LD-RSVIS: A Large-Scale and Diverse Benchmark for Referring Surgical Video Instrument Segmentation

**会议**: ICLR 2027  
**arXiv**: [2609.23067](https://arxiv.org/abs/2609.23067)  
**OpenReview**: [https://openreview.net/forum?id=KCPl6bitBT](https://openreview.net/forum?id=KCPl6bitBT)  
**领域**: 医学图像  
**关键词**: 指代手术视频器械分割, 手术视频基准数据集, 多目标与无目标指代, SAM 2, 级联上下文挖掘  
**网页版**: [https://papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/](https://papernotes.org/ICLR2027/medical_imaging/ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/)  

## 一句话总结
针对现有指代手术视频器械分割（RSVIS）基准规模小且仅支持单目标指代的问题，本文构建了包含 3,536 段视频、109 万帧并覆盖无目标/单目标/多目标三种指代场景的大规模基准 LD-RSVIS，并提出基于 SAM 2 的两阶段基线 Cascade-RSVIS，在 LD-RSVIS 测试集上取得 37.4% 的 $\mathcal{J}\&\mathcal{F}$，领先次优方法 FlowRVS 4.3 个百分点。

## 研究背景与动机
指代手术视频器械分割（Referring Surgical Video Instrument Segmentation, RSVIS）要求模型根据自然语言描述，在手术视频中持续定位并分割出目标器械或其关键部位，是手术机器人交互与智能手术助手的核心感知能力。尽管 EndoVis-RS、Ref-EndoVis、UniPVOS 与 Surg-IMotion 等基准推动了该任务的早期发展，但现有数据集存在两个制约领域演进的瓶颈：一是规模普遍偏小，所有已有基准的视频总数均不足 350 段、测试集不足 100 段，既难以支撑通用分割模型的充分训练，也让评测结果极易受少数视频偏差影响；二是任务设定过于理想化，现有数据集全部仅支持「单目标指代」，强制模型在每段视频中输出且仅输出一个目标。

在真实微创手术中，医生或助手的语言指令往往同时涉及协同操作的多个器械，或者指向当前视野中并未出现的器械；若模型缺乏对多目标和无目标场景的判别能力，就会在目标缺失时错误吸附到外观相似的干扰器械上。另一方面，手术场景中存在大量血污、烟雾、高频遮挡以及同类型器械反复进出视野的现象，仅靠单段文本特征直接去逐帧解码掩码，很难在剧烈的外观变化中稳定辨认目标。随着 15 个涵盖分割、阶段识别、工作流分析与大规模预训练的公开手术视频数据集逐步丰富，以及 SAM 2 在视频记忆追踪上的成熟，构建跨术式、大规模、全指代类型的基准与强基线成为可能。

**核心 idea：一方面通过整合 15 个公开手术视频源并进行多轮人工质检，构建规模扩大 10 倍且首次同时覆盖无目标、单目标与多目标指代的基准 LD-RSVIS；另一方面提出两阶段级联框架 Cascade-RSVIS，先用多线索文本表征在视频中挖掘高置信度的目标外观上下文，再以预测 IoU 加权融合的记忆特征联合文本引导全视频分割。**

## 方法详解

### 整体框架
本文工作由「数据基准构建」与「基线模型设计」两部分组成。在数据侧，LD-RSVIS 从 15 个公开手术视频数据集中筛选并切分出 3,536 段代表性连续片段，经专家撰写涵盖整件器械与语义部件的三类指代文本，并由标注团队与专家组多轮迭代精修出 385 万张时空一致掩码。在模型侧，Cascade-RSVIS 以 SAM 2 的图像编码器（Hiera-B+）、记忆编码器、记忆注意力与掩码解码器为骨架，引入 RoBERTa 编码指代文本，通过「多线索文本表征 → 目标上下文挖掘（TCM）→ 上下文引导分割（CGS）」的两阶段级联流程完成推理：第一阶段用文本直接定位视频中最可靠的目标外观作为记忆上下文（并在目标缺失时提前输出空掩码），第二阶段将该视觉上下文与文本语义共同注入全视频帧特征，完成高精度时空分割。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["LD-RSVIS 基准构建<br/>15源视频筛选 + 三类指代标注"] --> B["多线索文本表征<br/>词特征 + 句特征 + 可学习查询"]
    A --> C["目标上下文挖掘（TCM）<br/>跨模态注入 + 存在性门控 + Top-K 筛选"]
    B --> C
    C -->|最大存在得分 < 0| E["直接输出全空掩码（无目标）"]
    C -->|存在目标：Top-K 帧与掩码| D["上下文引导分割（CGS）<br/>IoU 加权记忆融合 + 时序自注意力解码"]
    B --> D
    D --> F["全视频帧级分割掩码"]
```

### 关键设计

**1. LD-RSVIS 基准构建：打破小规模与单一指代设定的双重瓶颈**

为了避免此前基准仅从分割数据集采样导致的术式单一问题，作者将视频源扩展到 5 类手术视频理解任务共 15 个公开数据集（涵盖分割/检测、阶段与动作识别、工作流分析、任务识别及大规模预训练，如 MultiBypass140、SurgeYoutube、HeiCo、SurgVU、Cholec80 等），统一按 1 fps 采样，最终整理出 3,536 段视频、109 万帧、30 类手术器械与 25 种手术术式，平均视频长度 308 帧。为杜绝数据泄漏，源自同一长手术视频的所有切片被严格互斥地划分至训练集（2,853 段，47,500 条表达）或测试集（683 段，11,166 条表达）。

在标注设计上，LD-RSVIS 借鉴广义指代图像分割（GRES）范式，共构建 58,666 条覆盖整件器械与精细语义部件（如器械尖端）的指代文本，包含 34,744 条单目标（STE）、14,144 条多目标（MTE）与 9,778 条无目标（NTE）表达。标注采用「专家定首帧与文本 → 志愿者补全时空掩码 → 专家逐项审查边界、完整性、时序一致性与身份」的多轮闭环流程，直至全员一致通过；独立外部专家对随机抽取的 50 段视频重标测试显示，新旧掩码的 IoU 达到 0.93，验证了标注的高可靠性。

**2. 多线索文本表征：聚合词级、句级与可学习互补语义**

手术指代文本往往同时包含器械类别、部件名称、空间方位与动作交互等多重线索，单一池化向量容易丢失细粒度约束，而纯词序列又缺乏全局归纳。为此，模型先用 RoBERTa 提取词级特征，并对其平均池化得到全局句级特征；同时引入 $N_q$（设为 3）个可学习查询向量，先通过交叉注意力从词序列中主动检索细粒度互补语义，再经自注意力完成查询间交互。最后将词特征、句级特征与查询特征拼接为统一的多线索文本表征，同时供给 TCM 与 CGS 两个阶段使用，在不显著增加计算开销的前提下显著增强了对长短指代及部件描述的表达能力。

**3. 目标上下文挖掘（TCM）：用高置信度帧提炼判别性外观线索并门控无目标样本**

在手术视频中，单靠文本描述难以在遮挡、运动模糊或同类干扰器械并存的帧中稳定分割目标，但同一视频中通常存在若干视野清晰、易于辨认的帧。TCM 阶段先通过带残差连接的交叉注意力将多线索文本注入每一帧的 Hiera-B+ 视觉特征，再用 SAM 2 掩码解码器逐帧预测初始掩码、预测 IoU 分数与目标存在分数。

随后，TCM 同时承担「无目标门控」与「上下文精选」两项职责：若全视频所有帧的最大目标存在分数小于 0，模型直接判定该文本无对应目标并返回全空掩码序列；否则在存在分数非负的帧中，按预测 IoU 从高到低选出 Top-$K$（$K=3$）帧，将其图像特征、初始掩码与 IoU 分数打包为目标上下文传递给第二阶段。这种显式筛选避免了低质量或漂移帧污染后续记忆库。

**4. 上下文引导分割（CGS）：IoU 加权记忆融合与文本-时序协同解码**

获得 TCM 挖掘的 Top-$K$ 目标上下文后，CGS 先调用 SAM 2 记忆编码器将每条上下文的图像特征与掩码编码为记忆特征，并在这 $K$ 个记忆特征之间执行自注意力以促成跨帧外观互补。与等权平均或纯学习门控不同，CGS 直接利用 TCM 预测的 IoU 分数做 softmax 归一化权重，将多帧记忆聚合为单一融合记忆表征：

$$\tilde{\mathcal{M}}_{\text{CGS}} = \sum_{i \in \mathcal{K}} \omega_i \cdot \bar{\mathcal{M}}_i, \qquad \omega_i = \frac{\exp(s_i^{\text{TCM}})}{\sum_{j \in \mathcal{K}} \exp(s_j^{\text{TCM}})}$$

这种质量感知的加权方式让掩码更准确的参考帧占据主导地位。接着，CGS 通过 SAM 2 的记忆注意力将融合记忆注入全部视频帧特征，再以交叉注意力+残差二次注入多线索文本表征，最后经由帧间自注意力建模时序关联并送入掩码解码器输出最终分割结果。视觉外观记忆与文本语义的双重约束，使模型在多目标并存和器械局部遮挡下仍能保持目标身份一致。

### 损失函数 / 训练策略
Cascade-RSVIS 沿用 SAM 2 的多任务帧级监督（包含 Focal Loss、Dice Loss、IoU Loss 与二值交叉熵损失），对视频全部帧求和分别构成 TCM 损失 $\mathcal{L}_{\text{TCM}}$ 与 CGS 损失 $\mathcal{L}_{\text{CGS}}$。训练采用两阶段分步优化：先在 2 张 NVIDIA A100（40GB）上训练 TCM 18 个 epoch，随后冻结 TCM 参数并训练 CGS 24 个 epoch，总训练耗时约 20 小时。使用 AdamW 优化器，批大小为 2，输入分辨率为 $896\times 896$，预训练参数学习率为 $5\times 10^{-6}$，新增模块学习率为 $1\times 10^{-4}$。模型总参数量为 292M；推理时受显存限制按 $L=8$ 帧切分片段并合并结果，单卡 A100 峰值显存 16 GB，推理速度达 25 fps。

## 实验关键数据

### 主实验
作者在 $\text{LD-RSVIS}_{\text{Tst}}$ 上统一重新训练并评测了 12 个代表性方法（含 3 个专用手术 RSVIS 方法与 9 个通用 RVOS 方法）。评测指标采用区域相似度 $\mathcal{J}$、轮廓精度 $\mathcal{F}$ 及其均值 $\mathcal{J}\&\mathcal{F}$；对于无目标表达（NTE），仅当整段视频输出完全为空时 $\mathcal{J}$ 与 $\mathcal{F}$ 记为 1，否则记为 0。

| 方法 | 类型 / 来源 | Overall $\mathcal{J}$ | Overall $\mathcal{F}$ | Overall $\mathcal{J}\&\mathcal{F}$ | MTE $\mathcal{J}\&\mathcal{F}$ | STE $\mathcal{J}\&\mathcal{F}$ | NTE $\mathcal{J}\&\mathcal{F}$ |
|------|-------------|-----------------------|-----------------------|--------------------------------------|----------------------------------|----------------------------------|----------------------------------|
| VIS-Net | 手术 RSVIS (T-MI'24) | 20.8 | 18.6 | 19.7 | 17.6 | 23.3 | 14.7 |
| ReferFormer | 通用 RVOS (CVPR'22) | 19.0 | 23.6 | 21.3 | 27.6 | 23.7 | 10.3 |
| LMPM | 通用 RVOS (ICCV'23) | 25.5 | 27.3 | 26.4 | 38.2 | 22.4 | 22.7 |
| ReSurgSAM2 | 手术 RSVIS (MICCAI'25) | 27.0 | 29.6 | 28.3 | 31.1 | 28.0 | 26.1 |
| SurgRef | 手术 RSVIS (AAAI'26) | 29.4 | 27.8 | 28.6 | 37.1 | 26.8 | 23.8 |
| DsHmp | 通用 RVOS (CVPR'24) | 24.7 | 33.3 | 29.0 | 37.5 | 26.8 | 25.0 |
| SAMWISE | 通用 RVOS (CVPR'25) | 28.8 | 32.2 | 30.5 | 35.1 | 35.8 | 15.4 |
| ReferDINO | 通用 RVOS (ICCV'25) | 29.2 | 33.6 | 31.4 | 33.8 | 37.3 | 17.3 |
| ReferMo | 通用 RVOS (CVPR'26) | 31.6 | 32.0 | 31.8 | 38.5 | 38.2 | 12.4 |
| FlowRVS | 通用 RVOS (ICLR'26) | 29.8 | 36.4 | 33.1 | 38.7 | 38.8 | 16.2 |
| **Cascade-RSVIS (本文)** | **手术 RSVIS** | **36.1** | **38.7** | **37.4** | **39.8** | **39.6** | **30.6** |

此外，在既有公开基准 EndoVis-RS 与 Ref-EndoVis（器械子集）上，Cascade-RSVIS 同样全面超越 FlowRVS、ReferMo 与 ReSurgSAM2：在 RS17 / RS18 上 mAP 达到 59.8% / 65.3%（领先 FlowRVS +1.7% / +1.3%），在 Ref17 / Ref18 上 $\mathcal{J}\&\mathcal{F}$ 达到 80.6% / 82.6%（领先 FlowRVS +1.4% / +0.8%）。

### 消融实验
在 $\text{LD-RSVIS}_{\text{Tst}}$ 上对 Cascade-RSVIS 各核心组件及超参的消融结果如下：

| 实验维度 | 配置 | $\mathcal{J}$ | $\mathcal{F}$ | $\mathcal{J}\&\mathcal{F}$ | 说明 |
|----------|------|---------------|---------------|------------------------------|------|
| 级联框架 | 仅 TCM | 28.9 | 32.5 | 30.7 | 缺少上下文记忆引导，掉点 6.7% |
| 级联框架 | **TCM + CGS（完整模型）** | **36.1** | **38.7** | **37.4** | 完整两阶段级联 |
| 多线索文本 | 仅词特征 | 33.7 | 36.3 | 35.0 | 基线文本表征 |
| 多线索文本 | 词 + 句特征 | 34.6 | 37.6 | 36.1 | 全局语义带来 +1.1% |
| 多线索文本 | 词 + 查询特征 | 35.2 | 38.0 | 36.6 | 可学习查询带来 +1.6% |
| 多线索文本 | **词 + 句 + 查询（$N_q=3$）** | **36.1** | **38.7** | **37.4** | 三者互补最优（$N_q=1/5/7$ 分别为 36.5/36.9/36.7） |
| 上下文融合 | 等权相加 | 34.8 | 37.2 | 36.0 | 忽视参考帧质量差异 |
| 上下文融合 | 门控融合 | 35.6 | 38.2 | 36.9 | 可学习权重优于等权 |
| 上下文融合 | **IoU 加权相加** | **36.1** | **38.7** | **37.4** | 掩码质量先验最可靠 |
| Top-$K$ 选择 | $K=1$ / **$K=3$** / $K=5$ | 34.9 / **36.1** / 35.9 | 37.5 / **38.7** / 38.3 | 36.2 / **37.4** / 37.1 | $K$ 过小上下文单一，过大引入噪声 |

### 关键发现
- **CGS 记忆引导贡献最大**：去掉 CGS 仅用 TCM 直接分割时，$\mathcal{J}\&\mathcal{F}$ 从 37.4% 骤降至 30.7%（-6.7%），说明在复杂手术视频中，先从视频内部提炼外观上下文再指导全序列分割远比单步文本解码有效。
- **现有 SOTA 在无目标指代（NTE）上严重失效**：强通用 RVOS 方法（如 ReferMo 12.4%、SAMWISE 15.4%、FlowRVS 16.2%）在 NTE 上普遍低于 20%，容易产生假阳性掩码；Cascade-RSVIS 凭借 TCM 的存在性门控在 NTE 上达到 30.6%，领先 FlowRVS 14.4 个百分点，但距离临床可靠仍有巨大提升空间。
- **基准挑战性极高**：即便在 EndoVis-RS / Ref-EndoVis 上已达 80%+ $\mathcal{J}\&\mathcal{F}$ 的方法，在 LD-RSVIS 上的整体得分仍全部低于 38%，反映出跨术式泛化、部件级小目标及多目标区分的真实难度。
- **超参呈现清晰倒 U 型规律**：上下文帧数 $K=3$ 与可学习文本查询数 $N_q=3$ 均为最优点，过多参考帧或过多查询均会引入背景噪声或语义冗余导致轻微掉点。

## 亮点与洞察
- **填补领域关键基础设施空白**：LD-RSVIS 不仅将 RSVIS 基准规模提升了一个数量级（3,536 段视频、385 万掩码），还首次把无目标与多目标指代以及部件级描述引入手术视频分割，使评测真正贴近临床交互需求。
- **轻量却高效的「先挖上下文、再做记忆分割」思路**：Cascade-RSVIS 没有魔改复杂的运动光流或大语言模型推理，而是顺着 SAM 2 的记忆机制，用第一阶段自身预测的 Top-$K$ 高 IoU 帧充当伪提示记忆，以极低改造成本拿到 +6.7% 增益，这种「自挖掘视觉原型 + 质量加权记忆」的范式可直接迁移到通用 RVOS、工业缺陷视频分割等外观变化剧烈的指代分割任务中。
- **严格防泄漏与高质量质检规范**：按原始长手术视频互斥划分训练/测试集，并公开 50 段视频外部独立重标 0.93 IoU 的质检量化指标，为医学视频基准建设树立了扎实的工程标准。

## 局限与展望
- **作者指出的局限**：在极小器械部件遭受严重遮挡、或多个高度相似器械同时出现时，Cascade-RSVIS 仍会性能下降；同时模型未显式建模器械运动轨迹或光流对应关系，仅靠帧间自注意力隐式捕捉时序信息，在快速移动或反复进出画面时容易受限。
- **数据与推理层面的局限**：LD-RSVIS 依赖多轮专家与志愿者人工标注，扩充新术式和临床中心的边际成本高，且继承自 15 个公开源数据集的术式/设备分布不均仍需临床验证；此外，Cascade-RSVIS 推理时因显存限制将长视频切分为 $L=8$ 帧短片段独立处理，跨片段的长期目标身份与无目标全局一致性仍有优化空间。
- **改进方向**：在模型侧引入显式运动轨迹/器械间空间交互建模，以及支持流式长时记忆的全局无目标判别；在数据侧探索人机协同半自动标注与跨院区前瞻性验证。

## 相关工作与启发
- **vs EndoVis-RS / Ref-EndoVis / UniPVOS / Surg-IMotion**：已有基准规模均在 25–319 段视频之间且仅支持单目标指代（Ref-EndoVis 与 UniPVOS 额外包含组织目标）；LD-RSVIS 将视频量级扩至 3,536 段并首次系统支持单目标、多目标与无目标三类指代，同时覆盖整件与部件级描述。
- **vs ReSurgSAM2**：ReSurgSAM2 同样基于 SAM 2，通过可信初始帧选择与多样性记忆库做长时追踪，但在单步文本检索和无目标判别上弱于本文；Cascade-RSVIS 用两阶段级联与 IoU 加权融合记忆，在 LD-RSVIS 整体 $\mathcal{J}\&\mathcal{F}$ 上领先 ReSurgSAM2 9.1 个百分点（37.4% vs 28.3%）。
- **vs FlowRVS / ReferMo**：近期通用 RVOS 强基线在单目标和多目标上迁移表现不俗，但缺乏针对无目标场景的有效抑制机制（NTE 仅 12.4%–16.2%）；Cascade-RSVIS 在保持 STE/MTE 领先的同时，将 NTE 提升至 30.6%。

## 评分
- 新颖性: ⭐⭐⭐⭐ 基准层面首次将大规模跨术式数据与无目标/多目标指代引入 RSVIS，方法层面基于 SAM 2 的两阶段上下文挖掘设计简洁有效但整体偏工程组合。
- 实验充分度: ⭐⭐⭐⭐⭐ 重新训练并对比 12 个手术及通用基线，覆盖三类指代细分指标、公开基准迁移与全面消融实验，并附带 50 视频外部重标质检。
- 写作质量: ⭐⭐⭐⭐ 结构清晰、动机扎实、附录详尽（仅正文中存在个别表号互指笔误及正文引述 STE 指标时误抄 $\mathcal{F}$ 值的小瑕疵）。
- 价值: ⭐⭐⭐⭐⭐ 10 倍规模且涵盖真实临床指代场景的高质量基准，有望成为未来数年指代手术视频分割的核心评测标准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] OphNet: A Large-Scale Video Benchmark for Ophthalmic Surgical Workflow Understanding](../../ECCV2024/medical_imaging/ophnet_a_large-scale_video_benchmark_for_ophthalmic_surgical_workflow_understand.md)
- [\[ICCV 2025\] GEMeX: A Large-Scale, Groundable, and Explainable Medical VQA Benchmark for Chest X-ray Diagnosis](../../ICCV2025/medical_imaging/gemex_a_large-scale_groundable_and_explainable_medical_vqa_benchmark_for_chest_x.md)
- [\[ICLR 2027\] Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation](structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta.md)
- [\[AAAI 2026\] Small but Mighty: Dynamic Wavelet Expert-Guided Fine-Tuning of Large-Scale Models for Optical Remote Sensing Object Segmentation](../../AAAI2026/medical_imaging/small_but_mighty_dynamic_wavelet_expert-guided_fine-tuning_of_large-scale_models.md)
- [\[CVPR 2026\] Instruction-Guided Lesion Segmentation for Chest X-rays with Automatically Generated Large-Scale Dataset](../../CVPR2026/medical_imaging/instruction-guided_lesion_segmentation_for_chest_x-rays_with_automatically_gener.md)

</div>

<!-- RELATED:END -->
