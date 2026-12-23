---
title: >-
  [论文解读] VCBench: A Streaming Counting Benchmark for Spatial-Temporal State Maintenance in Long Videos
description: >-
  [CVPR 2025][目标检测][视频流式评估] VCBench 将计数重新定位为诊断视频模型"时空状态维护"能力的最小探针，提出了覆盖物体计数（当前状态/身份追踪）和事件计数（瞬时事件/周期活动）的 8 种子类别，通过沿时间线的流式多点查询观察模型预测轨迹，在 406 个视频/4576 个查询点上评估主流模型，发现当前模型在时空状态维护上仍存在显著缺陷。
tags:
  - "CVPR 2025"
  - "目标检测"
  - "视频流式评估"
  - "计数benchmark"
  - "时空状态维护"
  - "长视频理解"
  - "Video LLM"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/object_detection/vcbench_a_streaming_counting_benchmark_for_spatial-temporal_state_maintenance_in/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/object_detection/vcbench_a_streaming_counting_benchmark_for_spatial-temporal_state_maintenance_in/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# VCBench: A Streaming Counting Benchmark for Spatial-Temporal State Maintenance in Long Videos

**会议**: CVPR 2025  
**arXiv**: [2603.12703](https://arxiv.org/abs/2603.12703)  
**代码**: GitHub (见项目页)  
**领域**: 视频理解  
**关键词**: 视频流式评估, 计数benchmark, 时空状态维护, 长视频理解, Video LLM  
**网页版**: [https://papernotes.org/CVPR2025/object_detection/vcbench_a_streaming_counting_benchmark_for_spatial-temporal_state_maintenance_in/](https://papernotes.org/CVPR2025/object_detection/vcbench_a_streaming_counting_benchmark_for_spatial-temporal_state_maintenance_in/)  

## 一句话总结
VCBench 将计数重新定位为诊断视频模型"时空状态维护"能力的最小探针，提出了覆盖物体计数（当前状态/身份追踪）和事件计数（瞬时事件/周期活动）的 8 种子类别，通过沿时间线的流式多点查询观察模型预测轨迹，在 406 个视频/4576 个查询点上评估主流模型，发现当前模型在时空状态维护上仍存在显著缺陷。

## 研究背景与动机
**领域现状**：视频理解 benchmark（Video-MME, MLVU, LVBench 等）已覆盖多种任务，流式评估（OVO-Bench, StreamingBench）引入了时间戳查询。

**现有痛点**：（1）现有评估大多是一次性答案（看完视频回答一个问题），无法观察模型如何随时间维护内部状态；（2）流式 benchmark 的查询时间窗口较短，无法施加长期累积状态维护压力；（3）计数任务未区分不同的追踪需求（当前可见 vs 累积唯一 vs 瞬时事件 vs 周期活动）。

**核心矛盾**：视频理解的核心要求是持续更新世界状态，但现有评估只检查孤立答案，无法诊断状态维护过程中的具体缺陷。

**本文目标** 如何系统地评估模型在视频播放过程中维护和更新时空状态的能力？

**切入角度**：计数是状态维护的最小探针——数值答案确定性强、无选项干扰、无法通过模糊语义绕过，且多点查询可以观察预测轨迹的演化模式。

**核心 idea**：计数作为探针 + 流式多点查询 + 8 类分类法 + 轨迹级评估指标。

## 方法详解

### 整体框架
VCBench = 系统化的计数能力分类法 + 逐帧标注的视频数据集 + 流式多点查询设计 + 三个互补评估指标。

### 关键设计

1. **8 子类别分类法**:

    - **物体计数**：O1-Snap（当前可见数量）、O1-Delta（相对变化）、O2-Unique（累积唯一个体）、O2-Gain（时间窗口内新增个体）
    - **事件计数**：E1-Action（瞬时动作累计次数）、E1-Transit（场景转换次数）、E2-Periodic（周期动作完整循环数）、E2-Episode（语义完整活动段数）
    - 设计动机：O1 测实时追踪（可升可降），O2 测身份去重（应单调不减），E1 测瞬时检测，E2 测完整生命周期追踪

2. **流式多点查询**:

    - 功能：在视频时间线上设定多个查询点，同一问题在不同时刻要求模型给出当前答案
    - 核心思路：查询点选择在帧稳定的时刻避免视觉歧义，正确答案根据该时刻之前的标注计算
    - 设计动机：多点查询产生预测轨迹而非孤立答案，轨迹的形状/一致性/方向变化都能诊断具体缺陷

3. **三个互补指标**:

    - **GPA（Gaussian Precision Accuracy）**：用高斯核度量预测与真值的匹配度，$\sigma = 0.05 \cdot \max(g_i, 1)$，>15% 偏差得分近零
    - **MoC（Monotonicity Consistency）**：检查累积任务（O2/E1/E2）的预测轨迹是否单调不减，第一个违规点的位置决定得分
    - **UDA（Update Direction Accuracy）**：检查相邻查询点的预测变化方向是否与真值一致
    - 联合诊断：高 GPA + 低 UDA = 数值准但时间感知差；低 GPA + 低 MoC = 全面失败

### 数据集统计
406 个视频、1000 个问题、10071 个标注事件时刻、4576 个查询点。视频来源包括 YouTube、ARKitScenes、ScanNet、Ego4D 等。

## 实验关键数据

### 评估模型
- **闭源模型**：Gemini-3-Flash、Doubao-Seed-1.8、Kimi-K2.5
- **开源离线模型**：Qwen3-VL-8B/30B、Qwen2.5-VL-7B、InternVL-3.5-8B、Molmo2-8B
- **在线模型**：StreamingVLM (基于 Qwen2.5-VL-7B)、Dispider
- **基线**：GPT-4-Turbo（纯文本盲基线）、人类标注者

### 主实验（Overall + Object Counting）

| 模型 | Overall GPA | MoC | UDA | O1-Snap GPA | O2-Unique GPA/MoC/UDA |
|------|------------|-----|-----|-------------|----------------------|
| Human | 96.1 | 100.0 | 99.3 | 96.7 | 94.5 / 100.0 / 98.8 |
| Gemini-3-Flash | **37.0** | 73.7 | 73.8 | 44.3 | 36.5 / 77.8 / 79.8 |
| Doubao-Seed-1.8 | 36.2 | 77.2 | 76.8 | 43.4 | 32.5 / 75.9 / 79.8 |
| Qwen3-VL-8B | 31.0 | **84.3** | 55.1 | 21.1 | 34.2 / 87.1 / 58.0 |
| GPT-4-Turbo (blind) | 18.7 | 95.7 | 4.3 | 15.7 | 15.8 / 96.4 / 3.6 |

### Event Counting 结果

| 模型 | E1-Action GPA | E1-Transit GPA | E2-Episode GPA | E2-Periodic GPA |
|------|--------------|----------------|----------------|-----------------|
| Human | 94.9 | 98.3 | 97.0 | 93.2 |
| Gemini-3-Flash | 28.5 | **49.8** | **41.7** | **3.9** |
| Doubao-Seed-1.8 | 24.0 | 38.2 | 40.5 | 0.8 |
| Qwen3-VL-8B | 22.5 | 36.9 | 35.6 | 0.0 |
| Dispider | 11.8 | 8.9 | 7.6 | 0.0 |

### 控制实验：E2-Periodic 的视觉-时间对齐瓶颈
- 在视频左上角叠加显式计数标注（如 "Current count: 5"），Gemini-3-Flash 的 E2-Periodic GPA 从 **3.9 飙升至 81.8**（21倍提升），接近人类的 93.2
- MoC 提升 37.6 分，单调性违规从 43.8% 降至 6.2%
- **关键洞察**：模型具备足够的数值推理能力，但完全缺乏从纯视觉输入检测周期边界的能力——瓶颈在"识别何时该增加"而非"理解计数应增加"

### 控制实验：旋转相机下的身份持久性退化
- 场景：相机原地 360° 旋转 60 圈，场景中只有 1 条长凳反复进出视野，正确答案始终为 1
- 前 10 圈 GPA：Gemini-3-Flash 76.2、Doubao-Seed-1.8 71.8、Qwen3-VL-8B 68.5
- 到 60 圈 GPA 分别降至 28.3、35.7、23.8（接近随机水平），而人类保持 100
- **说明模型缺乏跨时间的身份持久性表征**，随着重复出现次数增加，内部状态表征逐渐崩溃

### 关键发现
- **巨大的人机差距**：人类在所有子类别 GPA 92-100，最佳模型整体 GPA 仅约 37
- **E2-Periodic 全面崩溃**：所有模型 GPA < 4，人类 93.2——周期事件计数是最大挑战
- **闭源 vs 开源的有趣差异**：闭源模型 GPA 更高（37 vs 27-31），但开源模型 MoC 更高（84+ vs 67-77）——开源模型倾向输出平滑单调序列但数值不准
- **盲基线的高 MoC**：GPT-4-Turbo 无视觉输入 MoC 达 95.7，说明纯语言模型已理解"累积计数应增长"的先验，但 GPA 仅 18.7、UDA 仅 4.3
- O2 身份追踪中模型频繁出现"计数下降"（MoC 低），暴露状态维护机制的逻辑矛盾
- 在线模型整体 GPA 低于同参数量离线模型，但部分子类别 MoC 更高——流式架构的状态压缩导致信息丢失但预测轨迹更平滑

## 亮点与洞察
- **"计数作为最小探针"的定位非常巧妙**：计数绕过了开放式 QA 的评估噪声，直接量化了状态维护能力
- **MoC 指标揭示逻辑一致性缺陷**：如果累积计数出现下降，说明模型内部状态被错误重置——这在传统准确率指标中看不到
- **分类法的正交设计**：物体 vs 事件 × 当前 vs 累积的二维分解，每个象限有独立的诊断意义
- **可迁移思路**：流式多点查询 + 轨迹级评估的方法论可以推广到其他需要状态维护的任务（如视频问答中的因果推理）

## 局限与展望
- 计数只是状态维护的一个代理指标，更复杂的状态（如物体关系变化、因果链）未覆盖
- E2-Periodic 的视频通过循环拼接生成，可能引入分布偏差
- 标注成本高（10071 个逐帧标注），规模扩展困难
- 未测试模型在计数辅助提示（如 chain-of-thought）下的改善空间

## 相关工作与启发
- **vs Video-MME**: Video-MME 是综合评估框架，VCBench 专注状态维护的诊断——两者互补
- **vs OVO-Bench**: OVO-Bench 更广泛（实时感知/回溯/主动响应），VCBench 更专注（计数探针 + 时空状态）且查询时间跨度更长
- **vs TOMATO**: TOMATO 包含动作计数但不做流式多点查询，无法观察轨迹演化

## 评分
- 新颖性: ⭐⭐⭐⭐ "计数作为状态维护探针"的视角新颖
- 实验充分度: ⭐⭐⭐⭐ 8 子类别、三个互补指标、多源视频
- 写作质量: ⭐⭐⭐⭐⭐ 分类法清晰、指标设计精巧、诊断逻辑自洽
- 价值: ⭐⭐⭐⭐ 填补了视频模型状态维护评估的空白

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] RSAR: Restricted State Angle Resolver and Rotated SAR Benchmark](rsar_restricted_state_angle_resolver_and_rotated_sar_benchmark.md)
- [\[CVPR 2025\] Efficient Event-Based Object Detection: A Hybrid Neural Network with Spatial and Temporal Attention](efficient_event-based_object_detection_a_hybrid_neural_network_with_spatial_and_.md)
- [\[AAAI 2026\] CountVid: Open-World Object Counting in Videos](../../AAAI2026/object_detection/open-world_object_counting_in_videos.md)
- [\[CVPR 2025\] Show, Don't Tell: Detecting Novel Objects by Watching Human Videos](show_dont_tell_detecting_novel_objects_by_watching_human_videos.md)
- [\[NeurIPS 2025\] Spatio-Temporal Graphs Beyond Grids: Benchmark for Maritime Anomaly Detection](../../NeurIPS2025/object_detection/spatio-temporal_graphs_beyond_grids_benchmark_for_maritime_anomaly_detection.md)

</div>

<!-- RELATED:END -->
