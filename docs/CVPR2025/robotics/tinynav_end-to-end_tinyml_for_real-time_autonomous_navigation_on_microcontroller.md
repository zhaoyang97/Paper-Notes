---
title: >-
  [论文解读] TinyNav: End-to-End TinyML for Real-Time Autonomous Navigation on Microcontrollers
description: >-
  [CVPR2025][机器人][TinyML] 在 ESP32 微控制器上部署端到端量化 CNN，仅用 23k 参数和 ToF 深度相机实现 30ms 延迟的实时自主导航。 - 现有低成本机器人的自主导航通常依赖高功耗处理器（如单板计算机运行 SLAM），成本高且功耗大 - TinyML 领域 2020-2024 年发表量年…
tags:
  - "CVPR2025"
  - "机器人"
  - "TinyML"
  - "自主导航"
  - "微控制器"
  - "ESP32"
  - "端到端学习"
  - "模型量化"
  - "边缘推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/robotics/tinynav_end-to-end_tinyml_for_real-time_autonomous_navigation_on_microcontroller/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/robotics/tinynav_end-to-end_tinyml_for_real-time_autonomous_navigation_on_microcontroller/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TinyNav: End-to-End TinyML for Real-Time Autonomous Navigation on Microcontrollers

**会议**: CVPR2025  
**arXiv**: [2603.11071](https://arxiv.org/abs/2603.11071)  
**代码**: [regularpooria/TinyNav](https://github.com/regularpooria/TinyNav)  
**领域**: 机器人  
**关键词**: TinyML, 自主导航, 微控制器, ESP32, 端到端学习, 模型量化, 边缘推理  
**网页版**: [https://papernotes.org/CVPR2025/robotics/tinynav_end-to-end_tinyml_for_real-time_autonomous_navigation_on_microcontroller/](https://papernotes.org/CVPR2025/robotics/tinynav_end-to-end_tinyml_for_real-time_autonomous_navigation_on_microcontroller/)  

## 一句话总结

在 ESP32 微控制器上部署端到端量化 CNN，仅用 23k 参数和 ToF 深度相机实现 30ms 延迟的实时自主导航。

## 背景与动机

- 现有低成本机器人的自主导航通常依赖高功耗处理器（如单板计算机运行 SLAM），成本高且功耗大
- TinyML 领域 2020-2024 年发表量年均增长 59.23%，但在自主导航任务上的落地仍受限于微控制器的算力和内存瓶颈
- 微控制器（MCU）虽然便宜节能，但严格限制了模型复杂度：不支持 LSTM/GRU/Multi-Head Attention，内存仅 32MB 级别
- 作者希望证明：仅在 ~$20 的 ESP32 平台上，不依赖外部计算资源，也能实现响应式自主避障控制

## 核心问题

如何在 ESP32 微控制器的严苛约束（有限内存、无 RNN/Attention 支持、需 <50ms 推理延迟）下，设计并部署一个能从深度数据直接预测驾驶指令的端到端导航模型？

## 方法详解

### 硬件平台

- **微控制器**: ESP32-P4-WIFI6-M，双核 360MHz，32MB PSRAM，32MB Flash，约 $20
- **深度传感器**: Sipeed MaixSense A010 ToF 相机，100×100 原始分辨率，20 FPS，940nm 红外，有效距离 200-2500mm
- **机器人**: 坦克式驱动（tank drive），减少控制变量复杂度，支持原地旋转

### 数据采集与处理

- ToF 相机以 20 FPS 采集深度帧，每帧配对当时的转向和油门指令，形成有标签数据集
- 传感器端 4×4 binning 将分辨率从 100×100 降至 25×25，再 resize 到 24×24（方便卷积对齐）
- **时序编码**: 将连续 20 帧沿通道维叠加，构成 20-channel 输入张量（约 1 秒视觉历史），替代 LSTM 的时序建模
- 数据增强：水平翻转减少方向偏差；多轨道布局混洗防止序列偏差；60/40 训练/测试划分
- 训练数据在不同轨道几何（窄通道、急转弯、不同地面材质）上采集，增强泛化性

### 模型架构

- **2D CNN** + 多输出头架构：
    - 输入: 24×24×20（宽×高×20帧通道）
    - 卷积层提取空间特征（避免使用 3D 卷积以满足延迟要求）
    - 共享全连接层捕捉转向与油门的耦合关系
    - 两个输出头：转向（-1 到 1）、油门（0 到 1）
- 仅 **23k 参数**，推理延迟 **30ms**
- 滑动窗口机制：推理时新帧入队、旧帧出队，在双核共享内存中实现控制循环与推理的并行

### 模型压缩与部署

- TFLite 后训练量化：FP32 → INT8
- 使用完整训练集作为 representative dataset 校准量化参数
- 量化后保留 99.84% 转向精度和 99.79% 油门精度，精度损失可忽略
- 利用 ESP-NN 库的硬件加速核心获得最高 7× 加速

### 并行推理策略

- ESP32 双核分工：一个核运行控制循环，另一个核运行模型推理
- 通过共享内存交换帧数据，避免控制延迟受推理延迟影响

## 实验关键数据

| 指标 | 数值 |
|------|------|
| 模型参数 | 23k |
| 推理延迟 | 30ms |
| 量化精度保留（转向） | 99.84% |
| 量化精度保留（油门） | 99.79% |
| 转向/油门相关系数 | ~0.6（Pearson & Spearman） |
| 简单轨道连续圈数 | 40 圈无碰撞 |
| 硬件成本 | ~$20 |

- **Grad-CAM 分析**: 转向头关注帧上方区域（轨道边界边缘）和最近墙壁；油门头关注帧角落（通道开口）和前方死胡同
- **输出分布匹配**: 预测分布与真实分布重叠良好，未出现回归到均值的问题
- 复杂新布局上也能完成完整路线，但一致性不如训练类似布局，偶有轻微接触墙壁

## 亮点

1. **极端资源约束下的可行性验证**: 23k 参数 + 30ms 延迟，在 $20 MCU 上实现实时导航，工程意义显著
2. **巧妙的时序编码**: 用 20 帧通道叠加替代 LSTM/GRU，规避 TFLite Micro 不支持循环层的限制
3. **双核并行设计**: 控制循环与推理解耦，确保即使推理偶尔延迟也不影响电机控制
4. **完整的可复现方案**: 代码、固件、数据集、硬件 BOM 全部开源，便于复现和扩展
5. **量化损失极低**: INT8 量化几乎无精度损失（>99.7%），证明小模型量化的有效性

## 局限与展望

- **转向/油门相关系数仅 ~0.6**，说明模型控制精度仍有提升空间
- **数据集多样性不足**: 轨道结构高度相似（固定墙高、路宽），缺乏不同高度/形状障碍物，泛化到真实环境困难
- **仅支持前进**: 不支持倒车导航，后退动态更复杂需更丰富数据
- **无里程计/编码器反馈**: 完全依赖视觉深度，缺乏闭环运动状态估计，低纹理环境下状态估计不可靠
- **连接资源冲突**: ESP32 外设（SD 卡 vs WiFi）共享总线，限制系统扩展性
- 模型参数上限约 50k（保持 20FPS），更深架构无法部署

## 与相关工作的对比

| 方面 | TinyNav | 传统 MCU 导航 | 单板计算机方案 |
|------|---------|--------------|---------------|
| 硬件成本 | ~$20 | ~$10-30 | >$50 |
| 功耗 | 极低 | 低 | 中-高 |
| 模型复杂度 | 23k 参数 CNN | 规则算法 | 百万级参数 |
| 传感器 | ToF 深度相机 | 超声波/红外 | RGB/LiDAR |
| 时序建模 | 通道叠加 | 无 | LSTM/Transformer |
| 推理延迟 | 30ms | N/A | 50-200ms |

- 与 TinyML 语音识别工作 [3] 类似，强调传感器硬件一致性的重要性（训练与部署需用同一传感器）
- 比传统 TinyML 架构（如 Edge Impulse 1D CNN）更复杂，处理的是 2D 空间+时序的导航任务

## 启发与关联

- **通道叠加替代 RNN 的思路**可推广到其他需要时序感知但部署环境不支持循环层的场景
- 可结合轮式编码器做闭环控制，可能显著提升复杂环境表现
- 若 ESP32 未来支持更大模型（NPU 加速），可探索深度更大的架构或多传感器融合
- 数据多样性是提升泛化的关键瓶颈，sim-to-real transfer 或域随机化值得探索

## 评分

- 新颖性: ⭐⭐⭐⭐ — 核心技术（CNN+量化）并不新颖，但在 MCU 上的系统集成有实践价值
- 实验充分度: ⭐⭐⭐⭐ — 有 Grad-CAM 和相关分析，但定量评估较少，缺乏与其他方法的对比
- 写作质量: ⭐⭐⭐⭐⭐ — 结构清晰，方法描述详细，硬件工程部分尤为充实
- 价值: ⭐⭐⭐⭐ — 对 TinyML 机器人社区有参考价值，但泛化能力和控制精度仍需提升

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] SutureBot: A Precision Framework & Benchmark for Autonomous End-to-End Suturing](../../NeurIPS2025/robotics/suturebot_a_precision_framework_benchmark_for_autonomous_end-to-end_suturing.md)
- [\[CVPR 2025\] Reasoning in Visual Navigation of End-to-end Trained Agents: A Dynamical Systems Approach](reasoning_in_visual_navigation_of_end-to-end_trained_agents_a_dynamical_systems_.md)
- [\[NeurIPS 2025\] AutoVLA: A Vision-Language-Action Model for End-to-End Autonomous Driving with Adaptive Reasoning and Reinforcement Fine-Tuning](../../NeurIPS2025/robotics/autovla_a_vision-language-action_model_for_end-to-end_autonomous_driving_with_ad.md)
- [\[CVPR 2025\] SortScrews: A Dataset and Baseline for Real-time Screw Classification](sortscrews_a_dataset_and_baseline_for_real-time_screw_classification.md)
- [\[CVPR 2026\] RoboTAG: End-to-end Robot Pose Estimation via Topological Alignment Graph](../../CVPR2026/robotics/robotag_end-to-end_robot_pose_estimation_via_topological_alignment_graph.md)

</div>

<!-- RELATED:END -->
