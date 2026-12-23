---
title: >-
  [论文解读] OpenMobile-2: Building Versatile Mobile Agents with Scalable Environments and App-Native Tools
description: >-
  [ICLR 2027][LLM Agent][移动智能体] OpenMobile-2 构建了覆盖 110+ 应用的可扩展仿真与模拟器训练环境 MobileGym++，开源 1.16 万条轨迹与 2,475 个可验证 RL 任务，并探索共享状态下的混合 GUI 与应用原生工具交互，使 27B 模型在 AndroidWorld 达到 79.9、MobileWorld 达到 50.4，并在真机 SPA-Bench 上从 31.9 提升至 59.6。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "移动智能体"
  - "仿真环境扩展"
  - "商业应用复刻"
  - "混合GUI与原生工具"
  - "可验证强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OpenMobile-2: Building Versatile Mobile Agents with Scalable Environments and App-Native Tools

**会议**: ICLR 2027  
**arXiv**: [2610.14157](https://arxiv.org/abs/2610.14157)  
**OpenReview**: [https://openreview.net/forum?id=y9sRfrKe7T](https://openreview.net/forum?id=y9sRfrKe7T)  
**领域**: LLM Agent  
**关键词**: 移动智能体, 仿真环境扩展, 商业应用复刻, 混合GUI与原生工具, 可验证强化学习  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/](https://papernotes.org/ICLR2027/llm_agent/openmobile-2_building_versatile_mobile_agents_with_scalable_environments_and_app/)  

## 一句话总结
OpenMobile-2 构建了覆盖 110+ 应用的可扩展仿真与模拟器训练环境 MobileGym++，开源 1.16 万条轨迹与 2,475 个可验证 RL 任务，并探索共享状态下的混合 GUI 与应用原生工具交互，使 27B 模型在 AndroidWorld 达到 79.9、MobileWorld 达到 50.4，并在真机 SPA-Bench 上从 31.9 提升至 59.6。

## 研究背景与动机
基于视觉语言模型（VLM）的移动智能体近年来进步迅速，但核心能力高度依赖跨应用、跨任务的大规模交互经验。高质量交互轨迹目前大多掌握在闭源团队手中，开源社区主要依赖 Android 模拟器中的少量开源应用和系统工具（如 AndroidWorld、OpenMobile），或者依赖人工录制的静态轨迹数据集（如 AITW、GUI-Odyssey）。真实设备和模拟器虽然交互逼真，但面对淘宝、携程等真实商业应用时，存在登录门槛、不可逆副作用、难以干净重置以及并行采样成本过高等瓶颈，很难直接支撑大规模强化学习（RL）训练；而现有的仿真环境（如早期 MobileGym、AppWorld）虽然重置方便，但覆盖的商业应用数量少、页面深度浅，缺乏可扩展的构建方法。

这一现状背后隐藏着两个现实矛盾：一是真实商业场景下的长程、跨应用工作流需要丰富的持久化业务状态（订单、购物车、预算、行程），但模拟器难以低成本可控地复制这些状态；二是纯 GUI 交互虽然通用却冗长脆弱，而现有混合工具方案大多外挂外部 MCP 服务器或系统级快捷方式，而非由应用自身暴露原生接口，难以反映真实软件生态中 GUI 与结构化接口共存的趋势。

本文从“环境扩展 + 数据合成 + 混合动作空间”三端切入，在浏览器端仿真运行时上系统化复刻商业应用，并与 Android 模拟器结合形成百级应用训练场，同时让仿真应用在共享业务状态之上选择性暴露原生工具。**核心 idea：通过行为规范驱动的高保真商业应用仿真（MobileGym++）与模拟器融合扩展环境多样性，自动合成大规模 SFT 轨迹与可验证 RL 任务（OpenMobile-Data-v2），并在同一应用状态上统一 GUI 动作与应用原生工具调用，训练出兼具高泛化性与高效率的开源移动智能体。**

## 方法详解

### 整体框架
OpenMobile-2 是一套完整的开源移动智能体技术栈，涵盖可控环境、自动化数据管线、混合动作接口以及 SFT+RL 两阶段训练与评测。系统将新复刻的 35 个高保真商业仿真应用（连同原有仿真应用共 63 个客户端）与 62 个 Android 模拟器应用组合为 110+ 应用的训练场，通过状态-动作转移图自动合成用户指令与教师轨迹，并利用可验证状态差分奖励进行 DAPO 强化学习，最终在 MobileGym++ Bench 以及多项模拟器与真机基准上验证泛化能力。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["110+ 应用训练场<br/>63 仿真客户端 + 62 模拟器应用"] --> B["MobileGym++ 商业应用仿真<br/>行为规范驱动复刻 + 跨应用流转"]
    B --> C["共享状态混合 GUI 与原生工具接口<br/>300+ 前台动态工具与 GUI 共用存储"]
    C --> D["OpenMobile-Data-v2 数据管线<br/>状态转移图 → 合成指令 → 教师采样与过滤"]
    D -->|11.6K 轨迹| E["两阶段训练<br/>Hybrid SFT + DAPO RL"]
    D -->|2K+ 可验证任务| E
    E --> F["MobileGym++ Bench 与多基准评测<br/>GUI-only / Hybrid 同题对比 + 真机迁移"]
```

### 关键设计

**1. MobileGym++ 商业应用仿真：行为规范驱动的高保真复刻与跨应用流转**

针对现有仿真环境应用少、页面浅且难以扩展的痛点，MobileGym++ 在浏览器端扩展了 MobileGym 运行时，新构建了 35 个高保真商业风格应用（覆盖购物、出行、金融、社交、办公、内容和本地生活七大领域，如淘宝、京东、携程、滴滴、美团、小红书等），使仿真客户端总数达到 63 个（47 个商业风格应用 + 16 个系统应用）。智能体仅接收原始屏幕像素，没有无障碍树也不能直接读取后台状态，而整个设备状态可完全序列化，支持确定性重置和轻量级并行实例化。

为了保证复刻质量而非停留在静态页面，每个应用的构建从数据模式和交互图（行为规范）出发，先明确定义页面节点、UI 控件、动作标识、预期业务状态变化（如购物车增删商品）和状态校验规则，再由标注员对照真实商业应用迭代打磨视觉与交互细节。交付前必须通过两道检查：覆盖率检查确认每个声明的交互都绑定了实现，核心流程回放确认每次跳转都产生预期的状态变更。最终新应用的交互深度中位数为 3（从主屏出发），路由、交互动作和页面跳转中位数分别为 37、166 和 86，相对早期 MobileGym 商业应用动作数提升 1.48 倍、跳转数提升 1.91 倍。同时，环境显式支持剪贴板传输、应用间分享、支付重定向和媒体选择等跨应用机制，使订单、账单、行程等持久化业务对象可以在多应用之间自然流转。

**2. 共享状态混合 GUI 与原生工具接口：让工具调用与屏幕操作无缝交错**

纯 GUI 操作在长程商业任务中步数多且易出错，但以往混合方案大多外挂外部工具，与真实应用内部状态割裂。MobileGym++ 在 50+ 个应用（含时钟、备忘录等系统应用）中实现了 300+ 个粒度克制的应用原生工具，覆盖结构化查询（如检索商品、获取摘要）与写入操作（如加入购物车、创建闹钟）。

其核心原则是“语义等价与状态共享”：应用原生工具与前端 GUI 读写同一个底层业务状态存储（例如淘宝的 `useTaobaoStore`），因此无论是点击屏幕还是调用工具，对持久化状态的修改完全一致，也由同一个终止状态校验器评估。在动作空间设计上，原生工具与 `mobile_use` GUI 动作占用同一个单步动作槽位；只有当某个应用处于前台时，其工具目录才会被动态附加到当前可用工具列表中，切出前台即移除。这种设计既避免了工具爆炸，又让智能体能够在同一任务内自由交错 GUI 操作与原生工具调用。

**3. OpenMobile-Data-v2 数据管线：从环境抽象到可验证任务与轨迹合成**

为了在不依赖昂贵人工标注的前提下规模化获取多样化交互经验，OpenMobile-Data-v2 为每个应用构建状态-动作转移图：节点代表典型界面状态，边代表触发状态转移的动作。在 Android 模拟器上，系统通过自动探索发现界面并合并感知相似的截图；在 MobileGym++ 上，则直接从后端规范导出页面、动作和业务对象。由此得到全局视图（整体功能与入口位置）与局部视图（当前界面可达状态），送入 Gemini-3.1-Pro-Preview 生成符合真实用户意图、且不提及具体控件名或工具名的自然语言任务指令，并做质量与去重过滤。

随后，由 Gemini-3.1-Pro-Preview 作为教师智能体在对应环境中逐步执行（每轮输出 `Thought:` 与单个动作），按运行时分别过滤：模拟器任务用视觉语言裁判判定成败，MobileGym++ 任务用程序化状态校验器判定。通过验证的轨迹还会经过步级过滤，剔除无意义循环和未改变状态的无效动作。最终产出两类开源资产：11,643 条 SFT 示范轨迹（118,582 步，含 7,725 条模拟器轨迹与 3,918 条仿真轨迹，其中 1,774 条为混合 GUI-工具轨迹）以及 2,475 个可执行的 RL 任务三元组（指令、初始状态快照、程序化校验器）。数据在七大领域上分布较为均衡（整体基尼系数 0.43，仿真子集 0.25），任务目标平均两两余弦相似度为 0.43，跨应用任务占比达 30%。

**4. MobileGym++ Bench 评测协议：面向商业业务状态与双模式对照的长程基准**

现有移动基准往往依赖设备级信号（如系统数据库或文件）或模型裁判，难以准确衡量复杂商业工作流的完成度。MobileGym++ Bench 包含 215 个长程任务，覆盖七大商业领域，按涉及应用数分为 109 个单应用、74 个双应用、27 个三应用和 5 个四应用任务（跨应用任务共 106 个）。每个任务绑定固定初始状态，通过程序化校验器比对任务前后的应用业务状态差分（before/after diff）来判定成功，不检查轨迹截图也不依赖 LLM 裁判。更重要的是，所有任务均可用纯 GUI 完成，使 GUI-only 智能体与 Hybrid 智能体可以在完全相同的任务、初始状态和校验条件下做受控对比。

### 一个完整示例
以 MobileGym++ Bench 中的混合模式购物任务（Task 111）为例，指令要求购买一款 316 不锈钢材质的大容量 Jianmu 保温杯，选择标记为“School”的已保存地址，并使用花呗分期付款。

1. **前台工具加载**：智能体打开淘宝应用后，环境将淘宝的原生工具目录动态注入当前动作列表，与 `mobile_use` 并列。
2. **原生工具高效检索与加购**：智能体先调用 `taobao__search_items` 搜索目标保温杯，再调用 `taobao__get_item_summary` 确认 316 不锈钢规格，随后调用 `taobao__add_to_cart` 将匹配 SKU 写入共享的 `useTaobaoStore` 购物车状态（跳过繁琐的翻页与弹窗选择）。
3. **无缝交接回 GUI 完成支付**：智能体调用 `taobao__prepare_checkout` 打开订单确认页——该工具刻意设计为仅生成未持久化的草稿页而不直接下单扣款。此时智能体切换为 GUI 动作，在界面上选中“School”收货地址并点击花呗分期完成支付。
4. **状态差分验收**：任务结束后，程序化校验器直接检查业务状态中是否新增一条已支付订单，且商品、地址标签与支付方式全部匹配。

### 损失函数 / 训练策略
训练基于 Qwen3.5-9B 与 Qwen3.6-27B 两个视觉语言基座，采用 SFT + RL 两阶段配方，视觉编码器全程冻结：

- **监督微调（SFT）**：使用 Megatron-SWIFT 训练 5 个 epoch，学习率 $5 \times 10^{-6}$（余弦退火），原生 $1080 \times 2400$ 分辨率截图，归一化坐标空间 $999 \times 999$，上下文仅保留最近 3 张截图（更早截图折叠为占位文本）。论文对比了 GUI-only SFT（9,869 条轨迹 / 106,488 步）与 Hybrid SFT（全量 11,643 条轨迹 / 118,582 步，加入 1,774 条混合轨迹与工具感知系统提示）。
- **强化学习（RL）**：从 Hybrid SFT 权重出发，在 `verl` 框架下随机采样 512 个可执行 MobileGym++ 任务训练 150 步（每任务组大小 8，LoRA rank 64，学习率 $1 \times 10^{-6}$），采用 GRPO 风格的组相对优势与 DAPO 目标（非对称裁剪 $\epsilon_{\text{low}}=0.2$、$\epsilon_{\text{high}}=0.28$，KL 系数 0.01）。与 SFT 不同，RL 回合保留完整历史截图（短边缩放到 448px，最多 32 张，步数上限 30）。单条轨迹奖励定义为：

$$r = v \cdot m_{\text{tool}} \cdot \ell - 0.2\, n_{\text{fmt}} - 0.2\, f_{\text{succ}}$$

其中 $v \in \{0,1\}$ 为宽松状态校验器结果（目标达成且额外状态变动无害，评测报告则使用严格校验器）；$m_{\text{tool}}$ 在轨迹至少调用一次原生工具时取 2，否则取 1；$\ell$ 为长度惩罚因子（12,000 token 内为 1，之后线性衰减至 28,672 token 处的 0.5）；$n_{\text{fmt}}$ 为格式错误轮数；$f_{\text{succ}}=1$ 惩罚智能体宣称成功但校验失败的幻觉行为。

## 实验关键数据

### 主实验
下表汇总了 OpenMobile-2 在五大基准（AndroidWorld、MobileWorld、MobileGym、MobileGym++ Bench 与真机 SPA-Bench L3）上与闭源、开源权重及开源数据模型的对比（带 `*` 为作者复现结果）：

| 模型 / 方法 | AndroidWorld Pass@1 | AndroidWorld Pass@3 | MobileWorld GUI | MobileWorld MCP | MobileGym SR / PR | MobileGym++ GUI | MobileGym++ Hybrid | SPA-Bench L3 |
|---|---|---|---|---|---|---|---|---|
| GPT-5.6-Sol（闭源） | – | – | 70.1 | – | – | – | – | 68.1* |
| Gemini-3.1-pro-preview（闭源） | 70.7 | – | 58.1 | – | – | – | – | 70.2* |
| MAI-UI-235B-A22B（闭源） | 76.7 | – | 39.7 | 37.5 | – | – | – | – |
| UI-Venus-1.5-8B（开源权重） | 73.7 | – | – | – | 15.4 / 28.3 | 19.5* | 16.3* | 29.8* |
| GUI-Owl-1.5-32B（开源权重） | 69.4 | – | 43.9 | 42.5 | 18.4* / 30.9* | 18.6* | 23.3* | – |
| OpenMobile-1-8B（开源数据） | 64.7 | 78.0 | 17.7 | – | 13.7* / 25.5* | 13.5* | 7.0* | – |
| OpenMobile-2-9B Base (Qwen3.5-9B) | 54.3* | 69.8* | 12.8* | 12.5* | 9.4* / 20.0* | 9.3* | 12.1* | 25.5* |
| OpenMobile-2-9B GUI-only SFT | 72.8 | 81.9 | 38.5 | 12.5 | 34.8 / 51.6 | 40.9 | 41.9 | – |
| OpenMobile-2-9B Hybrid SFT | 73.3 | 83.6 | 39.3 | 27.5 | 35.9 / 52.2 | 39.1 | 44.7 | 48.9 |
| OpenMobile-2-9B + RL | 74.0 | 83.6 | 38.5 | 27.5 | 38.3 / 52.0 | 40.5 | 46.5 | 48.9 |
| OpenMobile-2-27B Base (Qwen3.6-27B) | 67.1* | 81.9* | 35.9* | 32.5* | 37.1* / 50.1* | 46.5* | 50.7* | 31.9* |
| OpenMobile-2-27B GUI-only SFT | 80.8 | 89.7 | 50.4 | 35.0 | 46.9 / 63.1 | 54.9 | 57.7 | – |
| OpenMobile-2-27B Hybrid SFT | 80.8 | 90.5 | 48.7 | 45.0 | 48.4 / 64.5 | 55.3 | 65.6 | 57.4 |
| OpenMobile-2-27B + RL | 79.9 | 90.5 | 50.4 | 42.5 | 51.2 / 66.6 | 57.2 | 67.0 | 59.6 |

### 消融实验
论文围绕“混合训练对原生工具使用的激活”与“固定数据预算下环境覆盖度的缩放效应”做了针对性分析。下表展示 MobileGym++ Bench（共 215 任务）上的工具调用统计（TR 为平均每任务调用次数，#Tools 为调用过的去重工具数，#Tasks 为至少调用一次工具的任务数）：

| 模型 | 训练阶段 | TR | #Tools | #Tasks (/215) | 说明 |
|---|---|---|---|---|---|
| GUI-Owl-1.5-8B | – | 0.58 | 15 | 20 | 工具使用极少，Hybrid 模式反而掉点（19.5 → 16.3） |
| GUI-Owl-1.5-32B | – | 0.51 | 51 | 45 | 工具使用有限，仅小幅增益 |
| Qwen3.5-9B | Base | 0.64 | 28 | 21 | 仅在 21 个任务中调工具，增益 +2.8 |
| Qwen3.5-9B | + Hybrid SFT | 1.41 | 110 | 113 | 工具增益翻倍至 +5.6，平均轨迹缩短 4.8 步 |
| Qwen3.6-27B | Base | 1.64 | 97 | 102 | 基座自带一定工具能力，增益 +4.2 |
| Qwen3.6-27B | + Hybrid SFT | 2.23 | 115 | 128 | 工具增益提升至 +10.3，平均轨迹缩短 5.8 步 |

在环境覆盖度消融中，固定 2,000 条模拟器轨迹预算、保持 15 个分布内（InD）应用不变，将训练应用数从 15 逐步扩展至 53（InD 数据占比从 100% 降至 39.1%）：

| 训练应用数 | InD 数据占比 | 分布外（OOD）Pass@1 | 分布内（InD）Pass@1 |
|---|---|---|---|
| 15 | 100.0% | 60.7 | 73.7 |
| 53 | 39.1% | 67.5 (+6.8) | 71.4 (-2.3) |

### 关键发现
- **数据与环境缩放带来跨环境普适收益**：在 OpenMobile-Data-v2 上微调后，9B 与 27B 模型在所有基准上全面跃升（AndroidWorld 分别 +19.7 与 +12.8），且在未参与训练的物理真机基准 SPA-Bench L3 上几乎翻倍（27B：31.9 → 59.6；9B：25.5 → 48.9），证明仿真与模拟器混合经验具备扎实的真机迁移性。
- **仅提供工具不够，混合训练才是关键**：未经过混合训练的模型很少能判断何时该调用原生工具，甚至会出现负迁移；加入仅 1.7K 条混合轨迹进行 Hybrid SFT 后，不仅在 MobileGym++ Hybrid 上带来 5.6～10.3 分提升并显著缩短交互步数，而且在不损失纯 GUI 性能的前提下，将未见工具的 MobileWorld MCP 成绩大幅推高（9B：12.5 → 27.5；27B：35.0 → 45.0），说明模型学到的是通用工具调用策略而非死记特定 API。
- **RL 收益依赖环境对齐度**：从 Hybrid SFT 出发在 512 个 MobileGym++ 任务上做 DAPO RL，在对齐度高的仿真环境与真机上均有进一步提升（27B MobileGym SR 48.4 → 51.2，MobileGym++ Hybrid 65.6 → 67.0，SPA-Bench 57.4 → 59.6），但在 AndroidWorld（80.8 → 79.9）与 MobileWorld MCP（45.0 → 42.5）上收益有限或略有波动。
- **应用多样性比单一应用堆量更利于泛化**：在固定 2K 轨迹预算下，把应用数从 15 扩到 53 让未见应用 Pass@1 提升 6.8 个点，同时分布内性能仅微降 2.3 个点。此外，基于 `text-embedding-3-large` 的重合度审计显示，SFT 指令与四大基准相似度超过 0.7 的比例仅 0.39%～2.25%，无任何样本超过 0.9，排除了明显的数据泄漏。

## 亮点与洞察
- **“规范先于界面”的商业应用仿真范式**：先定义页面、动作、状态变更与校验契约，再实现 UI 并通过覆盖率检查与流程回放验收。这种工程化方法把仿真环境从“手工写玩具 demo”升级为可扩展、可审计的数据工厂，非常值得迁移到桌面端或 Web 端复杂商业软件仿真中。
- **共享状态的语义等价工具设计**：原生工具不绕开应用状态，而是与 GUI 读写同一个 store，并按前台应用动态挂载工具目录。像 `taobao__prepare_checkout` 那样把“检索/加购”交给工具、把“最终支付确认”交回 GUI，既保证了高效率，又保留了真实商业风控与用户确认边界。
- **极少混合数据撬动跨基准工具泛化**：在 11.6K 轨迹中只混入 1,774 条混合轨迹，就能让模型在完全未见过的 MobileWorld MCP 工具集上大幅领先纯 GUI 训练版本，说明“何时用 GUI、何时用结构化工具”的元策略可以用较低数据成本激发。

## 局限与展望
- **RL 跨运行时迁移仍受限**：当前 RL 仅在 512 个 MobileGym++ 任务上训练（且奖励中对工具调用给予 $2\times$ 乘子），在仿真基准和 SPA-Bench 上有效，但在 AndroidWorld Pass@1 和 MobileWorld MCP 上相比 Hybrid SFT 略有回落；未来可引入模拟器与仿真器混合 RL 或更精细的过程奖励。
- **商业应用复刻的人工打磨成本与长尾差距**：虽然有行为规范加速构建，但 35 个应用仍需人工对照真实应用迭代修补视觉和细节，且浏览器模拟环境与真实商业 App 的动态弹窗、风控验证、网络延迟和实时推荐流仍有差距。
- **教师模型单一性与工具安全边界**：当前指令生成与轨迹采集均依赖单一闭源教师模型 Gemini-3.1-Pro-Preview，且应用原生工具在真实移动生态中尚未形成统一标准（如权限隔离、不可逆写操作确认），后续值得结合安全校验机制探索真实系统级 App Intent / MCP 协议落地。

## 相关工作与启发
- **vs MobileGym (Wu et al., 2026a)**：MobileGym 奠定了浏览器端可重置仿真框架，但商业应用仅 12 个且跨应用能力有限；OpenMobile-2 在其之上新增 35 个深度商业应用（交互动作 1.48×、页面跳转 1.91×），补齐显式跨应用机制与 300+ 应用原生工具，将仿真环境推进到百级应用规模。
- **vs OpenMobile-1 (Cheng et al., 2026)**：OpenMobile-1 提出了基于状态转移图的任务与轨迹合成，但主要局限于 Android 模拟器中的开源应用；OpenMobile-2 沿用其环境抽象思路并扩展到大规模商业仿真应用，同时开源可验证 RL 任务与混合工具数据，在 AndroidWorld 上从 64.7（8B）跃升至 74.0（9B）/ 79.9（27B）。
- **vs MobileWorld (Kong et al., 2026) / AppWorld (Trivedi et al., 2024)**：AppWorld 只有纯 API 而无手机 GUI，MobileWorld 则是在 GUI 智能体上外挂外部 MCP 服务器；OpenMobile-2 则让应用自身暴露与 GUI 共享持久化状态的原生工具，并允许在同一套任务与状态校验器下严格对比纯 GUI 与混合模式。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 系统性提出规范驱动的商业应用仿真扩展与共享状态的应用原生工具接口，思路务实且契合移动生态演进趋势。
- 实验充分度: ⭐⭐⭐⭐⭐ 横跨 5 个不同运行时基准（含物理真机 SPA-Bench），并配有数据重合度审计、应用覆盖度缩放与工具调用效率消融，论证扎实。
- 写作质量: ⭐⭐⭐⭐☆ 结构清晰、附录详实（含完整应用清单、规范样例、超参和任务案例），但部分正文图表的具体数值需结合附录对照。
- 价值: ⭐⭐⭐⭐⭐ 全栈开源 110+ 应用训练场、11.6K 轨迹、2.4K+ 可验证 RL 任务与 215 题双模式基准，对开源移动智能体社区具有很高的基础设施价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Pack Light, CarryOn: Building Object-Oriented Context for Long-Horizon Agents](pack_light_carryon_building_object-oriented_context_for_long-horizon_agents.md)
- [\[ICLR 2027\] CAVEAT: Towards Robust Computer-Use Agents in Incentive-Misaligned Environments](caveat_towards_robust_computer-use_agents_in_incentive-misaligned_environments.md)
- [\[ICLR 2027\] Schema: Discovering Unknown Environments via Agentic Program Induction](schema_discovering_unknown_environments_via_agentic_program_induction.md)
- [\[AAAI 2027\] Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms](../../AAAI2027/llm_agent/benchmarking_living-screen-native_gui_agents_on_short-video_platforms.md)
- [\[ICLR 2026\] ViMo: A Generative Visual GUI World Model for App Agents](../../ICLR2026/llm_agent/vimo_a_generative_visual_gui_world_model_for_app_agents.md)

</div>

<!-- RELATED:END -->
