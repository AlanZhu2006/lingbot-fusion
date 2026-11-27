# LingBot-Fusion → Route 1 · `Metric-ABot`（原生多模态米制 3D 基础模型 SLAM）

> **最新研究主线（2026-11-27 · 零 `if-else` 门控 · 零经典视觉外挂补丁）**：在完成历史 `token_surface` 全量复现以及真实 Oxford Spires `OQ01` 上的 **Track A（物理抽稀 FAST-LIO2）**、**Gate 1A（DINOv2 重访）** 与 **Gate 1B-0（被动视觉 SDF-TTT 证伪：`32.382` vs 打乱 `32.383 cm`）** 后，研究主线已收敛为 **Route 1 (`Metric-ABot`)**——以**同一个 36 层 3D 基础 Transformer（`ABot-Recon` 基座）**原生吸收「RGB + 稀疏 LiDAR (`64/32/16/8/4/0` 线) + 标定相机射线 + 原始 400 Hz 因果 IMU」，直接输出真米制稠密几何与连续流式位姿。
>
> - **全景复盘与 ELI5 深度指南**：[**`docs/ROUTE1_METRIC_ABOT.md`**](docs/ROUTE1_METRIC_ABOT.md)
> - **新增独立代码目录**（零修改历史封存 40 项 `reports/token-surface/manifest.json` 产物）：[`token_field/`](token_field/)（含 `lio/`、`m0/`、`m1/` 等 58 个纯源码文件）
> - **当前里程碑**：**Gate M0**（Torch `Job 24783032`，冻结 `ABot-Recon` + `Pi3X` 真实 OQ01 起跑线）已完赛；**Gate M1**（`Metric-ABot` 三臂 MVV，8/8 CPU 验收通过）正在 NYU Torch H200 运行（`Job 24794619`，`Arm 1` 与 `Arm 2` 已达 `400/400` 步，`Arm 2` 在同批 `metric/pts` 上领先 `Arm 1` `-34.6%`，`Arm 3` 训练中）。

---

## 历史基线归档 · 可写视觉几何地图 · 工程交接

机器人重返旧地点时，能否用当次 RGB 和 LiDAR 修正记忆，让**后续定位**更准？当前实现复用 FAST-LIO2 的高频运动估计，在慢后端把新观测配准到历史 LingBot token 解码出的米制表面。正式实验基线为 Git 提交 `b79386c`，数据为 Oxford Spires Observatory Quarter 01。

**交接时的结论。** 这一条路线共回放 352 帧，有参考的 349 帧覆盖 388.9 m。直接用地图连续校正时，分区 token TTT 的 ATE 为 1.234 m，共享 8 维为 1.853 m。FAST-LIO2 单独运行为 0.0552 m。开启独立扫描验收和回环后，分区地图验证了一次回环，终点误差由 46.11 cm 降到 43.50 cm，全程在线 ATE 却升到 6.66 cm。回环后分开改 DPT、共享或分区 token，后续各读到新地图 6 次，发布轨迹相同。[完整结果、曲线与比较口径](reports/token-surface/RESULTS.md)

**给接手工程师** · 从这份[交接说明与 work-pc 首轮命令](docs/HANDOFF.md)开始，先复现真实回环后的同状态分叉，再在独立路线上检验 TTT 是否减漂。

## 接手的第一小时

| 你的任务 | 从这里开始 | 怎样确认找对了 |
|---|---|---|
| 在自己的电脑读结果 | [结果报告](reports/token-surface/RESULTS.md) 和 [漂移曲线](reports/token-surface/drift.png) | 找到 36→300 的回环，能解释同一条边为何改善终点而增大全程 ATE |
| 校验所收文件、在工作站复算 | [运行手册](docs/RUNBOOK.md) | 检查已归档文件摘要，在独立目录复算 349 帧评分，再用 8 帧跑通旧地图读取 |
| 找到应改的函数与对照 | [工程说明](docs/ENGINEERING.md) | 能从当前扫描一路追到历史表面、候选位姿、激光否决及发布轨迹 |
| 查看完整运行顺序 | [慢后端运行入口](token_surface/README.md) | 能指出哪个命令训练读出器，哪个产生回环，哪个首次使用评测真值 |

## 实验沿革

| 研究问题 | 代码与记录 | 适用范围 |
|---|---|---|
| 在房间里写一次，之后还能改善深度吗？ | [早期设计与命令](docs/PILOT.md) · [模拟及迁移结果](reports/RESULTS.md) | MP3D、HM3D 和短 Oxford 试验。根目录 `reproduce.sh` 服务于这一阶段 |
| 同一 FAST-LIO2 前端接 PIN 后，神经地图怎样改变整段轨迹？ | [长序列协议](long_sequence/protocol.json) · [整路结果](reports/long-oxford/RESULTS.md) | 2 Hz、10 Hz 和不同初始化有各自的对照 |
| 新帧的误差能否真的写回历史 token？ | [写入代码](history_write/source_token.py) · [同一 C 帧对比](reports/history-write/RESULTS.md) | 区分写历史 K/V、改 DPT 输入、改 DPT 权重 |
| 再次回访时从同一 PIN 地图分叉，谁给出更好的回环？ | [运行说明](late_loop/README.md) · [配对结果](reports/late-loop/RESULTS.md) | A/B/C 三次到访是此处的控制实验 |
| 用 token 表面承担连续定位，接回 FAST-LIO2 后能减漂吗？ | [当前实现](token_surface/README.md) · [真实回环后逐帧候选](reports/token-surface/return-pose-proposals.json) | 当前主线。按时间全程回放，每个普通新帧就能读取旧地图 |

## 交付物在哪里

工作站上的 Git 仓库和原始实验产物位于 `/home/asus/Research/revisit-geometry`。Mac 的 `research idea/revisit-geometry` 是代码和报告镜像。交接包包含 Git 版本历史、源码、数值结果、图表和小型读出器权重。重跑所需的大模型、外部数据和未纳入 Git 的 `runs/` 位于工作站。既有路径、环境、数据恢复顺序及外部依赖列在[运行手册](docs/RUNBOOK.md)。

接下来优先检验**按运动方向加权的回环约束**。先固定现有候选、观测和整张图，只改变回环因子的旋转及平移权重，再用另一条有独立参考的路线检验。这是待验证的研究假设。[依据与验收指标](docs/ENGINEERING.md)
