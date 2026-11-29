# lingbot-fusion · token_field 阶段总结（2026-11-29）

主线：LingBot-Map v2 / ABot + SLAMFormer-∞ + TTT + LIN-SLAM。设计规则是不做门控，不调阈值：所有权重都来自似然或方差分量估计（VCE）。
代码在 [`token_field/`](../../token_field)，架构细节在 [`notes/ARCHITECTURE_v3_lingbot_fusion.md`](notes/ARCHITECTURE_v3_lingbot_fusion.md)，各运行的小报告在 [`runs/`](runs)。大数据、权重和缓存不进仓库。

## 当前架构

| 算子 | 内容 | 状态 |
|---|---|---|
| Operator 1 · 跟踪 (D2) | 固定滞后平方根 MAP：Forster IMU 预积分，LiDAR 首回波射线打在 LIN-SLAM 标量场上（0.20 m 网格），加 LingBot v2 位姿和深度行；在线 Helmert/Förstner VCE，分 4 组 | 冻结 |
| Operator 2 · 记忆写入 | 显式子图记录（关键帧 RGB、LingBot 深度、可选的 k-means 合并 KV） | 推理期 TTT 三次为负，已关闭 |
| Operator 3 · 回环 (A3) | LingBot 深度 + RGB 匹配 + PnP 得到回环测量；V1 全射线对数 Bayes 因子作为验证器（径向 σ 因果标定，BF>0 即接受）；用滞后（已退休）的 D2 状态和联合协方差构建多会话关键帧 PGO；里程计边用高斯，只有回环边用 Student-t；发布 map→odom | 开发集通过 |

几何信息保留在显式 LIN-SLAM 场里。T0 和 T1 表明，token 携带的可迁移米制几何信息不超过深度本身已提供的，所以 token 只用于地点识别和回环测量。

## 关键结果

- **OQ02 held-out (P1 PASS)**：D2 在 8 线和 4 线下的实时 ATE 为 0.174 m 和 0.304 m，同条件 FAST-LIO2 为 13.20 m 和 12.78 m。64 线和 16 线下 D2 为 0.669 m 和 0.503 m，仍落后于 FAST-LIO2 的 0.057 m 和 0.058 m。
- **S3-9 A3（dev = OQ01 + OQ02）**：OQ02 地图 ATE 由 D2 到 A3 的变化如下。所有设置下 RPE10 最多上升 0.06%；接受 128 条真回环边，假边为 0。

  | 线数 | D2 → A3 地图 ATE |
  |---|---|
  | 64 线 | 0.670 → 0.149 m |
  | 16 线 | 0.503 → 0.129 m |
  | 8 线 | 0.174 → 0.153 m |
  | 4 线 | 0.303 → 0.277 m |

- **Keble-02→03 unseen 测试**：无法评分。冻结的 D2 在 8 个 LiDAR 运行中都触发了时间戳断言（`token_field/stage1_diag/replay.py:113`），原因是 Keble 上相邻 spin 的发射时间有重叠。GT 尚未打开，这是基础设施问题，不能归因为方法失败。
- **负结果**：
  - 被动读取全量 KV 会损害精度（S2-0）。
  - 闭式残差 TTT 输给 k-means 合并（S2-1）。
  - 合并后的增益只有中位数 1%（S2-2）。
  - 在固定滞后窗口内直接加入回环因子会发散（S3-1）。
  - 自归一化的 χ² 验收会全部接受（OQ02 P2）。

## 外部 benchmark 定位（Oxford Spires obs-02）

| 方法 | 输入 | ATE |
|---|---|---|
| LingBot-Map | RGB | 3.53 m |
| AMB3R-SLAM | RGB | 1.74 m |
| Fast-LIO-SLAM | 64 线 | 0.24 m |
| VILENS-SLAM / Fast-LIVO2 | 64 线 | 0.09 / 0.07 m |
| 本项目 D2 + A3 | 8 线 | 0.153 m |
| 本项目 D2 + A3 | 64 线 | 0.149 m |

我们的数字目前只在相机帧上打分；必须先改为官方全轨迹 SE(3) ATE，才能和上表直接比较。

## 下一步

1. 修复 Keble 的 spin 重叠问题，只改时间区间语义，不调参。之后用新的未见路线重做一次性测试，OQ02 只算开发集。
2. 改用 Oxford Spires 官方全轨迹 SE(3) ATE 评测口径，做三张表：64 线、稀疏线束（16/8/4 线）和 0 线。
3. 做滞后长度探针（8 / 32 / 128 / batch），检验统一的 Bayes-tree 增量平滑器假设。
