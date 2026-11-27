# Route 1 · Metric-ABot：原生多模态米制 3D 基础模型 SLAM 全景梳理与 ELI5 深度指南

> **快照时间**：`2026-11-27 13:35 JST` · **主仓库**：[`AlanZhu2006/lingbot-fusion`](https://github.com/AlanZhu2006/lingbot-fusion) · **核心源码**：[`token_field/`](../token_field/)（58 个纯源码文件，零修改 `reports/token-surface/manifest.json` 封存的 40 项历史产物）

---

## 一、先用 5 岁小孩都能听懂的话讲明白（ELI5）

想象一个机器人走进一座陌生的大石堡（真实的牛津大学庭院 **Oxford Spires OQ01**，绕一圈将近 **400 米**）。我们要让它边走边做两件事：**① 随时知道自己走到了哪儿（定位）**，**② 把周围建筑画成一张精确到厘米的 3D 地图（建图）**。

以前手里有三位各有短板的“导航员”：

| 导航员 | ELI5 形象比喻 | 拿手绝活 | 致命短板（真实 OQ01 实测） |
| :--- | :--- | :--- | :--- |
| **经典激光老法师**<br>(`FAST-LIO2`) | 拿 **64 根激光尺子**不停量墙 + 每秒测 400 次的**内耳平衡器（IMU）** | 64 根尺子齐全时，走 400 米只偏 **5.6 厘米** | 尺子一变少就抓瞎：**16 线**终点飘 **3.01 米**；只剩 **8 线**时眼前 80% 是盲区，直接**发散飞偏 28.35 米**！ |
| **纯视觉 3D 大画家**<br>(`ABot-Recon` / `LingBot-Map` / `SLAM-Former`) | 只靠一只眼睛看照片，脑子里装了 **10 亿参数**的 3D 基础大模型 | **零激光、零 IMU** 也能靠视觉猜 3D，前 10 帧标一次尺就能把 400 米压到 **5.21 米 ATE**（已经比 8 线激光老法师强 **2.3 倍**！） | **心里没有真尺子**：原生直接输出偏 **24.88 米**；即便开头量一次，走着走着尺度仍会在 `0.95× ~ 1.14×` 乱晃，且不知道精确相机焦距，光射线畸变就多错 **`9.64 cm`**！ |
| **丢掉刻度的稀疏画家**<br>(`Pi3X`) | 会把稀疏激光点喂进大模型一起画画 | 补上外部定尺后，8 线视锥深度误差仅 **`25.42 cm`**（暴打经典曲面重建 `57.48 cm`），3 帧位姿仅 **`0.058 m / 0.275°`** | 代码前向时把输入深度除以均值、**直接扔掉了真实米数**！原生直接输出误差高达 **`89.86–90.59 cm`**（中位差 **2.32 米**），且非流式、无 IMU！ |

**我们走过的排雷实验（为什么果断转向零补丁 Route 1）：**
- **历史 `token_surface`**：用误差 `1.6 m` 的 2.5D 解码草图纠正误差 `7.5 mm` 的 `FAST-LIO2`，被激光验收器 `0/11` 全票否决；
- **Gate 1A（DINOv2 重访）**：`<1 m` 近距做到 `3.5–4.0 cm`，但 `3–10 m` 与 `34°–103°` 大转角 **`0/21` 全军覆没**；
- **Gate 1B-0（被动跨视角视觉 SDF-TTT）**：对齐照片 (`32.382 cm`) 与彻底打乱照片 (`32.383 cm`) 只差 **10 微米**——科学证伪；
- **Route 1 (`Metric-ABot`)**：撕掉所有 `if-else` 门控与经典视觉外挂补丁，把「照片 + 稀疏激光尺子 + 精确视线角 + 400 Hz 平衡器（IMU）」原生注入**同一个 36 层 3D 基础 Transformer（`ABot-Recon` 基座）**！

```mermaid
flowchart TB
    subgraph S["1. 原始多传感器输入（严格因果 · 零手工 if-else 门控）"]
        RGB["照片 280x504 -> 冻结 DINOv2-L/14 -> 720 块拼图 Token"]
        LIDAR["稀疏激光 64/32/16/8/4/0 线 + 每像素标定视线斜率 (u-cx)/fx, (v-cy)/fy"]
        IMU["真实 400 Hz IMU 因果 Forster 预积分 (rotvec + 无量纲比力均值 + log1p dt)"]
    end

    subgraph A["2. 零初始化残差接口（第 0 步输出严格 = 0.0，逐比特等于原版 ABot）"]
        PA["MetricPatchAdapter (1.97M): 19x19 重叠卷积 + 14x14 精确统计, W=0 b=0 -> 贴至 720 拼图"]
        MA["MotionTokenAdapter (1.32M): 因果 IMU + 全局尺度统计, W=0 b=0 -> 贴至 5 个 Register Tokens"]
    end

    subgraph T["3. 同一个 36 层 3D 基础 Transformer（934.6M 原生冻结 + 72 LoRA 3.54M）"]
        FE["Stage R1-A · 因果流式前端 (W=12, 3D RoPE): 零起点直连 (beta_z, beta_t) -> 直接输出真米制深度与位姿"]
        BE["Stage R1-B · 全局压缩记忆后端 (M1 过关解锁): 16 Token / 12 帧子图 -> 同 36 层双向回环写回"]
    end

    RGB --> PA --> FE
    LIDAR --> PA
    IMU --> MA --> FE
    FE -. "导出第 34/35 层 [B, N, 725, 2048]" .-> BE
    BE -. "全局米制锚修正写回" .-> FE
```

---

## 二、全阶段实证证据总账（SHA-256 校验）

### 2.1 前期排雷与经典前端物理基线（Oxford Spires OQ01，`396.77 m`）

| 阶段 / 实验 | 平台与证据 | 关键实测数字 | 结论 |
| :--- | :--- | :--- | :--- |
| **Track A · 物理抽稀 `FAST-LIO2`** | Docker (`ros:noetic`) | `64-ring`: ATE `0.055 m`, 终点 `0.215 m` · `16-ring`: 终点 **`3.011 m`** (`14×`), RPE10 `0.852°` · `8-ring`: **发散** ATE **`11.93 m`**, 终点 **`28.35 m`** | 钉死经典激光惯性前端稀疏退化物理红线 |
| **Gate 1A & 1A-ext** | Torch A100 (`24668362`, `24772353`) | 检索 AUROC `0.9803` (`R@5 23/24`)；`<1 m` 重访 `3.54–3.97 cm`；中/宽基线 **`0/21`** | 经典 2D 匹配无法解决宽基线重访 |
| **Gate 1B-0 · 被动视觉 SDF-TTT** | Torch A100 (`24772353`, `6,656` 射线) | TLS `coupled_3` **`32.382 cm`** vs `shuffled_vis_3` **`32.383 cm`**（10 微米差） | **NO-GO**：彻底否决被动跨视角视觉 TTT |

### 2.2 Gate M0 · 真实 OQ01 零训练冻结基础模型起跑线（Torch L40S `Job 24783032`, 2m17s）

**A. 13 锁定评测块相机视锥几何（`1,104` 条扣留 48-ring 射线，capped@100 cm，严格因果 `scan_end ≤ t_exp`）：**

| 方法 | 视锥 16-ring | 视锥 8-ring | 中位误差 (16r / 8r) | `<5 cm` (16r) | 3 帧位姿 `0→2` RMSE (16r) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B7-MLS`（TLS deskew） | 37.34 cm | 57.48 cm | 6.54 / 6.82 cm | **34.96%** | — |
| `Scan-only Angular NN` | 33.70 cm | 39.87 cm | 14.80 / 21.40 cm | 29.44% | — |
| `ABot-Recon`（冻结, prefix scale, K） | 42.26 cm | 42.58 cm | 26.53 / 26.54 cm | 14.31% | 0.222 m / 0.978° |
| `ABot-Recon`（冻结, per-frame, **native**） | 39.67 cm | 39.36 cm | 25.96 / 25.16 cm | 12.77% | — |
| `ABot-Recon`（冻结, per-frame, **K**） | 30.03 cm | 29.76 cm | 15.01 / 15.00 cm | 19.29% | 0.188 m / 0.978° |
| `Pi3X Sparse + K`（**原生直接输出**） | **89.86 cm** | **90.59 cm** | 232.47 / 233.64 cm | 3.44% | — |
| `Pi3X Sparse + K`（per-frame, K / native） | **26.19 / 27.01 cm** | **25.42 / 26.17 cm** | **11.37 / 11.23 cm** | 28.08% | **0.072 m / 0.329°** |

**B. `392.25 m` 连续 `cam0` 352 帧流式里程计：**

| 方法 | Rigid SE(3) ATE | 终点漂移 | 最大漂移 | 10 m RPE (m / °) | 50 m RPE (m / °) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FAST-LIO2` (64-ring) | 0.056 m | 0.190 m | 0.576 m | 0.050 / 0.368° | 0.195 / 0.410° |
| `FAST-LIO2` (16-ring) | 0.044 m | 0.567 m | 1.843 m | 0.098 / 0.880° | 0.333 / 0.874° |
| `ABot-Recon`（**原生未定尺**，纯 RGB） | **24.883 m** | **32.916 m** | **74.565 m** | **8.715 / 1.598°** | — |
| `ABot-Recon`（前 10 帧标定尺度，纯 RGB） | **5.212 m** | **9.146 m** | **14.501 m** | **1.309 / 1.598°** | **4.667 / 3.746°** |
| `FAST-LIO2` (8-ring) | 11.957 m | 26.850 m | 27.991 m | 2.325 / 3.085° | 8.417 / 5.567° |

---

## 三、Stage R1-A（Gate M1：`Metric-ABot`）实现、8/8 CPU 验收与 H200 实时战报

- **代码实现**（[`token_field/m1/`](../token_field/m1/)，16 个模块）：总冻结原生参数 **`934,604,374`**（含全部原生预测头），总可训练参数 **`7,091,463`**（`LoRA r=16 × 72 = 3,538,944`、`MetricPatchAdapter = 1,969,664`、`MotionTokenAdapter = 1,319,680`、`MetricScaleHead = 131,330`、`MetricPoseModulator = 131,845`）。
- **多域场景隔离语料（强制 `forward_only=True`，逐库对齐重力轴）**：`TartanGround` (`+Z` down, 8 场景训 / 3 未见场景 `OldTownSummer, NordicHarbor, Office` 验)、`ARKitScenes` (`-Z` down, 真实 Apple LiDAR 20 训 / 7 测)、`vKITTI2` (`+Y` down, `Scene01/02/06/18` 训 / `Scene20` 验)、`TUM-Dynamics`（8 序列纯 RGB 留存）。
- **8/8 CPU 硬性验收全绿**：Step-0 同路径 **`12/12` 字节一致 (`0.0`)**；`72/72` LoRA B + 7/7 适配器非零梯度、`0` 冻结参数获梯度；前缀因果 **`0.0`** 未来泄漏；`Arm 1` 空间洗牌 **`0.0`**、`Arm 2` 显著响应；单位旋转 **`0.0°`**；`100/100` 边界时间戳回归与 `SIGTERM` 断点续训（173 张量 + 优化器/调度器逐位一致）全过；OQ01 `4/8/16` 与扣留 `32/64` 线 **`0`** 目标重叠，原始 400 Hz IMU 旋转中位误差 **`0.205° / 0.212° / 0.223°`**。
- **NYU Torch 三臂 MVV 实时进度（`2026-11-27 13:35 JST`, `Job 24794619`）**：
  - 修复 v1（`Job 24791710`）发现的 1 ULP 时间戳截断与全局裁剪饿死 LoRA 问题后，v2 通过 Stage-1 **`99.12%`** 利用率准入，并在一次常规抢占后经 `SIGTERM` 原子存盘零损失无缝续跑至 **NVIDIA H200（`gh102`, `99–100%` 利用率）**；
  - **两臂已完赛（同批 `cursor=1600`, step 400）**：
    - **`Arm 1 (scalar_ray)` 完赛**：`loss = 2.411`、`metric/pts = 0.1053`、`twin_z = 0.1682`、`twin_t = 0.2943`、`rgb/pts = 0.0258`；
    - **`Arm 2 (spatial_ray)` 完赛（同批全面压制 Arm 1）**：`loss = 2.103`（**`-12.8%`**）、`metric/pts = 0.0689`（**`-34.6%`**）、`twin_z = 0.1135`（**`-32.5%`**）、`scaled_pose_t = 0.0979`（**`-24.8%`**）、`rgb/pts = 0.0227`；
  - **`Arm 3 (spatial_ray_imu)` 正在 H200 训练中**，完成后将自动执行 Stage-3 全量评测（多域固定面板 + TUM 纯 RGB 留存 + 零样本真实 OQ01 + 4 项反事实探针）。

```bash
# 本地 CPU 验收与不可变包复现（严禁初始化本地 CUDA）
CUDA_VISIBLE_DEVICES='' python -B -m token_field.m1.verify_sensors
CUDA_VISIBLE_DEVICES='' python -B -m token_field.m1.verify_layouts
CUDA_VISIBLE_DEVICES='' python -B -m token_field.m1.verify_m1_cpu
CUDA_VISIBLE_DEVICES='' python -B -m token_field.m1.pack_oq01_m1
CUDA_VISIBLE_DEVICES='' python -B -m token_field.m1.bundle
```
