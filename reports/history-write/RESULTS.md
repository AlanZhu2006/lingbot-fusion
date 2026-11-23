# LingBot-Map 的历史 token 写回与 DPT 对照

在 work-pc 的 Oxford Spires Observatory Quarter 01 路线上，B 处的 RGB 与 LiDAR 残差可回传到 A 的第 12 个全局注意力块，并影响随后 C 的深度。按回访事件等权平均，这一修改带来 4.10% 的 C 深度 MAE 降幅。原生 token 的 C MAE 低于完整 DPT 微调的事件有 0/20 个，低于 DPT 输入残差的有 4/20 个。

## 同一张 C 上的比较

20 个回访事件共 48,205 条留出的 C 激光射线。每个事件先算激光可见像素上的平均深度绝对误差，再对事件等权平均。变化量负值代表更准。远离支持投影是指距离所有 A/B 支持点在 C 的投影超过 4 像素，共 2,200 条射线。这是图像覆盖指标，其中仍可有同一物理表面的不同射线。

| B 处更新对象 | C MAE（m） | 相对冻结变化（cm） | 优于冻结 | C AbsRel | 远离支持投影的 C MAE（m） |
|---|---:|---:|---:|---:|---:|
| 冻结原模型 | 1.1256 | +0.00 | — | 0.1117 | 1.0472 |
| A 的原生 patch token，重建 K 和 V | 1.0794 | -4.62 | 20/20 | 0.1056 | 1.0167 |
| 只写 A 的 V | 1.1010 | -2.46 | 20/20 | 0.1083 | 1.0316 |
| 只改 DPT 的四尺度输入，跨帧保留 | 1.0634 | -6.22 | 20/20 | 0.1003 | 0.9920 |
| 只训练 DPT 深度头的权重 | 1.0086 | -11.70 | 20/20 | 0.0995 | 0.9734 |

冻结网络时，若只在 B 临时修改 DPT 特征并在离开 B 时丢弃，每次 C 都与冻结预测逐像素相同。上表把跨帧保留的 DPT 输入校正和真实解码器权重微调都列入竞争对照。第一次回访 event_273_000 的展示事先按时间顺序选择。图中深度图共用 0–20 m 色标，差值图共用 ±0.5 m 色标。计分使用原始预测与 0.7–25 m 范围内的留出深度。

![同一 C 的深度、差值和逐事件误差](paired-c.png)

## 写在哪里

上游固定版本为 `b9dd1b1de535e6d36e777fb42b8433c781bfd783`。实验启用 upstream SDPA 流式路径。历史帧 patch 进入 24 个全局注意力块各自的 K/V 缓存，当前帧以本层 query 读取这些缓存。DPT 取索引 4、11、17、23 的当前帧多尺度输出。实验在索引 11 的 `global_blocks[11].attn.qkv` 输入处保存 A0、A1 经归一化的 patch 向量。每帧 432 个 patch、6 个特殊 token，每个 patch 向量 1024 维。重建 K 时复用原有归一化和 A 的时空旋转位置编码。V 经原生投影得到。只替换该层缓存内 A 的 patch 行，B 的历史条目、特殊 token 及其他层缓存保留原值。[当前帧读取 K/V](https://github.com/Robbyant/lingbot-map/blob/b9dd1b1de535e6d36e777fb42b8433c781bfd783/lingbot_map/layers/attention.py#L633-L681) · [四尺度读出](https://github.com/Robbyant/lingbot-map/blob/b9dd1b1de535e6d36e777fb42b8433c781bfd783/lingbot_map/models/gct_stream.py#L297-L304) · [滑窗淘汰](https://github.com/Robbyant/lingbot-map/blob/b9dd1b1de535e6d36e777fb42b8433c781bfd783/lingbot_map/layers/attention.py#L689-L729)

1. 在 A0/A1 用支持激光估一个统一深度尺度。使用真实 FAST-LIO 估计位姿和 B0 到来前的 PIN 神经点建立空间索引。每个匹配空间格有一个 8 维残差，属于相同格的 A patch 共享更新。没有命中索引的 patch 不更新。
2. B1 的深度经可微重放与激光深度比较。RGB 项用 B1 对 A0、B0 的图像匹配重投影误差和实际 warp 后的颜色差。两个损失对 A 的可编辑 token 单独求导，再按 LiDAR 加 0.25 倍 RGB 拟合。由 B 的梯度选八个更新方向，至多进行三步 Adam，B 上独立像素划分的联合损失选 0–3 步。所选步数按事件可在 scores.json 查看。单独梯度范数范围为 LiDAR 0.00145–0.0118 和 RGB 0.000187–0.00319。这证明两个信号都到达历史 token，两种模态各贡献多少仍需单模态消融。
3. 在 B 封存更新，然后重放同一张 C。统一检查了 C 图像哈希、分支原始深度完全相同、空写回重建原生 K/V，以及撤销写回后回到逐元素相同的 C 深度。只写 V 和 DPT 输入两组采用相同空间索引、秩、选方向规则、学习率和验证准则。DPT 权重组单独用 Adam、学习率 1e-5，开放深度头的 32,654,562 个参数，步数也只由 B 的留出损失选。这是一个具体且有竞争力的全头配置，各组参数规模和更新成本不同。
4. 评估在单独的脚本完成。每次取时间戳严格晚于 C 的第一个可用 10 Hz 去畸变激光扫描，并按文件 ID 排除所有用于 A/B 的支持扫描。用传感器外参和同一 10 Hz FAST-LIO 重放的局部相对运动把点投到 C，相同像素保留最近回波，比较光轴深度。扫描滞后范围为 50.6–99.0 ms。C 的激光始终只进入评分器。

## 保留长度与结论边界

主实验每个事件送入 A0、A1、离开地点的一帧、B0、B1、C 共六次图像观测，其中 A0/A1 一起初始化。A0 至 B1 的真实时间跨度为 216.4–224.1 s，B1 至 C 为 0.70–0.90 s。这组实验刻意选用了有 A/C 视觉重叠的已有回访事件，且各事件在同一路径上有相关性。C 的图像重叠参与建立评估集，C 的 RGB 与激光均不用于 B 的优化或步数选择。

另在最早事件插入 19 张真实沿途 RGB。C 到来前处理了 23 帧，超过 16 帧滑窗。缓存有 18 帧完整 patch，包括始终保留的两帧 A。普通旧帧被淘汰后只保留特殊 token。在这个事件，原生 token 写回使 C 全图深度平均改变 10.78 cm，留出 MAE 从 1.1258 m 变为 1.0599 m。此测试只验证保留帧跨滑窗的路径。若回访的是一个已淘汰的普通关键帧，需要额外的保存与重新寻址机制。

## 更新能否传到相机位姿

额外重放了冻结的 LingBot 原生 camera head。对每个事件恢复相同的相机头 KV 和帧计数，加载在 B 封存的同一份 token 校正，并逐像素复核其 C 深度与主实验一致。相机头读取最终层的 camera token；DPT 解码权重与解码输入只位于深度分支，对原生相机头没有反向的数据通路。相机坐标沿用官方 demo 对解码输出的 C2W 约定。[官方位姿转换](https://github.com/Robbyant/lingbot-map/blob/b9dd1b1de535e6d36e777fb42b8433c781bfd783/demo.py#L252-L261)

采用 A 的激光尺度，以 Oxford 独立 TLS 位姿参考评分 A0→C 的相对变换。共 20/20 个事件两端都满足参考时间插值间隔小于 0.25 s。在这些事件上，冻结与 token 写回的平均平移误差分别为 1.23917 m 和 1.24072 m，旋转误差分别为 5.03586° 和 5.04141°。平移改善 9/20 次，旋转改善 10/20 次。C 原生位姿平均改变 12.93 mm 和 0.0416°。这次实验没有把新视觉约束反馈给 FAST-LIO 或 PIN 的全局轨迹，无法据此判断整段定位漂移。

## 复现与产物

work-pc 工程目录为 `/home/asus/Research/revisit-geometry`。权重文件 `weights/lingbot-map.pt` 的 SHA-256 为 `ee665103348e07e6b826d529b8e61de8f413d5432a4f2e84970d6c8fd2e1cd72`。该次使用 CPU FP32 及官方 SDPA 实现。工作站 GPU 查询阻塞，没有进行 GPU 吞吐测量。模型构造函数先尝试读取其默认空路径，随后实验代码加载本地实际 checkpoint 并检查缺失键。

在工程根目录、已有 Oxford 前端和事件数据时，依次运行下列命令。前 3 个脚本按事件保存并复用已完成结果。不同设置请单独指定输出目录，避免混用历史记录。

```sh
bash history_write/run_cpu.sh history_write/experiment.py
bash history_write/run_cpu.sh history_write/source_token.py
bash history_write/run_cpu.sh history_write/dpt_weights.py
bash history_write/run_cpu.sh history_write/window.py
bash history_write/run_cpu.sh history_write/camera.py
/home/asus/miniconda3/envs/lingbot-map/bin/python history_write/score_camera.py
/home/asus/miniconda3/envs/lingbot-map/bin/python history_write/score.py
```

- `runs/history-write/source/<event>/token-edit.npz` 保存 A patch 到空间格的对应关系、8 维校正系数与方向基。
- `runs/history-write/{events,source,head,window}/<event>/` 保存 C 的米制深度数组与各分支实验记录。
- [第一张 C 的图像、激光与五组原始深度](first-c.npz) · [逐事件配对误差](paired.csv) · [完整指标与配对检查](scores.json) · [跨滑窗验证](window.json) · [独立位姿评估](camera.json)
