# 工程说明 · 一次观测如何改变地图和位姿

## 一次回放的时序

| 时刻 | 实际发生什么 | 实现入口 |
|---|---|---|
| 快前端 | 读取旋转 LiDAR 与 IMU，产生 10 Hz 位姿和去畸变扫描。慢后端以相邻前端位姿增量传播上一次发布的估计 | [FAST-LIO2 回放桥接](../long_sequence/replay.hpp) · [Oxford 图像、内外参与扫描读取](../late_loop/visits.py) |
| 当前帧定位 | 最多取三个最近已提交锚点。旧表面的三维特征到当前匹配像素产生重投影残差，当前视场的激光点到旧表面产生点到平面残差，共同求一个 SE(3) 修正。覆盖、可观测性和留出残差决定是否形成候选 | [Surface.decode 与 register](../token_surface/registration.py) |
| 当前帧写图 | 每两个相机帧提交一份地图。每 16 个新帧建立局部上下文，前两视图用激光定尺度。第五个上下文视角用 RGB 和测距对历史 patch 反传，在第 12 个全局注意力块的 QKV 投影前写入，再重建 K/V、重解码旧锚点。版本从下一帧才可见 | [上下文、写盘、恢复](../token_surface/replay.py) · [历史 token 投影](../history_write/source_token.py) · [B 帧损失](../history_write/observations.py) |
| 独立验收 | 另一圈物理激光检查候选对多个方位的表面配准是否优于传播初值。被否决时发布传播位姿。这组扫描与慢后端拟合和建图所用的扫描编号不相交，FAST-LIO2 本身用过原始激光流 | [LaserWitness](../token_surface/validate_motion.py) |
| 回环及发布 | 用首次发布的冻结 token 描述符排历史候选。离开过至少 12 m 且相隔至少 35 s 才进入检索。前六个候选经过 PnP、联合配准和留出观测验证后才能向 iSAM2 加边，后续查询使用更新后的锚位姿 | [retrieve、loop_candidate 和 PoseGraph](../token_surface/loop_backend.py) |
| 回访时再写一次 | 从共同的已验证回环分叉。各组先接受同一时刻的图状态，再重建旧锚与本次表面。后续读取、位姿提议、激光是否采纳分别记录 | [event_maps 与 run](../token_surface/revisit.py) · [复核时读取的 6 帧](../reports/token-surface/return-pose-proposals.json) |

普通连续定位和回环共享同一个 `register`。局部验收与加回环的回放读取各自已经生成的地图库。普通图校正会移动锚位姿，封存窗口的梯度沿用生成该库时的因果轨迹。用于隔离「回环之后再训练一次」的入口是 `revisit.py`。这一区别影响“闭环训练”可声称的范围。

## 数据和坐标约定

- 地图的持久状态含四级 FP16 解码输入 token、历史 RGB、米制尺度、内参、锚帧编号和激光支持。原深度头以 FP32 重解码为当前锚相机坐标中的深度、三维点及法向。查询接口按相机视角返回表面。PIN 的连续空间 SDF 只出现在早期 PIN 基线。
- Oxford 读取器把三路曝光对齐到 cam0 的时间集合。主试验使用 cam0，三路图像目录和标定均为加载依赖。扫描使用曝光前最近的完整扫描，FAST 位姿插值到曝光时刻。评估发布时显式计入等待下一条前端里程计的时间。[数据读取](../late_loop/visits.py) · [发布与评分](../token_surface/score.py)
- 相机位姿是 `T_world_camera`。乘标定的 `T_cam_lidar` 得到评分所需的雷达机体位姿。TLS 参考经过时间覆盖检查与机体坐标换算，再用于评分。在线 ATE 对预测和参考做刚体对齐。终点误差和漂移曲线只对齐起始位姿。比较不同分支时保持时间戳、尺度和参考掩码一致。[参考读取](../late_loop/evaluate.py) · [指标公式](../long_sequence/trajectory_metrics.py)
- 共享 8 维将可写空间格绑定到同一组八个系数，分区 TTT 给不同空间格各自的系数。DPT 是把多级 token 转成逐像素深度的解码头。`head` 表示更新 DPT 权重，`context` 表示在回访处重读上下文、冻结参数，`reference` 表示沿用原图。[真实回访和所选梯度步数](../reports/token-surface/return-writes.json)
- SLAMFormer-∞ 在本主线提供按估计相对位姿重读多视图的设计思路。具体实现是 133 参数的注意力读出器，MP3D 的 5 栋训练、2 栋选轮次，另有 3 栋 MP3D 及 3 栋 HM3D 做测试。早期模拟试验另用过 SLAM-Former V1.1。ABot 是工作区内的备选研究代码，当前 Oxford 运行使用 LingBot。[读出器](../token_surface/conditional.py) · [训练入口](../token_surface/train_reader.py) · [建筑、划分与结果](../reports/token-surface/reader-training.json)

## 从结果反查故障

| 你要查什么 | 打开哪个文件 | 怎样解释 |
|---|---|---|
| B 是否真的更改了旧地图 | [writes.csv](../reports/token-surface/writes.csv) | 对比各模态梯度、选中步数、留出损失与旧锚点深度是否改变 |
| 后续查询是否真的读到旧锚点 | [registration.csv](../reports/token-surface/registration.csv) 与工作站 `runs/token-surface/route/frames.jsonl` | 用帧号连接读取记录、地图版本及提交时刻。写盘文件名包含运行尝试号 |
| 谁提出了位姿，谁否决了它 | [return-pose-proposals.json](../reports/token-surface/return-pose-proposals.json) | 逐帧比较原里程计、地图候选及独立激光。候选改变与最终轨迹改变是两项独立观测 |
| 是否找回了正确地点，边本身质量怎样 | [loop-factors.json](../reports/token-surface/loop-factors.json) 与 [validation.json](../reports/token-surface/validation.json) | 查看检索机会、独立检验、相对平移和转角误差，以及同状态分叉对照 |
| 分帧位姿文件用什么坐标和时间 | [score.py](../token_surface/score.py) 与 [汇总导出](../token_surface/report.py) | `route/tracks.npz` 保存相机位姿。`body-trajectories.npz` 和 `validated-trajectories.npz` 是评分机体系。`published-10hz.npz` 含发布时刻使用的源关键帧索引 |
| 可否把分区校正作为默认 | [窗口配对结果](../reports/token-surface/write-conditions.json) | 每组只有 11 个窗口。高空间误差变化组分区在 7 个窗口胜出，平均少约 5 cm。低变化组平均多约 2.6 cm。此诊断来自同一路线 |

## 接手后的第一项研究改动

第 36→300 帧是同一路线上有实测依据的入口。匹配后回环边的相对转角误差从前端的 0.334° 降到 0.157°，相对平移误差从 4.00 cm 变到 4.80 cm。当前回环噪声使用固定的 3° 和 0.30 m。可以先在 `PoseGraph` 替换回环边的不确定度模型，保留现有候选、初值、位姿因子与鲁棒核作为对照。

把 FAST-LIO2、冻结地图、共享 8 维和分区 TTT 放在同一时间集合上，分别报在线 ATE、起点对齐的终点误差、10 m RPE、平移与旋转分量，以及实际采纳了多少次修正。用另一条带参考的路线检验能否选择值得信任的运动方向。已选回环可验证实现，方法收益仍需独立路线支持。现阶段尚未实测机载 GPU 的端到端实时性。
