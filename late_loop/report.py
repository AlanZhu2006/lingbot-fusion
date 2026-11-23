"""Render the late-visit comparison and its measurements from completed work-pc runs."""

import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "runs/late-loop/token-retrieval"
dest = ROOT / "reports/late-loop"
result = json.loads((dest / "results.json").read_text())
retr = json.loads((out / "visits.json").read_text())
names = dict(
    pin_graph="无外加视觉边",
    frozen="冻结几何模型",
    shared8="共享 8 维校正",
    token="分空间格 token TTT",
    head="仅 DPT 权重 TTT",
    repeat="无外加视觉边",
    frozen_repeat="冻结模型的独立复跑",
)
arms = ["frozen", "shared8", "token", "head"]
events = result["events"]
use = [e for e in events if e["accepted"]]
fixed = result["graphs"]["pin-sigma-1"]
simple = result["graphs"]["lio"]
live = result["live"]
assoc = result["graphs"]["association-pin"]


def tab(rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


fixed_table = tab(
    [
        names[k],
        f"{fixed[k]['ate_m']:.6f}",
        f"{fixed[k]['end_m']:.5f}",
        f"{fixed[k]['rpe10_m']:.5f}",
        f"{fixed[k + '_online']['ate_m']:.5f}",
    ]
    for k in ["pin_graph", *arms]
)
live_table = tab(
    [
        names[k],
        f"{v['final']['ate_m']:.5f}",
        f"{v['causal']['ate_m']:.5f}",
        f"{v['final']['end_m']:.5f}",
        v["native_loops"],
        f"{1000 * v['prefix_max_translation_m']:.3f}",
    ]
    for k, v in live.items()
)
edge_table = tab(
    [
        names[k],
        f"{mean(e['depth_mae'][k] for e in use):.4f}",
        f"{mean(e['factor'][k]['m'] for e in use):.4f}",
        f"{mean(e['factor'][k]['deg'] for e in use):.4f}",
        f"{median(e['median_match_pixel_change'][k] for e in use):.4f}",
    ]
    for k in arms
)
sigtable = tab(
    [
        s,
        f"{1000 * (g['token']['ate_m'] - g['head']['ate_m']):+.4f}",
        f"{1000 * (g['token']['end_m'] - g['head']['end_m']):+.3f}",
    ]
    for s in ["0.5", "1", "2"]
    for g in [result["graphs"]["pin-sigma-" + s]]
)
ag = result["association"]
n_assoc = sum(r["accepted"] for r in ag)
path = out / "pin-input"
route = ROOT / "runs/long-oxford"
# One row per method and event, including rejected proposals.
with (dest / "events.csv").open("w", newline="") as f:
    wr = csv.writer(f, lineterminator="\n")
    wr.writerow(
        "event method accepted delay_s inliers parallax_deg held_C_depth_MAE_m loop_translation_error_m loop_rotation_error_deg".split()
    )
    for e in events:
        for k in arms:
            wr.writerow(
                [
                    e["name"],
                    k,
                    e["accepted"],
                    e["bc_s"],
                    e["inliers"],
                    e["median_parallax_deg"],
                    e["depth_mae"][k],
                    e["factor"][k]["m"],
                    e["factor"][k]["deg"],
                ]
            )
frozen_jitter = 1000 * abs(
    live["frozen_repeat"]["final"]["ate_m"] - live["frozen"]["final"]["ate_m"]
)
live_gap = 1000 * (live["token"]["final"]["ate_m"] - live["head"]["final"]["ate_m"])
ranks = []
for q in retr["queries"]:
    if "selected" in q:
        e = next(row for row in retr["events"] if row["name"] == q["selected"])
        ranks.append(
            1
            + next(
                i
                for i, (_, ca, a) in enumerate(q["ranked"])
                if ca == e["cameras"][0] and a == e["indices"][0]
            )
        )
common_section = ""
lead = ""
if "common_live" in result:
    rows = result["common_live"]
    lead = (
        "在相同地图状态分支的完整 2 Hz PIN 回放中，无外加视觉边、冻结视觉模型、共享 8 维、"
        "局部 token 和 DPT 的最终 ATE 分别为 "
        + "、".join(
            f"{rows[k]['final']['ate_m']:.4f}"
            for k in ("repeat", "frozen", "shared8", "token", "head")
        )
        + " m。冻结模型两个相同输入分支的最终 ATE 相差 "
        + f"{1000 * abs(rows['frozen_repeat']['final']['ate_m'] - rows['frozen']['final']['ate_m']):.3f} mm。"
    )
    t = rows["token"]["final"]
    f = rows["frozen"]["final"]
    d = rows["head"]["final"]
    s = rows["shared8"]["final"]
    base = rows["repeat"]["final"]
    ctable = tab(
        [
            names[k],
            f"{v['final']['ate_m']:.6f}",
            f"{v['causal']['ate_m']:.6f}",
            f"{v['final']['end_m']:.6f}",
            v["native_loops"],
        ]
        for k, v in rows.items()
    )
    common_section = f"""## 同一地图状态分支的完整 PIN

在扫描节点 {result["boundary"]["first_factor_frame"]}（从零计数）、加入第一条视觉边之前，复制同一单线程 CPU 进程的 PIN 地图、位姿图、点池和随机数状态。六个分支继续处理相同的余下扫描。所有因子前在线位姿逐元素一致。冻结模型与其重复分支的最终逐节点平移最大差为 {1000 * rows["frozen_repeat"]["max_null_translation_m"]:.6f} mm，最终位姿矩阵逐元素相同的验证结果为 {rows["frozen_repeat"]["identical_final_poses"]}。

| 同状态完整 PIN | 最终 ATE（m） | 在线 ATE（m） | 终点误差（m） | 原生 PIN 回环 |
|---|---:|---:|---:|---:|
{ctable}

冻结模型产生的四条回环已经使全程 ATE 下降 {100 * (base["ate_m"] - f["ate_m"]):.2f} cm。局部 token 减 DPT、冻结和共享 8 维的 ATE 差依次是 {1000 * (t["ate_m"] - d["ate_m"]):+.2f}、{1000 * (t["ate_m"] - f["ate_m"]):+.2f}、{1000 * (t["ate_m"] - s["ate_m"]):+.2f} mm。共享 8 维的最终 ATE、在线 ATE 和终点误差均为本次最低。局部 token 的 10 m 相对平移误差从无视觉边的 {base["rpe10_m"]:.4f} m 变为 {t["rpe10_m"]:.4f} m，远期回环改善整段和终点时，短距离相对运动仍可能变差。这是同一条路线中时间接近的四条边，泛化性仍需独立路线检验。
"""
report = f"""# 第三次到访时，写回历史 token 是否改善定位

Oxford Spires Observatory Quarter 01，同一条 {result["length_m"]:.1f} m 路线。对同一组回访比较 RGB + LiDAR 监督下的场景 token、共享 8 维校正、DPT 深度头以及冻结模型。{lead}固定 10 Hz 后端的 token 与 DPT 最终 ATE 差 {1000 * (fixed["token"]["ate_m"] - fixed["head"]["ate_m"]):+.4f} mm。以下数值反映一条路线上的四条有效视觉边。

## 三次到访和记忆读取

A 初次建档，B 返回后写入，C 再次离开并返回后读取。要求每段至少 20 秒，回访距 A 估计位置不超过 8 m，并在两段路程中分别至少连续 5 秒距 A 达到 15 m。用实际 FAST-LIO2 位姿、标定后针孔图像及三路相机的真实时间戳建立协议。B 至 C 的范围为 {min(e["bc_s"] for e in events):.1f}–{max(e["bc_s"] for e in events):.1f} 秒，中途距 A 最远 {min(e["departure_m"][1] for e in events):.1f}–{max(e["departure_m"][1] for e in events):.1f} m。4 组 A/B 使用了不同朝向的物理相机。所有相机独立矫正到同一内参。

先按过去的 RGB 匹配、估计位置和离开条件建立 A/B 候选档案。五次 C 查询预先按可验证重叠和时间间隔选择。用冻结的 LingBot 图像编码器输出 patch token，经 2×2 空间池化和归一化构成地点描述符。每次仅在 B 已经过去至少 20 秒的记忆中按余弦相似度取前五，再检查几何。各次候选库大小为 {[q["archive_size"] for q in retr["queries"]]}，最终锚点在库中的排名为 {ranks}。共有 {len(events)} 个已知真实回访机会，默认门限送入 {len(use)} 条因子。这个测试不估计全路段未知回访的漏检率或误报率。每个 B 的写入按时间因果重放并单独封存；未把未获选的每一份候选记忆都运行一次 TTT。

地点记忆保留历史关键帧的局部上下文。A 的激光给定度量尺度和空间地址，B 的 RGB 匹配重投影、光度以及激光深度残差用于更新。场景 token 在 LingBot 第 12 个全局注意力块的 QKV 投影前写入，并重建 A patch 的 K/V。共享臂将所有可写空间格绑定到一个 8 维系数。DPT 臂独立使用在 B 学得的完整解码器。步数均以 B 内留出信号选择。系统切走到其他图像后，再恢复该地点的局部上下文查询 C。检索键、C 的像素和评估参考都没有参与 B 的梯度更新。

## 回环约束

在主对照里固定两视图 RGB 匹配、冻结 patch 兼容度权重、共同的 RANSAC 内点和验收。C 的各组深度决定各自的 3D 点；把 C 的点重投影到 A，用相同的鲁棒求解器估计 A←C 的相对变换。门限沿用既有协议的 10 个内点、覆盖度 3.5%、相对 FAST-LIO 的平移创新小于 2 m、旋转创新小于 15°。因子协方差相同，采用 0.3 m / 3° 标准差与 Huber 核。C 深度参考来自严格晚于 C 的独立去畸变激光扫描。相对位姿参考来自 Oxford TLS。下表以通过验收的事件等权平均，最后一列为每个事件内像素位移中位数再取事件中位数。

| 方法 | C 深度 MAE（m） | 回环平移误差（m） | 回环旋转误差（°） | 匹配点投影移动（px） |
|---|---:|---:|---:|---:|
{edge_table}

## 同一后端的结果

固定图使用真实 FAST-LIO2 初始化的 10 Hz PIN-SLAM 输出，包括 {result["graph_frames"]} 个节点、{result["pin_loops"]} 条原生 PIN 回环和完全相同的里程计因子。按 C 到达时刻加入视觉因子，记录 iSAM2 在线结果与最终优化。ATE 用米制刚性对齐；终点误差仅对齐第一帧。10 m RPE 为相隔 10 m 的相对平移 RMSE。所有方法使用同一 TLS 有效时间集合。

| 10 Hz 固定图 | 最终 ATE（m） | 终点误差（m） | 10 m RPE（m） | 在线 ATE（m） |
|---|---:|---:|---:|---:|
{fixed_table}

| 视觉标准差倍数 | token − DPT 最终 ATE（mm） | token − DPT 终点误差（mm） |
|---|---:|---:|
{sigtable}

将同一批视觉边接入只有 FAST-LIO2 里程计的图，未加边的 ATE 为 {simple["pin_graph"]["ate_m"]:.4f} m，冻结、共享 8 维、token 和 DPT 分别为 {simple["frozen"]["ate_m"]:.4f}、{simple["shared8"]["ate_m"]:.4f}、{simple["token"]["ate_m"]:.4f}、{simple["head"]["ate_m"]:.4f} m。此行是删除 PIN 因子后的对照，尚未实现 token 地图的连续 scan-to-map 跟踪。

全链路重跑在 CPU 上处理 578 个 2 Hz 激光关键扫描，各次加载相同 FAST-LIO2 运动估计、配置与种子 42。外部因子到达时原生 PIN 重新做 PGO、移动神经点、重建空间索引、变换训练点池，后面的扫描再参与跟踪建图。两组实验的采样密度和原生 PIN 轨迹不同，绝对 ATE 应在各自表内比较。

{common_section}
## 独立进程的重复性

从头独立启动的 PIN 进程中，token 减 DPT 的最终 ATE 为 {live_gap:+.2f} mm，两个相同冻结配置之间也相差 {frozen_jitter:.2f} mm。表中“前缀差”是第一条外部因子到达前，与无边基线在线平移的最大偏差。这些运行在干预前已分化，方法排序应参考同状态分支。

| 2 Hz 完整 PIN | 最终 ATE（m） | 在线 ATE（m） | 终点误差（m） | 原生 PIN 回环 | 前缀差（mm） |
|---|---:|---:|---:|---:|---:|
{live_table}

## 允许写回的 key 改变关联

另做一组能直接影响匹配的对照。每个 C 图像关键点取四个 A 的 SIFT 候选，使用当前查询 Q 和存档 A 的 K 计算第 12 个全局注意力块的 patch 条件注意力。用描述子距离和注意力共同给候选打分，做唯一性、双视图几何验证和 PnP。冻结、DPT、共享与 token 均采用同一规则。五个机会中取所有分支都通过门限的 {n_assoc} 条边比较。token 相对冻结累计新增 {sum(r["added"] for r in ag)} 个、移除 {sum(r["lost"] for r in ag)} 个经过两视图检查的匹配，包含 RANSAC 内点集合随输入变化的影响。固定 10 Hz PIN 图的 ATE 依次为冻结 {assoc["frozen"]["ate_m"]:.6f} m、共享 {assoc["shared8"]["ate_m"]:.6f} m、token {assoc["token"]["ate_m"]:.6f} m、DPT {assoc["head"]["ate_m"]:.6f} m。该分支仅进行固定图回放。

## 对慢后端设计的含义

这组回访中，历史 token 已经能够影响 C 的几何和匹配，足以改变轨迹，但尚未显示分空间格写入比共享 8 维更有定位价值。局部写入最值得检验的场景，是共享校正后仍有空间不均匀的稳定误差，B 的多模态观测能约束该误差，而 C 的有效匹配恰好落在这些表面上。例如回访门框时，其轮廓和后方墙面需要不同的修正，侧向观察又能用视差区分二者。只在 B 降低深度误差不足以选择这种模型。应在独立路线使用持出回访的正确匹配、错误回环、相对位姿、ATE 和终点漂移检验该假设，比较各方法在匹配歧义、视差大小和激光退化条件下的结果。

目标系统保留 LIN-SLAM 的高频局部里程计、异步关键帧与 map←odom 校正接口。旧地点的 token 子图承担慢分支的几何存储、重定位和可微投影／表面查询，PGO 只更新其 SE(3) 锚。当前实验中保留 PIN 的原生地图用于后端比较。现场部署完整替代 SDF 仍需要可查询的表面、跟踪残差及不确定性，尤其是 LiDAR 输入时的遮挡、可见性和视野外几何。[LIN-SLAM](https://arxiv.org/html/2610.21199v1)

离线训练可以从 ABot-Recon 的 train 分支复用采样、数据混合、因果位姿损失、EMA、验证和断点。其发布模型的短窗口与相邻位姿累积适合做局部几何基线；持久地点索引、B 写回与 C 读出的训练目标需要扩展。建议用 HM3D/MP3D 按建筑划分，采样真正分离的 A、B、C 视角、异地负样本和 LiDAR 退化段。内层只看 B 的真实或模拟传感器，外层只在训练集用 C 的参考相对位姿、重投影与错误回环惩罚来学写入方向和门控。SLAMFormer-∞ 的局部记忆条件和回环触发的姿态与几何迭代可用于设计读写接口；梯度更新场景 token 是另外引入的机制。[ABot-Recon 训练分支](https://github.com/amap-cvlab/ABot-Recon/tree/train) · [SLAMFormer-∞ 第 3 节](https://arxiv.org/html/2608.03429v1)

### 待验证的替代架构

每份地点记忆保存一个关键帧锚位姿、从图像提取的稳定检索描述符、可写的局部 patch token，以及 token 与相机射线、有效 LiDAR 支撑及不确定性的对应关系。关键帧和射线共同提供坐标语义。世界坐标由锚位姿变换得到，图优化后重新变换锚即可。读出器应能按视角输出局部三维点、法向与置信度，进而给新的激光扫描形成点到平面的残差。这一接口补上用 token 取代 SDF 后丢失的可查询表面。

B 到达时，先做地点与静态几何验证，固定旧子图锚和局部尺度；用 RGB 重投影、可见激光表面距离和有协方差的惯性相对运动约束交替求解位姿与受限的场景 token 校正。保留未参与更新的传感器样本检验写回，防止把错误的位姿或动态遮挡永久写入地图。C 从库里召回旧子图，用历史 token 与当前图像决定对应和几何，输出包含相对 SE(3)、信息矩阵、残差支持的回环边。PGO 后对受影响的相邻子图做 SLAMFormer 式条件细化，再供后来的查询读取。在线高频里程计只接收异步 map←odom 修正。

### 如何组织离线训练

按建筑划分 MP3D/HM3D 的训练、验证和保留测试集。利用场景 mesh 和模拟器生成标定 RGB、稀疏 LiDAR、遮挡掩码与参考位姿；模拟扫描线与 IMU 必须注明传感器模型。一个 episode 给出 A、B、异地干扰段、C 和外观相似的错地点，留出 C 的视角与射线。平移视差、只有旋转、激光退化、跨相机与相似走廊应有各自的留出结果。场景划分要先于轨迹生成。

1. 用 ABot 的多源加载和相对位姿、局部点图损失训练基本读出，并保留原始冻结模型作为基线。默认配置中相对相机损失的最大配对间隔为 11 个采样帧。应显式从访问 ID 建立远期 A-C 配对，不能仅仅把短窗口采样器的步长调大。
2. 内循环冻结主干，只让 B 的 RGB 与激光监督更新旧地点的 token。外循环以训练集 C 的回环相对位姿误差、可靠关联与错误地点拒绝为目标，学习写入方向、幅度和置信度。训练时可用可微加权位姿求解，推理时仍以鲁棒几何验收。真实评测的 C 参考只进评分器。
3. 在相同检索预算、图、回环验收和延迟下比较冻结、按地点 DPT、共享 8 维、局部 token。报告地点识别、匹配、回环边、轨迹四个阶段，按独立路线重复。增加远期位姿边的可观测性并超过空差复跑波动，才有理由用更复杂的写入器。

![回访与轨迹差异](later-revisits.png)

复现实验的顺序见源码目录中的 README。[逐事件指标](events.csv) · [完整结果](results.json) · [检索排名](retrieval.json)
"""
(dest / "RESULTS.md").write_text(report)
(dest / "retrieval.json").write_text(
    json.dumps(dict(queries=retr["queries"]), indent=2)
)

if "common_live" in result:
    import hashlib
    import subprocess
    import numpy as np

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    visual = out / "pin-input" / "visual.json"
    (dest / "factors.json").write_bytes(visual.read_bytes())
    dense_graph = np.load(out / "pin-sigma-1.npz")
    exported = dict(
        graph_time=np.load(route / "rate10/pin-fast/trajectory.npz")["time"]
    )
    for k in ["pin_graph", *arms]:
        exported["graph_" + k] = dense_graph[k]
    manifest = dict(
        boundary=result["boundary"],
        primary_factors_sha256=digest(visual),
        upstream={
            name: subprocess.check_output(
                ["git", "-C", str(ROOT / "third_party" / name), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            for name in ("lingbot-map", "PIN_SLAM")
        },
        event_inputs={
            e["name"]: digest(out / "events" / e["name"] / "input.npz")
            for e in result["events"]
        },
        saved_pin_graph_sha256=digest(route / "rate10/pin-fast/trajectory.npz"),
        common_trajectories={},
    )
    for k in result["common_live"]:
        path = out / "pin-input/common-state" / k / "trajectory.npz"
        data = np.load(path)
        exported["live_" + k] = data["pgo"]
        exported["causal_" + k] = data["causal"]
        exported["live_time"] = data["time"]
        manifest["common_trajectories"][k] = digest(path)
    np.savez_compressed(dest / "paired-trajectories.npz", **exported)
    (dest / "verification.json").write_text(json.dumps(manifest, indent=2))
