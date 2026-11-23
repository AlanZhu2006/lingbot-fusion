"""Render the audit report from sealed trajectory and factor scores."""

import json
import sys
from pathlib import Path
import numpy as np

s = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
lines = []


def para(t):
    lines.extend([t, ""])


def table(head, rows):
    lines.extend(
        ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
    )
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")


def cm(v):
    return f"{100 * v:.2f}"


def pair_rows(mapping):
    return [
        [label] + [cm(m[k]) for k in ("ate_m", "rpe10_m", "rpe50_m", "end_m")]
        for label, m in mapping
    ]


f = s["variants"]["full"]
sp = s["variants"]["sparse"]
c = s["closed_loop"]
hi = s["high_rate"]
b = s["baselines"]
para("# Oxford Spires 长序列定位实验")
para(
    f"在 Observatory Quarter 01 的 {s['length_m']:.1f} 米、{s['time_s']:.1f} 秒上，比较共享 8 维解析校正、每个空间单元的 8 维解析校正，以及 LingBot 原生 token 梯度更新。主实验有 {s['fast']['poses']} 个 FAST-LIO2 位姿、{s['scored']} 个后端关键帧和 {f['accepted']} 条配对视觉约束。轨迹与回环因素的参考位姿均来自 Oxford 的 TLS 配准结果。数据集给出的参考轨迹准确度约为 1–2 厘米。[Oxford 评测定义](https://github.com/ori-drs/oxford_spires_dataset/wiki/Ground-Truth)"
)
para("## 整个系统的结果")
para(
    "下表使用相同的 578 个时间戳。ATE 为刚体对齐后的平移均方根误差，全程保持米制尺度。RPE 按参考轨迹行进 10 米或 50 米取相对位姿，报告平移误差的均方根。终点误差只在起点对齐一次。各列单位均为厘米，越小越好。主对照采用随机种子 42。"
)
table(
    ["轨迹", "ATE", "10 m RPE", "50 m RPE", "终点"],
    pair_rows(
        [
            ("FAST-LIO2", b["lio"]),
            (
                "10 Hz PIN，匀速初值，共用去畸变扫描",
                hi["pin-uniform"]["on_common_nodes"],
            ),
            ("10 Hz PIN，FAST-LIO2 增量初值", hi["pin-fast"]["on_common_nodes"]),
            ("2 Hz PIN，匀速初值", b["uniform_pin"]),
            ("2 Hz PIN，FAST-LIO2 增量初值", b["pgo"]),
            ("2 Hz PIN，加共享 8 维，反馈地图", c["closed-full-shared"]["final"]),
            (
                "2 Hz PIN，加每区域 8 维解析校正，反馈地图",
                c["closed-full-cell8"]["final"],
            ),
            ("2 Hz PIN，加 token TTT，反馈地图", c["closed-full-token"]["final"]),
            ("2 Hz PIN，按验证门限选择，反馈地图", c["closed-full-selective"]["final"]),
        ]
    ),
)
para(
    f"2 Hz PIN 原生确认 {s['pin_loops']} 个 LiDAR 回环，10 Hz 匀速初值和前端增量初值分别确认 {hi['pin-uniform']['lidar_loops']} 和 {hi['pin-fast']['lidar_loops']} 个。降采样会改变帧间运动、每米建图更新次数和以帧计数的回环机会。2 Hz 匀速初值的失败应放在这一设置下理解。"
)
para(
    f"10 Hz 时，匀速初值的 PIN 从纯里程计 ATE {cm(hi['pin-uniform']['on_common_odom']['ate_m'])} cm 经原生回环优化到 {cm(hi['pin-uniform']['on_common_nodes']['ate_m'])} cm。FAST-LIO2 增量初值的 PIN 从 {cm(hi['pin-fast']['on_common_odom']['ate_m'])} cm 到 {cm(hi['pin-fast']['on_common_nodes']['ate_m'])} cm。后者每帧从 LIO 提供的初值开始，最终增量由 PIN 的 SDF 配准决定。两次运行得到的原生回环集合也不同，现有实验无法把差距单独归给初值、地图学习或回环中的某一环。"
)
para("## 在线发布与最终回看")
para(
    f"下表的在线 ATE 使用 {hi['nodes']} 个可评分的前端时间戳。每个时间戳只使用最近已经到达的 PIN 位姿校正，再复合 FAST-LIO2 增量。原生反馈会修正神经点、重建空间索引、移动建图样本，并令后续扫描重新对齐到修正后的地图。视觉因素在后端关键帧到达时投递，离线重放省略了真实部署中的队列与推理延迟。"
)
table(
    [
        "慢端观测",
        "更新",
        "在线 10 Hz ATE（cm）",
        "最终关键帧 ATE（cm）",
        "最终 50 m RPE（cm）",
        "最终终点（cm）",
    ],
    [
        [
            label,
            arm,
            cm(m["online_10hz"]["ate_m"]),
            cm(m["final"]["ate_m"]),
            cm(m["final"]["rpe50_m"]),
            cm(m["final"]["end_m"]),
        ]
        for label, arm, m in [
            ("完整", "无相机", c["closed-full-repeat"]),
            ("完整", "共享 8 维", c["closed-full-shared"]),
            ("完整", "token TTT", c["closed-full-token"]),
            ("1/8", "共享 8 维", c["closed-sparse-shared"]),
            ("1/8", "token TTT", c["closed-sparse-token"]),
        ]
    ],
)
para(
    "完整观测下用三个种子重新训练各自序列的 PIN 神经场。视觉因子在各组保持相同。下表的差值为 token 减共享，正值表示 token 误差更大。三个种子覆盖同一段实测路线。"
)
rows = []
for seed in (42, 43, 44):
    suffix = "" if seed == 42 else f"-seed{seed}"
    aa = c["closed-full-shared" + suffix]
    bb = c["closed-full-token" + suffix]
    rr = c["closed-full-repeat" + suffix]
    rows.append(
        [
            str(seed),
            cm(rr["final"]["ate_m"]),
            cm(aa["final"]["ate_m"]),
            cm(bb["final"]["ate_m"]),
            f"{1000 * (bb['final']['ate_m'] - aa['final']['ate_m']):+.2f}",
            f"{1000 * (bb['online_10hz']['ate_m'] - aa['online_10hz']['ate_m']):+.2f}",
            f"{1000 * (bb['final']['end_m'] - aa['final']['end_m']):+.2f}",
        ]
    )
table(
    [
        "种子",
        "无相机最终 ATE（cm）",
        "共享最终 ATE（cm）",
        "TTT 最终 ATE（cm）",
        "最终 ATE 差（mm）",
        "在线 ATE 差（mm）",
        "终点差（mm）",
    ],
    rows,
)
para("## 在同一张图上隔离 token 的作用")
para(
    "下表固定 PIN 的里程计边、原生回环、图优化器、视觉候选、PnP 内点及因素权重。所有视觉分支都使用同一套显式表面混合。固定因素能识别更新本身的影响。原生反馈还会改变后续的扫描配准，因而可产生不同的轨迹。"
)
table(
    ["固定图分支", "完整观测 ATE（cm）", "1/8 观测 ATE（cm）", "完整观测终点（cm）"],
    [
        [
            label,
            cm(f["metrics"][a]["ate_m"]),
            cm(sp["metrics"][a]["ate_m"]),
            cm(f["metrics"][a]["end_m"]),
        ]
        for a, label in [
            ("pin_graph", "无视觉"),
            ("explicit", "冻结深度加显式表面"),
            ("shared", "共享 8 维"),
            ("cell8", "每区域 8 维解析解"),
            ("token", "token TTT"),
            ("selective", "通过验证才用 TTT"),
        ]
    ],
)
para(
    "10 Hz 原生 PIN 的图也重放了同样的视觉测量，并按图节点的实际时刻重新计算相机到节点的变换。视觉端沿用 2 Hz 地图快照，这个对照检验更密的轨迹骨架能否放大同一组视觉修正。"
)
table(
    ["10 Hz PIN 图", "无视觉 ATE（cm）", "共享 ATE（cm）", "TTT ATE（cm）"],
    [
        [label]
        + [
            cm(v["dense_pin_graph"][a]["ate_m"])
            for a in ("pin_graph", "shared", "token")
        ]
        for label, v in (("完整", f), ("1/8", sp))
    ],
)
para("## 何时值得付出更新成本")
for label, v in (("完整观测", f), ("慢端保留 1/8 测距", sp)):
    e = v["events"]
    timing = v["warm_median_ms"]
    wins = sum(x["token_m"] < x["shared_m"] for x in e)
    sup = sum(x["token_support"] < x["shared_support"] for x in e)
    diff = np.array([x["switch_ate_mm"] for x in e])
    para(
        f"**{label}。** {len(e)} 个回环中，TTT 在 {sup} 个上降低了留出测距的误差，在 {wins} 个上降低了相对平移误差。逐一将单条边由共享替换为 TTT，其余保持共享，有 {(diff < 0).sum()} 次全程 ATE 下降，单次变化范围为 {diff.min():+.3f} 到 {diff.max():+.3f} 毫米。预设 B 帧门限尝试 {v['attempted']} 次，最终选择 TTT {v['selected']} 次。热启动更新中位耗时分别为共享 {timing['shared_ms']:.2f} ms、每区域解析解 {timing['cell8_ms']:.2f} ms、原生 TTT {timing['token_ms']:.2f} ms，耗时未包含公共图像编码、匹配和图优化。共享在 CPU 求解，TTT 在工作站 GPU 反传。"
    )
e = next(x for x in f["events"] if x["select_token"])
para(
    f"唯一通过预设门限的完整观测事件为 {e['name']}。留出测距的平均绝对对数误差从 {e['shared_support']:.4f} 降至 {e['token_support']:.4f}，回环平移误差从 {cm(e['shared_m'])} cm 降至 {cm(e['token_m'])} cm。仅替换这一条边，全程 ATE 变化 {e['switch_ate_mm']:+.3f} mm。局部平移误差的标量大小无法描述这条六自由度约束将把全图拉向哪个方向。"
)
para(
    "作为独立诊断，取 A 和 C 图像之后的首个可用激光扫描，排除已作慢端支持的扫描，用 FAST-LIO2 提供相对运动初值做 GICP。它比主视觉管道多读取两圈实测 LiDAR。"
)
table(
    ["回环测量", "相对平移误差中位数（cm）"],
    [
        [label, cm(float(np.median([x[arm + "_m"] for x in f["events"]])))]
        for label, arm in [
            ("共享 8 维视觉 PnP", "shared"),
            ("token TTT 视觉 PnP", "token"),
            ("实测点云 GICP", "gicp"),
        ]
    ],
)
para(
    f"保留 FAST-LIO2 的里程计边，仅加视觉门限通过的回环，完整观测的共享与 token ATE 分别为 {cm(f['lio_visual_only']['shared']['ate_m'])} 和 {cm(f['lio_visual_only']['token']['ate_m'])} cm。相同候选换成 GICP 因素，ATE 为 {cm(f['laser_lio_only']['gicp']['ate_m'])} cm。该路线首先需要校准哪些视觉因素应该进入强 LiDAR 轨迹。"
)
para("## 复现实验的关键选择")
para(
    "1. FAST-LIO2 处理原始 Hesai QT64 的逐点时间、强度与线号，以及实测 IMU。适配层只转换消息、驱动官方节点并导出状态与去畸变扫描。PIN-SLAM 使用上游 SDF tracking、mapping、回环和 PGO，选用 NCD 128 配置，地图体素 0.4 m，建图 10 次迭代、batch 4096，回环检查间隔 20 帧。GT 文件只由评分器打开。[FAST-LIO 源码](https://github.com/hku-mars/FAST_LIO) · [PIN-SLAM 源码](https://github.com/PRBonn/PIN_SLAM)"
)
para(
    "2. 搜索超过 30 秒、估计距离小于 12 米且视向相容的旧关键帧，再用 SIFT 与对极几何验证。首次访问 A 的测距给冻结深度定尺度，重访的 B0、B1 写入场景状态。地址来自 B0 之前一个后端节点的原生 PIN 空间地图。原生 TTT 在每个可访问空间单元学习 8 个系数，经过模拟训练冻结的通道方向，写入 LingBot 的四层 DPT 深度输入。每次 Adam 三步，步长 0.2。共享方法为当前重访求一组 8 维系数。观测密度实验固定前端、PIN 地图和相机输入，仅将慢端测距保留 1/8。[LingBot-Map](https://github.com/Robbyant/lingbot-map)"
)
para(
    "3. 留出 B 帧每五个返回中的一个用于验证。后续 C 图像的匹配点用已冻结的地图估深，和历史 A 图像构成长期 PnP。各分支复用显式表面分支取得的 RANSAC 内点及固定鲁棒权重。旋转标准差设为 3°，平移 0.30 m。0.5 倍和 2 倍标准差的结果保存在评分文件。回环窗口采用七张图像重放 LingBot，视觉因素通过真正的 PIN 神经图反馈验证。跨随机种子或改变后端频率时复用已经生成的同一组视觉因素。"
)
para(
    "4. 20 条约束集中在同一次折返，当前观测来自起点后约 221–264 秒，跨访间隔约 217–225 秒。候选检索依赖前端位置先验，至多 12 米的搜索距离限制了对大漂移重定位的外推。在线校正、最终 ATE、终点误差和固定长度 RPE 衡量不同效果。"
)
para(
    "完整数值、逐事件结果和扫描控制条件见同目录的 scores.json。工作站原始实验目录为 `/home/asus/Research/revisit-geometry/runs/long-oxford`。"
)
out.write_text("\n".join(lines).rstrip() + "\n")
