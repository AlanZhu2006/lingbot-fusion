"""Stage pristine upstream FAST-LIO and compile the offline instrumented front on CPU."""
from pathlib import Path
import os
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UP = ROOT / "third_party/FAST_LIO"
RUN = ROOT / "runs/token-field-gate1b-001"
WS = RUN / "catkin"
IMAGE = "ros:noetic-perception"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Upstream anchor missing or ambiguous: {old}")
    return text.replace(old, new)


def build():
    dst = WS / "src/fast_lio"
    shutil.copytree(UP, dst, ignore=shutil.ignore_patterns(".git", "*.pcd"), dirs_exist_ok=True)
    shutil.copytree(ROOT / "runs/long-oxford/catkin/src/livox_ros_driver",
                    WS / "src/livox_ros_driver", dirs_exist_ok=True)
    node = dst / "src/laserMapping.cpp"
    s = node.read_text()
    for old, new in [
        ("void h_share_model(", '#include "replay_instrumented.hpp"\n\nvoid h_share_model('),
        ("    laserCloudOri->clear();", "    auto &replay = replay_writer();\n    replay.begin_iteration(s);\n    laserCloudOri->clear();"),
        ("    solve_time += omp_get_wtime() - solve_start_;", "    replay.capture_jacobian(ekfom_data.h_x, effct_feat_num, res_mean_last, LASER_POINT_COV);\n    solve_time += omp_get_wtime() - solve_start_;"),
        ("    while (status)", "    auto &replay = replay_writer();\n    while (status)"),
        ("        ros::spinOnce();", "        if (!replay.pump()) break;\n        ros::spinOnce();"),
        ("p_imu->Process(Measures, kf, feats_undistort);\n            state_point = kf.get_x();",
         "p_imu->Process(Measures, kf, feats_undistort);\n            state_point = kf.get_x();\n            replay.record_prior(state_point, kf.get_P());"),
        ("            publish_odometry(pubOdomAftMapped);", "            replay.record();\n            publish_odometry(pubOdomAftMapped);"),
    ]:
        s = replace_once(s, old, new)
    node.write_text(s)
    transport = (ROOT / "long_sequence/replay.hpp").read_text()
    (dst / "src/replay.hpp").write_text(replace_once(transport, "public:", "public:\n    int scan_id() const { return scan; }"))
    shutil.copyfile(HERE / "replay_instrumented.hpp", dst / "src/replay_instrumented.hpp")
    cmake = dst / "CMakeLists.txt"
    text = replace_once(cmake.read_text(), 'SET(CMAKE_BUILD_TYPE "Debug")', 'SET(CMAKE_BUILD_TYPE "Release")')
    cmake.write_text(text + "\nadd_dependencies(fastlio_mapping ${catkin_EXPORTED_TARGETS} ${PROJECT_NAME}_generate_messages_cpp)\n")
    with (RUN / "build.log").open("w") as log:
        subprocess.run(["docker", "run", "--rm", "--pull=never", "--network=none", "--runtime=runc",
                        "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                        "-e", "CUDA_VISIBLE_DEVICES=", "-v", f"{WS}:/catkin", "-w", "/catkin",
                        IMAGE, "catkin_make", "-DCMAKE_BUILD_TYPE=Release", "-j3"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    build()
