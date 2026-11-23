"""Create an isolated catkin source tree. Keep FAST-LIO2 estimation and scan matching upstream."""

import argparse
import shutil
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("upstream", type=Path)
p.add_argument("workspace", type=Path)
args = p.parse_args()
assert (args.upstream / "include/ikd-Tree/ikd_Tree.cpp").is_file(), (
    "Initialize FAST-LIO git submodules before staging"
)
src = args.workspace / "src"
out = src / "fast_lio"
if not out.exists():
    shutil.copytree(args.upstream, out, ignore=shutil.ignore_patterns(".git", "*.pcd"))
node = out / "src/laserMapping.cpp"
s = (args.upstream / "src/laserMapping.cpp").read_text()
for before, after in [
    (
        "int main(int argc, char** argv)",
        '#include "replay.hpp"\nint main(int argc, char** argv)',
    ),
    ("    while (status)", "    OxfordReplay replay;\n    while (status)"),
    (
        "        ros::spinOnce();",
        "        if (!replay.pump()) break;\n        ros::spinOnce();",
    ),
    (
        "            publish_odometry(pubOdomAftMapped);",
        "            replay.record();\n            publish_odometry(pubOdomAftMapped);",
    ),
]:
    assert s.count(before) == 1, before
    s = s.replace(before, after)
node.write_text(s)
shutil.copyfile(Path(__file__).with_name("replay.hpp"), out / "src/replay.hpp")
(out / "Log").mkdir(exist_ok=True)
cmake = out / "CMakeLists.txt"
s = (
    (args.upstream / "CMakeLists.txt")
    .read_text()
    .replace('SET(CMAKE_BUILD_TYPE "Debug")', 'SET(CMAKE_BUILD_TYPE "Release")')
)
s += "\nadd_dependencies(fastlio_mapping ${catkin_EXPORTED_TARGETS} ${PROJECT_NAME}_generate_messages_cpp)\n"
cmake.write_text(s)
msg = src / "livox_ros_driver"
(msg / "msg").mkdir(exist_ok=True, parents=True)
rev = "3d240d5666129e1a3052e78ee8487a04b08fdda3"
for f in ("CustomPoint.msg", "CustomMsg.msg"):
    (msg / "msg" / f).write_bytes(
        urllib.request.urlopen(
            f"https://raw.githubusercontent.com/Livox-SDK/livox_ros_driver/{rev}/livox_ros_driver/msg/{f}",
            timeout=40,
        ).read()
    )
(msg / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.0.2)
project(livox_ros_driver)
find_package(catkin REQUIRED COMPONENTS message_generation std_msgs)
add_message_files(FILES CustomPoint.msg CustomMsg.msg)
generate_messages(DEPENDENCIES std_msgs)
catkin_package(CATKIN_DEPENDS message_runtime std_msgs)
""")
(msg / "package.xml").write_text(
    """<package format="2"><name>livox_ros_driver</name><version>0.0.1</version><description>Upstream message declarations for offline replay.</description><maintainer email="local@example.org">Research</maintainer><license>MIT</license><buildtool_depend>catkin</buildtool_depend><build_depend>message_generation</build_depend><exec_depend>message_runtime</exec_depend><depend>std_msgs</depend></package>"""
)
