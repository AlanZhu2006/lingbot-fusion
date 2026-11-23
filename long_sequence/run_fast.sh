#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=runs/long-oxford
mkdir -p "$root/fast/deskew"
docker run --rm --user "$(id -u):$(id -g)" --memory=16g --memory-swap=16g --cpus=3 -v "$PWD:/proj" -w "/proj/$root/catkin" -e HOME=/tmp -e ROS_HOME=/tmp/ros -e ROS_HOSTNAME=localhost -e LIO_INPUT="/proj/$root/input" -e LIO_OUT="/proj/$root/fast" ros:noetic-perception bash -c '
set -e
source devel/setup.bash
roscore > /tmp/master.log 2>&1 &
for n in {1..50};do if rosparam list >/dev/null 2>&1;then break;fi;sleep .2;done
rosparam load "$LIO_INPUT/fast.yaml"
exec devel/lib/fast_lio/fastlio_mapping' > "$root/fast/replay.log" 2>&1
