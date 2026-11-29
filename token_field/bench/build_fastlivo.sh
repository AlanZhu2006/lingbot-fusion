#!/usr/bin/env bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES=''
root=$(cd "$(dirname "$0")/../.." && pwd)
dest="$root/runs/token-field-sota-bench/fast_livo2"
cache=/home/alan/.cache/sota_bench_repos
mkdir -p "$dest/catkin/src"
docker run --rm --pull=never --runtime=runc --network=none --cpus=5 --memory=22g \
  --user "$(id -u):$(id -g)" -e CUDA_VISIBLE_DEVICES= -e HOME=/tmp \
  -v "$cache:/repos:ro" -v "$dest/catkin:/catkin" -v "$root/token_field/bench:/bench:ro" \
  -w /catkin ros:noetic-perception bash -ec '
source /opt/ros/noetic/setup.bash
# Build-space sources are private copies. GCC 9 needs the std::complex setters.
if [ ! -e sophus-src ]; then
  mkdir sophus-src
  cp -r /repos/Sophus/{cmake_modules,sophus,CMakeLists.txt,SophusConfig.cmake.in} sophus-src/
  sed -i "s/real() = 1\.;/real(1.);/; s/imag() = 0\.;/imag(0.);/" sophus-src/sophus/so2.cpp
fi
cmake -S sophus-src -B sophus-build -DCMAKE_INSTALL_PREFIX=/catkin/local_deps -DCMAKE_CXX_COMPILER_LAUNCHER=/bench/noetic_cxx.sh -DCMAKE_CXX_FLAGS=-Wno-error=deprecated-copy
cmake --build sophus-build --target Sophus -j4
cmake --install sophus-build
# a621ff exports its config in the build tree only.
mkdir -p local_deps/share/Sophus/cmake
cat >local_deps/share/Sophus/cmake/SophusConfig.cmake <<EOF
set(Sophus_FOUND TRUE)
set(Sophus_INCLUDE_DIRS /catkin/local_deps/include)
set(Sophus_LIBRARIES /catkin/local_deps/lib/libSophus.so)
set(Sophus_LIBRARY_DIR /catkin/local_deps/lib)
EOF
if [ ! -d src/fast_livo ]; then
  mkdir -p src/fast_livo
  cp -r /repos/FAST-LIVO2/{include,src,CMakeLists.txt,package.xml,Log} src/fast_livo/
  ln -s /repos/rpg_vikit/vikit_common src/vikit_common
  ln -s /repos/rpg_vikit/vikit_ros src/vikit_ros
fi
export LIBRARY_PATH=/catkin/local_deps/lib
export LD_LIBRARY_PATH=/catkin/local_deps/lib:$LD_LIBRARY_PATH
catkin_make -DCMAKE_CXX_COMPILER_LAUNCHER=/bench/noetic_cxx.sh -DCMAKE_PREFIX_PATH="/catkin/local_deps;/opt/ros/noetic" -DCATKIN_ENABLE_TESTING=OFF -j4 fastlivo_mapping
if [ -f /bench/oq01_livo_replay.cpp ]; then
  if ! grep -q oq01_replay src/fast_livo/CMakeLists.txt; then
    cat >>src/fast_livo/CMakeLists.txt <<EOF

add_executable(oq01_replay /bench/oq01_livo_replay.cpp)
get_target_property(mapping_libs fastlivo_mapping LINK_LIBRARIES)
target_link_libraries(oq01_replay \${mapping_libs})
EOF
  fi
  catkin_make -j3 oq01_replay
fi
'
