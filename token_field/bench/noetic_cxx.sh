#!/bin/sh
# Match the distribution PCL/Eigen ABI in code that shares aligned point buffers.
export CUDA_VISIBLE_DEVICES=''
exec "$@" -march=x86-64 -mtune=generic
