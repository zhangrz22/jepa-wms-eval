#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export OPTCEM_METHOD=original-cem CEM_TIMING_FOUR=1 OPTCEM_GPUS=6,7,8,9
root=/data3/zhangrongzhou/world-model/original-cem/timing-four-v1
exec bash research/optcem/launch.sh "$root"
