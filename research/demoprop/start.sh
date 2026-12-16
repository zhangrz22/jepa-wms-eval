#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
root=/data3/zhangrongzhou/world-model/demoprop/restrict-v1
mkdir -p "$root"
nohup bash research/demoprop/launch.sh </dev/null >>"$root/scheduler.log" 2>&1 &
pid=$!
sleep 2
if ! kill -0 "$pid" 2>/dev/null; then
    tail -15 "$root/scheduler.log"
    exit 1
fi
echo "$pid" > "$root/scheduler.pid"
echo "DemoProp PID=$pid   $root/scheduler.log"
