#!/bin/bash
# Takes about 90 seconds, 45 MB of disk for that time. What one core can read, and products of 1 to 6 rows at that limit.
set -e
cd "$(dirname "$0")"
command -v rustc >/dev/null || export PATH="$HOME/.cargo/bin:$PATH"
trap 'rm -f bench weights.tmp' EXIT
rustc --edition 2024 -C opt-level=3 -C codegen-units=1 -C panic=abort -A warnings bench.rs -o bench
uptime
timeout 220 ./bench "$PWD/weights.tmp"
uptime
