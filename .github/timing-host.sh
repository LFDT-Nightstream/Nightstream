#!/usr/bin/env bash

snapshot() (
  export LC_ALL=C
  kernel=$(uname -srm)
  os=$(awk -F '"' '/^PRETTY_NAME=/ {print $2}' /etc/os-release)
  model=$(lscpu | awk -F ': *' '/^[[:space:]]*Model name:/ {print $2; exit}')
  cpus=$(nproc)
  load=$(awk '{print $1, $2, $3}' /proc/loadavg)
  idle=$(vmstat 1 2 | awk '
    NR == 2 {for (i = 1; i <= NF; i++) if ($i == "id") idle = i}
    NR == 4 && idle {print $idle}
  ')
  frequency=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)
  temperature=
  for sensor in /sys/class/thermal/thermal_zone*/temp; do
    if read -r temperature < "$sensor"; then break; fi
  done
  echo "Timing host $1: ${os:-unavailable}, ${kernel:-unavailable}"
  echo "  CPU=${model:-unavailable} count=${cpus:-unavailable} load_1_5_15m=${load:-unavailable} idle_percent_1s=${idle:-unavailable}"
  echo "  cpu0_kHz=${frequency:-unavailable} thermal_zone_mC=${temperature:-unavailable}"
) 2>/dev/null

snapshot before || true
status=0
"$@" || status=$?
snapshot after || true
exit "$status"
