#!/usr/bin/env bash

set -euo pipefail

: "${RAID_MOUNT:?Set RAID_MOUNT to the RAID0 mount point}"
: "${RAID_MD:?Set RAID_MD to the RAID0 device}"
RAID_MOUNT=$(realpath -e -- "$RAID_MOUNT")

verify_four_ssd_raid0() {
  local mounted_source md_path md_name raid_level
  mountpoint -q "$RAID_MOUNT" || {
    printf 'RAID0 mount is unavailable: %s\n' "$RAID_MOUNT" >&2
    return 1
  }
  [[ -e "$RAID_MD" ]] || {
    printf 'RAID0 device is unavailable: %s\n' "$RAID_MD" >&2
    return 1
  }
  mounted_source=$(findmnt -n -o SOURCE -M "$RAID_MOUNT")
  [[ "$(readlink -f "$mounted_source")" == "$(readlink -f "$RAID_MD")" ]] || {
    printf '%s is mounted from %s, expected %s\n' \
      "$RAID_MOUNT" "$mounted_source" "$RAID_MD" >&2
    return 1
  }
  md_path=$(readlink -f "$RAID_MD")
  md_name=$(basename "$md_path")
  raid_level=$(<"/sys/class/block/$md_name/md/level")
  [[ "$raid_level" == raid0 ]] || {
    printf '%s has level %s, expected raid0\n' "$RAID_MD" "$raid_level" >&2
    return 1
  }
  mapfile -t RAID_MEMBERS < <(
    find "/sys/class/block/$md_name/slaves" -mindepth 1 -maxdepth 1 \
      -printf '%f\n' | sort
  )
  if ((${#RAID_MEMBERS[@]} != 4)); then
    printf '%s must contain exactly four SSDs; found %s: %s\n' \
      "$RAID_MD" "${#RAID_MEMBERS[@]}" "${RAID_MEMBERS[*]:-none}" >&2
    return 1
  fi
  if printf '%s\n' "${RAID_MEMBERS[@]}" | rg -vq '^nvme[0-9]+n[0-9]+$'; then
    printf 'RAID0 members are not all NVMe namespaces: %s\n' \
      "${RAID_MEMBERS[*]}" >&2
    return 1
  fi
  export RAID_MD_REAL=$md_path RAID_MD_NAME=$md_name
}

capture_raid_stats() {
  local output=$1 member
  {
    printf 'device stat\n'
    printf '%s ' "$RAID_MD_NAME"
    tr -s ' ' <"/sys/class/block/$RAID_MD_NAME/stat"
    for member in "${RAID_MEMBERS[@]}"; do
      printf '%s ' "$member"
      tr -s ' ' <"/sys/class/block/$member/stat"
    done
  } >"$output"
}

calculate_raid_delta() {
  local before=$1 after=$2 output=$3
  awk '
    BEGIN {print "device read_ios_delta read_sectors_delta read_bytes_delta write_ios_delta write_sectors_delta write_bytes_delta"}
    NR==FNR && NR>1 {r[$1]=$2; rs[$1]=$4; w[$1]=$6; ws[$1]=$8; next}
    FNR>1 {printf "%s %d %d %d %d %d %d\n",$1,$2-r[$1],$4-rs[$1],($4-rs[$1])*512,$6-w[$1],$8-ws[$1],($8-ws[$1])*512}
  ' "$before" "$after" >"$output"
}

assert_target_gpus_idle() {
  local gpu pid _rest target busy=0 pmon
  target=",${GPU// /},"
  pmon=$(nvidia-smi pmon -c 1) || return 1
  while read -r gpu pid _rest; do
    [[ "$gpu" =~ ^[0-9]+$ && "$pid" =~ ^[0-9]+$ ]] || continue
    if [[ "$target" == *",$gpu,"* ]]; then
      printf 'target GPU %s is occupied by pid %s: %s\n' \
        "$gpu" "$pid" "$(ps -o args= -p "$pid" 2>/dev/null)" >&2
      busy=1
    fi
  done <<<"$pmon"
  ((busy == 0))
}

clear_cache_dir() {
  local cache_dir=$1
  [[ "$cache_dir" == "$RAID_MOUNT/fig01."???????? && ! -L "$cache_dir" && "$(dirname "$cache_dir")" == "$RAID_MOUNT" ]] || {
    printf 'refusing to clear unsafe cache path: %s\n' "$cache_dir" >&2
    return 1
  }
  mkdir -p "$cache_dir"
  find "$cache_dir" -mindepth 1 -delete
}

stop_pid() {
  local pid=${1:-} deadline
  [[ -n "$pid" ]] || return 0
  if kill -0 "$pid" 2>/dev/null; then
    kill -INT "$pid" 2>/dev/null || true
    deadline=$((SECONDS + 20))
    while kill -0 "$pid" 2>/dev/null && ((SECONDS < deadline)); do
      sleep 1
    done
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
}
