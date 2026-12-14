#!/usr/bin/env bash
# Read-only GB10 DGX Spark NVMe latency/bandwidth probe for kimi-fast-tp4 calibration.
# Run on a single IDLE Spark (e.g. ./tools/spark_nvme_bench.sh /path/to/rank0.kimi).
# Measures exact p50/p99/p99.9 and BW for TP4 expert sizes:
#   - 1520 KiB (k1p5 1.5 bpw TP4 expert, 4 KiB O_DIRECT aligned; 380 x 4K pages)
#   - 380 KiB  (1/4 expert stripe = 95 x 4K pages; stays below typical nvme-pci max_segments=127)
set -euo pipefail

TARGET="${1:-}"
if [[ -z "$TARGET" ]]; then
  echo "Usage: $0 <existing_large_file_or_readonly_blockdev> [runtime_sec=15]" >&2
  exit 2
fi
if [[ ! -e "$TARGET" || ! -r "$TARGET" ]]; then
  echo "ERROR: target '$TARGET' does not exist or is not readable (refusing to let fio create a file)" >&2
  exit 2
fi
RUNTIME="${2:-15}"
NVME_DEV="${NVME_DEV:-nvme0n1}"

echo "=== 1. NVMe Hardware & Queue Parameters (/sys/block/${NVME_DEV}) ==="
if [[ -d "/sys/block/${NVME_DEV}/queue" ]]; then
  for f in scheduler iostats nomerges max_sectors_kb max_hw_sectors_kb max_segments max_segment_size io_poll read_ahead_kb nr_requests logical_block_size physical_block_size; do
    if [[ -r "/sys/block/${NVME_DEV}/queue/${f}" ]]; then
      printf "  %-20s = %s\n" "$f" "$(cat "/sys/block/${NVME_DEV}/queue/${f}")"
    fi
  done
fi
POLL_QUEUES="0"
if [[ -r "/sys/module/nvme/parameters/poll_queues" ]]; then
  POLL_QUEUES="$(cat /sys/module/nvme/parameters/poll_queues)"
  printf "  %-20s = %s\n" "nvme.poll_queues" "$POLL_QUEUES"
fi
if command -v nvme >/dev/null 2>&1; then
  nvme list 2>/dev/null || true
  nvme get-feature "/dev/${NVME_DEV}" -f 0x0c -H 2>/dev/null | head -n 12 || true
fi

if ! command -v fio >/dev/null 2>&1; then
  echo "ERROR: fio not installed (sudo apt-get install -y fio)" >&2
  exit 1
fi

echo ""
echo "=== 2. FIO Read-Only Benchmarks (O_DIRECT randread, runtime=${RUNTIME}s each) ==="
run_fio() {
  local name="$1" bs="$2" engine="$3" qd="$4" extra="${5:-}"
  echo "--- ${name} (bs=${bs}, engine=${engine}, qd=${qd} ${extra}) ---"
  # shellcheck disable=SC2086
  fio --name="${name}" --filename="${TARGET}" --readonly --rw=randread \
      --bs="${bs}" --direct=1 --ioengine="${engine}" --iodepth="${qd}" \
      --numjobs=1 --runtime="${RUNTIME}" --time_based --group_reporting \
      --lat_percentiles=1 ${extra} \
      | grep -E "READ:|clat \(|50\.00th|95\.00th|99\.00th|99\.90th" || true
}

for bs in 1520k 380k; do
  run_fio "psync_${bs}_qd1"   "$bs" psync    1
  run_fio "uring_${bs}_qd1"   "$bs" io_uring 1
  run_fio "uring_${bs}_qd2"   "$bs" io_uring 2
  run_fio "uring_${bs}_qd4"   "$bs" io_uring 4
  run_fio "uring_fix_${bs}_qd1" "$bs" io_uring 1 "--fixedbufs"
  run_fio "uring_fix_${bs}_qd4" "$bs" io_uring 4 "--fixedbufs"
  if [[ -r "/sys/block/${NVME_DEV}/queue/io_poll" ]] && [[ "$(cat "/sys/block/${NVME_DEV}/queue/io_poll")" == "1" ]] && [[ "${POLL_QUEUES}" -gt 0 ]] 2>/dev/null; then
    run_fio "iopoll_${bs}_qd1" "$bs" io_uring 1 "--hipri=1"
    run_fio "iopoll_${bs}_qd4" "$bs" io_uring 4 "--hipri=1"
  else
    echo "--- skipping iopoll_${bs} (requires io_poll=1 AND nvme.poll_queues>0; current poll_queues=${POLL_QUEUES}) ---"
  fi
done
