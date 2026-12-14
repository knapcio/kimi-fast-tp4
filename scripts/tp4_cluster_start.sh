#!/usr/bin/env bash
# tp4_cluster_start.sh — pre-flight, launch, and health-check a 4-Spark kimi-fast-tp4 cluster over SSH.
#
# Usage:
#   scripts/tp4_cluster_start.sh [options]
#
# Options:
#   --config FILE         Read TP4_* settings from FILE (parsed line by line, never executed).
#   --turbo               Opt-in lossy mode (Profile 3 HYBRID_TP4 W4A8/W6A8 + BF16-wire c_ms + R-EDV + DynK).
#   --preset 512k|1m      Context / KV pool preset (default: 512k).
#                           512k: 524,288 KV / 524,288 max-model-len (cap=665/pin=200 lossless; cap=675/pin=200 --turbo)
#                           1m:   1,048,576 KV / 1,048,576 max-model-len (cap=635/pin=200 lossless; cap=645/pin=200 --turbo)
#   --no-draft            Disable DSpark TP4 speculative drafting (omits --draft).
#   --draft PATH          DSpark TP4 draft checkpoint directory (default ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5).
#   --cap N               Average resident experts per layer in VMM (256..896; default from preset/mode).
#   --pin N               Pinned hot-set experts per layer (0..cap-32; default 200 lossless, ~85% --turbo).
#   --hotset PATH         Path to tp4_hotset_*.bin on each node (default ~/kimi-tp4-run/tp4_hotset_universal.bin).
#   --kv-tokens N         Shared 4-way sharded KV pool tokens (default from --preset).
#   --max-model-len N     Per-request context cap (default from --preset).
#   --nvme-cache-dir DIR  Optional L2 NVMe prefix-cache directory (mode 0700 on each node; default disabled).
#   --nvme-cache-max-gib N  Per-node L2 NVMe prefix-cache budget in GiB (default 200).
#   --port PORT           Rank-0 loopback HTTP port on 127.0.0.1 (default 8199).
#   --dry-run             Validate settings and print the exact 4 remote commands without running SSH.
#   -h, --help            Show this help text.
#
# Environment / --config variables (defaults are RFC 5737 documentation placeholders — override them):
#   TP4_HOSTS             4 distinct SSH targets in rank order 0..3 (default: "node-0 node-1 node-2 node-3")
#   TP4_PEERS             4 rank-ordered IPv4:port RoCE endpoints
#                         (default: "198.51.100.1:29500,198.51.100.2:29500,198.51.100.3:29500,198.51.100.4:29500")
#   TP4_VERBS             Dual-rail <ib_dev>:<gid_idx> pairs (default: "rocep1s0f0:3,roceP2p1s0f0:3")
#   TP4_SERVE_BIN         Path to kimi-serve on each node    (default: ~/kimi-tp4-run/kimi-serve)
#   TP4_LIB               Path to libkimi_fast.so on each node (default: ~/kimi-tp4-run/libkimi_fast.so)
#   TP4_MODEL_DIR         Target checkpoint directory (tokenizer/config) (default: ~/models/Kimi-K3.1-Pro-exlr8-k1p5)
#   TP4_DRAFT_DIR         DSpark draft checkpoint directory  (default: ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5)
#   TP4_PACK_DIR          Directory holding rank{0..3}.kimi + tp4_boot_meta.bin (default: ~/models/kimi-pack-v6-tp4)
#   TP4_HOTSET            Hot-set file path on each node     (default: ~/kimi-tp4-run/tp4_hotset_universal.bin)
#   TP4_PRESET            Context preset: 512k or 1m         (default: 512k)
#   TP4_CAP / TP4_PIN     Average resident expert cap and pinned hot-set count per layer
#   TP4_NONUNIFORM_CAPS   1 = enable calibrated 92-layer nonuniform capacities via split slabs (default: 1)
#   TP4_TURBO             1 = enable --turbo, 0 = default lossless (default: 0)
#   TP4_TURBO_PROFILE     Turbo dense profile 0..3 (default: 3 = HYBRID_TP4)
#   TP4_NO_DRAFT          1 = disable DSpark drafter, 0 = enable DSpark TP4 (default: 0)
#   TP4_Z2B_MIN_FREE_MIB  Min free RAM MiB for lossless Z2B dense re-encode (default: 1024)
#   TP4_PORT              Rank-0 loopback HTTP port; strictly bound to 127.0.0.1 (default: 8199)
#   TP4_KV_TOKENS         4-way sharded KV pool size (default: 524288 for 512k, 1048576 for 1m)
#   TP4_MAX_MODEL_LEN     Per-request max context length (default: 524288 for 512k, 1048576 for 1m)
#   TP4_NVME_CACHE_DIR    Optional L2 NVMe prefix cache directory on each node (default: disabled)
#   TP4_NVME_CACHE_MAX_GIB  Per-node L2 NVMe prefix cache GiB budget (default: 200)
#   TP4_CUDA_LIB_DIR      CUDA shared library dir for LD_LIBRARY_PATH (default: /usr/local/cuda/lib64)
#   TP4_RUN_DIR           Private remote dir (mode 700) for pids/logs (default: ~/.cache/kimi-fast-tp4-cluster)
#   TP4_MEM_FLOOR_MIB     Per-node watchdog MemAvailable floor in MiB (default: 1500)
#   TP4_MIN_FREE_GIB      Pre-flight MemAvailable floor in GiB (default: 100)
#   TP4_HEALTH_TIMEOUT    Readiness deadline in seconds (default: 180)
#   TP4_STOP_TIMEOUT      Rollback SIGTERM->SIGKILL grace period in seconds (default: 10)
#   TP4_SSH               SSH command (default: "ssh -o BatchMode=yes -o ConnectTimeout=10")
#   TP4_EXTRA_ARGS        Bash array (--config only) of extra kimi-serve flags for all 4 ranks
#   TP4_ENV               Bash array (--config only) of extra VAR=value pairs for all 4 ranks
#
# Security: rank 0 strictly binds its HTTP listener to 127.0.0.1:<TP4_PORT> (never 0.0.0.0);
# ranks 1..3 bind no HTTP port. Never hardcode SSH keys, tokens, or private cluster secrets here.

set -euo pipefail

SCRIPT_NAME="$(basename "$0")"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
RANKS="0 1 2 3"
HTTP_BIND_HOST="127.0.0.1"

SETTINGS="TP4_HOSTS TP4_PEERS TP4_VERBS TP4_SERVE_BIN TP4_LIB TP4_MODEL_DIR TP4_DRAFT_DIR
  TP4_PACK_DIR TP4_HOTSET TP4_PRESET TP4_CAP TP4_PIN TP4_NONUNIFORM_CAPS TP4_TURBO
  TP4_TURBO_PROFILE TP4_NO_DRAFT TP4_Z2B_MIN_FREE_MIB TP4_PORT TP4_KV_TOKENS
  TP4_MAX_MODEL_LEN TP4_NVME_CACHE_DIR TP4_NVME_CACHE_MAX_GIB TP4_CUDA_LIB_DIR
  TP4_RUN_DIR TP4_MEM_FLOOR_MIB TP4_MIN_FREE_GIB TP4_HEALTH_TIMEOUT TP4_STOP_TIMEOUT
  TP4_SSH TP4_EXTRA_ARGS TP4_ENV"

usage() { awk 'NR == 1 { next } /^$/ { exit } { sub(/^# ?/, ""); print }' "$0"; }
die()   { echo "$SCRIPT_NAME: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------
# CLI options (override --config and environment)
# ---------------------------------------------------------------------------------------------------------
CONFIG_FILE=""
DRY_RUN=0
CLI_TURBO=""
CLI_PRESET=""
CLI_NO_DRAFT=""
CLI_DRAFT=""
CLI_CAP=""
CLI_PIN=""
CLI_HOTSET=""
CLI_KV_TOKENS=""
CLI_MAX_MODEL_LEN=""
CLI_NVME_CACHE_DIR=""
CLI_NVME_CACHE_MAX_GIB=""
CLI_PORT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)         [[ $# -ge 2 ]] || die "--config requires a file"; CONFIG_FILE="$2"; shift 2 ;;
    --config=*)       CONFIG_FILE="${1#*=}"; shift ;;
    --turbo)          CLI_TURBO=1; shift ;;
    --preset)         [[ $# -ge 2 ]] || die "--preset requires 512k or 1m"; CLI_PRESET="$2"; shift 2 ;;
    --preset=*)       CLI_PRESET="${1#*=}"; shift ;;
    --no-draft)       CLI_NO_DRAFT=1; shift ;;
    --draft)          [[ $# -ge 2 ]] || die "--draft requires a directory"; CLI_DRAFT="$2"; shift 2 ;;
    --draft=*)        CLI_DRAFT="${1#*=}"; shift ;;
    --cap)            [[ $# -ge 2 ]] || die "--cap requires an integer"; CLI_CAP="$2"; shift 2 ;;
    --cap=*)          CLI_CAP="${1#*=}"; shift ;;
    --pin)            [[ $# -ge 2 ]] || die "--pin requires an integer"; CLI_PIN="$2"; shift 2 ;;
    --pin=*)          CLI_PIN="${1#*=}"; shift ;;
    --hotset)         [[ $# -ge 2 ]] || die "--hotset requires a path"; CLI_HOTSET="$2"; shift 2 ;;
    --hotset=*)       CLI_HOTSET="${1#*=}"; shift ;;
    --kv-tokens)      [[ $# -ge 2 ]] || die "--kv-tokens requires an integer"; CLI_KV_TOKENS="$2"; shift 2 ;;
    --kv-tokens=*)    CLI_KV_TOKENS="${1#*=}"; shift ;;
    --max-model-len)  [[ $# -ge 2 ]] || die "--max-model-len requires an integer"; CLI_MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-model-len=*) CLI_MAX_MODEL_LEN="${1#*=}"; shift ;;
    --nvme-cache-dir) [[ $# -ge 2 ]] || die "--nvme-cache-dir requires a path"; CLI_NVME_CACHE_DIR="$2"; shift 2 ;;
    --nvme-cache-dir=*) CLI_NVME_CACHE_DIR="${1#*=}"; shift ;;
    --nvme-cache-max-gib) [[ $# -ge 2 ]] || die "--nvme-cache-max-gib requires an integer"; CLI_NVME_CACHE_MAX_GIB="$2"; shift 2 ;;
    --nvme-cache-max-gib=*) CLI_NVME_CACHE_MAX_GIB="${1#*=}"; shift ;;
    --port)           [[ $# -ge 2 ]] || die "--port requires a port"; CLI_PORT="$2"; shift 2 ;;
    --port=*)         CLI_PORT="${1#*=}"; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                die "unknown option: '$1' (use --help)" ;;
  esac
done

# ---------------------------------------------------------------------------------------------------------
# Safe config file parser (no command substitution, no globs, no arbitrary shell execution)
# ---------------------------------------------------------------------------------------------------------
CFG_SQ="'[^']*'"
CFG_DQ='"[^"$`\\]*"'
CFG_BW='[A-Za-z0-9_./:,@%+=-]+'
CFG_TOK="(${CFG_SQ}|${CFG_DQ}|${CFG_BW})+"
CFG_TAIL='([[:space:]]+(#.*)?)?$'
CFG_SCALAR_RE="^(TP4_[A-Z0-9_]+)=(${CFG_TOK})?${CFG_TAIL}"
CFG_ARRAY_RE="^(TP4_[A-Z0-9_]+)=[(]([[:space:]]*${CFG_TOK})*[[:space:]]*[)]${CFG_TAIL}"

is_setting() { case " $(echo $SETTINGS) " in *" $1 "*) return 0 ;; esac; return 1; }

load_config() {
  local file="$1" line n=0 name
  [[ -f "$file" && -r "$file" ]] || die "config file not readable: $file"
  while IFS= read -r line || [[ -n "$line" ]]; do
    n=$((n + 1))
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" =~ $CFG_SCALAR_RE ]] || [[ "$line" =~ $CFG_ARRAY_RE ]]; then
      name="${BASH_REMATCH[1]}"
      is_setting "$name" || die "$file:$n: unknown setting '$name'"
      eval "$line"
    else
      die "$file:$n: expected TP4_NAME=value or TP4_NAME=(word ...) without \$, \`, \\, globs or braces"
    fi
  done <"$file"
}

if [[ -n "$CONFIG_FILE" ]]; then load_config "$CONFIG_FILE"; fi

get_array() {
  local name="$1" mode="${2:-strict}" decl words
  REPLY_ARR=()
  decl="$(declare -p "$name" 2>/dev/null || true)"
  case "$decl" in
    "declare -a"*) eval "REPLY_ARR=(\${${name}[@]+\"\${${name}[@]}\"})" ;;
    "") ;;
    *)
      if [[ -n "${!name}" ]]; then
        [[ "$mode" == split ]] || die "$name must be a bash array in --config, e.g. $name=(word1 word2)"
        read -r -a words <<<"${!name}"
        REPLY_ARR=(${words[@]+"${words[@]}"})
      fi
      ;;
  esac
}

# ---------------------------------------------------------------------------------------------------------
# Defaults & CLI overrides
# ---------------------------------------------------------------------------------------------------------
TP4_TURBO="${TP4_TURBO:-0}"
[[ -n "$CLI_TURBO" ]] && TP4_TURBO="$CLI_TURBO"

TP4_PRESET="${TP4_PRESET:-512k}"
[[ -n "$CLI_PRESET" ]] && TP4_PRESET="$CLI_PRESET"

TP4_NO_DRAFT="${TP4_NO_DRAFT:-0}"
[[ -n "$CLI_NO_DRAFT" ]] && TP4_NO_DRAFT="$CLI_NO_DRAFT"

case "$TP4_PRESET" in
  512k|512K)
    TP4_PRESET="512k"
    DEFAULT_KV=524288
    DEFAULT_CTX=524288
    if [[ "$TP4_TURBO" == 1 ]]; then DEFAULT_CAP=675; DEFAULT_PIN=200; else DEFAULT_CAP=665; DEFAULT_PIN=200; fi
    ;;
  1m|1M)
    TP4_PRESET="1m"
    DEFAULT_KV=1048576
    DEFAULT_CTX=1048576
    if [[ "$TP4_TURBO" == 1 ]]; then DEFAULT_CAP=645; DEFAULT_PIN=200; else DEFAULT_CAP=635; DEFAULT_PIN=200; fi
    ;;
  *)
    die "TP4_PRESET must be '512k' or '1m' (got '$TP4_PRESET')"
    ;;
esac

TP4_CAP="${TP4_CAP:-$DEFAULT_CAP}"
TP4_PIN="${TP4_PIN:-$DEFAULT_PIN}"
[[ -n "$CLI_CAP" ]] && TP4_CAP="$CLI_CAP"
[[ -n "$CLI_PIN" ]] && TP4_PIN="$CLI_PIN"

TP4_NONUNIFORM_CAPS="${TP4_NONUNIFORM_CAPS:-1}"
TP4_TURBO_PROFILE="${TP4_TURBO_PROFILE:-3}"

TP4_PEERS="${TP4_PEERS:-198.51.100.1:29500,198.51.100.2:29500,198.51.100.3:29500,198.51.100.4:29500}"
TP4_VERBS="${TP4_VERBS:-rocep1s0f0:3,roceP2p1s0f0:3}"
TP4_SERVE_BIN="${TP4_SERVE_BIN:-~/kimi-tp4-run/kimi-serve}"
TP4_LIB="${TP4_LIB:-~/kimi-tp4-run/libkimi_fast.so}"
TP4_MODEL_DIR="${TP4_MODEL_DIR:-~/models/Kimi-K3.1-Pro-exlr8-k1p5}"
TP4_DRAFT_DIR="${TP4_DRAFT_DIR:-~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5}"
[[ -n "$CLI_DRAFT" ]] && TP4_DRAFT_DIR="$CLI_DRAFT"
TP4_PACK_DIR="${TP4_PACK_DIR:-~/models/kimi-pack-v6-tp4}"
TP4_HOTSET="${TP4_HOTSET:-~/kimi-tp4-run/tp4_hotset_universal.bin}"
[[ -n "$CLI_HOTSET" ]] && TP4_HOTSET="$CLI_HOTSET"

TP4_Z2B_MIN_FREE_MIB="${TP4_Z2B_MIN_FREE_MIB:-1024}"
TP4_PORT="${TP4_PORT:-8199}"
[[ -n "$CLI_PORT" ]] && TP4_PORT="$CLI_PORT"

TP4_KV_TOKENS="${TP4_KV_TOKENS:-$DEFAULT_KV}"
[[ -n "$CLI_KV_TOKENS" ]] && TP4_KV_TOKENS="$CLI_KV_TOKENS"

TP4_MAX_MODEL_LEN="${TP4_MAX_MODEL_LEN:-$DEFAULT_CTX}"
[[ -n "$CLI_MAX_MODEL_LEN" ]] && TP4_MAX_MODEL_LEN="$CLI_MAX_MODEL_LEN"

TP4_NVME_CACHE_DIR="${TP4_NVME_CACHE_DIR:-}"
[[ -n "$CLI_NVME_CACHE_DIR" ]] && TP4_NVME_CACHE_DIR="$CLI_NVME_CACHE_DIR"
TP4_NVME_CACHE_MAX_GIB="${TP4_NVME_CACHE_MAX_GIB:-200}"
[[ -n "$CLI_NVME_CACHE_MAX_GIB" ]] && TP4_NVME_CACHE_MAX_GIB="$CLI_NVME_CACHE_MAX_GIB"

TP4_CUDA_LIB_DIR="${TP4_CUDA_LIB_DIR:-/usr/local/cuda/lib64}"
TP4_RUN_DIR="${TP4_RUN_DIR:-~/.cache/kimi-fast-tp4-cluster}"
TP4_MEM_FLOOR_MIB="${TP4_MEM_FLOOR_MIB:-1500}"
TP4_MIN_FREE_GIB="${TP4_MIN_FREE_GIB:-100}"
TP4_HEALTH_TIMEOUT="${TP4_HEALTH_TIMEOUT:-180}"
TP4_STOP_TIMEOUT="${TP4_STOP_TIMEOUT:-10}"

if ! declare -p TP4_HOSTS >/dev/null 2>&1; then TP4_HOSTS="node-0 node-1 node-2 node-3"; fi
if ! declare -p TP4_SSH >/dev/null 2>&1; then TP4_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"; fi

get_array TP4_HOSTS split; HOSTS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
IFS=',' read -r -a PEER_LIST <<<"$TP4_PEERS"
get_array TP4_SSH split;   SSH_CMD=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
get_array TP4_EXTRA_ARGS;  EXTRA_ARGS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
get_array TP4_ENV;         ENV_WORDS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})

# ---------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------
valid_ipv4() {
  local ip="$1" o
  [[ "$ip" =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$ ]] || return 1
  for o in ${ip//./ }; do
    [[ "$o" =~ ^(0|[1-9][0-9]{0,2})$ ]] || return 1
    (( o <= 255 )) || return 1
  done
}
valid_port() { [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] && (( $1 <= 65535 )); }
valid_uint() { [[ "$1" =~ ^(0|[1-9][0-9]{0,9})$ ]]; }

validate_config() {
  local i j p n nl=$'\n'
  [[ ${#HOSTS[@]} -eq 4 ]] || die "TP4_HOSTS must list exactly 4 hosts (got ${#HOSTS[@]})"
  for i in $RANKS; do
    [[ "${HOSTS[$i]}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]] || die "invalid host at rank $i: '${HOSTS[$i]}'"
    for ((j = 0; j < i; j++)); do
      [[ "${HOSTS[$i]}" != "${HOSTS[$j]}" ]] || die "duplicate host '${HOSTS[$i]}' at ranks $j and $i"
    done
  done
  [[ ${#PEER_LIST[@]} -eq 4 ]] || die "TP4_PEERS must list exactly 4 IPv4:port entries (got ${#PEER_LIST[@]})"
  for i in $RANKS; do
    p="${PEER_LIST[$i]}"
    [[ "$p" == *:* ]] && valid_ipv4 "${p%:*}" && valid_port "${p##*:}" \
      || die "TP4_PEERS entry $i is not IPv4:port: '$p'"
    for ((j = 0; j < i; j++)); do
      [[ "$p" != "${PEER_LIST[$j]}" ]] || die "duplicate peer '$p' at ranks $j and $i"
    done
  done
  [[ "$TP4_VERBS" =~ ^[A-Za-z0-9_]+:[0-9]+,[A-Za-z0-9_]+:[0-9]+$ ]] \
    || die "TP4_VERBS must be exactly two <ib_dev>:<gid_idx> pairs (got '$TP4_VERBS')"
  valid_port "$TP4_PORT" || die "TP4_PORT must be 1..65535 (got '$TP4_PORT')"
  [[ "$TP4_TURBO" == 0 || "$TP4_TURBO" == 1 ]] || die "TP4_TURBO must be 0 or 1"
  [[ "$TP4_NO_DRAFT" == 0 || "$TP4_NO_DRAFT" == 1 ]] || die "TP4_NO_DRAFT must be 0 or 1"
  [[ "$TP4_NONUNIFORM_CAPS" == 0 || "$TP4_NONUNIFORM_CAPS" == 1 ]] || die "TP4_NONUNIFORM_CAPS must be 0 or 1"
  [[ "$TP4_TURBO_PROFILE" =~ ^[0-3]$ ]] || die "TP4_TURBO_PROFILE must be 0..3 (got '$TP4_TURBO_PROFILE')"
  for n in TP4_CAP TP4_PIN TP4_Z2B_MIN_FREE_MIB TP4_KV_TOKENS TP4_MAX_MODEL_LEN \
           TP4_NVME_CACHE_MAX_GIB TP4_MEM_FLOOR_MIB TP4_MIN_FREE_GIB TP4_HEALTH_TIMEOUT TP4_STOP_TIMEOUT; do
    valid_uint "${!n}" || die "$n must be a non-negative decimal integer (got '${!n}')"
  done
  (( TP4_CAP >= 256 && TP4_CAP <= 896 )) \
    || die "TP4_CAP must be 256..896 (got $TP4_CAP)"
  (( TP4_PIN <= TP4_CAP - 32 )) \
    || die "TP4_PIN ($TP4_PIN) must be <= TP4_CAP - 32 ($((TP4_CAP - 32))) to keep dynamic LRU slots"
  (( TP4_HEALTH_TIMEOUT >= 1 && TP4_STOP_TIMEOUT >= 1 )) \
    || die "TP4_HEALTH_TIMEOUT and TP4_STOP_TIMEOUT must be >= 1"
  for n in TP4_SERVE_BIN TP4_LIB TP4_MODEL_DIR TP4_PACK_DIR TP4_HOTSET TP4_RUN_DIR; do
    [[ -n "${!n}" && "${!n}" != *"$nl"* ]] || die "$n must be non-empty and single-line"
  done
  if [[ "$TP4_NO_DRAFT" == 0 ]]; then
    [[ -n "$TP4_DRAFT_DIR" && "$TP4_DRAFT_DIR" != *"$nl"* ]] || die "TP4_DRAFT_DIR must be non-empty when drafting is enabled"
  fi
  if [[ -n "$TP4_NVME_CACHE_DIR" ]]; then
    [[ "$TP4_NVME_CACHE_DIR" != *"$nl"* ]] || die "TP4_NVME_CACHE_DIR must be single-line"
  fi
  for p in ${ENV_WORDS[@]+"${ENV_WORDS[@]}"}; do
    [[ "$p" =~ ^[A-Za-z_][A-Za-z0-9_]*= && "$p" != *"$nl"* ]] || die "TP4_ENV entry is not VAR=value: '$p'"
  done
  for p in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; do
    [[ "$p" != *"$nl"* ]] || die "TP4_EXTRA_ARGS entries must not contain newlines"
  done
  [[ ${#SSH_CMD[@]} -ge 1 ]] || die "TP4_SSH must not be empty"
}

validate_config

# ---------------------------------------------------------------------------------------------------------
# Remote execution helpers
# ---------------------------------------------------------------------------------------------------------
WORK=""
make_work_dir() {
  [[ -n "$WORK" ]] && return 0
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/kimi-tp4-cluster.XXXXXX")" || die "cannot create temp dir"
  trap 'rm -rf "$WORK"' EXIT
}

remote() {
  local host="$1" script="$2"; shift 2
  local qargs=""
  if [[ $# -gt 0 ]]; then qargs="$(printf '%q ' "$@")"; fi
  "${SSH_CMD[@]}" "$host" "bash -s -- $qargs" <<<"$script"
}

FAN_RC=()
fanout() {
  local f="$1" idx pids=()
  make_work_dir
  for idx in $RANKS; do
    "$f" "$idx" >"$WORK/$f.$idx" 2>&1 &
    pids+=($!)
  done
  for idx in $RANKS; do
    if wait "${pids[$idx]}"; then FAN_RC[$idx]=0; else FAN_RC[$idx]=$?; fi
  done
}

rank_label() { printf 'rank %d (%s)' "$1" "${HOSTS[$1]}"; }

show_rank_output() {
  local f="$1" idx="$2" line
  if [[ "${FAN_RC[$idx]}" == 255 ]]; then echo "$(rank_label "$idx"): unreachable (ssh exit 255)" >&2; fi
  while IFS= read -r line; do echo "$(rank_label "$idx"): $line" >&2; done <"$WORK/$f.$idx"
}

mode_summary() {
  local m="default (lossless)"
  [[ "$TP4_TURBO" == 1 ]] && m="--turbo (opt-in lossy, profile ${TP4_TURBO_PROFILE})"
  if [[ "$TP4_NO_DRAFT" == 1 ]]; then m+=" + target-only (--no-draft)"; else m+=" + DSpark TP4"; fi
  printf '%s | preset=%s cap=%d/896 pin=%d nonunif=%d | kv=%d ctx=%d\n' \
    "$m" "$TP4_PRESET" "$TP4_CAP" "$TP4_PIN" "$TP4_NONUNIFORM_CAPS" "$TP4_KV_TOKENS" "$TP4_MAX_MODEL_LEN"
}

# ---------------------------------------------------------------------------------------------------------
# Dry-run preview
# ---------------------------------------------------------------------------------------------------------
if [[ "$DRY_RUN" == 1 ]]; then
  echo "dry run: nothing executed. Mode: $(mode_summary)"
  echo "rank 0 HTTP bind: http://${HTTP_BIND_HOST}:${TP4_PORT} (loopback only; ranks 1..3 bind no HTTP port)"
  for idx in $RANKS; do
    extra_bind=""
    [[ "$idx" == 0 ]] && extra_bind="--host ${HTTP_BIND_HOST} --port ${TP4_PORT}"
    turbo_arg=""
    [[ "$TP4_TURBO" == 1 ]] && turbo_arg="--turbo"
    draft_arg=""
    [[ "$TP4_NO_DRAFT" == 0 ]] && draft_arg="--draft ${TP4_DRAFT_DIR} --tree-budget 10 --spec-len 6"
    nvme_arg=""
    [[ -n "$TP4_NVME_CACHE_DIR" ]] && nvme_arg="--nvme-cache-dir ${TP4_NVME_CACHE_DIR} --nvme-cache-max-gib ${TP4_NVME_CACHE_MAX_GIB}"
    mode_env=""
    if [[ "$TP4_TURBO" == 0 ]]; then
      mode_env="KIMI_FAST_Z2B_DENSE=1 KIMI_FAST_Z2B_DENSE_MIN_FREE_MIB=${TP4_Z2B_MIN_FREE_MIB}"
    else
      mode_env="KIMI_TP4_TURBO_PROFILE=${TP4_TURBO_PROFILE}"
    fi
    echo "  $(rank_label "$idx"):"
    echo "    env KIMI_FAST_PACK_DIR=${TP4_PACK_DIR} KIMI_TP4_RESIDENT_CAP=${TP4_CAP} KIMI_TP4_PIN_HOT=${TP4_PIN} KIMI_TP4_NONUNIFORM_CAPS=${TP4_NONUNIFORM_CAPS} KIMI_TP4_HOTSET_PATH=${TP4_HOTSET} KIMI_FAST_PF_V5_CHUNK_M=4096 ${mode_env} ${ENV_WORDS[*]+"${ENV_WORDS[*]}"} \\"
    echo "      ${TP4_SERVE_BIN} --model ${TP4_MODEL_DIR} ${draft_arg} --lib ${TP4_LIB} --rank ${idx} --peers ${TP4_PEERS} --verbs ${TP4_VERBS} --kv-cache-tokens ${TP4_KV_TOKENS} --max-model-len ${TP4_MAX_MODEL_LEN} ${nvme_arg} ${turbo_arg} ${extra_bind} ${EXTRA_ARGS[*]+"${EXTRA_ARGS[*]}"}"
  done
  echo "pre-flight: identical sha256(kimi-serve, libkimi_fast.so), rank{0..3}.kimi + tp4_boot_meta.bin, hotset, MemAvailable >= ${TP4_MIN_FREE_GIB} GiB, watchdog floor ${TP4_MEM_FLOOR_MIB} MiB"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------------
# Remote scripts
# ---------------------------------------------------------------------------------------------------------
PRELUDE='
set -u
HOST_S="$(hostname -s 2>/dev/null || hostname)"
fail() { echo "FAIL $HOST_S: $*"; exit 1; }
expand() { case "$1" in "~/"*) printf "%s\n" "$HOME/${1#\~/}" ;; *) printf "%s\n" "$1" ;; esac; }
RUN_DIR="$(expand "$RUN_DIR_IN")"
PID_FILE="$RUN_DIR/rank$RANK.pid"
WD_FILE="$RUN_DIR/rank$RANK-watchdog.pid"
LOG="$RUN_DIR/rank$RANK.log"
WD_TAG="kimi-fast-tp4-watchdog-rank$RANK"
avail_mib() { awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo; }
run_dir_ok() {
  local mode
  if [ ! -e "$RUN_DIR" ] && [ ! -L "$RUN_DIR" ]; then return 1; fi
  if [ -L "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ] || [ ! -O "$RUN_DIR" ]; then
    fail "run directory $RUN_DIR must be a directory owned by $(id -un), not a symlink"
  fi
  mode="$(stat -c %a "$RUN_DIR")" || fail "cannot stat $RUN_DIR"
  [ $((8#$mode & 8#077)) -eq 0 ] || fail "run directory $RUN_DIR has mode $mode; must be 700"
  return 0
}
make_run_dir() {
  run_dir_ok && return 0
  mkdir -p "$(dirname "$RUN_DIR")" && mkdir -m 700 "$RUN_DIR" 2>/dev/null || [ -d "$RUN_DIR" ] || fail "cannot create $RUN_DIR"
  run_dir_ok || fail "cannot create $RUN_DIR"
}
proc_start() {
  local s f
  s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  s="${s##*) }"
  read -r -a f <<<"$s"
  [ "${#f[@]}" -ge 20 ] && [ "${f[0]}" != Z ] || return 1
  printf "%s\n" "${f[19]}"
}
proc_arg0() { { tr "\0" "\n" <"/proc/$1/cmdline" | head -n 1; } 2>/dev/null; }
proc_has_arg() { { tr "\0" "\n" <"/proc/$1/cmdline" | grep -Fxq -- "$2"; } 2>/dev/null; }
same_proc() {
  local st
  st="$(proc_start "$1")" || return 1
  [ "$st" = "$2" ] && proc_has_arg "$1" "$3"
}
read_pidfile() {
  PF_PID=""; PF_START=""; PF_TAG=""
  if [ ! -e "$1" ] && [ ! -L "$1" ]; then return 1; fi
  [ -f "$1" ] && [ ! -L "$1" ] || return 2
  { IFS=" " read -r PF_PID PF_START && IFS= read -r PF_TAG; } <"$1" || return 2
  [[ "$PF_PID" =~ ^[1-9][0-9]{0,9}$ ]] && [[ "$PF_START" =~ ^[0-9]{1,20}$ ]] && [ -n "$PF_TAG" ] || return 2
  return 0
}
write_pidfile() {
  local tmp
  tmp="$(mktemp "$RUN_DIR/.pid.XXXXXX")" || return 1
  printf "%s %s\n%s\n" "$2" "$3" "$4" >"$tmp" && mv -f "$tmp" "$1" || { rm -f "$tmp"; return 1; }
}
pid_state() {
  local rc=0
  read_pidfile "$1" || rc=$?
  case "$rc" in
    1) PSTATE=none ;;
    2) PSTATE=invalid ;;
    *) if same_proc "$PF_PID" "$PF_START" "$PF_TAG"; then PSTATE=running; else PSTATE=stale; fi ;;
  esac
}
'

PREFLIGHT_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; BIN_IN="$3"; LIB_IN="$4"; MODEL_IN="$5"; PACK_DIR_IN="$6"; HOTSET_IN="$7"; MIN_FREE_GIB="$8"
'"$PRELUDE"'
BIN="$(expand "$BIN_IN")"
LIB="$(expand "$LIB_IN")"
MODEL="$(expand "$MODEL_IN")"
PACK_DIR="$(expand "$PACK_DIR_IN")"
HOTSET="$(expand "$HOTSET_IN")"
[ -f "$BIN" ] && [ -x "$BIN" ] || fail "kimi-serve not executable at $BIN"
[ -f "$LIB" ] && [ -r "$LIB" ] || fail "libkimi_fast.so not readable at $LIB"
[ -f "$MODEL/config.json" ] || fail "model config.json not found in $MODEL"
[ -f "$PACK_DIR/rank$RANK.kimi" ] && [ -r "$PACK_DIR/rank$RANK.kimi" ] || fail "missing TP4 pack $PACK_DIR/rank$RANK.kimi"
[ -f "$PACK_DIR/tp4_boot_meta.bin" ] && [ -r "$PACK_DIR/tp4_boot_meta.bin" ] || fail "missing $PACK_DIR/tp4_boot_meta.bin"
[ -f "$HOTSET" ] && [ -r "$HOTSET" ] || fail "missing hot-set file $HOTSET"
command -v curl >/dev/null || fail "curl not installed"
command -v setsid >/dev/null || fail "setsid (util-linux) not installed"
make_run_dir
for f in "$PID_FILE" "$WD_FILE"; do
  pid_state "$f"
  case "$PSTATE" in
    running) fail "rank $RANK already running (pid $PF_PID); run tp4_cluster_stop.sh first" ;;
    invalid) fail "malformed pid file $f; inspect and remove it first" ;;
  esac
done
A="$(avail_mib)"
[ "$A" -ge $((MIN_FREE_GIB * 1024)) ] || fail "MemAvailable ${A} MiB < ${MIN_FREE_GIB} GiB"
S="$(sha256sum "$BIN" "$LIB")" || fail "sha256sum failed"
echo "PACK $PACK_DIR/rank$RANK.kimi"
echo "SHA $(printf "%s\n" "$S" | sed -n 1p | cut -d" " -f1) $(printf "%s\n" "$S" | sed -n 2p | cut -d" " -f1)"
'

WD_BODY='PID="$1"; START="$2"; FLOOR="$3"; LOG="$4"
alive() {
  local s f
  s="$(cat "/proc/$PID/stat" 2>/dev/null)" || return 1
  s="${s##*) }"; read -r -a f <<<"$s"
  [ "${f[0]}" != Z ] && [ "${f[19]:-}" = "$START" ]
}
while alive; do
  A=$(awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo)
  if [ "$A" -lt "$FLOOR" ]; then
    echo "WATCHDOG_KILL $(date -Iseconds) MemAvailable=${A}MiB < ${FLOOR}MiB" >>"$LOG"
    kill -TERM "$PID" 2>/dev/null
    sleep 3
    alive && kill -KILL "$PID" 2>/dev/null
    exit 0
  fi
  sleep 1
done
'

LAUNCH_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; BIN_IN="$3"; LIB_IN="$4"; MODEL_IN="$5"; DRAFT_IN="$6"; PACK_DIR_IN="$7"; HOTSET_IN="$8"; CUDA_LIB="$9"; FLOOR_MIB="${10}"; CAP="${11}"; PIN="${12}"; NONUNIF="${13}"; TURBO="${14}"; TURBO_PROF="${15}"; NO_DRAFT="${16}"; Z2B_MIN="${17}"; NVME_DIR_IN="${18}"; NVME_GIB="${19}"; NENV="${20}"; shift 20
'"$PRELUDE"'
'"WD_BODY=$(printf '%q' "$WD_BODY")"'
ENV_WORDS=(); i=0; while [ "$i" -lt "$NENV" ]; do ENV_WORDS+=("$1"); shift; i=$((i + 1)); done
BIN="$(expand "$BIN_IN")"
LIB="$(expand "$LIB_IN")"
MODEL="$(expand "$MODEL_IN")"
DRAFT="$(expand "$DRAFT_IN")"
PACK_DIR="$(expand "$PACK_DIR_IN")"
HOTSET="$(expand "$HOTSET_IN")"
LIB_DIR="$(dirname "$LIB")"
make_run_dir
RUN_ENV=(
  "LD_LIBRARY_PATH=${LIB_DIR}:${CUDA_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  "KIMI_FAST_PACK_DIR=${PACK_DIR}"
  "KIMI_TP4_RESIDENT_CAP=${CAP}"
  "KIMI_TP4_PIN_HOT=${PIN}"
  "KIMI_TP4_NONUNIFORM_CAPS=${NONUNIF}"
  "KIMI_TP4_HOTSET_PATH=${HOTSET}"
  "KIMI_FAST_PF_V5_CHUNK_M=4096"
)
if [ "$TURBO" = 0 ]; then
  RUN_ENV+=("KIMI_FAST_Z2B_DENSE=1" "KIMI_FAST_Z2B_DENSE_MIN_FREE_MIB=${Z2B_MIN}")
else
  RUN_ENV+=("KIMI_TP4_TURBO_PROFILE=${TURBO_PROF}")
fi
RUN_ENV+=(${ENV_WORDS[@]+"${ENV_WORDS[@]}"})
EXTRA_DRAFT=()
if [ "$NO_DRAFT" = 0 ]; then
  EXTRA_DRAFT=(--draft "$DRAFT" --tree-budget 10 --spec-len 6)
fi
EXTRA_NVME=()
if [ -n "$NVME_DIR_IN" ]; then
  NVME_DIR="$(expand "$NVME_DIR_IN")"
  mkdir -p "$NVME_DIR" && chmod 700 "$NVME_DIR"
  EXTRA_NVME=(--nvme-cache-dir "$NVME_DIR" --nvme-cache-max-gib "$NVME_GIB")
fi
setsid env "${RUN_ENV[@]}" "$BIN" --model "$MODEL" "${EXTRA_DRAFT[@]}" --lib "$LIB" "${EXTRA_NVME[@]}" "$@" >"$LOG" 2>&1 </dev/null &
PID=$!
START="$(proc_start "$PID")" || fail "rank $RANK exited immediately: $(tail -n 5 "$LOG" | tr "\n" "|")"
end=$((SECONDS + 10)); ok=0
while [ "$(proc_start "$PID" || true)" = "$START" ]; do
  if [ "$(proc_arg0 "$PID")" = "$BIN" ]; then ok=1; break; fi
  [ "$SECONDS" -lt "$end" ] || break
  sleep 0.1
done
if [ "$ok" != 1 ]; then
  [ "$(proc_start "$PID" || true)" = "$START" ] && kill -KILL "$PID" 2>/dev/null
  fail "rank $RANK did not start (pid $PID): $(tail -n 5 "$LOG" | tr "\n" "|")"
fi
write_pidfile "$PID_FILE" "$PID" "$START" "$BIN" || { kill -KILL "$PID" 2>/dev/null; fail "cannot write $PID_FILE"; }
setsid bash -c "$WD_BODY" "$WD_TAG" "$PID" "$START" "$FLOOR_MIB" "$LOG" >/dev/null 2>&1 </dev/null &
WPID=$!
WSTART="$(proc_start "$WPID" || true)"
end=$((SECONDS + 5)); ok=0
while [ -n "$WSTART" ]; do
  if same_proc "$WPID" "$WSTART" "$WD_TAG"; then ok=1; break; fi
  [ "$SECONDS" -lt "$end" ] && [ "$(proc_start "$WPID" || true)" = "$WSTART" ] || break
  sleep 0.1
done
if [ "$ok" != 1 ] || ! write_pidfile "$WD_FILE" "$WPID" "$WSTART" "$WD_TAG"; then
  [ "$ok" = 1 ] && kill -KILL "$WPID" 2>/dev/null
  kill -TERM "$PID" 2>/dev/null || true
  rm -f "$PID_FILE"
  fail "rank $RANK watchdog failed to start; kimi-serve stopped"
fi
echo "LAUNCHED rank=$RANK pid=$PID watchdog=$WPID log=$LOG"
'

READY_SCRIPT='RUN_DIR_IN="$1"; RANK=0; HTTP_HOST="$2"; PORT="$3"; MAXT="$4"
'"$PRELUDE"'
run_dir_ok || { echo DEAD; exit 0; }
pid_state "$PID_FILE"; [ "$PSTATE" = running ] || { echo DEAD; exit 0; }
curl -s -o /dev/null -w "%{http_code}\n" --max-time "$MAXT" "http://$HTTP_HOST:$PORT/health_generate?timeout_ms=10000" || echo 000
'

ALIVE_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"
'"$PRELUDE"'
run_dir_ok || { echo "missing $RUN_DIR"; exit 1; }
pid_state "$PID_FILE"; [ "$PSTATE" = running ] || { echo "kimi-serve exited; see $LOG"; exit 1; }
echo "OK MemAvailable=$(avail_mib) MiB"
'

preflight_rank() {
  remote "${HOSTS[$1]}" "$PREFLIGHT_SCRIPT" "$TP4_RUN_DIR" "$1" "$TP4_SERVE_BIN" "$TP4_LIB" \
    "$TP4_MODEL_DIR" "$TP4_PACK_DIR" "$TP4_HOTSET" "$TP4_MIN_FREE_GIB"
}

launch_rank() {
  local idx="$1"
  local args=(--rank "$idx" --peers "$TP4_PEERS" --verbs "$TP4_VERBS"
    --kv-cache-tokens "$TP4_KV_TOKENS" --max-model-len "$TP4_MAX_MODEL_LEN")
  [[ "$TP4_TURBO" == 1 ]] && args+=(--turbo)
  [[ "$idx" == 0 ]] && args+=(--host "$HTTP_BIND_HOST" --port "$TP4_PORT")
  args+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
  remote "${HOSTS[$idx]}" "$LAUNCH_SCRIPT" "$TP4_RUN_DIR" "$idx" "$TP4_SERVE_BIN" "$TP4_LIB" \
    "$TP4_MODEL_DIR" "$TP4_DRAFT_DIR" "$TP4_PACK_DIR" "$TP4_HOTSET" "$TP4_CUDA_LIB_DIR" "$TP4_MEM_FLOOR_MIB" \
    "$TP4_CAP" "$TP4_PIN" "$TP4_NONUNIFORM_CAPS" "$TP4_TURBO" "$TP4_TURBO_PROFILE" "$TP4_NO_DRAFT" "$TP4_Z2B_MIN_FREE_MIB" \
    "$TP4_NVME_CACHE_DIR" "$TP4_NVME_CACHE_MAX_GIB" \
    "${#ENV_WORDS[@]}" ${ENV_WORDS[@]+"${ENV_WORDS[@]}"} "${args[@]}"
}

alive_rank() { remote "${HOSTS[$1]}" "$ALIVE_SCRIPT" "$TP4_RUN_DIR" "$1"; }

START_LAUNCHED=0
abort_start() {
  trap - INT TERM
  echo "start: $1" >&2
  if [[ "$START_LAUNCHED" == 1 && -x "$SCRIPT_DIR/tp4_cluster_stop.sh" ]]; then
    wait 2>/dev/null || true
    echo "start: stopping started ranks ..." >&2
    local stop_args=()
    [[ -n "$CONFIG_FILE" ]] && stop_args+=(--config "$CONFIG_FILE")
    TP4_HOSTS="$TP4_HOSTS" TP4_RUN_DIR="$TP4_RUN_DIR" TP4_STOP_TIMEOUT="$TP4_STOP_TIMEOUT" \
      TP4_SSH="$TP4_SSH" "$SCRIPT_DIR/tp4_cluster_stop.sh" ${stop_args[@]+"${stop_args[@]}"} >&2 || true
  fi
  exit 1
}

# ---------------------------------------------------------------------------------------------------------
# Execute: Pre-flight -> Launch -> Readiness
# ---------------------------------------------------------------------------------------------------------
echo "mode: $(mode_summary)"
echo "pre-flight on 4 nodes ..."
fanout preflight_rank
ref=""; rc=0
for idx in $RANKS; do
  out="$WORK/preflight_rank.$idx"
  if [[ "${FAN_RC[$idx]}" != 0 ]]; then show_rank_output preflight_rank "$idx"; rc=1; continue; fi
  sha="$(sed -n 's/^SHA //p' "$out" | tail -n 1)"
  pack="$(sed -n 's/^PACK //p' "$out" | tail -n 1)"
  if [[ ! "$sha" =~ ^[0-9a-f]{64}\ [0-9a-f]{64}$ ]]; then
    echo "$(rank_label "$idx"): missing binary SHA-256" >&2; show_rank_output preflight_rank "$idx"; rc=1; continue
  fi
  echo "$(rank_label "$idx"): pack=$pack"
  if [[ -z "$ref" ]]; then ref="$sha"; elif [[ "$sha" != "$ref" ]]; then
    echo "$(rank_label "$idx"): binary SHA-256 differs from rank 0" >&2; rc=1
  fi
done
[[ "$rc" == 0 && -n "$ref" ]] || die "pre-flight failed; nothing started"
echo "pre-flight OK (kimi-serve ${ref%% *}, libkimi_fast.so ${ref##* })"

trap 'abort_start "interrupted"' INT TERM
START_LAUNCHED=1
echo "launching 4 ranks ..."
fanout launch_rank
for idx in $RANKS; do
  line="$(grep '^LAUNCHED ' "$WORK/launch_rank.$idx" | tail -n 1 || true)"
  if [[ "${FAN_RC[$idx]}" == 0 && "$line" =~ ^LAUNCHED\ rank=$idx\ pid=[1-9][0-9]*\ watchdog=[1-9][0-9]*\  ]]; then
    echo "$(rank_label "$idx"): ${line#LAUNCHED }"
  else
    show_rank_output launch_rank "$idx"; echo "$(rank_label "$idx"): launch FAILED" >&2; rc=1
  fi
done
[[ "$rc" == 0 ]] || abort_start "launch failed"

echo "waiting up to ${TP4_HEALTH_TIMEOUT}s for rank 0 (${HOSTS[0]}) http://${HTTP_BIND_HOST}:${TP4_PORT}/health_generate ..."
t0=$SECONDS; deadline=$((SECONDS + TP4_HEALTH_TIMEOUT)); next_alive=$SECONDS; code=""
while :; do
  left=$((deadline - SECONDS))
  (( left > 0 )) || break
  if (( SECONDS >= next_alive )); then
    fanout alive_rank
    for idx in $RANKS; do
      if [[ "${FAN_RC[$idx]}" != 0 && "${FAN_RC[$idx]}" != 255 ]]; then
        show_rank_output alive_rank "$idx"; rc=1
      fi
    done
    [[ "$rc" == 0 ]] || break
    next_alive=$((SECONDS + 10))
  fi
  maxt=$(( left < 15 ? left : 15 ))
  code="$(remote "${HOSTS[0]}" "$READY_SCRIPT" "$TP4_RUN_DIR" "$HTTP_BIND_HOST" "$TP4_PORT" "$maxt" 2>/dev/null | tail -n 1)" || code="ssh-failed"
  [[ "$code" == 200 ]] && break
  if [[ "$code" == DEAD ]]; then echo "$(rank_label 0): kimi-serve exited" >&2; rc=1; break; fi
  sleep 2
done

if [[ "$code" != 200 || "$rc" != 0 ]]; then
  abort_start "cluster did not become healthy within $((SECONDS - t0))s (last http=${code:-none})"
fi

trap - INT TERM
echo "healthy in $((SECONDS - t0))s — API listening on ${HOSTS[0]} http://${HTTP_BIND_HOST}:${TP4_PORT}/v1/chat/completions"
fanout alive_rank
for idx in $RANKS; do
  echo "$(rank_label "$idx"): $(tail -n 1 "$WORK/alive_rank.$idx")"
done
