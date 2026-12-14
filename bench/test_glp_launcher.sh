#!/usr/bin/env bash
# No network. Supply a failing SSH command even for dry runs.
set -euo pipefail
export CLUSTER_SSH=false CLUSTER_TURBO=0
dry() { bash scripts/cluster_6x.sh --dry-run start "$@"; }
reject() {
  if dry "$@" >/dev/null 2>&1; then echo "accepted invalid options: $*" >&2; exit 1; fi
}
opts=(--glp /vectors/test.gguf --glp-base a/b@123 --glp-alpha 0)
out="$(dry "${opts[@]}")"
[[ $(grep -c -- "${opts[*]}" <<<"$out") == 6 ]]
[[ "$out" == *"experimental GLP"* ]]
[[ "$(dry)" != *"--glp"* ]]
[[ "$(dry --turbo)" == *"--turbo (lossy)"* ]]
out="$(dry "${opts[@]}" --turbo)"
[[ $(grep -c -- "--turbo ${opts[*]}" <<<"$out") == 6 ]]
[[ "$out" == *"--turbo (lossy) + experimental GLP"* ]]
out="$(CLUSTER_TURBO=1 dry "${opts[@]}")"
[[ $(grep -c -- "--turbo ${opts[*]}" <<<"$out") == 6 ]]
reject "${opts[@]}" --glp-alpha 1
reject --glp /vectors/test.gguf
reject --glp-base a/b
reject --glp x --glp-base a/b
reject --glp /x --glp-base a/b --glp-alpha nan
echo "[PASS] GLP launcher dry runs and invalid combinations"
