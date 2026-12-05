#!/usr/bin/env bash
# Runs every pending Nemotron (OpenRouter free tier) evaluation, one after another.
# Resumable: finished tasks are skipped; --retry-errors re-tries earlier 429/5xx/timeouts.
# Needs OPENROUTER_API_KEY in the environment (or saved as a Windows user variable).
set -u
cd "$(dirname "$0")/.." || exit 1
if [ -z "${OPENROUTER_API_KEY:-}" ] && command -v powershell >/dev/null; then
  OPENROUTER_API_KEY="$(powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('OPENROUTER_API_KEY','User')" | tr -d '\r\n')"
  export OPENROUTER_API_KEY
fi
M="nvidia/nemotron-3.5-super-vl:free"
COMMON="--provider openrouter --model $M --condition image --max-output-tokens 16384 --retry-errors --service-retries 1"
run() { echo "=== $(date +%H:%M:%S) $1"; shift; python -m packcheck evaluate "$@" | grep -v '^ \|^{\|^}' ; }
run light-basic       --dataset data/sample_light --families basic_box,basic_tag $COMMON --out runs/nemotron-image-light.jsonl
run sweep-twin        --dataset data/sweep_nearmiss_twin  $COMMON --out runs/sweep-nearmiss-twin-nemotron.jsonl
run sweep-cross       --dataset data/sweep_nearmiss_cross $COMMON --out runs/sweep-nearmiss-cross-nemotron.jsonl
run sweep-items4      --dataset data/sweep_items_4 $COMMON --out runs/sweep-items4-nemotron.jsonl
run sweep-items8      --dataset data/sweep_items_8 $COMMON --out runs/sweep-items8-nemotron.jsonl
run countfirst-mirror --dataset data/sample --families mirror_box,mirror_tag --prompt-style count_first $COMMON --out runs/nemotron-image-countfirst.jsonl
echo "=== all done $(date +%H:%M:%S)"
