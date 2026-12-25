#!/usr/bin/env bash
# Never pass provider credentials into the simulator.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?history or current}
[[ $mode = history || $mode = current ]]
out=${2:?absolute generation directory}
[[ $out = /* && ! -e "$out/generation.log" ]]
image=$(python3 -B -c 'from verify_issue_gate import IMAGE; print(IMAGE)')
[[ $image =~ ^ghcr\.io/compiler-team-ru/pyasc-sim-dev@sha256:[0-9a-f]{64}$ ]]
[[ ${PYASC_SIM_IMAGE:-$image} == "$image" ]]
docker run --rm --pull=never --network none --read-only --tmpfs /tmp:exec,size=2g --cap-drop=ALL --security-opt=no-new-privileges \
  --ulimit nofile=65536:65536 --ulimit core=0 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -w /tmp \
  -v "$PWD:/tests/integration/issue_gate:ro" -v "$out:/generated:ro" "$image" \
  timeout --kill-after=10s 1200 python3.11 -B /tests/integration/issue_gate/suite.py "$mode" \
  2>&1 | tee "$out/generation.log"
python3 -B verify_issue_gate.py "$mode" "$out" > "$out/generation-receipts.json"
echo "Verified 8 stages for $mode"
