#!/usr/bin/env bash
# The examples job has already pulled the anonymous, digest-pinned image.
set -euo pipefail
cd "$(dirname "$0")"
out=${ISSUE_RESULTS:?set ISSUE_RESULTS to a fresh absolute directory}
[[ $out = /* ]]
mkdir "$out"
image=$(python3 -B -c 'from verify_issue_gate import IMAGE; print(IMAGE)')
[[ $image =~ ^ghcr\.io/compiler-team-ru/pyasc-sim-dev@sha256:[0-9a-f]{64}$ ]]
[[ ${PYASC_SIM_IMAGE:-$image} == "$image" ]]
printf '%s\n' "$image" > "$out/image.txt"
python3 -B verify_issue_gate.py preflight "${ISSUE_BASE:-}" | tee "$out/sources.txt"
cp -R candidates "$out/"
docker run --rm --pull=never --network none --cap-drop=ALL --security-opt=no-new-privileges \
  --ulimit nofile=65536:65536 --ulimit core=0 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -w /tmp \
  -v "$PWD:/gate:ro" "$image" timeout --kill-after=10s 1200 python3.11 -B /gate/suite.py \
  2>&1 | tee "$out/docker.log"
python3 -B verify_issue_gate.py audit "$out/docker.log" > "$out/receipts.json"
echo 'Verified all 20 stages for #98–#101'
