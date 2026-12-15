# PyAsc wheels for CANNBench

The separate `pyasc-cannbench` distribution provides `asc` and `asc.experimental.asctile` for the official CPython 3.13 evaluator. It shares the verified manylinux_2_28 compiler payload and version of the corresponding `pyasc-dev` release. The evaluator pins NumPy 2.5.1. The upstream dev distribution requires NumPy below 2. Never install both providers in one environment.

The workflow checks the upstream GitHub release manifest, PyPI file digest, target pins, archive contents, RECORD and licenses. It changes distribution metadata, regenerates RECORD and preserves native bytes. A metadata change alone cannot establish NumPy compatibility. Both architectures require native clean installs. Each release also requires a CANN model run on one supported host. The two example interfaces cover only FP16 Exp case 1. Broader API compatibility is untested.

## Where the code runs

The [AscTile workflow](https://github.com/compiler-team-ru/asctile/blob/main/.github/workflows/cannbench-wheels.yml) owns the build runners, retained artifacts and PyPI identity. It checks out this directory at an immutable Git revision for both build and publication. After changing these tools, review the changes and update the workflow's `WHEEL_TOOLS_REVISION` to the full merged commit. The build uses `ASCTILE_ROOT` to read the AscTile checkout's existing toolchain pins and wheel checks. The simulator needs only these tools, the retained pair and the evaluator files.

## One-time release setup

Configure a protected GitHub environment named `pypi-cannbench` for main with required reviewers and self-review disabled. Register a separate PyPI Trusted Publisher for project `pyasc-cannbench`, owner `compiler-team-ru`, repository `asctile`, workflow `cannbench-wheels.yml`, environment `pypi-cannbench`. Use a pending publisher for the first release. Leave the existing dev publisher and recipe unchanged.

## Build and qualify

Same-repository AscTile pull requests that touch the workflow test both native targets against `1.1.1.dev20261214205151`. These artifacts are for review only. The publication check rejects pull request runs. After merge, start a main build for the version to publish.

1. A successful **Development wheel** run on main with a publication marker starts **CANNBench wheels**. To backfill, dispatch the latter on main with only the exact published dev version, for example `1.1.1.dev20261214205151`. There is no publish step on build runs.
2. Check both native jobs. Each performs two clean installations with the locked dependencies, pip check, origin and native module checks. Download both `cannbench-aarch64` and `cannbench-x86_64` artifacts from the same successful run into a new `inputs/` directory, retaining those directory names. Keep the candidate reports with the wheels.
3. On the simulator host, use a fresh directory containing those inputs, this directory as `wheels/` at the revision pinned in the build workflow and reviewed CANNBench files under `cann-bench/` including `VERSION`, `src/kernel_eval`, `docker/eval/uv.lock`, `tasks/level1/exp/golden.py` and both `examples/{pyasc,asctile}_cann_example` directories. Verify the transferred file hashes before execution. Use the host's execution locks. Run the following in a fresh CPython 3.13 environment with pip, setuptools, wheel, the dependencies below and CPU Torch 2.10.0. Use the site's matching Ascend environment and simulator paths.

```bash
set -e
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r wheels/requirements.lock setuptools wheel pyyaml psutil attrs decorator cloudpickle scipy ml-dtypes
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cpu
ulimit -n 65536
ulimit -c 0
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/simulator/Ascend950PR_9599/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=2
python wheels/qualify.py inputs cann-bench results
```

The qualifier mutates only the disposable environment and new results directory. It verifies both candidate hashes, installs the host wheel, builds and installs each example in turn, and checks the evaluator dependency pins, discovers each operator through PackageManager and compares the OpRunner model output with the upstream FP16 reference. Retain the launcher revision, example revision, toolkit version, logs, logs.json and evidence.json together. Review both model results, dependency list, wheel hashes and log hashes before approval. An offline build has run ID `local` and cannot be published.

## Approve the retained pair

Dispatch **CANNBench wheels** on main with the numeric `build_run` and the contents of `results/evidence.json` as `model_evidence`. Leave `version` empty. The environment reviewer must verify the supporting logs independently. The workflow accepts the evidence as a reviewer attestation, checks its run and wheel hashes and uploads only the missing verified files. It stops on a conflicting or yanked file. It downloads both published wheels to verify their hashes and publishes `cannbench-manifest.json` under `cannbench-wheel-<version>`.

After an interrupted release, check PyPI and the GitHub release before dispatching against the same retained pair. Never rebuild a partial published version. Give the manifest to the 950PR operator for testing the official evaluator image before requesting upstream review.

## Offline tests

Run from the skill stack root with an AscTile checkout available locally.

```bash
export ASCTILE_ROOT=/path/to/asctile
python3 -m unittest discover -s integrations/cannbench/wheels
(cd "$ASCTILE_ROOT" && python3 -m unittest discover -s ci -p 'test_*.py')
actionlint "$ASCTILE_ROOT/.github/workflows/cannbench-wheels.yml"
```
