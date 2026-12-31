# CaModel checks for issues 98–101

Every PR and merge group needs four successful jobs on the tested SHA.
After the static PR checks, the controls, historical reproduction and
current skill run independently. Each preserves its own results even if
a sibling fails. The simulator comes from [ENV.json](../../../reference/images/ENV.json).
No NPU or benchmark credentials are needed.

## Historical reproduction and current skill

[The four requests](reproductions/) contain the original skill excerpt
from 795cfdef and a short PyAsc program to edit. The defective construct
is absent from each starting program. The tasks ask for limiting panel
width, extracting a reusable helper, selecting a dtype route and extending
a single copy to a runtime length. They were developed interactively
to isolate failures. They are not a benchmark of model quality or a replay
of the full historical KDA and TopK campaigns.

The [generator](generation_check.py) runs in two modes.

**issue-history** uses frozen inputs from the original experiment. It calls OpenCode 1.19.0 with gateway/glm-5.3 (low) for #98,
and local Ollama with the pinned qwen3-coder:30b digest for #99–#101.
The recorded answers in the repository document the initial experiment.
They never substitute for a fresh call. For each live baseline, two
independent responses must exhibit the requested defect within six attempts.
The test records every attempt and stops on two matches. Other exceptions,
incomplete responses and unrelated compiler errors cannot prove reproduction.
Two calls may produce identical code. GLM trials use independent
OpenCode session IDs, recorded as hashes. The numbers in GLM trial file
names are attempt identifiers. For Qwen they are sampling seeds. The AST check selects candidates.
The pinned compiler or Torch dispatch must then confirm the diagnosis
for both complete modules. Only Markdown fences and whitespace are normalized.

**issue-current** gets the same task and starting program with the
current skill guidance. Local Qwen generates one answer per task. It gets
no previous model output, compiler diagnostic or retry. A correct answer
on the first call is the desired result. The public wrapper must compile
without changing the output, then match Torch exactly after synchronization
on CaModel. For dtype it must also reject int32 before launch. The tasks
and guidance were developed together. A passing run establishes coverage
on these four examples only.

Each job audits eight Docker receipts against the request, response,
source SHA-256 and expected stage. Inspect the separate
`issue-history-<sha>-<attempt>` and `issue-current-<sha>-<attempt>`
artifacts. A missing model, unmatched historical defect, wrong exception,
timeout or missing receipt fails the corresponding check. Provider drift
can block the historical job even with a correct current skill. A queued
job on an offline runner provides no successful status. The runner must
reach local Ollama via `host.docker.internal:11434` or loopback. Repository
variables `ISSUE_OLLAMA_HOST` and `ISSUE_OLLAMA_PORT` override the defaults.

The runner provisions the same pinned ARM64 OpenCode CLI and GLM-5.3
profile used by generation CI. Keep OPENCODE_BASE_URL and OPENCODE_API_KEY
in the existing Actions variable and secret. A missing credential blocks
the check. The model step verifies its Python and provider file hashes.
It runs OpenCode in a temporary directory with tools disabled. The separate
Docker step has no gateway credentials. Run only reviewed code on isolated
Linux ARM64 workers with trusted access to the Docker socket. Direct fork
PRs skip the self-hosted jobs and fail the aggregate. Use a reviewed
same-repository branch. Restrict runner access and review workflow
changes separately, including changes entering a merge queue.

On a developer workstation OpenCode uses the configured gateway connection
with the repository profile's model settings. Ollama defaults to 127.0.0.1. Set
`OLLAMA_PORT` for another local port. Run the second command on the
simulator host after reviewing the generated files. For separate hosts
transfer the generated directory and test sources with verified hashes.

```bash
mode=current  # repeat independently with mode=history
out="$(mktemp -d)/$mode"
python3 -B tests/integration/issue_gate/generation_check.py "$mode" "$out"
bash tests/integration/issue_gate/check-generation.sh "$mode" "$out"
```

## Fixed controls

Main pushes and manual CI also run this offline matrix. No model is
called during these 20 stages.

| Issue | Rejected control | Positive control | Separate example from local Qwen |
|---|---|---|---|
| [98](https://github.com/aloschilov/pyasc-skill-stack/issues/98) | PlainValue reassigned to int | One min, 64 + 33 elements | Add 3 to two panels, including the partial write |
| [99](https://github.com/aloschilov/pyasc-skill-stack/issues/99) | Undecorated plain helper | JIT helper adds 1 | JIT helper doubles 64 values |
| [100](https://github.com/aloschilov/pyasc-skill-stack/issues/100) | torch.dtype.name before JIT | Dispatch by torch.dtype | Host wrapper adds 5 for FP32 and rejects int32 before launch |
| [101](https://github.com/aloschilov/pyasc-skill-stack/issues/101) | Runtime while in JIT | Bounded copy of two panels | Wrapper passes the panel count and copies 128 values from a different input |

Each row needs five receipts in order. The negative control must fail for
the specific reason in [cases.json](cases.json). Both positive programs
must compile without writing to output and report compiler memory use.
Both must then launch in separate clean processes, synchronize and match
Torch exactly on CaModel. An exception, timeout, empty run or missing
receipt fails the job. Inspect the `issue-gate-<sha>-<attempt>` artifact for
the source, hashes, log and audited results. These are small mechanism
checks. They do not measure full TopK or KDA accuracy or speed.

## Updating an example

1. Edit the corresponding guidance. The three paragraphs under “Validate the
   generated entry point” cover dtype, helper and clamp respectively. The
   supported core constructs and the introduction to supported-syntax.md
   cover loop. [generate_issue_examples.py](generate_issue_examples.py) constructs a task from these
   excerpts. The clamp and helper tasks give Qwen partial code to complete.
2. Run `python3 tests/integration/issue_gate/generate_issue_examples.py clamp` locally
   with Ollama and `qwen3-coder:30b`. Choose helper, dtype or loop as needed.
   Omitting the name regenerates all four. Review the generated code
   before executing it. Include the .py and .json together with the fix.
3. CI recomputes the prompt and source hashes. A changed prompt requires
   a different Python AST relative to the PR or merge-group base. If the
   model repeats the old implementation, vary the task while preserving
   its contract. Unrelated PRs rerun the accepted examples. The hashes
   show which inputs and source were tested. They cannot authenticate the
   model or prove when someone generated a file. Review changes to the
   guidance, generator, tests and workflow together.

On the Linux simulator host after pulling the pinned image, run from the
repository root with a fresh results path. Use the actual target revision
for the base. For a scoped transfer without Git, run the preflight against
the base on the source checkout first and verify transferred hashes.

```bash
ISSUE_BASE=$(git rev-parse origin/main) \
ISSUE_RESULTS="$(mktemp -d)/results" bash tests/integration/issue_gate/run.sh
```

## Enforcing the result on main

The final job `required-camodel` runs even when a dependency fails or is
skipped. It requires successful `pr-gate` and `examples-gate` jobs plus the
exact workflow SHA from the controls and both live jobs on PRs and merge groups. The existing post-merge upstream
target compile and optional evaluation workflows keep their previous scope.

The [ruleset](../../../.github/rulesets/required-camodel.json) is a proposed
[GitHub repository ruleset](https://docs.github.com/en/rest/repos/rules#create-a-repository-ruleset).
Checking in a JSON file does not activate it. After the check has run on a
PR, confirm the GitHub Actions app ID and exact check name, then have an
administrator apply the ruleset before merging. It requires a PR, a current
base and the GitHub Actions check on main. It has no bypass actors. It also
blocks deletion and force pushes. It does not impose a review quota.

On a test PR verify that a missing example blocks merge, then restore it
and verify all checks on the new SHA. A required status alone does not
protect the definition of its own workflow. Only run trusted changes on
the self-hosted runner. Use independent review of CI changes or an
organization-managed required workflow when accepting untrusted changes.


When benchmark submissions are prohibited, keep the following trailer
in the final commit message on main, including after a squash. The skill
paths here trigger the existing automatic SwiGLU route unless the trailer
is present on that commit.

```text
CANNBench-Evaluation: skip
```
