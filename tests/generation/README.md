# Bounded generation experiments

This is the executor slice of [nightly coverage #22](https://github.com/aloschilov/pyasc-skill-stack/issues/22).
The default commands are offline and do not invoke OpenCode, Docker or a provider:

```bash
python3 tests/tools/generation_plan.py --results-dir /outside-checkout/plan
python3 tests/tools/generation_executor.py --plan /outside-checkout/plan/plan.json
```

Planning verifies pinned task/runtime agreement and source drift, and binds case
ASTs, skills, profile, image digest and the executor/verifier source closure.
Validation rejects modified plans, even if someone recomputes the plan checksum.
A plan is `not-run`, not spending authorization or numerical evidence.

## Numerical contract

The inventory has three explicit upstream task anchors. It does not run every
pytest parametrization or reproduce the upstream random-input distribution.

| Task | Shape and dtype | Oracle | Probe acceptance |
|---|---|---|---|
| `vadd_test_2` | 199 elements, float32 | x + y | rtol 1e-5, atol 1e-6; tail |
| `reduce_sum_test_1` | 61 elements to [1], int32 | sum(axis=0, keepdim=True) | exact; padded input |
| `broadcast_test_2` | [1,5,8] to [4,5,8], float32 | broadcast | exact; four cores |

Adapters check shape/dtype/block/operation attributes against the pinned rows
without importing them. Each uses three deterministic input patterns, poisoned
output, and checks both results and unchanged inputs. Candidate code provides a
`launch` function with one JIT kernel call; host arithmetic, Torch fallbacks,
runtime reconfiguration and arbitrary imports are rejected. This intentionally
restricted candidate interface is described in each generated prompt.

The same candidate bytes pass static checks, JIT lowering with suppressed
launches, real **Model simulator** execution, and a separate suppressed-launch
negative control. Comparisons belong to trusted probes, not candidate self-tests.
Missing launches, missing comparisons, wrong results, inconclusive controls,
changed bytes or unavailable runtime cannot pass. These guards do not constitute
a sandbox against deliberately hostile Python; execution uses a networkless
container without credentials or device mounts.

## Explicit execution, budgets and evidence

An authorized manual run uses `--execute --approve-plan <exact plan_sha256>
--results-dir /outside-checkout/new-run`. It needs OpenCode, the locally available
digest-pinned simulator, and the endpoint/credential variables declared by the
selected profile (`OPENCODE_BASE_URL` / `OPENCODE_API_KEY` for the default). The executor
never pulls an image, submits to CANNBench, or selects an NPU backend. No schedule
is added. Manual CI dispatch is described below. A provider-backed simulator pilot is recorded below; ordinary PR checks
continue to use fixed fixtures and local provider doubles only.

The executor runs serially, reserves the full worst-case output and execution
budget **before** each attempt, and never recycles unused reservations to enlarge
the matrix. Current maxima are 3 attempts total, 8 provider requests per attempt,
8192 completion tokens per request, 300 s generation + 300 s qualification per
attempt: 196,608 output tokens and 1800 execution seconds. Input tokens, provider
prices, setup, cleanup and archival overhead are outside these ceilings. The initial 4096-token response limit was exhausted by a GLM-5.3
reasoning-only response during manual qualification; it was raised under the
user's expanded model-use authorization, keeping the attempt/time caps. Cleanup
has a separate 20 s timeout. OpenCode/SDK/protocol compatibility is checked during
execution; an unavailable client/provider becomes `blocked`, not a mock success.

OpenCode receives selected skills in a fresh Git worktree/private state directory
(no commits are created). The worktree makes its file-edit permission patterns
resolve to the intended project. It runs with shell, delegation, web access and unrelated edits denied. Native session and
skill-load events plus provider-observed model/usage bind attribution.

New plans bind the selected profile bytes and provider/model configuration.
Missing selected variables or configuration drift block execution before commands
or requests; another provider's ambient credentials are never a fallback. Each
request records allowlisted wire sampling/seed, reasoning/thinking and effective
token-cap settings before dispatch. Read-only qualification requires those fields
when the hashed provider implementation records them, including the exact cap and
the distinction between omitted and explicit-null settings. Historical receipts
remain readable without acquiring this new evidence. Unspecified defaults and
immutable provider weights revisions stay unknown; recording a setting does not
prove the provider honored it.
The nightly matrix requests `gateway/volcengine/glm-5.3`. OpenCode uses
`gateway` as the provider and forwards the full `volcengine/glm-5.3` route.
Every response must report exactly `volcengine/glm-5.3`. The ID identifies
the observed route. Immutable weights remain unverified.

The previous series requested `gateway/glm-5.3` and required
`glm-5-3-260814`. [Run 51853873806](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/51853873806)
and [run 52422270672](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/52422270672)
returned `glm-5.3` and failed identity verification. Keep those attempts
and the earlier baseline separate from the routed series.

A local Chat Completions gate replaces the provider URL/key for this
process and reserves each request before forwarding it. It sets `max_tokens`,
requires complete usage (including reasoning), and rejects additional requests
at the round cap. OpenCode's step setting alone is insufficient because it may
request a final summary. The gate currently supports only
`@ai-sdk/openai-compatible` providers with complete Chat Completions usage and a
matching pinned response-model ID. It buffers each bounded response to verify usage before
allowing the next request. It cannot cancel remote computation or guarantee a
provider's billing behavior; missing/over-limit usage is retained as unknown and
stops subsequent work. No blind request retries or automatic recovery are allowed.

Provider completion and client delivery are recorded separately. A failed local
response write stops the gate while preserving measured provider usage; even a
successful socket write is not an application acknowledgement. Identical requests
(after output-limit normalization and canonical JSON ordering) cannot be sent to
the provider twice within an attempt. OpenCode's local `headerTimeout` covers the
existing session deadline because the gate buffers the complete response before
returning headers; this does not extend the watchdog or change model budgets.

The process-group watchdog kills local children on deadline or cancellation;
Docker cleanup is separately confirmed. All attempts, failed candidates, usage
reservations, commands, hashes, timings and partial cell states stay outside Git.
An unfinished attempt leaves subsequent cells `not-run` and retains a durable
`active.json` latch under `~/.local/state/pyasc-generation`, in addition to an OS
lock preventing concurrent executors. Do not bypass it with another state directory.
Inspect the referenced run's provider usage, commands and container cleanup before
manually reconciling the latch. A new execution requires a new directory and explicit
approval; there is no automatic `resume` or replay of an interrupted attempt.

Keep `private/` (OpenCode's local application state and raw provider responses)
private and out of published archives. Rejected responses retain their hash,
HTTP status/request ID and a fixed validation reason in `usage.json`; raw bytes
are private reconciliation evidence, never a reason to replay a request. Complete
`finish_reason=length` responses retain their measured usage and fail the cell
as budget exhaustion; they are not mislabeled as unknown delivery.
Permanent rejection returns a non-retryable client error and stops the process
group immediately, instead of letting the SDK spend the remaining deadline
retrying a local rejection. `files.json` deliberately excludes it. Provider credentials are not
passed to OpenCode or written into model configuration, request records or logs.
Execution is not isolated from a hostile local user; permissions and the budget
gate protect the ordinary agent workflow, not adversarial credential theft.

## Model-free checks

```bash
python3 -m unittest discover -s tests/unit/python -p 'test_generation*.py'
python3 tests/integration/check-generation-adapters.py \
  --results-dir /outside-checkout/adapter-fixtures
```

The first command covers planning, native attribution, process deadlines/child
cleanup, serial reservations, partial outcomes, locking and usage enforcement
against a loopback fake provider. It needs neither credentials nor Docker.
The second uses the pinned simulator with three correct permanent fixtures and
three deliberately incorrect variants, plus one nonexistent-API negative fixture. Each correct fixture must reject suppressed
launches; each incorrect variant must fail an actual post-launch comparison. The unknown
API must be classified as a candidate failure, not an unavailable simulator.
`examples-gate` retains these reports in a separate artifact. This is verification
of the adapters/executor, **not** newly generated-kernel or hardware qualification.

The controller and independent alert/recovery path passed the revised manual
acceptance on 2026-11-06; see the [retained results](#manual-controller-acceptance-2026-11-06).
[Actual scheduled single-generation recovery](#scheduled-single-generation-recovery-2026-11-27)
was verified on 2026-11-27; its recovery notification remains unconfirmed. The controller and health observer are
described below. #23 skills-effect comparisons and #24 model diversity
reuse these contracts; #20 owns separate reviewer/tuner handoffs.

## Manual CI dispatch

The existing `CI` workflow routes explicit `generation_action=plan|execute` to
`generation-simulator.yml` after the normal PR checks. Its default is `none`;
pushes and pull requests never invoke a model. Hardware and simulator generation
cannot be selected in the same dispatch. There is no schedule trigger.

```bash
gh workflow run ci.yml --ref <reviewed-branch> -f generation_action=plan
# Inspect plan/plan.json and SUMMARY.md in generation-evidence-<run>-<attempt>.
gh workflow run ci.yml --ref <same-branch> -f generation_action=execute \
  -f generation_plan_sha256=<exact-reviewed-plan-sha256>
```

The runner must provide Docker and the pinned simulator image; the normal
examples gate pulls that image. Execute mode installs OpenCode 1.19.0 for Linux
arm64 from its official release asset with a pinned SHA256. The execution step alone receives
`OPENCODE_API_KEY` and the repository's `OPENCODE_BASE_URL` variable. Its child
OpenCode process still receives only the local gate credential. No CANNBench
credential or NPU backend is passed. Plan-only runs need no provider credential.
The approval digest binds the commit and complete plan: advancing the branch
requires a new plan. Merely dispatching `execute` does not approve a changed plan.

The first successful execution is **qualified**, not automatically accepted as
a baseline or a passing regression comparison. Review its full evidence, retain
the selected archive durably, then pass both baseline inputs on a later execute:

```bash
-f generation_baseline=<RUN_ID/ATTEMPT-or-release/TAG> \
-f generation_baseline_sha256=<SHA256-of-generation.tar.gz>
```

Run references download that exact named Actions artifact; `release/TAG`
downloads `generation.tar.gz` from that exact Release in the same repository.
No `latest` lookup or automatic baseline promotion is used. Archive checksum,
safe extraction, origin and baseline qualification are checked; incompatible
plans/clients stop **before** provider dispatch. The comparison's baseline index
digest is derived from this verified archive. A missing/expired artifact stops
the job; do not silently substitute another run. Actions evidence lasts 90 days,
so an accepted baseline must also live in a durable archive (for example a
reviewed Release asset) with its checksum and locator recorded outside Git.

CI retains raw evidence under the runner's persistent shared work volume:
`$(dirname "$RUNNER_WORKSPACE")/.pyasc-generation/results/<run>-<attempt>/`,
with its stable executor latch in the adjacent `state/` directory. This volume
must be mounted at the same absolute path in the runner and its Docker daemon;
the runner container's `HOME` must not hold the only copy of evidence or the latch.
Local jobs sharing this runner must use that same state directory. CI refuses an
existing default-HOME latch instead of silently switching away from it. Only a
public `generation.tar.gz`, checksum and summary are
uploaded. The archive excludes every `private/` tree and symlinks; unpacking
rejects links, traversal, duplicate files, missing hashes and oversized payloads.
Failed/partial evidence is collected with `always()` when the runner is still
available. Hard termination or runner loss may prevent upload; inspect the
persistent directory and shared executor latch before taking further action.
Re-running a CI job creates a new directory but cannot bypass that latch.

Comparison alerts appear in the job summary and cause a failing check; a
qualification-only result cannot claim regression coverage. The separate health
observer does not infer fresh coverage from a
green ordinary CI job.

## Nightly controller and health observer

<a id="inactive-nightly-controller-and-health-observer"></a>

`generation-nightly.yml` reuses the same executor. PRs only prepare a plan without
provider credentials; explicit manual execute requires its reviewed digest.
`tests/generation/nightly.json` is enabled following user authorization on
2026-11-06, with an activation timestamp and dedicated alert issue #37.
Generation runs daily at 17:17 UTC (20:17 Moscow); the independent observer
runs hourly at minute 43. GitHub can delay schedules. A configured cron is not
evidence that a scheduled run or notification delivery has passed. The policy's
exact Release baseline and checksum are checked before any generation. The policy
snapshot/hash and controller hash are retained separately from execution inputs;
changing the enable flag does not silently requalify an incompatible executor.

The current policy selects [qualification-generation-52485765362](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-generation-52485765362)
on `4a18755`, archive SHA256
`2cc70c99be79154cf8a36907c6b9f79e6421acb491668e505ed1757231e02336`.
[CI 52485765362](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/52485765362)
qualified Add, ReduceSum and Broadcast with OpenCode 1.19.0 on the explicit Volcengine route.
The run recorded nine CaModel launches, 21 numerical checks and three rejecting
suppressed-launch controls. All 13 responses reported `volcengine/glm-5.3`.
The executor used 143,360 input tokens and 8,241 output tokens over 434.74 seconds.
Only runs with the same route and compatible execution inputs belong in this series.

The preceding policy selected [qualification-generation-45936861357](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-generation-45936861357)
on `b7706fd`, archive SHA256
`4a39e4e437c0feec7d0a4afd45e71996cc6ca62c88d24d2496e2aa211c4f0138`.
[CI 45936861357](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/45936861357)
qualified **3/3** fresh GLM-5.3 candidates with the client-delivery guard:
nine real Model launches, 21 output/input checks and three rejecting suppressed-launch
controls. All 240 archive members, 236 Bundle files and 105 execution-source hashes
were verified. Executor time was 145.90 s; 13 unique requests used 5,317 output
and 136,314 input tokens. Every response had complete provider usage and a recorded
successful client write; this is not an application-level acknowledgement.
The observed response cap remained 8,192, and the local client header timeout was
301,000 ms, above the unchanged 300-second session deadline. No structured Model
error diagnostics occurred. The earlier [45935029260](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/45935029260)
stopped in an offline test before generation; its final usage-save race was fixed
and covered by a deterministic delivery-barrier test before this new run.
This qualification does not establish an independent comparison or a scheduled
result on the new helper revision. The code and compatible pointer are delivered
together; execution compatibility and numerical criteria remain strict.

The preceding baseline [qualification-generation-45865783111](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-generation-45865783111)
on `a885e34`, archive SHA256
`1129df7d48340f0072a6f6ff9a28a449619d90638c328eb26b86d655e3793d98`.
[CI 45865783111](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/45865783111)
qualified **3/3** fresh GLM-5.3 candidates with OpenCode 1.19.0: nine real Model
launches, 21 output/input checks and three rejecting suppressed-launch controls.
All 236 indexed files and 105 execution-source hashes were verified. The executor
took 166.83 s; 15 requests used 6,074 output tokens (including 4,700 reasoning)
and 171,887 input tokens, with an observed 8,192-token response limit.
The outer Model verifier now rejects the observed structured
`mte_gdma_illegal_burst_len_t0` diagnostic even if the child exits successfully
and numerics match; the original report and native log are retained. Such a
diagnostic in a suppressed-launch control cannot prove numerics. Intentional
nonfinite arithmetic diagnostics remain separate. This qualified run had no
Model error diagnostics. The change does not claim a complete native-error
taxonomy or standalone `execute_kernel.py` native-stream capture.

The preceding [baseline 45855210108](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-generation-45855210108)
remains immutable, SHA256
`c1740d3cbb761982cea9a2d147dacf4d33164a8eff84007cca4a936aaabe835d`.
It repaired [scheduled run 45732623206](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/45732623206):
the complete `ci.yml` hash differed from the historical baseline, so compatibility
correctly stopped before generation. Its independent
[comparison 45859148113](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-generation-comparison-45859148113)
passed 3/3 with nine Model launches, 21 checks and three rejecting controls;
[the observer](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/45863312303)
reported `verified-manual`. Updating the verifier requires the new baseline above;
no source compatibility fields or numerical criteria were relaxed. Qualification
alone does not establish a comparison on the new verifier or scheduled recovery;
the later scheduled result below supplies that evidence for the single-generation lane.

### Scheduled single-generation recovery, 2026-11-27

[Run 45920011665](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/45920011665)
is an actual `schedule` event for `generation-nightly.yml`, attempt 1 on
`e4fb754f`. It executed three fresh GLM-5.3 candidates (add/reduce/broadcast):
**3/3 passed**, nine unsuppressed Launcher calls, 21 post-launch assertions and
three rejecting suppressed-launch controls. No structured Model errors or
hardware evaluation occurred. The comparison with the selected `45865783111`
baseline passed with compatible inputs, no lost PASS and no coverage gaps.
All 241 indexed archive members and 105 execution-source snapshots were verified.
The retained `generation.tar.gz` SHA256 is
`24db179b0beb3277fdf827878fa7a344a650f2a80f85384792533318e58b6f4d`.
A [durable selected subset](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-scheduled-generation-45920011665)
retains the candidates, sanitized result/comparison and original archive index;
its distinct SHA256 is
`a9311c24b9f2d93dbcf55903944b05caaea9f1e5fe509b77a0b472dcf6afb77b`.
The subset is not the full generation archive.

Executor time was 161.82 s (qualify job 182 s); 14 completed requests used
6,492 output tokens, including 5,251 reasoning tokens. GitHub recorded the
schedule event at 01:00:12 UTC despite the declared 17:17 UTC cron. This proves
execution from a schedule event, not punctual delivery or coverage of the
paired/model-diversity lanes.

A separate local GET-only observer check at 01:47:45 UTC reported `healthy`
for `scheduled-coverage`, selected this run as `last_qualified`, and found no
alerts. It sent no notification and does not establish issue closure.

**Recovery notification remains unconfirmed.** The prior observer and issue #37
still recorded the older failure. A later explicit observer dispatch returned
HTTP 500; its outcome is **UNKNOWN**, retained for reconciliation without a
retry. This run does not establish notification recovery, improved performance
or broader generator correctness. Earlier manual evidence remains historical.

The earlier integrated `asctile-*` baseline remains immutable historical evidence:
[run 42237343185](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42237343185)
on `e2f4c31`, OpenCode 1.19.0 / GLM-5.3 (reported `glm-5-3-260814`),
**3/3** fresh add/reduce/broadcast candidates, nine Model launches,
21 output/input checks and three rejecting controls. Executor wall time was
209.67 s (231 s qualification job); 13 completed requests used 6,920 output and
118,554 input tokens, with monetary cost unavailable. Its
[durable Release](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/verification-integration-e2f4c31)
retains `generation.tar.gz`, SHA256
`0f5e68b989e1fd5d89d2ec0a9d16113f52d8bc1353094678d82b214b95fe7e71`.
All 227 archive members, 98 execution-source hashes, native skill/session traces
and container cleanup were verified before selection; the anonymous download
and separate VM copy matched. This qualifies the final context without a new
baseline comparison, scheduled coverage or NPU claim. The earlier
[42134641956 baseline](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-generation-42134641956)
remains immutable historical evidence and is not compatible with this context.

```bash
gh workflow run generation-nightly.yml --ref <reviewed-branch> -f mode=plan
# Inspect generation-control-<run>-<attempt>, then use its exact digest:
gh workflow run generation-nightly.yml --ref <same-branch> \
  -f mode=execute -f approve_plan=<reviewed-plan-sha256>

# GET-only audit of an existing manual run; no provider or Docker calls:
python3 scripts/generation_operations.py monitor \
  --root /outside-checkout/new-observation --inspect-run <RUN_ID/ATTEMPT>
```

The independent `generation-health.yml` runs on GitHub-hosted Ubuntu, not the
self-hosted simulator runner. Scheduled observations cover all three lanes and
update their dedicated alert issues; manual notification still defaults to false.
Disabled policy yields `disabled`; a manual archive audit can yield only
`verified-manual`, never scheduled acceptance. Monitor exit 1 means an alert;
the workflow retains/delivers it before its final failing check.

When explicitly enabled, scheduled observations filter the dedicated workflow's
`schedule` events on `main` after `enabled_since`. Healthy coverage requires the
exact run/attempt and revision, selected baseline, full numerical proof and a
fresh independent comparison. A recent GitHub success without verified evidence
is an alert. Failed/cancelled runs, more than two hours queued/running, missing
coverage after the 36-hour activation grace period, stale results, expired or
corrupt artifacts and observation failures remain visible. History/inspection
limits fail closed. An in-grace period with no completed result is `pending`,
not fresh coverage. A later verified run can clear older failures.

Alerts use one **dedicated**, preconfigured issue whose body begins with
`<!-- pyasc-generation-health:v1 -->`; do not point this at a development issue.
The notifier never creates issues or mentions people. Explicit notification
updates that issue idempotently and reopens it for an alert. Scheduled observation
closes it only on verified healthy coverage. An explicit manual inspection may
close it with the distinct `verified-manual` status; that does not verify cron. Unchanged findings cause no edit. A PATCH is followed
by GET confirmation; unknown delivery is reconciled, never blindly repeated.
`delivery.json` is evidence that GitHub stored the update, not proof a person read
a notification. No model or CANNBench credential is available to the observer.

Activation was authorized on 2026-11-06. Baseline compatibility is checked
against the current execution inputs, including the complete `ci.yml` and
`generation-simulator.yml` bytes. A workflow edit can therefore invalidate an
accepted baseline even when the model, runtime and task inventory are unchanged.
Do not remove a source hash, reuse old results under new hashes, or skip the
comparison to clear that failure. Qualify a fresh manual run with the current
plan and all required gates, review and archive it as a new immutable Release,
then update the explicit baseline locator/checksum in `nightly.json`. Keep the
previous archive intact and verify a separate fresh comparison. Policy and
controller records remain separately hashed; updating only the selected baseline
does not change the execution protocol. Paired skills and model comparisons check
daily at 17:47 and 18:47 UTC
(20:47 and 21:47 Moscow), respectively, but execute no more often than every
168 hours. Failed/cancelled attempts consume that interval; daily deferred checks
do not. Their dedicated alert destinations are #38 and #39. The shared executor
serializes all provider work; budgets and UNKNOWN protections remain in force.

Independent baseline comparison, complete paired/model cohorts and confirmed
alert/recovery delivery are required for acceptance. On 2026-11-06 the user
authorized manual controller runs instead of waiting for cron. These can satisfy
that revised acceptance, but cannot establish actual scheduled delivery.
Activation alone is not qualification. The delivery
drill uses an explicitly invalid read-only observer token in a temporary branch:
the real GitHub API rejects observation, the production notifier records the alert,
and subsequent valid observation may close it after verified scheduled coverage
or an explicitly selected, labelled manual qualification. This demonstrates an
observation failure, not a candidate/NPU failure.
No failure-injection hook is added to the deployed workflows.

To explicitly publish a retained manual result, dispatch the independent observer
with both `inspect_run=RUN_ID/ATTEMPT` and `notify=true`. The CLI equivalent is a
GET-only `monitor --inspect-run` followed by `notify --notify-inspection` for the
same external directory and lane. Notification is off by default; a manual report
without this explicit selection cannot update the scheduled alert channel.
The issue identifies the exact inspected run and says that cron is unqualified.
Pending/incomplete checks cannot clear an alert. The ordinary hourly observer
still filters `schedule` events and reopens the issue for missing/stale scheduled
coverage after the policy grace period; manual delivery does not reset that grace.
Observation on the same GitHub platform cannot guarantee delivery during a
GitHub-wide outage; job summaries/artifacts remain the audit trail when available.

## Offline regression policy

`generation-no-lost-pass-v1` compares two retained runs without model, Docker or
network calls. Select a reviewed, complete PASS baseline explicitly by the SHA256
of its `files.json`; do not automatically promote the newest run. Store its archive,
archive checksum, index checksum and locator durably outside Git. A failed candidate
never replaces the baseline. Hashes establish integrity, not independent authenticity.

```bash
python3 tests/tools/generation_compare.py \
  --baseline /outside-checkout/accepted-run \
  --baseline-sha256 <reviewed-files.json-sha256> \
  --candidate /outside-checkout/new-run \
  --report /outside-checkout/comparison.json
```

Both bundles must have indexed, matching public files and source snapshots. PASS
cells additionally need unchanged candidate bytes, command/cleanup receipts,
native session and model/skill attribution, known provider usage, numerical checks
and a rejecting suppressed-launch control. Missing evidence fails closed. Private
wire responses are unnecessary and must remain excluded. Reusing the baseline or
one of its successful sessions is not a fresh comparison.

Compatibility requires the same ordered inventory/case anchors, model/profile,
observed provider response ID, OpenCode version, runtime digest, budgets, required
gates and non-skill input hashes. Only skill contents and checkout revision may
change; changed skill files are listed. The offline comparison tool itself is
excluded from execution compatibility. All other executor, adapter, verifier,
profile or task changes require a new baseline, even when apparently harmless.
An incompatible run is reported explicitly and receives no comparative score.

The denominator is always every planned cell in the baseline. One prior PASS
becoming `failed` emits `lost-pass` and exit **1**; there is no percentage threshold.
`blocked`/`not-run` cells remain coverage gaps, with exit **2**, never disappearing
from the denominator. A regression with additional gaps lists both. Complete
compatible runs without alerts exit **0**. This is a deterministic regression
signal from one trial per configured attempt, not a statistical skills-effect or
performance claim; the separate [paired context experiment](paired.md) records
repeated measurement and its conditional uncertainty.

New executor receipts include UTC `started_at` and `finished_at`. The reporter
emits `stale-coverage` when completion is older than 36 hours by default
(`--max-age-hours` is explicit in the report); missing/future/naive timestamps
emit `unknown-coverage-time`. File modification time is never evidence of fresh
coverage. Legacy runs can be inspected or selected explicitly, but cannot prove
fresh coverage without recorded completion time. This tool produces alert records
and nonzero exits; it does not itself monitor a schedule, send notifications or
prove that a scheduled job ran. The health observer implements the independent
checks and explicit issue-update path. Subsequent manual controller and live
alert/recovery acceptance is recorded below; the later
[scheduled single-generation result](#scheduled-single-generation-recovery-2026-11-27)
qualifies that lane, with notification recovery still unconfirmed.

## Manual pilot, 2026-11-06

Commit `651233ebd5db074ef25eb810a07891fcce4941a9`, OpenCode 1.19.0,
requested `gateway/glm-5.3`, observed `glm-5-3-260814`: **3/3 fresh candidates**
passed static/JIT/Model numerical checks and rejecting suppressed-launch controls.
Candidate bytes were not edited or replaced between generation and qualification.
The three cells used 15 provider requests and 12,851 completion tokens (including
reasoning); summed cell execution was 312.58 s. Each task used the three input
patterns above. This does not establish general generation quality, performance,
NPU coverage, a baseline regression policy or scheduled/nightly acceptance.

The initial 4096-token pilot exposed incomplete rejection diagnostics, a provider
alias/revision mismatch, an OpenCode worktree permission mismatch, rejection of
bare JIT decorators, an incorrect reduction API call, and reasoning-only token
exhaustion. Failed attempts and their original candidates remain separate. One
original request has unknown usage because its response was not retained by the
old gate; later responses were reconciled from private wire evidence. The final
pilot used the explicitly increased 8192-token response limit, not the old cap.

Maintainer archive `manual-simulator-651233e.tar.gz` is retained outside checkout
on both the development host and Linux VM. SHA256:
`f030e4981d4a60117b3c96ccd292a65002ffde25341ea08c5e4ca1b175cce410`.
It contains 210 hash-verified members including the plan, source snapshot,
candidates, sessions/skill attribution, usage, commands and numerical reports.
Private application state/raw provider responses are excluded. The separate
`development-attempts-20261106.tar.gz` preserves failed attempts and reconciliation;
SHA256 `2854eb3b1068fd3d8878177849a6b7ee9882fe22a104a79f2e8d514259da1ffa`.
Archive locations and CI verification belong in the PR handoff; no run artifacts
are committed to Git.

## Manual CI qualification, 2026-11-06

[Dispatch 42126948369](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42126948369)
on `53ef52e6d592d06400e1351effa44c8b9776b20d` qualified **3/3 fresh candidates**
with OpenCode 1.19.0 / `gateway/glm-5.3` (reported `glm-5-3-260814`).
Add, reduce-sum and broadcast passed unchanged-byte static/JIT/Model numerics:
three patterns each, nine real simulator launches, 21 output/input comparisons,
and three rejecting suppressed-launch controls. All containers were removed.
Executor wall time was **278.08 s**; the complete qualification job took **336 s**
including provisioning/collection. Usage was **15 requests, 11,323 completion
tokens and 155,935 input tokens**; provider cost was unavailable. Limits were unchanged.
This is `qualified`, without baseline comparison or promotion, NPU/performance
measurement, or scheduled/nightly acceptance.

The public archive has 216 hash-verified members and 87 source hashes checked
against that commit. Maintainer copies outside checkout on the development host
and Linux VM: `~/pyasc-qualification-runs/issue22-ci-20261106/generation-ci-42126948369.tar.gz`.
SHA256: `bb574ef974083bc1352c9c5d347a67047203b5a7aea6998ecd4730125e8f3d67`.
Private response/application state is excluded. The earlier pilot and failed
attempts remain intact; this run does not replace their records.

## Selected baseline and compatible comparison

The reviewed `42126948369/1` run was explicitly selected and published in a
[durable qualification Release](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-generation-42126948369)
before the independent comparison. Its `generation.tar.gz` retains the checksum
above; it is never a moving `latest` reference or an automatically promoted run.

[Comparison dispatch 42129712051](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42129712051)
on `6a2e82756247f6865b5f1930680ddcbd8895cc33` fetched that Release and passed
`generation-no-lost-pass-v1`: **3/3**, compatible inputs, no reused sessions,
regressions or coverage gaps. All three new candidates passed Model numerics and
suppressed-launch controls. Executor wall time: **246.42 s**; qualification job:
**305 s**. Usage: **15 requests / 7,671 completion / 154,866 input tokens**;
provider cost unavailable. This single same-skills comparison validates the
comparison path and repeatability for these cells, not a skills-effect estimate
or scheduled coverage. This describes the historical selection; the current
policy baseline is recorded in the controller section above.

The same Release retains `comparison-42129712051.tar.gz` (217 checked members),
SHA256 `125a6119a3cb14eb6c430a224db9da4c1b7e0771a898827cf42066d9ac289408`.
Copies also remain outside checkout on Mac and Linux VM under
`~/pyasc-qualification-runs/issue22-comparison-20261106/`. Both public archives
exclude private response/application state; their source hashes and attribution
were independently verified after download.

## Manual controller acceptance, 2026-11-06

The user accepted manual dispatch instead of waiting for cron for #22/#23/#24.
Single and paired production controllers ran on `ab28634`; the model controller
used `42b2e84` with explicit low reasoning for both arms. Hosted recovery
retains each observer's exact revision in the archive. Schedules remain enabled,
but actual cron delivery was **unverified at that acceptance**. The later
[scheduled single-generation result](#scheduled-single-generation-recovery-2026-11-27)
is separate evidence; it does not qualify the other lanes or their notifications.
The hourly observer retains missing/stale scheduled-coverage checks.

| Experiment | Run | Complete inventory | Qualified candidates | Qualified Model launches / numerical checks / rejecting controls | Executor time |
| --- | --- | --- | --- | --- | --- |
| Single + baseline comparison | [42267022076](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42267022076) | 3/3 | 3 | 9 / 21 / 3 | 253.91 s |
| Paired context | [42268541914](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42268541914) | 24/24 | 4 | 12 / 27 / 4 | 1447.44 s |
| Two models | [42282303554](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42282303554) | 24/24 | 7 | 21 / 51 / 7 | 1494.50 s |

Single generation lost no PASS against the compatible, explicitly selected
baseline. Paired P6 qualified 4/6;
P2/P3/P4 each qualified 0/6. All 18 candidate
failures and 2 known budget failures remain counted.
Model outcomes: deepseek41: P3 0/6, P6 6/6; glm53: P3 0/6, P6 1/6.
The low-reasoning GLM P6 result is 1/6, compared with 5/6 in the separately
retained historical high-reasoning cohort; these are different conditions and
are not a controlled reasoning-level comparison.
All paired/model conditional intervals include zero: no general skills benefit,
model ranking, independent-provider or kernel-performance claim. Provider cost
and immutable weights revisions are unknown. Source/candidate hashes and native
session/context attribution were checked for these complete cohorts. Own
processes/containers were absent after execution. No NPU was invoked.

The [HTTP 401 observer drill](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42254492779)
reopened #37/#38/#39. Hosted observers then verified these exact manual runs and
closed those issues with confirmed fingerprints and bot events:
[single](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42268779343), [paired](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42272661300), [models](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42287699312).
Two separate high-reasoning cohorts
([42272623803](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42272623803),
[42277416458](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42277416458))
stopped on incomplete GLM streams after 12 and 11 valid trials. Each retained
one UNKNOWN request and its 24,000-token reservation; 11 and 12 trials were
unrun. Both original archives and process-cleanup receipts are preserved. The
new low-reasoning cohort uses isolated sessions and does not pool these results.
This is a changed experimental condition, not evidence of a repaired transport.
The [first](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42277095472)
and [second](https://github.com/aloschilov/pyasc-skill-stack/actions/runs/42281939427)
real-failure observers also confirmed the #39 alert before recovery. The second
failed archive was recovered from persistent runner storage after an Actions
upload DNS error; its checksum matched the collection log.

This proves GitHub stored the updates, not that anyone read them. The drill
exercises observation failure, not candidate failure; no fault hook is deployed.

[Durable archive](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/manual-controller-acceptance-20261106): `manual-controller-acceptance-20261106.tar.gz`, SHA256
`d912a26cd55a2a11b0ad9ee3ef928e190c48866dfb15ebd2f59881ec015a8ad8`. All 8,291 indexed files and anonymous-download bytes
were verified; copies remain on both qualification hosts outside checkout. Full
results, timings and usage are in the archive; private provider bodies are excluded.
