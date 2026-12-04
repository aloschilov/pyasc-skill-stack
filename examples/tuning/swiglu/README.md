# One measured SwiGLU tuning session

This checkout recipe lets OpenCode qualify a supplied SwiGLU baseline, propose one parameter change, compare the unchanged snapshots in CaModel, and select from actual measurements. It uses the existing installer, generation executor and numerical verifier. The skills-only archive does not include this evaluator.

**Readiness:** a clean Linux preflight, one fresh installed-skill GLM-5.3 pilot and a separate four-session comparison completed this workflow at `51b24e9f`. The [pilot evidence](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-swiglu-consumer-20261204) preserves its generated candidate, numerical and suppressed-launch checks, simulator samples, usage and actual decision-tool receipt. The [four-session comparison](https://github.com/aloschilov/pyasc-skill-stack/releases/tag/qualification-swiglu-parallelism-four-20261204) demonstrated complete workflows in both skill arms, but **did not meet its predeclared incremental-guidance criterion**. Neither study establishes hardware speedup. The clean Linux/native OpenCode preflight below is still required in the consumer's own prepared environment.

The public [source dependency](https://github.com/aloschilov/pyasc-skill-stack/releases/download/qualification-vf-entry-study-20261127/swiglu-row-tuning-engine-v3.tar.gz) contains the pinned CaModel qualification/timing helpers and official CANN comparator sources. Its SHA256 is `eaec7a2e81fcdb1abd4a6477d47cc89508ffc8aa9ae5c3a62ca9c83b946b4a86`. Version 3 splits the same fixed comparison into three synchronous per-shape actions; versions 1 and 2 and their original incomplete preflights remain preserved. No GLM calls occurred in those preflights. The entry checks every source member against [engine-lock.json](engine-lock.json), rejects links and unexpected members, and copies the existing checkout checker by hash. Source licenses and provenance accompany the dependency; no runtime wheel, result tensor or provider transcript is included.

## Prerequisites

Use a clean reviewed checkout on ordinary Linux, Python 3.10 or later, OpenCode **1.19.0** on `PATH`, Git, and access to Docker as the current non-root user. The image in [engine-lock.json](engine-lock.json) must already be present. The recipe does not pull images, change machine configuration or install credentials. It uses the caller's UID/GID, two CPUs, 8 GiB memory and no container network. Docker must have no other running workload.

Use the project's **existing generation executor state directory** for every command. An unresolved latch blocks execution; choosing another directory is not reconciliation. Cross-machine resource ownership remains the operator's responsibility. For the real session, supply `OPENCODE_BASE_URL` and `OPENCODE_API_KEY` using the existing `cloud-glm-5.3-low` profile. They are not needed or read by the synthetic preflight.

All run directories must be new and outside the checkout. Use paths without whitespace or shell metacharacters. Preparation binds the entry script, checkout revision, complete helper source, profile and four installed skill trees; edits after preparation require a new explicit preparation, never mutation of an existing run.

## Prepare, preflight, run

Download the source archive from the link above. From the clean checkout, set `ENGINE` to that file, `STATE` to the existing executor state directory, and `RUNS` to an external evidence directory. These variables contain paths, not credentials.

```sh
python3 -B examples/tuning/swiglu/recipe.py prepare \
  --directory "$RUNS/preflight" --engine "$ENGINE" \
  --skills-ref HEAD --state-dir "$STATE"
python3 -B examples/tuning/swiglu/recipe.py verify --directory "$RUNS/preflight"
python3 -B examples/tuning/swiglu/recipe.py preflight --directory "$RUNS/preflight"

python3 -B examples/tuning/swiglu/recipe.py prepare \
  --directory "$RUNS/session" --engine "$ENGINE" \
  --skills-ref HEAD --state-dir "$STATE"
python3 -B examples/tuning/swiglu/recipe.py run \
  --directory "$RUNS/session" --preflight "$RUNS/preflight"
```

`prepare` and `verify` are offline. They install four skills through the repository installer into the consumer's context, retaining symlinks and exact alias/canonical read permissions. They neither run a candidate nor contact a model.

`preflight` first checks the six fixture/seed CPU oracles: native outputs accepted, zero and poisoned outputs rejected. A fixed **synthetic** local response sequence then drives real OpenCode tool calls. Before any CaModel work it must observe allowed baseline/reference reads and native denial of a harmless unapproved command. It qualifies the retained baseline and retained parameter derivative and exercises the comparison and decision commands. Synthetic responses are not GLM evidence or billed usage. This phase can consume at most **108 real simulator invocations and 18 suppressed controls**, separately from later sessions. It has no external provider, CANNBench or NPU access.

`run` admits exactly one fresh GLM-5.3-low session using the same tools through the existing `run_session` provider gate. The native output limit remains **32,768**. Limits are **12 requests**, **200,000 output tokens**, **900 seconds of non-tool elapsed time** within **2,700 seconds total**. Before each request the gate reserves the full native output limit against the remaining token budget; it stops rather than reducing that limit. The existing client watchdog also enforces the 900-second budget before the first request and after the final response. Only bounded, nonoverlapping evaluator intervals receive time credit: live intervals require the original PID/startticks and pinned action identity, and terminal receipts must bind the same immutable clock. The watchdog never waits behind an in-flight provider request. Raw responses and actual usage are retained privately. Unknown delivery or usage remains unresolved and blocks further execution.

There is one evaluated variant. The model must record its hypothesis and intended control before evaluation. Only bounded `_row_geometry` height parameters may change; device arithmetic, width calculation, resource query, UB loop and launch-count formula remain unchanged. No source repair or replacement is scheduled after an outcome. The exact task and selection rule are in [TUNING_TASK.md](TUNING_TASK.md).

## Evidence and limits

Every qualified snapshot must pass six numerical checks and six rejecting suppressed-launch controls, input canaries, unchanged-input checks and native-error gates. The three explicit `compare-1`, `compare-2` and `compare-3` actions run sequentially in fixed fixture order and together perform 24 warm series in both ABBA and BAAB order: **96 real invocations, 72 retained samples and six suppressed controls**. It uses the same module/JIT objects within each series, with actual resource queries, grids, effective compiler options, UB and CPP/ELF/source bindings. Each complete session is bounded by 108 real invocations and 18 controls; actual counts remain in the receipts.

Each shape uses a fixed resource chain: 300 seconds of aggregate measurement time, a 330-second inner bound, a 335-second client bound, 360 seconds for the owned supervisor including 25-second cleanup, a 370-second subprocess wait, a 400-second full action cap and a 600,000 ms native bash timeout. Actual preparation plus the wait and ten seconds of postprocessing reserve must fit the action cap. Delayed preparation stops before Model work. Each action requires exactly eight series, 32 real invocations, 24 samples and two rejecting controls; decision aggregation rechecks all three distinct receipts, fixture order and unchanged source hashes before applying the selection rule. Resource-budget failure or incomplete timing does not classify a numerically qualified candidate as incorrect. Incomplete timing retains the baseline and leaves the tuning procedure incomplete. No command is retried.

The three comparison caps plus qualification and decision caps total 1,750 seconds; with the unchanged 900-second non-tool generation budget this fits the 2,700-second whole-session limit. The zero-model preflight has its own bounded 2,700-second native phase, with CPU calibration recorded separately. Its fixed sequence has 12 synthetic responses, including final completion; allowed baseline/reference reads share one response. It still proves native permission denial before any Model work.

The baseline is retained on a tie, ambiguity, incomplete comparison or material per-shape regression. To select the variant, no shape may regress by more than 1% in either order, both orders must agree in direction for every shape, and at least one shape must improve by more than 1% in both orders. The 1% engineering margin comes from retained simulator variability; it is not a confidence interval or hardware-noise estimate.

Read `result.json`, `attempt/tuning-accounting.json` and `evaluation/*/public-receipt.json`. The evaluated sources, hypothesis, final native writes and measured selection are linked by hashes. A known terminal rejection can retire only its own latch after process/container absence is confirmed. An unknown outcome retains the latch and original evidence; no command is automatically replayed. A successful client exit without the required tuning procedure is not a successful tuning result.

The measurements cover only the three finite FP16 fixtures and synchronized CaModel launch ticks. They do not establish NPU performance, wider operator coverage, reliability across fresh sessions or general skill superiority. An A/B study must predeclare its revisions and order, use new directories with the same executor state and tools, retain every outcome, and compare cohorts separately. The preflight is operational evidence, not one of those model sessions.

The December 4 comparison fixed A at `324ada4e` and B at `9c04de2d`, changing
only eleven lines about comparing row height against reported AIV parallelism.
The fresh order was A1, B1, B2, A2. B improved the selected result in the first
pair; the second pair tied within the declared 1% margin. A2 and B2 emitted
identical CPP/ELF and geometry on the three fixtures despite different host
formulas. Their small tick differences do not demonstrate better generated
code. No extra pairs or repairs were run. All four original workflows completed:
44 responses, 21,993 output tokens, 432 real CaModel launches, 72 rejecting
controls and 288 measured samples. The
[complete archive](https://github.com/aloschilov/pyasc-skill-stack/releases/download/qualification-swiglu-parallelism-four-20261204/swiglu-four-session-comparison-evidence-20261204.tar.gz)
has SHA256 `39f4c1a93bef74fb546240e57d0f4f59f311387cb9df88cc340eb255725e238e`.
Its separately packaged B skills are experimental reproduction material,
not a promoted default. Earlier pilots and failed or unknown attempts remain
separate from these four outcomes.

Offline regression tests:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover \
  -s tests/unit/python -p 'test_swiglu_tuning_*.py'
```
