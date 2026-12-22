# GPU Workload Bring-up, Validation and Observability Lab

A single-node platform that brings up a GPU inference workload the way a validation engineer would:
prove the hardware and software stack is healthy, prove the outputs are numerically correct, measure
performance against a frozen baseline, watch everything with Prometheus, and detect, alert on and
recover from injected failures within fixed time limits.

The workload is ResNet18 inference served over HTTP on CPU or CUDA. The lab was run end to end on an
**NVIDIA A100-SXM4-80GB** on Arizona State University's Sol supercomputer, and every number in this
README comes from the committed evidence in [`evidence/`](evidence/).

**Stack:** Python · PyTorch (CUDA 12.8) · FastAPI · Prometheus · Alertmanager · Grafana · NVIDIA
`nvidia-smi` / DCGM · Slurm · Docker Compose · promtool · pytest

---

## Highlights

| Area | Result on one A100 |
|---|---|
| **Bring-up** | 6 preflight checks (inventory, GPU identity, CUDA execution, assets, capability discovery, DCGM diagnostics) all pass; `gpu_ready=True` |
| **Correctness** | GPU logits match the CPU FP32 reference within 1.5e-5 (tolerance 1e-4) across 256 inputs and batch sizes 1, 8 and 32; 100% top-1 agreement |
| **Performance** | 54 of 54 benchmark runs (18 configurations × 3 trials) with 100% request success. Up to **2,027 images/s**, and **15.3×** CPU throughput at batch 32 |
| **Stability** | 30-minute soak: 286,497 requests, 100% success, GPU memory flat at 637 MiB |
| **Overload safety** | 64 clients against a queue of 32: the queue never exceeded its limit, excess load got explicit `429`s, and memory did not grow |
| **Fault handling** | 5 fault scenarios × 3 trials. Worst alert in 24.3 s against a 45 s target; crash recovery in 5.8–10.3 s against a 60 s target |
| **No silent fallback** | With the GPU hidden, the service refused traffic with `503 cuda_unavailable` in 3 of 3 trials instead of quietly running on CPU |
| **Acceptance** | 7 of 9 acceptance criteria pass, 1 is a documented skip (no Docker on Sol), 1 needs an independent reviewer |

---

## Contents

1. [Architecture](#architecture)
2. [Bring-up: preflight checks](#bring-up-preflight-checks)
3. [Validation methodology](#validation-methodology)
4. [Benchmark methodology](#benchmark-methodology)
5. [Observability and alerting](#observability-and-alerting)
6. [Recovery controller](#recovery-controller)
7. [Fault drills](#fault-drills)
8. [Results](#results)
9. [Acceptance criteria](#acceptance-criteria)
10. [Getting started](#getting-started)
11. [Testing](#testing)
12. [Repository layout](#repository-layout)
13. [Design decisions](#design-decisions)
14. [Known issues and deviations](#known-issues-and-deviations)
15. [Evidence and reproducibility](#evidence-and-reproducibility)

---

## Architecture

```mermaid
flowchart LR
    LG["Load generator<br/>closed loop, every attempt recorded"] -->|POST /infer| SVC

    subgraph SVC["Inference service (FastAPI)"]
        direction TB
        ADM["Admission<br/>queue ≤ 32, 10 s deadline"] --> W["Single model worker<br/>CPU or CUDA"]
    end

    SVC -->|/metrics| PROM["Prometheus<br/>recording + alert rules"]
    GPUX["GPU exporter<br/>DCGM metric names"] --> PROM
    NODE["Node exporter"] --> PROM
    PROM --> AM["Alertmanager"] --> RX["Local alert receiver<br/>JSONL"]
    PROM --> GRAF["Grafana<br/>readiness, performance, incidents"]

    CTRL["Recovery controller<br/>/readyz probes, bounded restarts"] -->|probe| SVC
    CTRL -->|restart| SVC
    CTRL -->|lab_workload_restarts_total| PROM
    FAULT["Fault harness<br/>F01–F05"] -.->|inject| SVC
    FAULT -.->|inject| GPUX
```

### Components

| Component | Path | Responsibility |
|---|---|---|
| Inference service | `app/` | Loads checksum-verified ResNet18 weights, serves `/infer`, `/readyz`, `/livez`, `/metrics`. One worker thread owns the model; admission is bounded |
| Preflight | `preflight/` | PF01–PF06 bring-up checks with explicit PASS / FAIL / SKIP / ERROR results |
| Validation | `validation/` | CPU-vs-GPU logit comparison, batch consistency, bad-weights cases, API contract tests, tolerance calibration and freezing |
| Load generator | `loadgen/` | Closed-loop HTTP client that records every attempt, including rejects and timeouts |
| Benchmarks | `benchmarks/` | 18-cell matrix, soak, overload, start-up timing, aggregation, frozen latency baseline |
| GPU exporter | `ops/gpu_exporter.py` | Publishes `nvidia-smi` readings under DCGM metric names (utilisation, memory, clocks, power, temperature, ECC) |
| Recovery controller | `ops/controller.py` | Probes readiness, restarts within a bounded budget, routes configuration faults to an operator |
| Alert receiver | `ops/alert_receiver.py` | Loopback webhook that appends every Alertmanager notification to JSONL with receive time |
| Fault harness | `faults/` | Five scripted failure scenarios, each run under healthy baseline load and validated afterwards |
| Monitoring | `monitoring/` | Prometheus config, alert rules with promtool unit tests, Alertmanager routing, Grafana dashboards |
| Native mode | `sol/` | Docker-free runtime for Slurm clusters: process supervisor, config rendering, verified tool downloads, sbatch scripts |
| Report | `report/` | Joins evidence into the acceptance table; refuses to mark a criterion PASS without evidence |

### Failure domains

The monitoring and recovery paths are separate from the workload, so a workload crash never takes the
evidence of that crash with it.

| Domain | Components | Survives a workload crash |
|---|---|---|
| Request path | inference service, load generator | No (this is what fails) |
| Monitoring path | Prometheus, Alertmanager, Grafana, exporters, alert receiver | Yes: separate processes and storage |
| Recovery | recovery controller | Yes: state persisted in `artifacts/controller/state.json` |
| Evidence | `artifacts/` on the host | Yes: never inside the workload process or container |

### Request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API (FastAPI)
    participant Q as Admission queue (≤ 32)
    participant W as Model worker
    C->>A: POST /infer {input ids}
    A->>A: validate request (422 on bad input)
    A->>A: readiness gate (503 + reason code)
    A->>Q: admit (429 if 32 already pending)
    Q->>W: next batch
    W->>W: forward pass, CUDA events + synchronize
    W-->>A: logits on device
    A-->>C: predictions, backend from tensor device, model and queue ms
    Note over A,W: 10 s deadline. Work not yet started is skipped (504)
    Note over A,W: Work already running on the GPU finishes and is logged as late
```

`/readyz` returns `200` only after every stage succeeds in order: configuration validated,
weights checksum verified, input manifest checksum verified, requested backend proven with a real
CUDA operation, weights loaded, and a smoke inference completed on that backend. The reported
backend is read from the output tensor's device, so a CPU result can never be labelled as GPU.

---

## Bring-up: preflight checks

| Check | What it proves |
|---|---|
| PF01 | Hardware and software inventory recorded (CPU, GPU, driver, CUDA, framework versions, environment lock hash) |
| PF02 | The GPU the job uses is the one the framework sees, matched by UUID |
| PF03 | A CUDA tensor operation actually executes in the workload environment |
| PF04 | Model checksum, input manifest, disk space and mounted-path permissions are correct |
| PF05 | Telemetry and diagnostic capabilities are discovered and labelled supported, unsupported or unavailable (never reported as zero) |
| PF06 | DCGM readiness diagnostic (`dcgmi diag -r 1`) passes on the job's own GPU while it is idle |

Each check returns PASS, FAIL, SKIP or ERROR with its evidence. A required check that is skipped does
not count as passing.

## Validation methodology

- **Reference:** CPU FP32 logits for 256 fixed, checksummed inputs. GPU runs use FP32 with TF32 disabled.
- **Tolerance:** calibrated from measured error, then frozen (`atol 1e-4`, `rtol 1e-3`) before the
  GPU results of record were produced. Until frozen, tolerances are marked candidate.
- **Checks:** logits per batch size (1, 8, 32), batch-of-32 versus individual requests, top-1 flips,
  three bad-weights cases (missing, wrong checksum, corrupt) that must each fail with their own
  reason code, and API contract cases (invalid input, oversized batch, malformed JSON return `422`).

## Benchmark methodology

- **Matrix:** backend {CPU, GPU} × batch {1, 8, 32} × client concurrency {1, 4, 8}, 3 trials each,
  60 s measured after warm-up. Every attempt is recorded, so failures cannot disappear from the averages.
- **Statistics:** mean throughput, p50, p95 and p99 latency per run, coefficient of variation across
  trials. p99 is flagged as weak evidence when a run has fewer than 1,000 successful requests.
- **Baseline:** per-(backend, batch) p95 values are frozen into `monitoring/rules/baseline.yml`; the
  latency alert compares live p95 against the matching frozen value.
- **Soak, overload, start-up:** a 30-minute steady run, a 64-client overload run, and cold and
  cached start-up timing, each with service RSS, GPU memory and temperature sampled throughout.

## Observability and alerting

**Service metrics** (bounded labels `workload`, `backend`, `precision`, `status`, `batch_size`; request
IDs appear only in logs): `inference_requests_total`, `inference_attempts_total`,
`inference_request_duration_seconds`, `inference_model_duration_seconds`,
`inference_queue_wait_seconds`, `inference_queue_depth`, `inference_queue_capacity`,
`inference_in_flight_requests`, `inference_ready`, `inference_model_loaded`,
`inference_startup_seconds`, `inference_worker_busy_seconds`. Series are pre-created at zero so
`rate()` and `increase()` work from the first scrape.

**GPU metrics** under DCGM names: `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_FB_FREE`,
`DCGM_FI_DEV_SM_CLOCK`, `DCGM_FI_DEV_MEM_CLOCK`, `DCGM_FI_DEV_POWER_USAGE`, `DCGM_FI_DEV_GPU_TEMP`,
`DCGM_FI_DEV_MEM_COPY_UTIL` and ECC error counters.

| Alert | Condition | Hold |
|---|---|---|
| ServiceUnavailable | service down, or `inference_ready == 0` | 10 s |
| TelemetryUnavailable | GPU exporter down (GPU health becomes *unknown*, not idle) | 10 s |
| RestartObserved | `increase(lab_workload_restarts_total[1m]) > 0` | 0 s |
| WorkloadErrorRate | (errors + timeouts) above 5% over 60 s with at least 20 requests; `429` and `422` excluded | 10 s |
| LatencyRegression | p95 above 2× the frozen baseline for the same backend and batch, with at least 100 completions in 60 s | 15 s |

Supporting alerts: `ControllerHeartbeatStale`, `ControllerTargetDown`, `RecoveryUnresolved`,
`OperatorActionRequired`. Rule behaviour, including absent series and low traffic, is unit-tested
with promtool (`make rules-test`). Grafana has three dashboards: readiness, performance and incidents.
Every alert maps to a runbook in [`docs/runbooks/`](docs/runbooks/) (RB-001 to RB-006).

## Recovery controller

```mermaid
stateDiagram-v2
    [*] --> STARTING
    STARTING --> HEALTHY: /readyz 200
    HEALTHY --> RECOVERING: 3 failed probes at 2 s
    RECOVERING --> STARTING: restart (≥ 60 s since last, < 3 in 5 min)
    RECOVERING --> UNRESOLVED: restart budget used up (runbook RB-006)
    HEALTHY --> NEEDS_OPERATOR: not ready with a configuration reason code
    NEEDS_OPERATOR --> HEALTHY: operator fixes config
    UNRESOLVED --> HEALTHY: operator intervention
```

The controller restarts only what a restart can fix. A configuration fault such as missing weights or
an inaccessible GPU is reported once to an operator and is never restarted in a loop. Restart counters
persist across controller restarts, and every restart increments `lab_workload_restarts_total`, so a
restart faster than any alert hold time is still caught.

## Fault drills

Each drill runs under the same healthy baseline load, injects one failure, measures detection, alert
delivery and recovery, then re-validates the service before the trial counts.

| Drill | Failure injected | Expected behaviour |
|---|---|---|
| F01 | Workload process killed (`SIGKILL`) | Detected, alerted, restarted, re-validated |
| F02 | GPU exporter stopped for 32 s | Telemetry alert; inference unaffected; no restart |
| F03 | Model weights removed | `weights_missing` reason, `503` to clients, routed to operator, no restart |
| F04 | 100 ms delay injected in the worker | Latency alert against the frozen baseline |
| F05 | GPU hidden from the process | `cuda_unavailable`, `503` to clients, **no CPU fallback**, no restart |

---

## Results

**Environment:** ASU Sol, AMD EPYC 7413 (8 cores per job), Rocky Linux 8.10, NVIDIA
A100-SXM4-80GB, driver 615.71.09, PyTorch 2.11.0+cu128, CUDA runtime 12.8, FP32 with TF32 disabled.
Jobs ran on shared nodes, and different jobs landed on different physical A100s of the same model.

### Correctness (256 fixed inputs, CPU FP32 reference)

| Check | Result |
|---|---|
| Max abs logit error, batch 1 / 8 / 32 | 1.48e-5 / 1.38e-5 / 1.53e-5 (tolerance: atol 1e-4, rtol 1e-3) |
| Batch of 32 vs individual requests | 8.2e-6 |
| Top-1 agreement | 100%, no flips |
| Bad weights (missing / wrong checksum / corrupt) | each fails with its own reason code |
| Invalid input, oversized batch, malformed JSON | `422` |

Inputs are synthetic images, so this validates numerical equivalence and performance, not
classification accuracy.

### Throughput and latency (3 trials per cell, 60 s measured, 100% success in every cell)

| Backend, batch | Images/s at concurrency 1 / 4 / 8 | p95 latency (ms) at concurrency 1 / 4 / 8 |
|---|---|---|
| CPU, 1 | 76.7 / 75.5 / 74.7 | 13.4 / 64.6 / 120.5 |
| CPU, 8 | 131.7 / 126.8 / 130.0 | 66.9 / 279.0 / 620.6 |
| CPU, 32 | 119.2 / 117.4 / 115.6 | 282.0 / 1433 / 2493 |
| GPU, 1 | 286.5 / 308.0 / 330.1 | 3.5 / 26.9 / 43.3 |
| GPU, 8 | 1461 / 1559 / 1594 | 5.5 / 30.3 / 55.8 |
| GPU, 32 | 2027 / 1793 / 1778 | 16.0 / 80.5 / 221.4 |

- GPU over CPU throughput at concurrency 4: **4.1×** (batch 1), **12.3×** (batch 8), **15.3×** (batch 32).
- Run-to-run variation was low: coefficient of variation 0.006–0.082 across trials.
- With one model worker, extra client concurrency adds queueing, not throughput, which the p95 column shows.

### Soak, overload and start-up

| Test | Result |
|---|---|
| Soak (30 min, GPU, batch 8, concurrency 4) | 286,497 requests, 100% success. GPU memory flat at 637 MiB, temperature 43–49 °C, service RSS flat (1.46 → 1.48 GB). Throughput fell 13.3% from the first to the last quarter (see known issues) |
| Overload (64 clients, batch 32, 90 s) | Pending work never exceeded 32. 143,789 requests rejected with `429` and 230 timed out, all counted. RSS slope −2.7 MB/min. The service stayed ready and passed validation afterwards |
| Start-up | Cold start 4.1–4.6 s; cached restart 3.9–8.2 s; no downloads at start-up |

### Fault drills (3 validated trials each)

| Drill | First observed | Alert received | Recovery | Notes |
|---|---|---|---|---|
| F01 crash | 0.0–0.2 s | 8.9–12.1 s | 5.8–10.3 s fault to validated | See known issue 1 |
| F02 exporter outage | 3.2–3.5 s | 18.8–19.2 s | 1.4–1.8 s after restore | Inference stayed 100% successful; no restarts |
| F03 missing weights | 3.5–6.7 s | 18.5–24.3 s | 35–43 s after correction | `weights_missing`; routed to operator; 0 restarts |
| F04 latency regression | immediate | 43–51 s | 0.1–0.2 s after removal | Alert waits for the 60 s rate window to fill |
| F05 GPU inaccessible | 3.0–3.8 s | 18.0–23.3 s | 29–33 s after correction | `cuda_unavailable`; no CPU fallback in 3 of 3; 0 restarts |

Crash events were logged 0.01–0.03 s after they happened (target: 5 s).

---

## Acceptance criteria

| ID | Criterion | Status | Evidence |
|---|---|---|---|
| AC01 | Deploy from documented commands, pinned, with image digest | SKIP | Sol has no container runtime; native deployment with an environment lock was used instead |
| AC02 | CUDA proven, no silent CPU fallback, CPU profile independent | **PASS** | PF01–PF06 pass; F05 returned `503` in 3 of 3; CPU preflight and API checks pass |
| AC03 | Correctness within frozen tolerances | **PASS** | Max abs error 1.5e-5 against 1e-4 |
| AC04 | 18 cells × 3 trials baseline plus 30-minute soak | **PASS** | 54 of 54 runs; soak complete |
| AC05 | 5 fault scenarios × 3 trials | **PASS** | 15 validated drills |
| AC06 | Alert within 45 s for held faults; crash logged within 5 s | **PASS** | Worst notification 24.3 s (9 of 9); crash logged in ≤ 0.03 s |
| AC07 | Validated recovery within 60 s; cold start within 120 s | **PASS** | Recovery 5.8–10.3 s; cold start 4.1–4.6 s |
| AC08 | Bounded overload, no memory growth | **PASS** | Queue capped at 32; RSS slope −2.7 MB/min |
| AC09 | A second person reproduces the demo | NOT RUN | Needs an independent reviewer ([checklist](docs/reviewer_checklist.md)) |

The full joined report is [`evidence/report/REPORT.md`](evidence/report/REPORT.md).

---

## Getting started

### On a Slurm GPU cluster (how the results were produced)

Full guide: [`docs/sol.md`](docs/sol.md).

```bash
./sol/setup_env.sh                                  # environment plus verified Prometheus/Alertmanager binaries
F="-A <account> -p general -q <qos> -G a100:1"
./sol/submit.sh bringup $F                          # weights, inputs, CPU reference, preflight, tolerance calibration
python -m sol.lab stage freeze-tolerances           # after reviewing the calibration errors
./sol/submit.sh validate $F
./sol/submit.sh benchmark $F
./sol/submit.sh soak $F
./sol/submit.sh faults $F
./sol/submit.sh cpu -A <account> -p general -q <qos> -G 0
python -m sol.lab stage report                      # writes artifacts/report/REPORT.md
```

Run one job per checkout at a time; chain jobs with `sbatch --dependency=afterany:<jobid>`.

### On a GPU host with Docker

```bash
make init weights fixtures reference up-gpu controller preflight validate
make benchmark fault-test report
```

See [`docs/setup_gpu_host.md`](docs/setup_gpu_host.md). The Compose path is written and syntax-checked
but was not run against a Docker daemon (see [deviations](#known-issues-and-deviations)).

### CPU only, any machine

```bash
make init venv-torch weights fixtures reference
make test rules-test
```

### Main make targets

| Target | Purpose |
|---|---|
| `preflight`, `preflight-cpu` | Run PF01–PF06 |
| `calibrate`, `freeze-tolerances` | Measure numerical error, then freeze tolerances |
| `validate`, `validate-gpu`, `validate-cpu` | Correctness and API contract validation |
| `benchmark`, `freeze-baseline` | 18-cell matrix and baseline freezing |
| `soak`, `overload`, `startup` | Stability, overload and start-up tests |
| `fault-test` | Run F01–F05 |
| `report` | Build the acceptance report from evidence |
| `test`, `rules-test` | Unit tests and promtool alert-rule tests |

---

## Testing

```bash
make test         # 134 unit and logic tests pass on CPU; 10 hardware-dependent tests skip without a GPU
make rules-test   # promtool tests for every alert, including absent series and low-traffic cases
```

Tests cover preflight decision logic with injected command output, admission and deadline handling,
readiness gating, controller policy (restart budget, cooldown, operator routing), alert receiver
timing, benchmark aggregation and report generation.

---

## Repository layout

```
app/          inference service: model, engine, admission, metrics, structured logging
preflight/    PF01–PF06 checks and runner
validation/   correctness, tolerance calibration, API contract checks
loadgen/      closed-loop load generator
benchmarks/   matrix, soak, overload, start-up timing, aggregation, baseline freezing
ops/          recovery controller, GPU exporter, alert receiver
faults/       drills F01–F05 and the drill harness
monitoring/   Prometheus, alert rules and tests, Alertmanager, Grafana dashboards
sol/          Docker-free mode for Slurm: supervisor, config rendering, sbatch scripts
deploy/       Docker Compose stack and image pins
manifests/    model, input and preprocessing manifests with SHA-256
report/       acceptance report and evidence packaging
evidence/     committed results; see evidence/README.md
docs/         architecture, runbooks RB-001–RB-006, Sol guide, deviations, limitations, demo guide
tests/        unit and logic tests
```

---

## Design decisions

- **One model worker with bounded admission.** A single thread owns the model, so GPU memory and
  latency stay predictable. Overload is rejected early with `429` instead of building an unbounded
  queue, which the overload test confirms.
- **No silent fallback.** A service configured for CUDA stays not-ready if CUDA fails, and the reported
  backend comes from the output tensor's device. A wrong-device result is treated as a failure.
- **Restart only what a restart can fix.** Configuration faults go to an operator with a runbook; crash
  restarts are rate-limited and end in an explicit `UNRESOLVED` state rather than looping.
- **Unknown is not zero.** A missing telemetry source raises its own alert, and unsupported GPU fields
  are labelled unavailable, so a dead exporter never looks like an idle GPU.
- **Evidence first.** Tolerances and baselines are frozen before the results of record, every request
  attempt is logged, and the report cannot mark a criterion PASS without the evidence behind it.

---

## Known issues and deviations

**Known issues**

1. **F01 double restart.** In trials 2 and 3 the process supervisor restarted the crashed service within
   0.6 s, faster than the controller's 2 s probe. The controller then saw three failed probes while the
   new process was loading and restarted it once more. Recovery still met the 60 s target (10.1–10.3 s
   instead of 5.8 s). The fix is to open a start-up grace window whenever a workload's start time
   changes, then re-run F01.
2. **Soak drift.** Throughput fell 13.3% over the 30-minute soak while memory and temperature stayed
   flat. The cause was not investigated.
3. **F04 trial 1 rejected.** A latency alert left over from the previous drill was still active. The
   harness now waits for alerts to clear before a trial starts, and the rejected record is kept as
   `BASELINE_ALERT_ACTIVE`.
4. **Slow redeploy under load.** Redeploying during F03 and F05 took 29–43 s, against about 4 s on an
   idle stack. Suspected CPU contention from the baseline load; not tested.

**Deviations from the specification** (details in [`docs/deviations.md`](docs/deviations.md))

- **No Docker on Sol**, so AC01 is a recorded skip and there is no image digest. The Compose files,
  Dockerfile and DCGM Exporter path were written and syntax-checked but not run against a Docker daemon.
- **GPU telemetry comes from `nvidia-smi`** published under DCGM metric names, so XID errors are not
  available. The DCGM diagnostic (PF06) did run on the job's own GPU.
- **PF02** compares the framework's GPU UUID with `nvidia-smi` instead of host versus container.
- **F05** hides the device with `CUDA_VISIBLE_DEVICES=""` instead of removing a container device mapping.
- **Shared nodes:** other users' load affects CPU numbers; it was recorded, not controlled.
- **Commit identity:** jobs ran from an rsync copy, so evidence records `commit: unknown`. Two files
  changed after the final copy (`sol/lab.py`, `sol/lab.sbatch`); neither affects the measurements.
- **History is preserved:** early preflight records show `gpu_ready=False` from a bug in the PF06 check,
  since fixed. The preflight of record passes.
- GPU integration tests (`make test-gpu`) and container integration tests were not run.

---

## Evidence and reproducibility

- [`evidence/`](evidence/) holds byte-identical copies of the result files: preflight, validation,
  benchmark runs, soak, overload, start-up, fault drills, alerts and controller state.
- The raw request logs and service samples are in the release archive `raw-artifacts.tgz`. Its SHA-256
  is in `evidence/MANIFEST.json`, and `evidence/report/evidence_index.json` lists a SHA-256 for every
  raw file so the archive can be verified.
- Model weights, inputs and preprocessing are pinned by SHA-256 in [`manifests/`](manifests/).
- The evidence contains the cluster username and node names in file paths.
