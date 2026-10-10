# V2 modern-baseline fairness contract

The primary comparisons use the unchanged Kovasznay reference-free publication
config and Allen–Cahn manufactured benchmark config. Scientific config overrides
are unavailable in the comparison CLI. AD compatibility is tested, but final AD
runs require an independent protocol freeze. Cavity remains deferred.

## Pairing and information

`protocol.verify_pair` checks benchmark, seed, scientific contract, model and
initial Adam-state hashes, all permitted observation hashes, evaluator coordinate
hashes, and analytical/manufactured reference-definition hashes. Backend models,
residuals, forcing, boundary/initial labels, sparse labels, normalization and
pressure gauge are reused. Kovasznay uses 1000 permitted interior UVP observations,
not the historical reference-informed runner. BC and sparse pools stay fixed.
Dense field metrics are evaluated only after training. Manufactured forcing is
prescribed PDE physics and remains available during training.

VARA uses the native full reference-free controller. Non-VARA methods never
generate, rank, apply or evaluate controller candidates. The Kovasznay scaffold
constructs an unused controller object even in its native Vanilla constructor;
its policy methods are not called. Exact model and optimizer-state parity tests
cover both Vanilla and VARA against their native protocols.

Final state only: no dense-error checkpoint selection, repair, L-BFGS, or early
stopping based on field accuracy. All methods share Adam LR, clipping, backbone,
observations and evaluator. RoPINN uses Adam instead of upstream L-BFGS; its
continuous-neighborhood sampling and calibration are preserved. Its positive
offsets can exceed domain boundaries by up to .01, exactly as upstream: this is
an explicit difference in residual coordinate support, not a silent clip. BC/IC
conditions are imposed at the original fixed points. Allen–Cahn/AD forcing is
analytically defined on this slight extension.

## Compute regimes

Equal steps: 4000 **retained model updates**, including one retained probe branch
where applicable. RoPINN MC samples, candidate residual pools, gPINN derivatives,
attention optimizers and discarded VARA probe branches incur different costs.

The scoped `ComputeAccounting` records actual model optimizer calls, scalar
backward calls, all `autograd.grad` queries, residual calls/points, model forward
calls/points, candidate-pool points, auxiliary attention optimizer calls and
synchronized elapsed training time. The autograd-query count includes PDE
derivatives as well as controller gradients; it is not a parameter-backprop-only
count or a FLOP estimate. Final evaluation and current attempt wall time are
reported separately. CUDA hardware/runtime details are in every paired manifest;
GPU utilization telemetry is not implemented. CPU timings are not GPU forecasts.

Compute-matched sensitivity: explicit common `--budget-seconds`, same device and
precision. Baselines stop between steps; VARA stops at **complete retained control
block boundaries** to preserve rollback validity. Report overshoot rather than
claim exact elapsed equality. The frozen 4000-step ceiling remains in force.
Choose the time budget below the fastest equal-step arm's measured full runtime;
`time_budget_censored_by_step_ceiling` identifies otherwise underused budgets.
This is a time-capped sensitivity with transparent granularity, not equal FLOPs.
Report accuracy-versus-measured-time alongside the primary equal-step table.

Checkpoint I/O and policy bookkeeping are included in timed training. Construction
and final evaluation are outside that clock. Resume verifies source, config,
runtime and checkpoint checksums; masks, adaptive weights, gradients history,
optimizer/controller state and all RNG streams are restored. Python-level failed
attempt work is retained in immutable attempt records. Abrupt kills with a
`RUNNING` status are refused because exact post-checkpoint work is unknown.

## Development opportunity and freeze

No hyperparameters were selected from these smoke errors. Smoke uses seed 999,
tiny networks and 12 steps and is excluded from publication aggregation.
Development default seeds are 1000; use 1000 and 1001 for pilots. Prespecify the
same budget for every method, including VARA: at most 8 settings × 2 development
seeds, each with the same time cap measured on the target device. Save every pilot
directory, including failures. This proposed tuning budget has **not been spent**.

| Method | Starting point | Bounded pilot choices |
|---|---|---|
| RoPINN | Upstream radius 1e-4, MC=1, history=10 | Radius {1e-5,1e-4,1e-3}; MC {1,2}; history fixed 10 |
| RAD | k=1,c=1; pool=10000 | k {0.5,1,2}; c {0,1}; reject insufficient positive support |
| ReLoBRaLo | Official T=1,alpha=.999,rho=1 | T {.1,1}; alpha {.99,.999}; rho {.99,1} |
| SA-PINN | Official quadratic PDE/IC masks, IC init scale 100, attention LR .005/beta1 .99 | LR {.001,.005,.01}; IC scale {1,100}; mask rule fixed |
| gPINN | Gradient coefficient .01, development choice | {.001,.01,.1}; signed residual derivatives fixed |
| VARA V2 | Frozen controller config | Same pilot opportunity; any approved threshold sensitivity must be separate from the frozen primary protocol |

These ranges are development proposals around cited starting points, not claims
that the upstream authors recommend every value. Model selection must use a
prespecified permitted-data or physics criterion, with equivalent opportunities;
do not tune on dense final-seed errors. Freeze settings and controller before
final seeds 0–4. `--mode final` requires a reviewed freeze file, at least five
seeds, disjoint declared development seeds and completed pilot audit. The example
freeze deliberately contains false readiness flags. No study is final-ready
merely because a smoke run succeeds.

## Inference

Kovasznay primary: `velocity_rel_l2`. Allen–Cahn primary:
`allen_cahn_u_rel_l2`. AD compatibility uses `advdiff_u_rel_l2` only after freeze.
Secondary metrics retain native definitions, including centered pressure and
physics/BC/IC fit. Aggregation enumerates every method/seed in the saved study
plan, refuses inference for missing pairs or smoke/pilot studies, computes raw
paired differences, deterministic bootstrap CIs, exact sign-flip and sign tests,
and Holm correction over the declared primary family. Sign flips assume
exchangeability/symmetry; five seeds cannot guarantee significance. Relative
changes are descriptive; raw errors drive inference. Failed runs remain evidence.
