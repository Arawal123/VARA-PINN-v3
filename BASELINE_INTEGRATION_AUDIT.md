# V2 baseline integration audit

## Inspection and reuse plan (before implementation)

Base: `ee80c76c6e64a83eb7fa5365e743b2d9789a3c85`, full-guard cavity branch.
Dedicated branch: `codex/v2-modern-baseline-integration`.
Live remote refs were checked on 2026-10-10; the specified Kovasznay and transient
branches still point to `33d2a4d` and `cdb27c8`. The AD worktree is separate.

| Infrastructure | Decision | Reason |
|---|---|---|
| Kovasznay V2 publication | Import isolated files unchanged from `33d2a4d` | Missing on cavity branch; shared scaffold diff is empty |
| Allen–Cahn/AD | Reuse trainer construction, residuals, loss channels, evaluator | Preserve manufactured forcing and allowed observations |
| V2 controller | Reuse unchanged | No controller redesign authorized |
| Legacy modern runner | Preserve | Uses historical VARA, unsuitable as V2 comparator |
| RoPINN | Implement isolated policy from pinned source | Positive uniform neighborhood, rolling normalized gradient std |
| PaRS | Fail closed pending full equations | Abstract insufficient; publisher/full preprint access restricted |
| RAR | Reuse selection logic concept, label fixed-budget variant | Existing runner couples to legacy trainer and reference diagnostics |
| RAD | Implement official probability law | Distribution resampling differs from greedy refinement |
| ReLoBRaLo | Correct isolated adapter | Legacy recurrence chooses one reference then EMA; published recurrence mixes both |
| SA attention | Audit existing; isolated quadratic-mask implementation | Existing ascent direction correct but bounded mean-one softplus differs from paper |
| Gradient balancing/RBA | Audit; exclude unsupported canonical labels | Existing methods include normalization/clipping deviations |
| gPINN | Reuse residual differentiation machinery | Must differentiate signed residual, not squared loss |
| FD/LSFD | Separate feasibility investigation | Changes operator discretization; outside matched adaptive-policy table |

This is a development integration, not new publication evidence. No definitive
multi-seed study is launched. Completion and limitations are recorded below after validation.

## Implementation and compatibility

`src/baseline_comparisons/` adds policies, registry, protocol hashing, scoped
compute instrumentation, resumable runner, statistics and atomic storage.
Historical modern runners, controller logic, PDE trainers, cavity physics,
scientific configs, historical results and checkpoints are unchanged. Kovasznay
publication files are imported unchanged from `33d2a4d`, including their regression
and packaging dependencies. Existing RAR's empirical-score kernel is reused as
`rar`; `rar_fixed` is a separately named greedy replacement variant. Neither is
presented as original growing-budget RAR-G. RAD's published density is ported.

| Method | Official source | Fidelity status | Kovasznay | AC | AD | Cavity | Operator changed | Tests | Final readiness |
|---|---|---|---|---|---|---|---|---|---|
| Vanilla | Frozen trainers | Exact native model/Adam parity | yes | yes | smoke | deferred | no | pass | after protocol freeze |
| VARA V2 | Reference-free controller | Exact native model/Adam parity, controller unchanged | yes | yes | smoke | native separate runner only | no | pass | after freeze |
| RoPINN | pinned upstream | Genuine positive MC neighborhoods and rolling normalized gradient std; common Adam adaptation | yes | yes | smoke | deferred | no | pass | bounded pilot required |
| PaRS | publisher abstract; full equations unrecovered | blocked, no mislabeled reconstruction | blocked | blocked | blocked | blocked | unknown | fail-closed test | no |
| RAD | pinned upstream | Correct residual density; benchmark cadence/Adam retained | yes | yes | smoke | deferred | no | pass | bounded pilot required |
| RAR reuse | existing repository | Existing fixed-budget half-uniform/score-distribution variant | yes | yes | smoke | deferred | no | pass | variant label + pilot |
| RAR fixed greedy | original RAR idea | Explicit replacement variant, not growing refinement | yes | yes | smoke | deferred | no | pass | sensitivity only |
| ReLoBRaLo | pinned upstream | Correct two-reference recurrence and first-two-update schedule | yes | yes | smoke | deferred | no | pass | bounded pilot required |
| SA-PINN | pinned upstream AC.py | Quadratic PDE/IC masks, ascent, LR .005, beta1 .99, IC init scale 100; benchmark model LR/coefficients retained | yes | yes | smoke | deferred | no | pass | pilot + reset deviation |
| gPINN | cited paper; shared derivative helpers | Signed residual gradient penalty, all input axes; development coefficient .01 | yes | yes | smoke | deferred | no | pass | coefficient pilot required |
| Gradient-balanced | existing repository inspected | Inverse L2-gradient mean balancing differs from canonical annealing; excluded | no | no | no | no | no | helper norm tested | no |
| Residual attention | existing repository inspected | Mean normalization/clipping alters canonical RBA recurrence; excluded | no | no | no | no | no | audit only | no |
| FD/LSFD | pinned LSFD notebook inspected | Separate numerical-formulation feasibility only | no | no | no | separate future study | yes | not implemented | no |

The SA adapter follows the official example's PDE/IC attention choice; BC and
sparse data coefficients remain fixed. PDE masks and moments reset at native
batch-refresh boundaries; IC masks/moments persist on frozen IC coordinates.
There is no nearest-neighbor mask transfer. No published L-BFGS phase is used.
RoPINN's official L-BFGS closure-gradient means become one gradient per matched
Adam step; positive offsets and population-std calibration are preserved, with
source filenames, commit and MIT attribution retained. All deviations are also
recorded in run provenance. This is a benchmark adaptation, not a claim to have
reproduced the upstream paper's full training results.

PaRS needs the main paper's precise Pareto weight equation, training-progress
references, regional objective/BC decomposition, weight normalization, allocation
rounding, resampling rule and cadence. ACS full-text access was unavailable; a
possibly related anonymous OpenReview preprint also returned restricted access.
No authoritative code was located. Its abstract supports regional decomposition
and coupling only; that is insufficient to infer the algorithm. Registry/CLI
reject `pars` with the exact blocker. Revisit when lawful full-text or official
implementation details are available; no generic region-weighted RAR is supplied.

## Numerical-formulation feasibility

Inspected `XiaoY-1012/LSFD-PINN@2041117bf02df0e98ce8310c4fb868771f42cacd`,
`LSFD-PINN_Cavity.ipynb`, without executing it. The notebook constructs weighted
Taylor least-squares stencil matrices using 18 neighbors and terms through cubic
order, and applies precomputed derivative matrices to network output differences.
Its cavity residual path also contains central FD near-boundary/grid expressions,
hard overwrites of lid/wall network values, viscosity `1/1000`, grid reshaping, and
100000 Adam iterations at 1e-4. It reads different Re1000 Excel references.

The existing full-guard cavity contract instead uses Re100, soft UVP BC,
regularized lid, frozen 2% sparse-CFD indices and a 4000-step matched Adam schedule.
A future FD/LSFD arm needs independently verified stencil consistency and boundary
accuracy, conditioned stencil solves, Re100 parameterization, identical observations
and evaluator, separate operator-error/grid sensitivity, and accounted stencil
assembly/neighborhood work. Reusing the notebook unchanged would not be fair.
FD/LSFD remains a separate comparison category and does not block Tier A.

## Reviewer-response evidence matrix

| Objection | Implemented response | Still required before manuscript claims |
|---|---|---|
| R3 single seed/statistical power | Prespecified paired family, seed-level outcomes, bootstrap, exact paired tests, Holm | Run >=5 frozen paired seeds; consider >=10; report uncertainty without significance guarantee |
| R3 unclear thresholds | Source-cited defaults, bounded development proposal, freeze-file gate, full settings in each run | Complete same-budget pilots and preserve negative configurations |
| R4 omitted PaRS/RoPINN | Genuine RoPINN port/tests; precise PaRS blocker rather than surrogate | Recover PaRS main algorithm; run direct paired comparisons |
| R4 regional adaptation vs guarded control | Identical V2 observations/residuals/evaluator, controller decisions and full overhead | Evaluate frozen RoPINN and PaRS against V2; accept negative VARA outcomes |
| R5 M4 inadequate tuning | Official defaults/provenance, explicit legacy fidelity failures and exclusions | Bounded equal-opportunity development audit, freeze before final seeds |
| R5 M5 compute mismatch | Actual optimizer/backward/residual/forward/attention counts and synchronized timing | Target-GPU measurement and time-capped sensitivity; disclose block overshoot and ceiling censorship |
| R6 FD/LSFD omissions | Pinned notebook/formulation feasibility assessment, separate category | Future matched engineering operator study, not adaptive-policy table |

## Verification and limits

CPU regression fixtures cover independent RoPINN sampling/calibration/reaction
kernel, RAD law and budgets, independently computed ReLoBRaLo updates, attention
ascent, signed residual derivatives, native Vanilla/VARA exact state hashes,
paired pools, no non-VARA controller policy calls, RNG-separated resumability,
actual compute counts, checksum tampering, package roundtrip and missing-seed
inference refusal. Relevant existing Kovasznay, manufactured-PDE, RAR and cavity
tests are included. The CUDA-only restoration test skips on this CPU host.

CLI smoke uses seed 999, reduced network and 12 steps; all raw errors remain
development evidence. Full-size five-seed plans were dry-run only. PaRS dry-run
fails closed. Frozen final runs require audited flags and disjoint development
seeds. Neither GPU training nor final tuning nor statistical evidence of VARA's
superiority is claimed. The most important remaining scientific dependency is
PaRS's authoritative mathematics; baseline pilots and the controller freeze are
also intentionally outstanding.

Final local verification: **102 passed, 1 CUDA-only skipped** in the combined
comparison/Kovasznay/PDE/RAR/full-guard cavity regression set. Python compilation
and `git diff --check` passed. The original controller, PDE trainer/config and
cavity source paths have no diff from the base revision. Two eight-method CLI
smoke studies completed on CPU; these are 12-step development fixtures, not
publication runs. Reproducibility verifier/package roundtrip and tampering checks
passed. Full-size Kovasznay and conditional AD dry-runs passed without training.
