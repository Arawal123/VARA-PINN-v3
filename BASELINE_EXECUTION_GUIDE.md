# Execution guide

Branch: `codex/v2-modern-baseline-integration`. Install the existing repository
requirements in a Python environment with PyTorch. CPU verification was performed
with PyTorch 2.12.0+cpu; CUDA fidelity and runtime require target-device pilots.
No definitive five-seed campaign was launched.

## Verify without training

```bash
python scripts/run_v2_modern_comparisons.py --benchmark kovasznay --methods vanilla vara_v2 ropinn rad rar relobralo self_adaptive gpinn --seeds 0 1 2 3 4 --device cuda --dry-run --output-dir experiments/v2_modern_kovasznay_plan
python scripts/prepare_v2_baseline_configs.py
python -m pytest tests/test_v2_modern_comparisons.py tests/test_kovasznay_v2_publication.py tests/test_pde_generalization_smoke.py tests/test_pde_generalization_reproducibility.py tests/test_pde_generalization_controller_isolation.py tests/test_pde_generalization_residuals.py tests/test_rar_baseline.py -q -p no:cacheprovider --basetemp YOUR_FRESH_WRITABLE_TEST_DIRECTORY
```

`--config` supplies **method settings**, not a replacement scientific benchmark.
The generated `configs/baseline_comparisons/<benchmark>/<method>.yaml` files
contain source provenance and only the relevant settings. `methods.yaml` supplies
the full portfolio's starting settings. Frozen physical configs remain unchanged.

## CPU smoke

```bash
python scripts/run_v2_modern_comparisons.py --benchmark kovasznay --methods vanilla vara_v2 ropinn rad rar relobralo self_adaptive gpinn --seeds 999 --smoke --device cpu --output-dir experiments/v2_modern_kovasznay_smoke_NEW
python scripts/run_v2_modern_comparisons.py --benchmark allen_cahn --methods vanilla vara_v2 ropinn rad rar relobralo self_adaptive gpinn --seeds 999 --smoke --device cpu --output-dir experiments/v2_modern_allen_cahn_smoke_NEW
```

Each output directory must be new. CLI smoke artifacts are local development
evidence, not analytical performance claims. Use `--resume` with the original
arguments to resume an orderly interruption or verify and skip completed runs.
Resume refuses source/settings/runtime changes and unclean termination where
physical post-checkpoint work is unknowable. Failed attempts and the prior atomic
checkpoint remain available. Do not load checkpoints from untrusted sources.

## Bounded pilots and compute sensitivity

Measure equal-step wall time on the intended GPU before fixing a common time cap.
Use the same cap and prespecified development seeds for every method; record
every unsuccessful setting as well as successful ones. Example (300 seconds is
illustrative, not a measured recommendation):

```bash
python scripts/run_v2_modern_comparisons.py --benchmark kovasznay --methods vanilla vara_v2 ropinn rad relobralo self_adaptive gpinn --seeds 1000 1001 --mode pilot --device cuda --budget-regime compute_matched --budget-seconds 300 --output-dir experiments/v2_modern_kovasznay_pilot_SETTING_ID
```

Review radius/candidate/attention diagnostics and fidelity before interpreting
poor competitor accuracy. Check budget overshoot and step-ceiling censorship;
V2 decisions must finish an entire control block. The fairness report describes
the limitations of time-capped matching and the proposed bounded tuning budget.

## First full benchmark, only after freeze

Copy `freeze.example.json` to a reviewed freeze record, insert the policy hash
printed by the config preparation script, link all pilot directories, list
development seeds, and set readiness flags only when those audits are complete.
PaRS remains unavailable and must not be entered under another method's name.

```bash
python -u scripts/run_v2_modern_comparisons.py --benchmark kovasznay --methods vanilla vara_v2 ropinn rad rar relobralo self_adaptive gpinn --seeds 0 1 2 3 4 --mode final --freeze-file configs/baseline_comparisons/kovasznay_reviewed_freeze.json --device cuda --output-dir experiments/v2_modern_kovasznay_final_TIMESTAMP
python scripts/aggregate_v2_modern_comparisons.py --input-dir experiments/v2_modern_kovasznay_final_TIMESTAMP --output experiments/v2_modern_kovasznay_final_TIMESTAMP/paired_statistics.json
python scripts/package_v2_modern_comparisons.py --input-dir experiments/v2_modern_kovasznay_final_TIMESTAMP --output v2_modern_kovasznay_final_TIMESTAMP.zip
```

Repeat with `--benchmark allen_cahn` and its independently reviewed freeze file.
AD requires `ad_protocol_frozen: true`; cavity is rejected pending full-guard
integration. The launcher runs sequentially to avoid device contention.

For Colab: clone this integration branch at its eventual committed revision,
install `requirements.txt`, select a GPU, run the dry-run, then use the same CLI
with a new mounted-Drive output directory. Existing Kovasznay notebooks remain
the unchanged two-arm V2 reference package, not the expanded baseline campaign.

## Artifacts

Study plan fixes benchmark, seed family, methods, regime and settings. Each arm
contains resolved config, paired manifest/source hashes/hardware, permitted
observations, complete-state checkpoint plus integrity pointer, final model and
Adam state, native primary/secondary metrics, component losses, method diagnostics,
actual compute counters, status and immutable attempt records. VARA also exports
controller decisions. `artifact_manifest.json` covers every completed arm file.
The packaging command verifies pairing and file hashes before archiving raw
attempts and the exact current scientific source with a ZIP SHA256 inventory.
Missing arms are reported; aggregation does not silently discard their seeds.
