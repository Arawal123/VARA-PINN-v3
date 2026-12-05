"""Explicit compatibility and provenance; no aliases to historical VARA."""
BLOCKER = (
    "The cited ACS version is paywalled, its supplement describes case results, and "
    "no author implementation or version mapping was verified. The anonymous public "
    "draft splits direct parameter-space search (Algorithm 1) from Adam training but "
    "also describes weight-space search after Eq. 11, without an objective mapping for "
    "weight candidates or numerical search bounds. Use pars_openreview for the explicitly "
    "labeled Algorithm-1 interpretation."
)
AC_ABLATIONS = {
    "ac_guard_veto_off": {"component_guard_veto_enabled": False},
    "ac_legacy_no_guard": {},
    "ac_probe_10": {"probe_steps": 10},
    "ac_probe_50": {"probe_steps": 50},
    "ac_guard_01": {"counterfactual_guard_margin": .01},
    "ac_guard_04": {"counterfactual_guard_margin": .04},
}
KOVASZNAY_ABLATIONS = {
    "region_only": "region_only", "sampling_only": "sampling_only",
    "local_loss_only": "local_loss_only", "guard_veto_off": "guard_veto_off",
}
OPERATORS = {"fd", "lsfd"}
ADAPTIVE = {"vara_v2", *AC_ABLATIONS, *KOVASZNAY_ABLATIONS}
HISTORICAL = {"self_adaptive_legacy", "relobralo_legacy", "gradient_balanced", "residual_attention"}

METHODS = {
    'vanilla': {'status':'reference', 'source':'frozen V2 vanilla trainers'},
    'vara_v2': {'status':'reference', 'source':'reference-free V2 controller'},
    'ropinn': {'status':'ported', 'source':'https://github.com/thuml/RoPINN',
        'commit':'cc4d70826473e0a5cea88a81f8baac09f8c41a02',
        'deviations':['Adam instead of L-BFGS', 'fixed benchmark BC/IC observations; residual neighborhoods only']},
    'rad': {'status':'ported', 'source':'https://github.com/lu-group/pinn-sampling',
        'commit':'c20433036c3eaec21758384e1710e15024745d95'},
    'rar_fixed': {'status':'variant', 'source':'src/training/vara_trainer.py:_resample_rar_batch',
        'deviations':['fixed-budget replacement, not growing original RAR']},
    'rar': {'status':'legacy_variant', 'source':'src/training/vara_trainer.py:_resample_rar_batch',
        'deviations':['existing half-uniform empirical score resampling reused; fixed budget, not original growing RAR']},
    'relobralo': {'status':'corrected', 'source':'https://github.com/rbischof/relative_balancing',
        'commit':'b3c76d2bed7c6bebb2e2628575008a04858472cf'},
    'self_adaptive': {'status':'adapted', 'source':'https://github.com/levimcclenny/SA-PINNs',
        'commit':'30b5927b3b9f414f99d406c05299f129894f4f6d',
        'deviations':['PDE mask reset on benchmark block resampling; IC masks persist; BC/data weights fixed',
                      'benchmark model LR, scalar coefficients and gradient clipping retained; no L-BFGS']},
    'gpinn': {'status':'adapted', 'source':'https://doi.org/10.1016/j.cma.2022.114823',
        'deviations':['signed system residual gradient sums, all input coordinates']},
    'pars': {'status':'blocked', 'source':'https://doi.org/10.1021/acs.iecr.6c00048','reason':BLOCKER},
    "pars_openreview": {"status": "adapted", "source":
        "https://openreview.net/pdf/6c00c566fba69b9475fb94300eb2e8979db3ea9b.pdf",
        "deviations": ["Algorithm 1 parameter-space interpretation", "bounded NSGA-II", "matched 4000-step cadence"]},
    "self_adaptive_legacy": {"status": "legacy_variant", "source": "src/losses/modern_baselines.py:self_adaptive_objective"},
    "relobralo_legacy": {"status": "legacy_variant", "source": "src/losses/modern_baselines.py:ReLoBRaLoWeights"},
    "gradient_balanced": {"status": "legacy_variant", "source": "src/training/vara_trainer.py:_train_gradient_balanced_epochs"},
    "residual_attention": {"status": "legacy_variant", "source": "src/losses/modern_baselines.py:ResidualAttentionState"},
    "vanilla_extra_work": {"status": "adapted", "source": "Seed-matched full V2 audited Adam work"},
    "fd": {"status": "adapted", "source": "https://arxiv.org/abs/2501.00014v1",
           "deviations": ["scattered centers with axis-aligned virtual neighbors", "no cavity domain decomposition"]},
    "lsfd": {"status": "adapted", "source": "https://doi.org/10.1016/j.camwa.2024.08.035",
             "commit": "2041117bf02df0e98ce8310c4fb868771f42cacd",
             "deviations": ["18 nearest existing scattered centers", "weighted cubic SVD", "soft native Kovasznay BCs"]},
    **{m: {"status": "ablation", "source": "frozen Allen-Cahn V2", "overrides": flags}
       for m, flags in AC_ABLATIONS.items()},
    **{m: {"status": "ablation", "source": "frozen Kovasznay V2", "ablation": flag}
       for m, flag in KOVASZNAY_ABLATIONS.items()},
}


def validate(benchmark, method):
    if benchmark not in {'kovasznay','allen_cahn','advection_diffusion'}:
        raise ValueError('Cavity integration deferred until full-guard protocol freeze')
    if method not in METHODS: raise ValueError(f'Unknown method {method}')
    if method in {*AC_ABLATIONS, *HISTORICAL, "pars_openreview", "vanilla_extra_work"} and benchmark != "allen_cahn":
        raise ValueError(f"{method} belongs to Allen-Cahn")
    if method in {*KOVASZNAY_ABLATIONS, *OPERATORS} and benchmark != "kovasznay":
        raise ValueError(f"{method} belongs to Kovasznay")
    if METHODS[method]['status'] == 'blocked': raise NotImplementedError(METHODS[method]['reason'])
