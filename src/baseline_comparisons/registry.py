"""Explicit compatibility and provenance; no aliases to historical VARA."""
from .pars import BLOCKER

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
    'gradient_balanced': {'status':'blocked', 'reason':'Legacy inverse L2 gradient-norm policy is not canonical Wang learning-rate annealing; exclude pending fidelity audit.'},
    'residual_attention': {'status':'blocked', 'reason':'Legacy mean normalization/clipping changes published RBA recurrence; exclude pending verified port.'},
}


def validate(benchmark, method):
    if benchmark not in {'kovasznay','allen_cahn','advection_diffusion'}:
        raise ValueError('Cavity integration deferred until full-guard protocol freeze')
    if method not in METHODS: raise ValueError(f'Unknown method {method}')
    if METHODS[method]['status'] == 'blocked': raise NotImplementedError(METHODS[method]['reason'])
