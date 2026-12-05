"""Seed-level inference over prespecified paired raw primary errors."""
from itertools import product
import numpy as np


def describe(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                std=float(a.std(ddof=1)) if len(a)>1 else None)


def paired_effect(reference, competitor, seed=20261010, resamples=20000):
    a,b=np.asarray(reference,dtype=float),np.asarray(competitor,dtype=float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2 or not np.isfinite(a+b).all():
        raise ValueError('At least two complete finite prespecified pairs required')
    if len(a)>20:raise ValueError('Exact sign-flip enumeration limited to 20 pairs')
    # Negative delta favors reference (VARA); tests operate on raw errors.
    d=a-b
    rng=np.random.default_rng(seed)
    samples=d[rng.integers(len(d),size=(resamples,len(d)))].mean(axis=1)
    observed=abs(d.mean())
    null=np.array([abs(np.mean(d*np.array(signs))) for signs in product((-1,1),repeat=len(d))])
    nonzero=d[d!=0]
    relative = np.divide(-d, b, out=np.zeros_like(d), where=b != 0)
    defined = b != 0
    sd = float(d.std(ddof=1))
    from math import comb
    n=len(nonzero);small=min(int((nonzero<0).sum()),int((nonzero>0).sum()))
    sign_p=min(1.,2*sum(comb(n,k) for k in range(small+1))/2**n) if n else 1.
    return dict(reference=describe(a),competitor=describe(b),paired_absolute_changes=d.tolist(),
        paired_relative_changes=[-float(value) if valid else None for value, valid in zip(relative, defined)],
        seedwise_percent_gains=[100 * float(value) if valid else None for value, valid in zip(relative, defined)],
        mean_seedwise_percent_gain=100 * float(relative[defined].mean()) if defined.any() else None,
        valid_percent_denominators=int(defined.sum()),
        ratio_of_means=float(a.mean()/b.mean()) if b.mean() != 0 else None,
        paired_cohen_dz=float(d.mean()/sd) if sd else None,
        effect_mean=float(d.mean()),bootstrap_ci=np.quantile(samples,[.025,.975]).tolist(),
        exact_sign_flip_p=float(np.mean(null>=observed-8*np.finfo(float).eps*max(observed, float(np.abs(d).mean())))),exact_sign_test_p=sign_p,
        favorable=int((d<0).sum()),unfavorable=int((d>0).sum()),ties=int((d==0).sum()))


def holm(pvalues):
    names=sorted(pvalues,key=pvalues.get);result={};previous=0.
    for i,name in enumerate(names):
        previous=max(previous,min(1.,(len(names)-i)*pvalues[name]));result[name]=previous
    return result
