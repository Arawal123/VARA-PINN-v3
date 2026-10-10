"""Aggregate a declared study without silently dropping failed seeds."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.baseline_comparisons.statistics import paired_effect,holm,describe
from src.baseline_comparisons.protocol import verify_pair
from src.training.kovasznay_v2_publication import atomic_json


def aggregate(root, reference='vara_v2'):
    root=Path(root);plan=json.loads((root/'plan.json').read_text())
    if reference not in plan['methods']:raise ValueError('Reference method absent from declared family')
    if plan['smoke'] or plan['mode']!='final':raise ValueError('Only prespecified final studies support publication inference')
    key={'kovasznay':'velocity_rel_l2','allen_cahn':'allen_cahn_u_rel_l2',
         'advection_diffusion':'advdiff_u_rel_l2'}[plan['benchmark']]
    results={};missing=[];raw=[]
    family=[m for m in plan['methods'] if m!=reference]
    for method in family:
        a=[];b=[];runtime_a=[];runtime_b=[]
        for seed in plan['seeds']:
            paths=[root/f'seed_{seed}'/m/'summary.json' for m in (reference,method)]
            if not all(p.exists() for p in paths):
                missing.append(dict(seed=seed,method=method));continue
            left,right=[json.loads(p.read_text()) for p in paths]
            verify_pair(left['manifest'],right['manifest'])
            if left['status']!='COMPLETE' or right['status']!='COMPLETE':raise ValueError('Incomplete run')
            a.append(left['metrics'][key]);b.append(right['metrics'][key])
            runtime_a.append(left['compute']['seconds']);runtime_b.append(right['compute']['seconds'])
            raw.append(dict(seed=seed,method=method,reference_error=a[-1],competitor_error=b[-1],
                reference_compute=left['compute'],competitor_compute=right['compute']))
        if len(a)==len(plan['seeds']):
            results[method]=paired_effect(a,b)
            results[method]['reference_training_seconds']=describe(runtime_a)
            results[method]['competitor_training_seconds']=describe(runtime_b)
    if missing:
        return dict(status='INCOMPLETE',missing=missing,raw_pairs=raw,
                    inference='refused; retain every prespecified seed')
    corrected=holm({m:r['exact_sign_flip_p'] for m,r in results.items()})
    for m,value in corrected.items():results[m]['holm_p']=value
    return dict(status='COMPLETE',primary_metric=key,reference=reference,family=family,
        comparisons=results,raw_pairs=raw,
        assumptions='Sign-flip test assumes exchangeability/symmetry of paired differences; sign test also reported. Five seeds do not guarantee significance.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True);p.add_argument('--output',required=True)
    p.add_argument('--reference',default='vara_v2');args=p.parse_args()
    if Path(args.output).exists():raise FileExistsError('Aggregate output exists')
    atomic_json(args.output,aggregate(args.input_dir,args.reference))
