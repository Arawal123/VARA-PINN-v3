"""Explicit V2 comparison jobs. No campaign is launched without CLI invocation."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import yaml
from src.baseline_comparisons.registry import METHODS, validate
from src.baseline_comparisons.protocol import load_config, verify_pair
from src.baseline_comparisons.runner import ComparisonRun
from src.training.kovasznay_v2_publication import digest, file_sha
from src.baseline_comparisons.storage import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',choices=['kovasznay','allen_cahn','advection_diffusion','cavity'],required=True)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=['vanilla','vara_v2','ropinn','rad','relobralo','self_adaptive'])
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--config',default=str(ROOT/'configs/baseline_comparisons/methods.yaml'),help='Method settings only; benchmark config is frozen')
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--output-dir',required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--budget-regime',choices=['equal_steps','compute_matched'],default='equal_steps')
    p.add_argument('--budget-seconds',type=float)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--mode',choices=['pilot','final'],default='pilot')
    p.add_argument('--freeze-file',help='Reviewed development freeze JSON, required for final')
    args=p.parse_args()
    if args.seeds is None:args.seeds=[0,1,2,3,4] if args.mode=='final' else [1000]
    if len(set(args.methods))!=len(args.methods) or len(set(args.seeds))!=len(args.seeds):
        p.error('Duplicate methods/seeds refused')
    for method in args.methods:validate(args.benchmark,method)
    if args.budget_regime=='compute_matched' and (not args.budget_seconds or args.budget_seconds<=0):
        p.error('Compute matching requires positive --budget-seconds measured on the same device')
    if args.budget_regime=='equal_steps' and args.budget_seconds is not None:
        p.error('--budget-seconds requires compute_matched')
    policy=yaml.safe_load(Path(args.config).read_text())
    if set(policy)-{'checkpoint_every','ropinn','rad','relobralo','self_adaptive','gpinn'}:
        p.error('Only method settings allowed in --config')
    configs={seed:load_config(args.benchmark,seed,args.device,args.smoke) for seed in args.seeds}
    plan=dict(benchmark=args.benchmark,methods=args.methods,seeds=args.seeds,smoke=args.smoke,
        mode=args.mode,budget_regime=args.budget_regime,budget_seconds=args.budget_seconds,
        policy=policy,contracts={str(s):digest(c) for s,c in configs.items()},
        provenance={m:METHODS[m] for m in args.methods})
    if args.mode=='final':
        if args.smoke or not args.freeze_file:p.error('Final mode requires reviewed --freeze-file and cannot be smoke')
        freeze=json.loads(Path(args.freeze_file).read_text())
        if freeze.get('policy_hash')!=digest(policy) or freeze.get('benchmark')!=args.benchmark:
            p.error('Freeze benchmark/settings mismatch')
        if args.benchmark=='advection_diffusion' and not freeze.get('ad_protocol_frozen'):
            p.error('AD final comparison awaits independent controller protocol freeze')
        if not freeze.get('controller_frozen') or not freeze.get('pilot_audit_complete'):
            p.error('Controller and pilot fidelity/tuning audits must be frozen')
        if not freeze.get('development_seeds') or set(args.seeds)&set(freeze['development_seeds']):
            p.error('Prespecified development seeds must be disjoint from final seeds')
        if len(args.seeds)<5:p.error('Publication-oriented mode requires at least five prespecified paired seeds')
    if args.dry_run:
        print(json.dumps(plan,indent=2));return
    output=Path(args.output_dir)
    if (output/'plan.json').exists():
        if not args.resume:p.error('Study exists; select a new output directory or --resume')
        if json.loads((output/'plan.json').read_text())!=plan:p.error('Study plan mismatch')
    elif output.exists() and any(output.iterdir()):p.error('Nonempty output directory refused')
    output.mkdir(parents=True,exist_ok=True)
    if not (output/'plan.json').exists():atomic_json(output/'plan.json',plan)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    failures=[]
    for seed,cfg in configs.items():
        paired=None
        for method in args.methods:
            run_dir=output/f'seed_{seed}'/method
            if args.resume and (run_dir/'summary.json').exists():
                from scripts.package_v2_modern_comparisons import verify_study
                verify_study(output)
                saved=json.loads((run_dir/'summary.json').read_text())
                fair=saved['manifest']
                checksum=json.loads((run_dir/'checkpoint_integrity.json').read_text())['sha256']
                if checksum!=file_sha(run_dir/'comparison_checkpoint.pt'):raise ValueError('Completed run integrity mismatch')
            else:
                try:
                    run=ComparisonRun(cfg,method,run_dir,policy,args.smoke,args.budget_seconds,
                                      resume=args.resume and (run_dir/'comparison_checkpoint.pt').exists())
                    fair=run.fair
                    if paired:verify_pair(paired,fair)
                    run.run()
                except Exception as error:
                    failures.append(dict(seed=seed,method=method,error=repr(error)))
                    print(f'FAILED seed={seed} method={method}: {error}',file=sys.stderr,flush=True)
                    continue
            if paired:verify_pair(paired,fair)
            else:paired=fair
            print(f'Completed seed={seed} method={method}',flush=True)
    atomic_json(output/'study_status.json',dict(status='FAILED' if failures else 'COMPLETE',failures=failures))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
