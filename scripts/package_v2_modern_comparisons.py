"""Verify and archive raw V2 studies with checksums; no scientific reprocessing."""
import argparse
import json
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.training.kovasznay_v2_publication import file_sha
from src.baseline_comparisons.protocol import source_hashes,verify_pair


def verify_study(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text())
    verified=[];missing=[]
    for seed in plan['seeds']:
        paired=None
        for method in plan['methods']:
            folder=root/f'seed_{seed}'/method
            if not (folder/'summary.json').exists():
                missing.append(dict(seed=seed,method=method));continue
            summary=json.loads((folder/'summary.json').read_text())
            inventory=folder/'artifact_manifest.json'
            if not inventory.exists():raise ValueError(f'Missing integrity manifest: {folder}')
            files=json.loads(inventory.read_text())
            actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and
                    p.name!='artifact_manifest.json' and not p.name.endswith('.tmp')}
            if actual!=set(files):raise ValueError('Artifact manifest does not cover exact file set')
            for name,sha in files.items():
                path=(folder/name).resolve()
                if not path.is_relative_to(folder.resolve()):raise ValueError('Invalid artifact path')
                if file_sha(path)!=sha:raise ValueError(f'Artifact checksum mismatch: {path}')
            if summary['method']!=method or summary['seed']!=seed:raise ValueError('Run identity mismatch')
            if summary['smoke']!=plan['smoke']:raise ValueError('Mixed smoke/primary results')
            if paired:verify_pair(paired,summary['manifest'])
            else:paired=summary['manifest']
            verified.append(dict(seed=seed,method=method))
    return dict(verified=verified,missing=missing,status='INCOMPLETE' if missing else 'COMPLETE')


def package(root, output):
    root,output=Path(root),Path(output)
    if output.exists():raise FileExistsError(output)
    if output.resolve().is_relative_to(root.resolve()):raise ValueError('Archive must be outside raw root')
    result=verify_study(root)
    sources=source_hashes()
    for summary in root.glob('seed_*/*/summary.json'):
        saved=json.loads(summary.read_text())['manifest']['source_hashes']
        if saved!=sources:raise ValueError('Current source differs from recorded run; archive source at its actual revision')
    files={f'raw/{p.relative_to(root).as_posix()}':p for p in root.rglob('*') if p.is_file()}
    for name in sources:files['source/'+name]=ROOT/name
    for pattern in ('configs/baseline_comparisons/**/*.yaml','tests/test_v2_modern_comparisons.py',
                    'scripts/*v2_modern_comparisons.py','BASELINE_*.md',
                    'docs/baseline_sources/*.json','docs/baseline_sources/README.md',
                    'docs/baseline_sources/ropinn_LICENSE'):
        for path in ROOT.glob(pattern):files['source/'+path.relative_to(ROOT).as_posix()]=path
    for path in (ROOT/'configs/kovasznay_v2_publication.yaml',ROOT/'PROTOCOL_FROZEN.json',
                 ROOT/'configs/pde_generalization/allen_cahn.yaml',ROOT/'configs/pde_generalization/advection_diffusion.yaml'):
        files['source/'+path.relative_to(ROOT).as_posix()]=path
    hashes={name:file_sha(path) for name,path in files.items()}
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,path in sorted(files.items()):archive.write(path,name)
        archive.writestr('SHA256.json',json.dumps(hashes,sort_keys=True,indent=2))
        archive.writestr('verification.json',json.dumps(result,indent=2))
    with zipfile.ZipFile(output) as archive:
        import hashlib
        if archive.testzip() is not None:raise ValueError('ZIP CRC error')
        for name,sha in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=sha:raise ValueError('ZIP checksum error')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True)
    p.add_argument('--output');args=p.parse_args()
    print(json.dumps(package(args.input_dir,args.output) if args.output else verify_study(args.input_dir),indent=2))
