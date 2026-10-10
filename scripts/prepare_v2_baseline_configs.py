"""Generate small method-setting files without copying frozen scientific YAML."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import yaml
from src.baseline_comparisons.registry import METHODS
from src.training.kovasznay_v2_publication import digest,file_sha


def main():
    base=ROOT/'configs/baseline_comparisons'
    defaults=yaml.safe_load((base/'methods.yaml').read_text())
    for benchmark in ('kovasznay','allen_cahn','advection_diffusion'):
        folder=base/benchmark;folder.mkdir(exist_ok=True)
        for method in ('vanilla','vara_v2','ropinn','rad','rar','rar_fixed','relobralo','self_adaptive','gpinn'):
            path=folder/f'{method}.yaml'
            settings={'checkpoint_every':defaults['checkpoint_every']}
            section='rad' if method in {'rar','rar_fixed'} else method
            if section in defaults:settings[section]=defaults[section]
            path.write_text(f'# Benchmark: {benchmark}; method: {method}\n'
                            f'# Provenance: {METHODS[method].get("source","native V2")}\n'
                            '# Inherits frozen benchmark scientific config via --benchmark.\n'
                            '# Development defaults; final runs require audited freeze.\n'
                            +yaml.safe_dump(settings,sort_keys=False),encoding='utf-8')
    print('Method policy hash:',digest(defaults))
    inventory={}
    for path in sorted((ROOT/'docs/baseline_sources').glob('*')):
        if path.is_file() and path.name!='SOURCE_HASHES.json':inventory[path.name]=file_sha(path)
    (ROOT/'docs/baseline_sources/SOURCE_HASHES.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')


if __name__=='__main__':main()
