"""Combine frozen, same-version evaluations for disjoint-date calibration diagnostics."""
import argparse
import json
from pathlib import Path
import pandas as pd
from strict_summary import compare
from progress import atomic_json


def compare_runs(folders):
    manifests=[json.loads((p/'manifest.json').read_text(encoding='utf-8')) for p in folders]
    if not manifests or any(m.get('status')!='completed' for m in manifests):
        raise ValueError('Use completed validation runs')
    for field in ['model_hashes','probability_projection_version']:
        if any(m.get(field)!=manifests[0].get(field) for m in manifests[1:]):
            raise ValueError('Cannot mix different frozen models/probability projection versions')
    if not manifests[0].get('probability_projection_version'):
        raise ValueError('Legacy projections cannot calibrate the corrected pipeline')
    report={'training_executed':False,'models_not_modified':True,'scope':'candidate diagnostic, not promotion',
            'runs':list(map(str,folders)),'models':{}}
    for kind in ['demand','alternative']:
        parts=[pd.read_csv(p/(kind+'_predictions.csv'),parse_dates=['landmark_at']) for p in folders]
        f=pd.concat(parts,ignore_index=True)
        keys=['ticket_id','landmark_at','horizon_days']
        if f.duplicated(keys).any():
            raise ValueError('Repeated prediction rows across runs; do not inflate calibration samples')
        report['models'][kind]={str(h):compare(part,kind,int(h)) for h,part in f.groupby('horizon_days')}
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-folder',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=compare_runs(args.run_folder)
    atomic_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
