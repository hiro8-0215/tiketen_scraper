"""Store development overlap evidence for immutable price controls."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from price_legacy_baselines import frozen_controls
from registration import ROOT, BASELINE, read_registration, sha


def run(output):
    if output.exists():
        raise FileExistsError(output)
    _,_,_,_,members,inputs,cutoff=frozen_controls(include_registries=True)
    reg=read_registration()
    guards={str(p):sha(p) for p in inputs}
    output.parent.mkdir(parents=True,exist_ok=True)
    receipts={}
    with TemporaryDirectory(prefix='m19_reference_controls_',dir=output.parent) as tmp:
        staged=Path(tmp)/'development'
        staged.mkdir()
        for name,data in members.items():
            weights='model16_weights' if name=='frozen_model16' else 'model18_weights'
            target=staged/name
            target.mkdir()
            asset=target/'identities.joblib'
            joblib.dump(data,asset,compress=3)
            receipt={'status':'development_scope_reproduced','task':'reference_price','member':name,
                     'protocol_sha256':reg['inputs']['protocol_sha256'],'model_sha256':sha(ROOT/BASELINE[weights]),
                     'development_data_through_jst':cutoff[name],
                     'index_sha256':sha(asset),'input_sha256':guards,
                     'counts':{k:len(v) for k,v in data.items()},
                     'copied_model_weights':False,'production_promotion':False}
            (target/'report.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            receipts[name]=receipt['counts']
        if any(sha(Path(p))!=value for p,value in guards.items()):
            raise ValueError('Control evidence changed before publication')
        staged.rename(output)
    return receipts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.output.resolve()),indent=2))
