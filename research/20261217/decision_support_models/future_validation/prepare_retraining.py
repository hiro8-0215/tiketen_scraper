"""Integrate verified source-time cohorts and audit refit readiness; never fits."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import joblib
import pandas as pd
from run import ROOT, HERE, BASE, sha
from snapshot_inputs import prepare_snapshot, pair_identities
from progress import Progress, atomic_json
from stage_process import run_stage

HORIZONS_DAYS = (1, 3, 5, 7)

def verify_inputs(guards):
    for name, expected in guards.items():
        if sha(Path(name)) != expected:
            raise ValueError('Prepared input changed: '+name)


def physical_cohorts(frame, identities):
    """Union physical IDs and repeated-text groups for leakage-safe CV only."""
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        parent[max(a,b)]=min(a,b)
    physical=[]
    for row in frame.itertuples(index=False):
        key=str(row.event_id)+'|ticket:'+str(row.ticket_id)
        identity=identities[key]
        physical.append(identity)
        union('physical:'+identity,'text:'+str(row.duplicate_group))
    frame=frame.copy()
    frame.attrs={}
    frame['ticket_id']=physical  # Excluded identifier, never a predictive input.
    frame['duplicate_group']=[hashlib.sha256(find('physical:'+key).encode()).hexdigest() for key in physical]
    if frame.duplicated(['ticket_id','landmark_at']).any():
        raise ValueError('Repeated source prediction time; choose one latest target per source')
    return frame


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-run',type=Path,action='append',help='Completed v4 run(s), default latest')
    args=p.parse_args()
    runs=args.validation_run or [Path(json.loads((HERE/'artifacts/latest.json').read_text())['folder'])]
    manifests=[json.loads((folder/'manifest.json').read_text(encoding='utf-8')) for folder in runs]
    if any(m.get('status')!='completed' or m.get('evaluation_version')!='snapshot_evidence_v4' for m in manifests):
        raise ValueError('Need completed v4 snapshot validation, not a running/legacy run')
    output=HERE/'artifacts'/('observed_training_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    progress=Progress(output/'progress.json')
    guards={}
    for meta in manifests:
        for key in ['manual_hashes','snapshot_hashes']:
            for name,value in meta[key].items():
                if name in guards and guards[name]!=value:
                    raise ValueError('Inconsistent manual/input versions across runs: '+name)
                guards[name]=value
        for name,value in meta['model_hashes'].items():
            absolute=str(ROOT/name)
            if absolute in guards and guards[absolute]!=value:
                raise ValueError('Different frozen model versions across runs')
            guards[absolute]=value
    code=[HERE/name for name in ['snapshot_worker.py','snapshot_inputs.py','observation.py','demand_observations.py','alternative_labels.py','prepare_retraining.py']]
    for folder in ['demand_state_model','alternative_arrival_model']:
        code += [BASE/folder/name for name in ['config.py','data_loader.py','features.py','observed_training.py']]
    code += [ROOT/'semantic_feature_data/semantic_features.csv',ROOT/'semantic_feature_data/semantic_manifest.json']
    guards.update({str(path):sha(path) for path in code})
    state={'schema':'observed_cohort_v1','status':'running','training_executed':False,
           'horizons_days':list(HORIZONS_DAYS),
           'input_hashes':guards,'validation_runs':list(map(str,runs)),
           'limitations':['Only real saved source times; no reconstruction of missing historical observations.',
                          'Current manual metadata: conditional retrospective inputs, not proven historical availability.',
                          'Future identity evidence is used only for label/group matching, never source features.',
                          'Fully matured labels only; unknown is never negative.']}
    atomic_json(output/'manifest.json',state)
    try:
        verify_inputs(guards)
        pairs=[pair for meta in manifests for pair in meta['label_readiness']]
        originals=[Path(pair[key]) for pair in pairs for key in ['source','target']]
        identities=pair_identities(originals)
        parts={kind:[] for kind in ['demand','alternative']}
        for i,pair in enumerate(pairs):
            progress.phase(f'cohort {i}: source-time normalization')
            source=prepare_snapshot(Path(pair['source']),output/f'inputs/{i}_source')
            target=prepare_snapshot(Path(pair['target']),output/f'inputs/{i}_target')
            prices=output/f'prices_{i}.csv'
            progress.phase(f'cohort {i}: frozen Model16 prices')
            run_stage([sys.executable,'-u','-X','utf8',str(BASE/'model16_price_bridge/build_fair_price_cache.py'),
                '--data-dir',str(source),'--output',str(prices)],BASE/'model16_price_bridge',output/'run.log')
            for kind in parts:
                path=output/f'{kind}_cohort_{i}.joblib'
                progress.phase(f'cohort {i}: observed {kind} labels')
                run_stage([sys.executable,'-u','-X','utf8',str(HERE/'snapshot_worker.py'),
                    '--kind',kind,'--source',str(source),'--target',str(target),'--prices',str(prices),
                    '--output',str(output/f'{kind}_{i}.csv'),'--export-frame',str(path)],HERE,output/'run.log')
                frame=joblib.load(path)
                frame.attrs={}
                parts[kind].append(frame)
        progress.phase('integrate observed cohorts and check purged CV')
        # A prepared feature matrix already contains its historical manual and
        # semantic values. Freeze that context instead of requiring tomorrow's
        # live masters/cache to remain unchanged forever.
        frozen=output/'frozen_context'
        frozen.mkdir()
        frozen_guards={}
        for name in guards:
            path=Path(name)
            if path in code or any(name in meta['manual_hashes'] for meta in manifests):
                destination=frozen/(hashlib.sha256(name.encode()).hexdigest()[:12]+'_'+path.name)
                shutil.copy2(path,destination)
                frozen_guards[str(destination)]=sha(destination)
        for path in (output/'inputs').rglob('*'):
            if path.is_file():
                frozen_guards[str(path)]=sha(path)
        frozen_guards.update({str(path):sha(path) for path in output.glob('prices_*.csv')})
        from observation import read_snapshot, snapshot_end
        cutoff=max(snapshot_end(read_snapshot(Path(pair['target']))) for pair in pairs)
        reports={}
        for kind,frames in parts.items():
            frame=physical_cohorts(pd.concat(frames,ignore_index=True),identities)
            frame.attrs={'schema':'observed_cohort_v1','kind':kind,'no_daily_backfill':True,
                         'labels_fully_matured_only':True,'observation_cutoff':str(cutoff),
                         'snapshot_dir':str(output),'manual_metadata':'current, conditional retrospective'}
            path=output/f'{kind}_observed.joblib'
            joblib.dump(frame,path)
            atomic_json(path.with_suffix('.manifest.json'),{'schema':'observed_cohort_v1','kind':kind,
                'frame_sha256':sha(path),'input_hashes':frozen_guards,
                'original_input_hashes':guards,'limitations':state['limitations']})
            # Isolated model imports and the exact model's splitter. No fit.
            import subprocess
            model=BASE/('demand_state_model' if kind=='demand' else 'alternative_arrival_model')
            checked=subprocess.run([sys.executable,'-X','utf8',str(model/'observed_training.py'),str(path)],
                cwd=model,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8')
            if checked.returncode:
                raise RuntimeError(checked.stderr)
            reports[kind]=json.loads(checked.stdout.rsplit('OBSERVED_READINESS_JSON=',1)[1])
        state.update(status='completed',readiness=reports,
            ready_for_all_three_models=all(r['ok'] for r in reports.values()),
            buy_timing='Retrain from newly generated purged OOF files only after both upstream refits pass')
        verify_inputs(guards)
        atomic_json(output/'readiness.json',state)
        atomic_json(HERE/'artifacts/observed_training_latest.json',{'folder':str(output)})
        progress.finish()
    except BaseException as error:
        state.update(status='failed',error=str(error))
        progress.fail(error)
        raise
    finally:
        atomic_json(output/'manifest.json',state)
    print(json.dumps({'output':str(output),'readiness':reports,'training_executed':False},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
