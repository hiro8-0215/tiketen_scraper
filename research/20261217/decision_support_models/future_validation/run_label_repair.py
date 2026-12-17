"""Retrain an isolated bundle using repaired labels and unchanged frozen features.

No Git/network, semantic generation, new feature extraction, or model promotion.
Uses the existing training/checkpoint runner and all four fitted horizons.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import joblib
import pandas as pd
from demand_observations import ActiveObservationIndex, LABEL_VERSION, repair_saved_labels
from observation import coverage_records, read_snapshot
from snapshot_inputs import identity_map, stage_readonly_evidence
from stage_cache import file_hash, fingerprint
from progress import atomic_json, Progress
from fit_first_runner import fit_stages
from run_retraining import training_lock, execute_training

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def require_unchanged(guards):
    for name, expected in guards.items():
        if file_hash(Path(name)) != expected:
            raise ValueError('Frozen input/model changed: '+name)


def prepare(base, output, progress):
    state = json.loads((base/'training_state.json').read_text(encoding='utf-8'))
    if state.get('status') != 'completed':
        raise ValueError('Base bundle is not completed')
    prepared = Path(state['observed_dir'])
    meta = json.loads((prepared/'demand_observed.manifest.json').read_text(encoding='utf-8'))
    guards = dict(meta['input_hashes'])
    feature_guards = dict(meta['input_hashes'])
    for kind in ['demand', 'alternative']:
        path = prepared/f'{kind}_observed.joblib'
        manifest = path.with_suffix('.manifest.json')
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        guards.update(saved['input_hashes'])
        guards[str(path)] = saved['frame_sha256']
        guards[str(manifest)] = file_hash(manifest)
        feature_guards.update(saved['input_hashes'])
        feature_guards.update({str(path):saved['frame_sha256'],str(manifest):file_hash(manifest)})
    for stage in state['stages'].values():
        if stage.get('status') != 'completed':
            raise ValueError('Base training stage is incomplete')
        guards.update(stage['outputs'])
    source = Path(state['context']['training_target'])
    from snapshot_storage import storage_files
    original = json.loads((prepared/'manifest.json').read_text(encoding='utf-8'))
    source_guards = {}
    for path in storage_files(source):
        expected = original['input_hashes'].get(str(path.resolve()))
        if expected is None:
            raise ValueError('Original training snapshot guard missing: '+str(path))
        source_guards[str(path.resolve())] = expected
    guards.update(source_guards)
    # Record current code separately from frozen code that produced features.
    runtime_code = []
    for directory in [HERE, ROOT/'decision_support_models/demand_state_model',
                      ROOT/'decision_support_models/alternative_arrival_model',
                      ROOT/'decision_support_models/buy_timing_model']:
        runtime_code.extend(p.resolve() for p in directory.glob('*.py') if not p.name.startswith('test_'))
    guards.update({str(p):file_hash(p) for p in runtime_code})
    progress.phase('verify frozen feature/evidence/model hashes')
    require_unchanged(guards)
    signature = fingerprint(LABEL_VERSION,guards)
    destination = output/'prepared'
    if destination.exists():
        completed = json.loads((destination/'manifest.json').read_text(encoding='utf-8'))
        if completed.get('status') != 'completed' or completed.get('signature') != signature:
            raise ValueError('Prepared repair is incomplete/different; use a new output folder')
        for kind in ['demand','alternative']:
            p=destination/f'{kind}_observed.joblib'
            m=json.loads(p.with_suffix('.manifest.json').read_text(encoding='utf-8'))
            if file_hash(p)!=m['frame_sha256']:
                raise ValueError('Repaired frame changed')
        return destination, guards, dict(state['context'])
    destination.mkdir(parents=True)
    manifest={'status':'running','signature':signature,'parent_prepared':str(prepared),
              'input_hashes':source_guards,'training_executed':False,
              'horizons_days':[1,3,5,7],'label_version':LABEL_VERSION}
    atomic_json(destination/'manifest.json',manifest)
    progress.phase('index local dated positive observations')
    links=sorted((prepared/'inputs').glob('*/identity_links.csv'))
    identities=identity_map([pd.read_csv(p,dtype=str).fillna('') for p in links])
    old=joblib.load(prepared/'demand_observed.joblib')
    cutoff=pd.Timestamp(old.attrs['observation_cutoff'])
    index=ActiveObservationIndex(coverage_records([prepared/'inputs/target']),identities,
                                 cutoff=cutoff,wanted=set(old.ticket_id))
    later=read_snapshot(prepared/'inputs/target',identities).set_index('logical_id')
    progress.phase('repair unknown labels from actual observations')
    repaired, changes=repair_saved_labels(old,later,index,cutoff)
    cols=[c for c in old if not c.startswith('state_')]
    pd.testing.assert_frame_equal(old[cols],repaired[cols])
    for h in [1,3,5,7]:
        c=f'state_{h}d';known=old[c].ge(0)
        pd.testing.assert_series_equal(old.loc[known,c],repaired.loc[known,c])
    print('Recovered labels, 1/3/5/7d:',changes,flush=True)
    # Read-only hardlinks prevent duplicating hundreds of MB of immutable
    # observations. These staged inputs are read, not normalized or modified.
    staged=destination/'inputs/target';staged.mkdir(parents=True)
    for p in (prepared/'inputs/target').iterdir():
        if p.is_file():stage_readonly_evidence(p,staged/p.name)
    frozen=destination/'frozen_context';frozen.mkdir()
    for kind in ['artist','venue','tour']:
        matches=list((prepared/'frozen_context').glob('*_master_'+kind+'.csv'))
        if len(matches)!=1:raise ValueError('Frozen manual context ambiguous: '+kind)
        shutil.copy2(matches[0],frozen/matches[0].name)
    # Frame lineage references immutable feature inputs and frozen repair code,
    # not tomorrow's editable source files, raw snapshots, or parent models.
    # Live runtime/base-model guards still protect this training execution.
    code_dir=destination/'repair_context';code_dir.mkdir()
    import hashlib
    for code in runtime_code:
        copy=code_dir/(hashlib.sha256(str(code).encode()).hexdigest()[:12]+'_'+code.name)
        shutil.copy2(code,copy)
    new_guards=dict(feature_guards)
    new_guards.update({str(p.resolve()):file_hash(p) for p in code_dir.iterdir()})
    for p in list(staged.iterdir())+list(frozen.iterdir()):
        if p.is_file():new_guards[str(p.resolve())]=file_hash(p)
    for kind in ['demand','alternative']:
        path=destination/f'{kind}_observed.joblib'
        if kind=='demand':
            repaired.attrs['snapshot_dir']=str(destination.resolve())
            joblib.dump(repaired,path)
        else:
            shutil.copy2(prepared/path.name,path)
        atomic_json(path.with_suffix('.manifest.json'),{'schema':'observed_cohort_v1','kind':kind,
                    'frame_sha256':file_hash(path),'input_hashes':new_guards,
                    'parent_frame':str(prepared/path.name),'label_version':LABEL_VERSION if kind=='demand' else 'unchanged',
                    'features_reused_without_change':True})
    manifest.update(status='completed',recovered=changes,active_evidence_audit=index.audit,
                    features_unchanged=True,known_labels_unchanged=True)
    require_unchanged(guards)
    atomic_json(destination/'manifest.json',manifest)
    return destination,guards,dict(state['context'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    base,output=args.base_training.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if base==output or base in output.parents or output in base.parents:
        raise ValueError('Repair output must be isolated from the base bundle')
    if shutil.disk_usage(output).free < 2*1024**3:
        raise ValueError('At least 2 GiB free disk required')
    progress=Progress(output/'repair_progress.json')
    with training_lock():
        try:
            prepared,guards,context=prepare(base,output,progress)
            for kind in ['demand','alternative']:
                path=prepared/f'{kind}_observed.joblib'
                guards.update({str(path):file_hash(path),str(path.with_suffix('.manifest.json')):file_hash(path.with_suffix('.manifest.json'))})
            context.update(label_version=LABEL_VERSION,parent_training_bundle=str(base))
            progress.phase('group crossfit and full fits; then buy-policy training')
            execute_training(prepared,output,guards,context=context,stage_factory=fit_stages)
            progress.finish()
        except BaseException as error:
            progress.fail(error);raise


if __name__=='__main__':
    main()
