"""Pin a manual-metadata version and measure effective model input changes.

The manual capture time is distinct from the last observation in the CSV.
Replays with newly entered metadata are retrospective, not prospective tests.
"""
import argparse
import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from datetime import datetime, timezone, timedelta

import pandas as pd

from evaluate_frozen_holdout import manual_paths, read_json
from holdout_endpoint_audit import fresh_active
from observation import snapshot_end
from progress import atomic_json
from snapshot_inputs import canonical_frame, load_raw
from stage_cache import file_hash, fingerprint
from manual_features import TOUR_KEY, TOUR_FEATURES, join_manual_features

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = HERE / 'artifacts'
JST = timezone(timedelta(hours=9))
KEYS = {'tour': TOUR_KEY, 'venue': ['venue'], 'artist': ['artist_id']}
FIELDS = {'tour': TOUR_FEATURES,
          'venue': ['capacity'], 'artist': ['fc_members']}
NUMERIC = {'base_price', 'seat_rule', 'total_stages', 'capacity', 'fc_members'}
DATES = {'lottery_date', 'first_day', 'last_day'}


def tables(files):
    clean = {}
    for name, payload in files.items():
        f = pd.read_csv(io.BytesIO(payload), dtype=str).fillna('')
        cols = KEYS[name] + FIELDS[name]
        if missing := set(cols) - set(f):
            raise ValueError(f'{name}: missing columns {sorted(missing)}')
        f = f[cols].copy()
        if f[KEYS[name]].apply(lambda s: s.str.strip().eq('')).any().any():
            raise ValueError(f'{name}: blank join keys')
        for k in FIELDS[name]:
            text = f[k].str.strip()
            if k in NUMERIC:
                parsed = pd.to_numeric(text, errors='coerce')
            elif k in DATES:
                parsed = pd.to_datetime(text, format='mixed', errors='coerce')
            else:
                continue
            if (text.ne('') & parsed.isna()).any():
                raise ValueError(f'{name}.{k}: invalid populated values')
            f[k] = parsed
        if f.drop_duplicates().duplicated(KEYS[name]).any():
            raise ValueError(f'{name}: conflicting rows share a model join key')
        clean[name] = f.drop_duplicates(KEYS[name])
    return clean


def same_values(before, after):
    return before.eq(after).fillna(False) | (before.isna() & after.isna())


def compare_tables(old, new):
    counts = {}
    for name in KEYS:
        lhs, rhs = (frames[name].replace('', pd.NA).set_index(KEYS[name])
                    for frames in (old, new))
        shared = lhs.index.intersection(rhs.index)
        a, b = lhs.loc[shared], rhs.loc[shared]
        changed = ~same_values(a, b)
        counts[name] = {'before_rows': len(lhs), 'after_rows': len(rhs),
                        'added_keys': len(rhs.index.difference(lhs.index)),
                        'removed_keys': len(lhs.index.difference(rhs.index)),
                        'edited_keys': int(changed.any(axis=1).sum()),
                        'filled_fields': (a.isna() & b.notna()).sum().to_dict(),
                        'cleared_fields': (a.notna() & b.isna()).sum().to_dict()}
    return counts


def compare_inputs(a, b):
    if not a.logical_id.equals(b.logical_id) or not a.logical_id.is_unique:
        raise ValueError('Manual join changed the evaluation identities/order')
    keys = sorted({'artist_id', *(k for cols in FIELDS.values() for k in cols)})
    a, b = (f[keys].replace('', pd.NA) for f in (a, b))
    changed = ~same_values(a, b)
    return {'active': len(a),
            'rows_with_changed_features': int(changed.any(axis=1).sum()),
            'before_missing': a.isna().sum().to_dict(),
            'after_missing': b.isna().sum().to_dict(),
            'filled': (a.isna() & b.notna()).sum().to_dict(),
            'cleared': (a.notna() & b.isna()).sum().to_dict(),
            'corrected': (changed & a.notna() & b.notna()).sum().to_dict()}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def run(source, target, manual_dir, output):
    with patch.object(sys, 'path', [str(HERE.parent / 'demand_state_model'), *sys.path]):
        import data_loader
    old_paths = manual_paths()
    new_paths = {key: manual_dir / f'master_{key}.csv' for key in KEYS}
    old, new = ({name: path.read_bytes() for name, path in paths.items()}
                for paths in (old_paths, new_paths))
    old_hash, new_hash = ({key: digest(data) for key, data in files.items()} for files in (old, new))
    old_tables, new_tables = tables(old), tables(new)
    proofs = {p.as_posix(): file_hash(p / 'snapshot_evidence.json') for p in (source, target)}
    contract = {'old': old_hash, 'new': new_hash, 'snapshots': proofs,
                'code_sha256': {p.name: file_hash(p) for p in
                                (Path(__file__), HERE / 'manual_features.py')}}
    folder = output / fingerprint('manual_metadata_audit', contract)[:20]
    if folder.exists():
        report = read_json(folder / 'report.json')
        if report['contract'] != contract or any(file_hash(folder / f'master_{k}.csv') != v
                                                  for k, v in new_hash.items()):
            raise ValueError('Frozen audit report or manual input changed')
        return folder
    captured = datetime.now(JST)
    coverage, times = {}, {}
    for label, directory in (('source', source), ('target', target)):
        frame = canonical_frame(load_raw(directory))
        as_of = snapshot_end(frame)
        if pd.isna(as_of):
            raise ValueError(f'{label}: no proven observation end')
        active = fresh_active(frame, as_of)
        if active.empty:
            raise ValueError(f'{label}: no fresh active rows')
        active['group_slug'] = active.source_file.str.removesuffix('_master.csv')
        with patch.object(data_loader, '_load_master', old_tables.__getitem__):
            old_join = data_loader.merge_manual_masters(active)
        with patch.object(data_loader, '_load_master', new_tables.__getitem__):
            legacy_join = data_loader.merge_manual_masters(active)
        new_join = join_manual_features(active, new_tables)
        coverage[label] = {'events': int(active.event_id.nunique()),
                           'data_update_only': compare_inputs(old_join, legacy_join),
                           'new_join_on_current_manual': compare_inputs(legacy_join, new_join),
                           'full_change': compare_inputs(old_join, new_join)}
        times[label] = str(as_of)
        print(f'{label} {as_of} JST: {len(active):,} fresh active rows', flush=True)
    if pd.Timestamp(times['source']) >= pd.Timestamp(times['target']):
        raise ValueError('Audit source must precede target')
    if (any(file_hash(path) != new_hash[key] for key, path in new_paths.items())
            or any(file_hash(Path(path) / 'snapshot_evidence.json') != sha for path, sha in proofs.items())):
        raise ValueError('Snapshot evidence or manual input changed during audit')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='manual_refresh_stage_', dir=output) as staging:
        staged = Path(staging) / 'bundle'
        staged.mkdir()
        for key, data in new.items():
            (staged / f'master_{key}.csv').write_bytes(data)
        atomic_json(staged / 'report.json', {
            'status': 'frozen_for_development', 'feature_capture_jst': captured.isoformat(),
            'historical_availability_verified': False, 'observations_jst': times,
            'shared_tour_keys': {label: int(t['tour'].groupby(TOUR_KEY[:2]).size().gt(1).sum())
                                 for label, t in [('old', old_tables), ('new', new_tables)]},
            'table_change_counts': compare_tables(old_tables, new_tables),
            'effective_model_inputs': coverage, 'contract': contract,
        })
        staged.rename(folder)
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--target', required=True, type=Path)
    parser.add_argument('--manual-dir', type=Path, default=ROOT / '手動_data')
    parser.add_argument('--output', type=Path, default=ARTIFACTS / 'manual_refresh')
    args = parser.parse_args()
    print(run(args.source.resolve(), args.target.resolve(), args.manual_dir.resolve(), args.output.resolve()))
