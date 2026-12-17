"""Evaluation-only copies: explicit alias identities and proven UTC observations.

No target values are used to construct source features. The two-snapshot
identity map is used only for outcome matching, never source feature creation.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from snapshot_storage import master_files

TIME_COLUMNS = ['first_observed_at', 'last_observed_at', 'sold_at',
                'identity_first_observed_at', 'state_checked_at',
                'absence_first_observed_at', 'description_checked_at', 'content_checked_at']


def load_raw(folder):
    with master_files(folder) as files:
        parts = [pd.read_csv(p, dtype=str).fillna('').assign(source_file=p.name) for p in files]
        logical_paths = {p.name: p for p in files}
        meta_path = Path(folder) / 'snapshot_evidence.json'
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if set(meta['csv_hashes']) != set(logical_paths):
                raise ValueError('Evidence CSV set differs from restored snapshot')
            for name, value in meta['csv_hashes'].items():
                if hashlib.sha256(logical_paths[name].read_bytes()).hexdigest() != value:
                    raise ValueError('Evidence/input changed after import: ' + name)
    meta_path = Path(folder) / 'snapshot_evidence.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        for name, value in meta['evidence_hashes'].items():
            if hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() != value:
                raise ValueError('Evidence/input changed after import: ' + name)
        if meta.get('naive_observation_timezone') != 'UTC':
            raise ValueError('Unsupported evidence timezone')
        history_mark = meta['timezone_proven_from']
        if not isinstance(history_mark,str) or not history_mark:
            raise ValueError('Missing verified UTC history clock')
    else:
        history_mark = None
    return normalize_frames(parts,logical_paths,history_mark)


def normalize_frames(parts,names,history_mark):
    if not parts:
        raise ValueError('No master files in snapshot')
    frame = pd.concat(parts,ignore_index=True)
    frame.attrs['master_filenames'] = sorted(names)
    start = None
    if history_mark is not None:
        at = pd.Timestamp(history_mark)
        if pd.isna(at) or at.utcoffset()!=pd.Timedelta(0):
            raise ValueError('Verified UTC history cutoff must carry a UTC offset')
        start = at.tz_localize(None).floor('s')
    for col in TIME_COLUMNS:
        if col not in frame:
            continue
        values = pd.to_datetime(frame[col], errors='coerce')
        # Imported legacy timestamps preceding proven UTC logging are retained
        # as legacy local times, not silently rewritten by nine hours.
        if start is not None:
            utc = values.ge(start)
            values.loc[utc] = values.loc[utc] + pd.Timedelta(hours=9)
        frame[col] = values
    return frame


def identity_map(frames):
    """Union only public alias evidence or the legacy event+creation key."""
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for f in frames:
        for r in f.to_dict('records'):
            key = str(r['event_id']) + '|ticket:' + str(r['ticket_id'])
            find(key)
            created = str(r.get('created_at_unix', '')).removesuffix('.0')
            if created and created != 'nan':
                union(key, str(r['event_id']) + '|created:' + created)
            if r.get('observation_state') == 'alias':
                canonical = r.get('canonical_ticket_id', '')
                if not canonical:
                    raise ValueError('Alias is missing its canonical ID: ' + key)
                union(key, str(r['event_id']) + '|ticket:' + canonical)
    return {key: find(key) for key in parent}


def canonical_frame(frame, identities=None):
    f = frame.copy()
    mapping = identities if identities is not None else identity_map([f])
    f['logical_id'] = [mapping[str(e) + '|ticket:' + str(t)]
                       for e, t in zip(f.event_id, f.ticket_id)]
    f['priority'] = f.status.map({'deleted': 0, 'listing': 1, 'sold': 2})
    # Keep the current physical row, not an alias with an inherited sold label.
    state = f.get('observation_state', pd.Series('', index=f.index))
    candidates = f[state.ne('alias')].copy()
    chosen = candidates.sort_values(['last_observed_at', 'priority', 'ticket_id'],
                                    na_position='first').drop_duplicates('logical_id', keep='last')
    original_first = chosen.first_observed_at.copy()
    first = f.first_observed_at
    if 'identity_first_observed_at' in f:
        first = pd.concat([first, f.identity_first_observed_at], axis=1).min(axis=1)
    earliest = first.groupby(f.logical_id).min()
    chosen['first_observed_at'] = chosen.logical_id.map(earliest)
    # A canonical code first seen after rotation is not a new physical listing.
    reliable = f.get('first_observed_source', pd.Series('', index=f.index)).eq('scrape_observed')
    first_reliable = f[reliable].groupby('logical_id').first_observed_at.min()
    same_first = chosen.logical_id.map(first_reliable).eq(chosen.first_observed_at)
    inherited_unproven = ~same_first & chosen.first_observed_at.ne(original_first)
    chosen.loc[inherited_unproven, 'first_observed_source'] = 'identity_origin_unknown'
    chosen.loc[same_first, 'first_observed_source'] = 'scrape_observed'
    return chosen.reset_index(drop=True)


def stage_readonly_evidence(source, destination):
    """Share immutable evidence bytes on one volume; copy across volumes.

    Evaluators only read these JSONLs. The runner hashes original inputs before
    and after execution, so any external mutation still invalidates the run.
    Do not link CSVs: normalization must remain isolated from saved snapshots.
    """
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_snapshot(folder, destination):
    """Stage source-local identity normalization for unchanged frozen loaders."""
    raw = load_raw(folder)
    f = canonical_frame(raw)
    destination.mkdir(parents=True, exist_ok=False)
    raw[[col for col in ['event_id', 'ticket_id', 'created_at_unix',
        'observation_state', 'canonical_ticket_id'] if col in raw]].to_csv(
            destination / 'identity_links.csv', index=False)
    for name in raw.attrs['master_filenames']:
        part = f[f.source_file.eq(name)].drop(columns=['logical_id', 'priority', 'source_file'])
        for col in TIME_COLUMNS:
            if col in part:
                part[col] = part[col].dt.strftime('%Y-%m-%d %H:%M:%S').fillna('')
        part.to_csv(destination / name, index=False, encoding='utf-8-sig')
    for path in Path(folder).glob('observation_*.jsonl'):
        stage_readonly_evidence(path, destination / path.name)
    if (Path(folder) / 'arrival_evidence.jsonl').exists():
        stage_readonly_evidence(Path(folder) / 'arrival_evidence.jsonl', destination / 'arrival_evidence.jsonl')
    (destination / 'normalized_snapshot.json').write_text(json.dumps({
        'source': str(folder), 'observation_timezone': 'Asia/Tokyo',
        'aliases_excluded': int(raw.get('observation_state', pd.Series(dtype=str)).eq('alias').sum()),
        'unique_rows': len(f), 'source_features_use_target': False}, indent=2), encoding='utf-8')
    return destination


def pair_identities(folders):
    frames = []
    for folder in folders:
        frames.append(load_raw(folder))
        links = Path(folder) / 'identity_links.csv'
        if links.exists():
            frames.append(pd.read_csv(links, dtype=str).fillna(''))
    return identity_map(frames)
