"""Materialize exact public Git CSVs and bounded evidence without a full clone."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

from evidence_jsonl import arrival_record,decode_records
from github_snapshot_evidence import API, REPOSITORY, fetch, git_blob_sha
from import_evidence import change_log_records
from progress import atomic_json
from stage_cache import file_hash

HERE = Path(__file__).resolve().parent
OBS = re.compile(r'observation_(\d{8})\.jsonl')
CHANGES = re.compile(r'ticket_changes_(\d{8})(?:_(\d{3,}))?\.jsonl')


def days(first, last):
    if last < first:
        raise ValueError('Snapshot end date precedes evidence start')
    return [(first + timedelta(days=d)).strftime('%Y%m%d') for d in range((last-first).days+1)]


def dated_files(entries, pattern, first, last):
    required = dict.fromkeys(days(first, last), None)
    for name in sorted(entries):
        m = pattern.fullmatch(name)
        if m and m[1] in required:
            if required[m[1]] is None:
                required[m[1]] = []
            required[m[1]].append(name)
    missing = [d for d, names in required.items() if not names]
    if missing:
        raise ValueError(f'Missing dated evidence: {missing}')
    if pattern == CHANGES:
        for day, names in required.items():
            parts = sorted(int(CHANGES.fullmatch(n)[2]) for n in names if CHANGES.fullmatch(n)[2])
            if parts and parts != list(range(1, len(parts)+1)):
                raise ValueError(f'Non-contiguous change ledger segments on {day}: {parts}')
    return required


def tree_entries(clone, commit):
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('An exact full Git commit SHA is required')
    source = subprocess.check_output(['git', '-C', str(clone), 'remote', 'get-url', 'origin'],
                                     text=True).strip().removesuffix('.git')
    if source != f'https://github.com/{REPOSITORY}':
        raise ValueError('Use the isolated clone of the explicit source repository')
    raw = subprocess.check_output(['git', '-C', str(clone), 'ls-tree', '-z', f'{commit}:data'])
    entries = {}
    for line in raw.decode('utf-8').split('\0'):
        if not line:
            continue
        meta, name = line.split('\t', 1)
        mode, kind, sha = meta.split(' ')
        if kind == 'blob' and mode in {'100644', '100755'}:
            entries[name] = sha
    if not entries:
        raise ValueError('No data blobs in pinned Git tree')
    return entries


def api_tree_entries(commit, read=fetch):
    """Read only the pinned commit and its data tree; never follow response URLs."""
    def require_sha(value):
        if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{40}', value):
            raise ValueError('GitHub tree lookup requires exact full Git object SHAs')
        return value

    def tree(sha):
        payload = json.loads(read(f'{API}/git/trees/{require_sha(sha)}'))
        if payload.get('sha') != sha or payload.get('truncated') is not False:
            raise ValueError('Pinned GitHub tree differs or is incomplete')
        return payload['tree']

    record = json.loads(read(f'{API}/git/commits/{require_sha(commit)}'))
    if record.get('sha') != commit:
        raise ValueError('GitHub returned a different commit')
    roots = [node['sha'] for node in tree(record['tree']['sha'])
             if node['path'] == 'data' and node['type'] == 'tree' and node['mode'] == '040000']
    if len(roots) != 1:
        raise ValueError('Exactly one pinned data tree is required')
    entries = {}
    for node in tree(roots[0]):
        if node['type'] == 'blob' and node['mode'] in {'100644', '100755'}:
            name = node['path']
            if not name or Path(name).name != name or '/' in name or '\\' in name or name in entries:
                raise ValueError('Unexpected or duplicate filename in the pinned data tree')
            entries[name] = require_sha(node['sha'])
    if not entries:
        raise ValueError('No data blobs in pinned Git tree')
    return entries


def remote_reader(commit, entries):
    def read(name):
        if name not in entries or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Unknown pinned Git blob')
        url = f'https://raw.githubusercontent.com/{REPOSITORY}/{commit}/data/{quote(name, safe="")}'
        data = fetch(url)
        if git_blob_sha(data) != entries[name]:
            raise ValueError(f'Pinned Git blob hash mismatch: {name}')
        print(f'  verified {name}: {len(data):,} bytes', flush=True)
        return data
    return read


def publish(path, data):
    digest = hashlib.sha256(data).hexdigest()
    if path.exists():
        if file_hash(path) != digest:
            raise FileExistsError(f'Existing evidence differs: {path}')
        return digest
    temporary = path.with_suffix(path.suffix + '.partial')
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def master_blob_names(entries):
    master_names = sorted({n.removesuffix('.gz') for n in entries
                           if n.endswith(('_master.csv', '_master.csv.gz'))})
    if not master_names:
        raise ValueError('No master CSVs in this Git commit')
    return master_names


def master_bytes(name, entries, read):
    alternate = name + '.gz'
    if alternate not in entries:
        return read(name)
    data = gzip.decompress(read(alternate))
    if name in entries and read(name) != data:
        raise ValueError(f'Git has conflicting master formats: {name}')
    return data


def utc_history_origin(entries, read):
    # Use the original UTC provenance from the same pinned repository, not
    # the date of a trimmed download. This keeps earlier CSV rows correct.
    for name in sorted(n for n in entries if OBS.fullmatch(n)):
        data = read(name)
        stamps = [r['observed_at_utc'] for r in decode_records(data, name)
                  if r.get('observed_at_timezone') == 'UTC' and r.get('observed_at_utc')]
        if stamps:
            return min(stamps)
    raise ValueError('No UTC provenance in pinned Git observation logs')


def collect_snapshot(folder, commit, entries, read, first, last, workers):
    if (folder / 'snapshot_evidence.json').exists():
        raise FileExistsError('Snapshot already complete; use its existing manifest')
    observations = dated_files(entries, OBS, first, last)
    master_names=master_blob_names(entries)
    if {p.name for p in folder.glob('*_master.csv')} - set(master_names):
        raise ValueError('Output contains masters from another capture')
    folder.mkdir(parents=True, exist_ok=True)

    def get_master(name):
        return name, publish(folder / name, master_bytes(name,entries,read))

    def get_observation(name):
        data = read(name)
        starts = [r['observed_at_utc'] for r in decode_records(data, name)
                  if r.get('observed_at_timezone') == 'UTC' and r.get('observed_at_utc')]
        return name, publish(folder / name, data), min(starts) if starts else None

    history_mark = utc_history_origin(entries,read)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        csv_hashes = dict(executor.map(get_master, master_names))
        observations = [n for group in observations.values() for n in group]
        evidence = {name: digest for name, digest, _ in executor.map(get_observation, observations)}
    manifest = {'schema': 'git_snapshot_evidence_v1', 'repository': REPOSITORY, 'commit': commit,
                'csv_hashes': csv_hashes, 'evidence_hashes': evidence,
                'naive_observation_timezone': 'UTC', 'timezone_proven_from': history_mark,
                'observation_files_utc_days': [first.isoformat(), last.isoformat()],
                'arrival_scope': 'not_imported'}
    atomic_json(folder / 'snapshot_evidence.json', manifest)
    return manifest


def first_sightings_by_day(names, read):
    rows = []
    for name, blob in change_log_records(names, read):
        for record in decode_records(blob, name):
            if (item := arrival_record(record)) is not None:
                rows.append(item)
    return rows


def collect_arrivals(folder, commit, entries, read, first, last, workers):
    path = folder / 'snapshot_evidence.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['commit'] != commit or manifest['arrival_scope'] != 'not_imported':
        raise ValueError('Need a matching exact snapshot without published arrivals')
    for name, digest in {**manifest['csv_hashes'], **manifest['evidence_hashes']}.items():
        if file_hash(folder / name) != digest:
            raise ValueError(f'Existing snapshot data changed: {name}')
    obs_from, obs_to = map(date.fromisoformat, manifest['observation_files_utc_days'])
    if first < obs_from or last > obs_to:
        raise ValueError('Arrival days exceed the certified observation scope')
    groups = dated_files(entries, CHANGES, first, last)
    result = []
    # A worker holds at most one segment (plus any legacy prefix). Raw change
    # logs never go to disk. Weeks outside the requested range are not read.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = executor.map(lambda names: first_sightings_by_day(names, read), groups.values())
        for day, rows in zip(groups, tasks):
            print(f'  UTC {day}: {len(rows):,} first sightings retained', flush=True)
            result.extend(rows)
    if not result:
        raise ValueError('No first-sighting evidence: refusing to certify an empty outcome history')
    ledger = 'arrival_evidence.jsonl'
    data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in result).encode('utf-8')
    manifest['evidence_hashes'][ledger] = publish(folder / ledger, data)
    manifest['arrival_scope'] = {'from_utc_date': first.isoformat(), 'through_utc_date': last.isoformat(),
                                 'raw_blob_count': sum(map(len, groups.values())), 'rows': len(result)}
    atomic_json(path, manifest)
    return manifest


def run(args):
    output = args.output.resolve()
    if not output.is_relative_to(HERE / 'artifacts' / 'future_holdout_inputs'):
        raise ValueError('Use a new isolated future_holdout_inputs folder')
    entries = api_tree_entries(args.commit) if args.api_tree else tree_entries(args.clone, args.commit)
    reader = remote_reader(args.commit, entries)
    worker = collect_arrivals if args.arrivals_only else collect_snapshot
    report = worker(output, args.commit, entries, reader, args.first_day, args.last_day, args.workers)
    print(json.dumps({'output': str(output), 'commit': report['commit'],
                      'masters': len(report['csv_hashes']), 'evidence': len(report['evidence_hashes']),
                      'arrival_scope': report['arrival_scope']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--clone', type=Path)
    source.add_argument('--api-tree', action='store_true', help='Read pinned GitHub objects without mutating a clone')
    parser.add_argument('--commit', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--first-day', required=True, type=date.fromisoformat)
    parser.add_argument('--last-day', required=True, type=date.fromisoformat)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 9))
    parser.add_argument('--arrivals-only', action='store_true')
    run(parser.parse_args())
