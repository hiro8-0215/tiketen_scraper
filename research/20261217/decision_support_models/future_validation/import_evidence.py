"""Attach Git observation evidence only after every supplied CSV matches that commit."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path
import subprocess
import shutil
import sys
import re
from evidence_jsonl import arrival_record,decode_records

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from snapshot_storage import master_files


def change_log_records(names, read):
    """Prefer numbered logs only after proving a stale legacy file is their prefix.

    Never concatenate both representations of the same daily history. Conflicts
    stop import before any evidence is published, rather than dropping records.
    """
    groups = {}
    for name in names:
        match = re.fullmatch(r'ticket_changes_(\d{8})(?:_(\d{3,}))?\.jsonl', name)
        if match:
            groups.setdefault(match[1], []).append((int(match[2] or 0), name))
    for _, items in sorted(groups.items()):
        items.sort()
        legacy = next((name for index, name in items if index == 0), None)
        numbered = [name for index, name in items if index > 0]
        if not numbered:
            yield legacy, read(legacy)
            continue
        old = read(legacy) if legacy else b''
        offset = 0
        for name in numbered:
            data = read(name)
            overlap = min(len(data), max(0, len(old) - offset))
            if data[:overlap] != old[offset:offset + overlap]:
                raise ValueError('Conflicting legacy and numbered change logs: ' + str(legacy))
            offset += len(data)
            yield name, data
        if len(old) > offset:
            raise ValueError('Numbered change logs are incomplete versus legacy: ' + str(legacy))


def import_evidence(clone, ref, folder, output=None, *, git_reader=None):
    with master_files(folder) as paths:
        return _import_evidence(clone, ref, folder, output, {p.name: p for p in paths}, git_reader=git_reader)


def _import_evidence(clone, ref, folder, output, local_files, *, git_reader=None):
    def git(*args):
        if git_reader is not None:
            return git_reader(*args)
        return subprocess.check_output(['git', '-C', str(clone), *args])
    commit = git('rev-parse', ref).decode().strip()
    names = git('ls-tree', '--name-only', commit + ':data').decode().splitlines()
    masters = sorted({n.removesuffix('.gz') for n in names if n.endswith(('_master.csv', '_master.csv.gz'))})
    supplied = sorted(local_files)
    if supplied != masters:
        raise ValueError('CSV file set differs from Git commit; evidence import refused')
    hashes = {}
    for name in masters:
        print('Verify CSV: ' + name, flush=True)
        compressed_name = name + '.gz'
        if compressed_name in names:
            remote = gzip.decompress(git('show', commit + ':data/' + compressed_name))
            if name in names and git('show', commit + ':data/' + name) != remote:
                raise ValueError('Git CSV and gzip representations differ: ' + name)
        else:
            remote = git('show', commit + ':data/' + name)
        expected = hashlib.sha256(remote).hexdigest()
        if hashlib.sha256(local_files[name].read_bytes()).hexdigest() != expected:
            raise ValueError('CSV differs from Git commit: ' + name)
        hashes[name] = expected
    destination = output or folder
    if output:
        for name in masters:
            path = output / name
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
                raise ValueError('Output CSV already differs: ' + name)
    evidence = {}
    timezone_starts = []
    # These logs certify coverage, not anonymous sold identities. Do not import
    # or manufacture anonymous sale labels from aggregate inventories.
    for name in names:
        if not (name.startswith('observation_') and name.endswith('.jsonl')):
            continue
        print('Read coverage: ' + name, flush=True)
        data = git('show', commit + ':data/' + name)
        for r in decode_records(data, commit + ':data/' + name):
            if r.get('observed_at_timezone') == 'UTC' and r.get('observed_at_utc'):
                timezone_starts.append(r['observed_at_utc'])
        path = destination / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError('Existing evidence differs; refusing overwrite: ' + name)
        evidence[name] = data
    arrivals = []
    # Keep only first-sighting records, not hundreds of MB of repeated text.
    # Their price/description is an independently dated observation. A later
    # snapshot's changed price must not be used as its original arrival price.
    for name, data in change_log_records(names, lambda n: git('show', commit + ':data/' + n)):
        print('Read first sightings: ' + name + f' (retained={len(arrivals):,})', flush=True)
        for r in decode_records(data, commit + ':data/' + name):
            if (item := arrival_record(r)) is not None:
                arrivals.append(item)
    if arrivals:
        evidence['arrival_evidence.jsonl'] = ('\n'.join(json.dumps(r, ensure_ascii=False)
            for r in arrivals) + '\n').encode('utf-8')
    for name, data in evidence.items():
        if (destination / name).exists() and (destination / name).read_bytes() != data:
            raise ValueError('Existing evidence differs; refusing overwrite: ' + name)
    if not timezone_starts:
        raise ValueError('No explicit UTC observation provenance in this commit')
    metadata = {'schema': 'git_snapshot_evidence_v1', 'commit': commit,
                'csv_hashes': hashes, 'evidence_hashes': {
                    name: hashlib.sha256(data).hexdigest() for name, data in evidence.items()},
                'naive_observation_timezone': 'UTC',
                'timezone_proven_from': min(timezone_starts)}
    manifest = destination / 'snapshot_evidence.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != metadata:
        raise ValueError('Existing provenance differs; refusing overwrite')
    destination.mkdir(parents=True, exist_ok=True)
    if output:
        for name in masters:
            if not (output / name).exists():
                shutil.copy2(local_files[name], output / name)
    for name, data in evidence.items():
        (destination / name).write_bytes(data)
    manifest.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return {'commit': commit, 'csv_files_verified': len(masters),
            'observation_logs_imported': sum(n.startswith('observation_') for n in evidence),
            'arrival_evidence_rows': len(arrivals), 'csv_modified': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clone', type=Path, required=True)
    p.add_argument('--ref', required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, help='Keep original folder/logs intact in a separate evidence copy')
    a = p.parse_args()
    print(json.dumps(import_evidence(a.clone, a.ref, a.data_dir, a.output_dir), indent=2))
