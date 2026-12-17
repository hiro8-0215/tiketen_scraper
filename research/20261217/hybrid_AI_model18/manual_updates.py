"""Version current manual metadata without pretending it was known historically."""
import csv
import hashlib
import io
from pathlib import Path

from config import ROOT, MODEL_DIR
from provenance import read_json

MANUAL_KEYS = {
    '手動_data/master_tour.csv': ('event_id', 'venue'),
    '手動_data/master_venue.csv': ('venue',),
    '手動_data/master_artist.csv': ('artist_id',),
}


def capture_manual(manifest):
    result = {}
    for key in MANUAL_KEYS:
        if key not in manifest:
            continue
        raw = (ROOT / key).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest[key]:
            raise ValueError(f'Manual metadata changed while reading: {key}')
        result[key] = raw.decode('utf-8-sig')
    return result


def row_changes(old_text, new_text, keys):
    def indexed(text):
        reader = csv.DictReader(io.StringIO(text))
        if not set(keys) <= set(reader.fieldnames or []):
            raise ValueError(f'Missing manual key columns: {keys}')
        result, conflicts = {}, []
        for row in reader:
            key = tuple(row[k] for k in keys)
            if key in result and result[key] != row:
                conflicts.append({'key': list(key), 'selected_first_row': result[key], 'ignored_later_row': row})
            if key in result:
                continue
            result[key] = row
        return result, conflicts
    new, conflicts = indexed(new_text)
    ambiguity = {'conflicting_duplicate_rows': conflicts,
                 'duplicate_policy': 'first row, identical to the existing merge_masters loader'}
    if old_text is None:
        return {'classification': 'previous_rows_not_saved', 'current_rows': len(new), **ambiguity,
                'note': 'Old file hash exists but additions versus corrections cannot be reconstructed.'}
    old, _ = indexed(old_text)
    added, removed = new.keys()-old.keys(), old.keys()-new.keys()
    corrected = [k for k in new.keys() & old.keys() if new[k] != old[k]]
    return {'classification': 'compared_rows', **ambiguity, 'added': [new[k] for k in sorted(added)],
            'removed': [old[k] for k in sorted(removed)],
            'corrected': [{'before': old[k], 'after': new[k]} for k in sorted(corrected)]}


def manual_audit(contract, current):
    texts = capture_manual(current)
    old = contract['manifest']
    changes = {}
    for key in MANUAL_KEYS:
        if key in old and key not in current:
            raise ValueError(f'Manual metadata file was removed: {key}')
        if key in texts and old.get(key) != current[key]:
            changes[key] = {'training_sha256': old.get(key), 'evaluation_sha256': current[key],
                            **row_changes(contract.get('manual_snapshots', {}).get(key), texts[key], MANUAL_KEYS[key])}
    return {'policy': 'same_current_manual_metadata_for_both_models', 'changes': changes,
            'evaluation_manual_snapshots': texts,
            'historical_availability_verified': False,
            'interpretation': 'Retrospective evaluation with current manual metadata. Collection does not record when each manual fact became known; listing-time availability is not certified.'}


def compatible_code_change(key, before, after):
    """Only exact reviewed evaluator revisions may migrate an existing model."""
    path = MODEL_DIR / 'evaluation_compatibility.json'
    if not path.exists():
        return False
    pairs = read_json(path).get('code_migrations', {}).get(key, [])
    return any(p['before'] == before and p['after'] == after for p in pairs)
