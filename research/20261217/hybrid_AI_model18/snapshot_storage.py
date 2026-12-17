"""Read old CSV, verified Drive parts and Git gzip as the same logical snapshot.

Storage conversion never modifies the input or changes IDs, values or times.
Evidence must still be checked separately; decompression is not label provenance.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import tempfile

from drive_backup_parts import is_backup_metadata, restore_directory


def shared_code_paths():
    root = Path(__file__).resolve().parent
    return [root / 'snapshot_storage.py', root / 'drive_backup_parts.py',
            root / 'hybrid_AI_model15/data_loader.py']


def has_master_files(folder):
    folder = Path(folder)
    return any(folder.glob('*_master.csv')) or any(folder.glob('*_master.csv.gz'))


def storage_files(folder):
    """Physical dependency paths, including manifests and every numbered part."""
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and (
        p.name.endswith(('_master.csv', '_master.csv.gz'))
        or p.name in {'snapshot_evidence.json', 'arrival_evidence.jsonl'}
        or p.name.startswith(('observation_', 'ticket_changes_'))))


@contextmanager
def master_files(folder):
    """Yield canonical master paths; no copy for the ordinary legacy format."""
    folder = Path(folder)
    files = sorted(folder.glob('*_master.csv'))
    packed = any(is_backup_metadata(p.name) for p in files) or any(folder.glob('*_master.csv.gz'))
    if packed:
        with tempfile.TemporaryDirectory(prefix='ticket-snapshot-') as directory:
            yield restore_directory(folder, Path(directory))
    else:
        if not files:
            raise ValueError(f'No master CSVs or supported backups: {folder}')
        yield files


def canonical_hashes(folder):
    """SHA256 of uncompressed original bytes; unchanged by storage format."""
    with master_files(folder) as paths:
        result = {}
        for path in paths:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            result[path.name] = digest.hexdigest()
        return result


def exclude_observed_aliases(frame, *, cumulative=False):
    """Keep archived IDs on disk, but never use them as independent offers.

    In a union of snapshots, a code superseded by a later alias must also
    remove its older active copies. A later re-observation of the code as a
    real listing supersedes the old alias. Never join by text or price.
    """
    if "observation_state" not in frame:
        return frame
    import pandas as pd

    state = frame["observation_state"].fillna("")
    alias = state.eq("alias")
    keep = ~alias
    if cumulative and alias.any():
        stamp = pd.to_datetime(frame["last_observed_at"], errors="coerce")
        if "state_checked_at" in frame:
            stamp = stamp.where(~alias, pd.to_datetime(
                frame["state_checked_at"], errors="coerce").fillna(stamp))
        latest_alias = stamp[alias].groupby(
            [frame.loc[alias, "event_id"], frame.loc[alias, "ticket_id"]]).max()
        row_keys = pd.MultiIndex.from_frame(frame[["event_id", "ticket_id"]])
        superseded_at = pd.Series(latest_alias.reindex(row_keys).to_numpy(), index=frame.index)
        current = stamp
        if "state_checked_at" in frame:
            current = pd.to_datetime(frame["state_checked_at"], errors="coerce").fillna(stamp)
        keep &= superseded_at.isna() | current.gt(superseded_at)
    result = frame.loc[keep].copy()
    if "identity_first_observed_at" in result and "first_observed_at" in result:
        own = pd.to_datetime(result["first_observed_at"], errors="coerce")
        inherited = pd.to_datetime(result["identity_first_observed_at"], errors="coerce")
        earlier = inherited.notna() & own.notna() & inherited.lt(own)
        result.loc[earlier, "first_observed_at"] = inherited[earlier]
    return result
