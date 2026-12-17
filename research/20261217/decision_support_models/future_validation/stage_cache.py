"""Reuse only completed, fingerprinted stages; never trust legacy/partial output."""
import hashlib
import json
from pathlib import Path
import shutil
from progress import atomic_json


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(stage, dependencies):
    return hashlib.sha256(json.dumps({'stage': stage, 'dependencies': dependencies},
                                    sort_keys=True).encode()).hexdigest()


class StageCache:
    def __init__(self, root):
        self.root = Path(root)

    def restore(self, key, outputs):
        folder = self.root/key
        marker = folder/'complete.json'
        if not marker.exists():
            return False
        try:
            record = json.loads(marker.read_text(encoding='utf-8'))
            names = [Path(p).name for p in outputs]
            if record.get('key') != key or set(record['outputs']) != set(names):
                return False
            if any(not (folder/name).is_file() or file_hash(folder/name) != value
                   for name, value in record['outputs'].items()):
                return False
        except (ValueError, KeyError, OSError):
            return False
        for path in map(Path, outputs):
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder/path.name, path)
        return True

    def store(self, key, outputs):
        outputs = list(map(Path, outputs))
        if not outputs or len({p.name for p in outputs}) != len(outputs):
            raise ValueError('Stage outputs must be non-empty and have distinct names')
        # Completion marker is written last. A stopped/failed stage has none.
        folder = self.root/key
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder/'complete.json'
        marker.unlink(missing_ok=True)
        hashes = {}
        for path in outputs:
            hashes[path.name] = file_hash(path)
            shutil.copy2(path, folder/path.name)
        atomic_json(marker, {'key': key, 'outputs': hashes})
