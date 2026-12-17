"""Restore a Drive backup and attach exact-commit evidence in a separate copy."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from drive_backup_parts import BACKUP_MANIFEST, read_manifest, restore_directory
from snapshot_storage import canonical_hashes
from import_evidence import import_evidence
from run_retraining import check_target


def prepare(source, output, clone, ref, *, git_reader=None):
    source, output = source.resolve(), output.resolve()
    if source == output:
        raise ValueError('原本は変更しません。別の出力フォルダを指定してください')
    expected = canonical_hashes(source)
    if not expected:
        raise ValueError('Source has no master CSVs')
    present = {p.name for p in output.glob('*_master.csv')}
    if present - set(expected):
        raise ValueError('Output has CSVs from another snapshot; choose a clean directory')
    for name in present:
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected[name]:
            raise ValueError('Existing output CSV differs; refusing overwrite: ' + name)
    restore_directory(source, output)
    report = (import_evidence(clone, ref, output) if git_reader is None else
              import_evidence(clone, ref, output, git_reader=git_reader))
    _, end = check_target(output)
    report.update(output=str(output), observation_cutoff_jst=str(end),
                  training_executed=False, llm_executed=False, original_csv_modified=False)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('source-dir', 'output-dir', 'clone'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--ref', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output_dir, args.clone, args.ref),
                     ensure_ascii=False, indent=2), flush=True)
