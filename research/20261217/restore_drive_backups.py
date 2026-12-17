"""Restore Drive CSV parts to verified original masters in a separate folder."""
import argparse
import csv
import shutil
from pathlib import Path

from drive_backup_parts import restore_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    try:
        # Keep exact evidence beside logical CSVs. Never replace different logs.
        evidence = [p for p in args.source_dir.iterdir() if p.is_file() and
                    (p.name.endswith('.jsonl') or p.name == 'snapshot_evidence.json')]
        for path in evidence:
            target = args.output_dir / path.name
            if target.exists() and target.read_bytes() != path.read_bytes():
                raise ValueError('Existing evidence differs; refusing overwrite: ' + path.name)
        paths = restore_directory(args.source_dir, args.output_dir)
        for path in evidence:
            target = args.output_dir / path.name
            if not target.exists():
                shutil.copy2(path, target)
    except (OSError, EOFError, ValueError, csv.Error) as error:
        parser.exit(1, f'Restore failed: {error}\n')
    for path in paths:
        print(f'Restored: {path.name}')


if __name__ == '__main__':
    main()
