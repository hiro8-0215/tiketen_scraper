"""Snapshot-scoped quality counts; retained historical errors are not its denominator."""
import argparse
import json
from pathlib import Path
import pandas as pd
from config import MAX_PARSE_ERROR_RATE, OUTPUT_FILE, SCHEMA_VERSION, SEMANTIC_FEATURES
from data_loader import load_descriptions


def quality_report(frame, hashes):
    hashes = set(hashes)
    required = {'text_hash', 'semantic_source', 'semantic_schema_version', *SEMANTIC_FEATURES}
    if not required.issubset(frame):
        raise ValueError('Semantic cache missing columns: ' + str(sorted(required-set(frame))))
    if frame.text_hash.duplicated().any() or not frame.semantic_schema_version.eq(SCHEMA_VERSION).all():
        raise ValueError('Semantic cache has duplicate hashes or mixed schema')
    selected = frame[frame.text_hash.isin(hashes)]
    errors = int(selected.semantic_source.eq('parse_error').sum())
    missing = len(hashes-set(selected.text_hash))
    rate = errors / max(len(hashes), 1)
    return {'unique_descriptions': len(hashes), 'covered_descriptions': len(selected),
            'missing_descriptions': missing, 'parse_errors': errors, 'parse_error_rate': rate,
            'max_parse_error_rate': MAX_PARSE_ERROR_RATE,
            'quality_gate_passed': missing == 0 and rate <= MAX_PARSE_ERROR_RATE}


def check(folder):
    descriptions, _ = load_descriptions(folder)
    cache = pd.read_csv(OUTPUT_FILE, dtype={'text_hash':str})
    report = quality_report(cache, descriptions.text_hash)
    return dict(snapshot=str(folder), **report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, action='append', required=True)
    a = p.parse_args()
    reports = [check(folder) for folder in a.data_dir]
    print(json.dumps(reports, ensure_ascii=False, indent=2), flush=True)
    if not all(r['quality_gate_passed'] for r in reports):
        raise SystemExit('Semantic quality gate failed; retry only unresolved parse-error rows (do not reset successes)')
