"""Apply a saved ask-price candidate to an evidenced source snapshot only."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from ask_refresh import listing_features, load_manual, predict, snapshot_end
from provenance import digest, read_json, save_joblib, write_json
from snapshot_inputs import canonical_frame, load_raw


def predict_snapshot(model_dir, snapshot, bundle, *, retrospective=False):
    report_path = model_dir / 'report.json'
    report = read_json(report_path)
    candidate = model_dir / 'candidate.joblib'
    if (report['status'] != 'retrospective_candidate_not_promoted' or
            digest(candidate) != report['outputs']['candidate.joblib']):
        raise ValueError('Price candidate checksum does not match its report')
    for file, expected in report['contract']['code'].items():
        if digest(file) != expected:
            raise ValueError(f'Price inference dependency changed since fit: {file}')
    model = joblib.load(candidate)
    masters, metadata = load_manual(bundle)
    manual_version = metadata['contract']['new']
    if manual_version != model['manual_sha256']:
        raise ValueError('Use the same pinned manual bundle as the price candidate')
    proof = snapshot / 'snapshot_evidence.json'
    snapshot_hash = digest(proof)
    saved = canonical_frame(load_raw(snapshot))
    origin = snapshot_end(saved)
    capture = pd.Timestamp(metadata['feature_capture_jst']).tz_convert('Asia/Tokyo').tz_localize(None)
    if pd.isna(origin) or origin < pd.Timestamp(model['training_cutoff_jst']):
        raise ValueError('Candidate training knowledge is later than the source snapshot')
    if origin <= max(capture, pd.Timestamp(model['training_cutoff_jst'])) and not retrospective:
        raise ValueError('Prediction requires a source after the training and metadata capture times')
    x = listing_features(saved, origin, masters)
    if not x.logical_id.is_unique or x.empty:
        raise ValueError('No distinct, positive-priced active source rows')
    predicted = x[['logical_id', 'ticket_id', 'event_id', 'asof_ask', 'asof_quantity']].copy()
    predicted['candidate_sale_unit_price'] = predict(model, x)
    if digest(proof) != snapshot_hash:
        raise ValueError('Source snapshot evidence changed while forecasting')
    return predicted, {'scope': 'retrospective_smoke' if retrospective else 'source_only_candidate',
                       'origin_jst': str(origin), 'manual': manual_version, 'rows': len(predicted),
                       'training_cutoff_jst': model['training_cutoff_jst'], 'model_sha256': digest(candidate),
                       'source_evidence_sha256': snapshot_hash, 'recipe': model['name'],
                       'target': model['definition'], 'production_promotion': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('model-dir', 'snapshot', 'bundle', 'output'):
        parser.add_argument('--'+argument, type=Path, required=True)
    parser.add_argument('--retrospective-smoke', action='store_true',
                        help='Explicitly allow a snapshot before metadata capture; not for prospective evaluation')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    forecast, result = predict_snapshot(args.model_dir, args.snapshot, args.bundle,
                                        retrospective=args.retrospective_smoke)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'forecast.joblib'
    save_joblib(path, forecast)
    result['predictions_sha256'] = digest(path)
    write_json(args.output / 'report.json', result)
    print(result)
