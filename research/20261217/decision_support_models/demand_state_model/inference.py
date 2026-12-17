"""Predict competing state probabilities for listings active at an as-of time."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from config import ARTIFACT_DIR
from data_loader import load_tickets
from features import add_market_features
from modeling import aligned_probabilities, apply_temperature, enforce_monotonic_wide
from timeline import add_end_times
from calibration_bundle import load_bundle, apply_horizon, model_sha256
from probability_paths import PROJECTION_VERSION


def supported_horizons(payload):
    """Use real trained horizons; never fabricate 5d from an old model."""
    horizons = tuple(sorted(int(h) for h in payload['selected_features']))
    declared = tuple(sorted(int(h) for h in payload.get('supported_horizons', horizons)))
    if not horizons or declared != horizons:
        raise ValueError('Demand model horizon declaration is inconsistent')
    for h in horizons:
        if str(h) not in payload['models'] or str(h) not in payload['temperatures']:
            raise ValueError(f'Demand model is missing {h}d weights/calibration')
    return horizons


def predict(data_dir: Path | None = None, as_of: pd.Timestamp | None = None,
            calibration_path: Path | None = None, allow_diagnostic_calibration=False) -> pd.DataFrame:
    model_path = ARTIFACT_DIR / "demand_state.joblib"
    payload = joblib.load(model_path)
    horizons = supported_horizons(payload)
    bundle = (load_bundle(calibration_path, model_path, horizons, allow_diagnostic_calibration)
              if calibration_path else None)
    tickets = load_tickets(data_dir)
    tickets, cutoff = add_end_times(tickets)
    as_of = pd.Timestamp(as_of) if as_of is not None else cutoff
    active = tickets[
        tickets["first_observed_at"].le(as_of)
        & tickets["last_observed_at"].ge(as_of)
        & (tickets["outcome_at"].isna() | tickets["outcome_at"].gt(as_of))
        & (tickets["performance_at"].isna() | tickets["performance_at"].gt(as_of))
    ].copy()
    if 'observation_state' in tickets:
        active = tickets[tickets.status.eq('listing') & tickets.observation_state.eq('active')
            & tickets.first_observed_at.le(as_of)
            & tickets.last_observed_at.between(as_of-pd.Timedelta(hours=2), as_of)
            & (tickets.performance_at.isna() | tickets.performance_at.gt(as_of))].copy()
    if active.empty:
        raise ValueError(f"No active listings at {as_of}")
    active["landmark_at"] = as_of
    active["landmark_date"] = as_of.floor("D")
    active["days_since_listing"] = (as_of - active["first_observed_at"]).dt.total_seconds() / 86400
    active["days_until_event"] = (active["performance_at"] - as_of).dt.total_seconds() / 86400
    frame = add_market_features(active, tickets,
        snapshot_as_of=as_of if 'observation_state' in tickets else None)
    output_columns = [column for column in (
        "ticket_id", "event_id", "price", "fair_price",
        "market_price_median", "market_prior_sold_median",
    ) if column in frame]
    output = frame[output_columns].copy()
    output["as_of"] = as_of
    for horizon in horizons:
        selected = payload["selected_features"][str(horizon)]
        features = selected["numeric"] + selected["categorical"]
        raw = aligned_probabilities(payload["models"][str(horizon)], frame[features])
        calibrated = apply_temperature(raw, payload["temperatures"][str(horizon)])
        if bundle:
            calibrated = apply_horizon(calibrated, bundle['horizons'][str(horizon)])
        output[[f"p_active_{horizon}d", f"p_sold_{horizon}d", f"p_deleted_{horizon}d"]] = calibrated
    result = enforce_monotonic_wide(output, horizons)
    result.attrs['prediction_provenance'] = {
        'base_model_sha256': model_sha256(model_path), 'projection_version': PROJECTION_VERSION,
        'calibration_path': str(calibration_path.resolve()) if calibration_path else None,
        'calibration_sha256': model_sha256(calibration_path) if calibration_path else None,
        'calibration_status': bundle.get('status') if bundle else 'none',
        'base_model_training_executed': False}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--as-of")
    parser.add_argument("--output", type=Path, default=ARTIFACT_DIR / "latest_predictions.csv")
    parser.add_argument('--calibration', type=Path, help='Explicit same-model calibration bundle; never auto-enabled')
    parser.add_argument('--allow-diagnostic-calibration', action='store_true', help='Research use only; not independent-test approval')
    args = parser.parse_args()
    if args.allow_diagnostic_calibration and not args.calibration:
        parser.error('--allow-diagnostic-calibration requires --calibration')
    result = predict(args.data_dir, pd.Timestamp(args.as_of) if args.as_of else None,
                     args.calibration, args.allow_diagnostic_calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    args.output.with_suffix(args.output.suffix+'.provenance.json').write_text(
        json.dumps(result.attrs['prediction_provenance'],ensure_ascii=False,indent=2),encoding='utf-8')
    if args.allow_diagnostic_calibration:
        print('WARNING: explicitly enabled diagnostic calibration; not approved by an untouched final test')
    print(f"saved {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
