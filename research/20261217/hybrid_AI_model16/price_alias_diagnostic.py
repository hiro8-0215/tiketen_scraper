"""Compare frozen Model16 and one OOF-fitted global residual offset on later sales."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import ARTIFACT_DIR, TARGET
from data_loader import prepare_dataset
from incremental_evaluation import _logical_keys, _load_model_state, _sha256, BASELINE_ROWS, BASELINE_JSON
from inference import predict_payload
from modeling import metrics, fit_lgbm_full, make_tabular


def run(snapshot, output, earlier=None):
    evaluation, oof, model, path = _load_model_state()
    baseline = json.loads(BASELINE_JSON.read_text(encoding='utf-8'))
    if (baseline['model_sha256'] != _sha256(path)
            or baseline['oof_sha256'] != _sha256(ARTIFACT_DIR/'oof_predictions_model16.csv')
            or baseline['dataset_fingerprint'] != evaluation['dataset_fingerprint']):
        raise ValueError('Model16 baseline fingerprint mismatch')
    known = pd.read_csv(BASELINE_ROWS)
    frame = prepare_dataset(snapshot)
    frames = frame.loc[
        ~_logical_keys(frame).isin(known.logical_ticket_id)
        & ~frame.ticket_id.astype(str).isin(oof.ticket_id.astype(str))
        & frame.first_observed_at.gt(pd.Timestamp(baseline['training_cutoff']) + pd.Timedelta(hours=9))
    ].copy()
    if frames.empty:
        raise ValueError('No eligible price outcomes')
    offset = float(np.median(oof.true_price - oof.pred_primary))
    y = frames[TARGET].to_numpy(float)
    p = predict_payload(model, frames)
    adjusted = np.maximum(0, p + offset)
    report = dict(rows=len(y), snapshot=str(snapshot), global_offset_yen=offset,
                  original=metrics(y,p), adjusted=metrics(y,adjusted),
                  test_labels_used_to_fit=False, production_updated=False,
                  limitations=['Model13-clean sold-only observed display price, not paid amount.',
                               'Previously collected snapshot and current manual metadata.',
                               'Selection by observed sale and outcome price quantiles is conditional.'])
    if earlier:
        # Keep a dated training snapshot separate from the later outcome data.
        # For uncertain naive clocks, leave a nine-hour buffer on the test side.
        from data_loader import load_snapshot
        history = load_snapshot(earlier)
        cutoff = history.last_observed_at.max()
        train = prepare_dataset(earlier)
        eligible = (frames.first_observed_at.gt(cutoff + pd.Timedelta(hours=9))
                    & ~_logical_keys(frames).isin(_logical_keys(history))
                    & ~frames.ticket_id.isin(history.ticket_id))
        later = frames.loc[eligible].copy()
        train = train[~train.duplicate_group.isin(set(later.duplicate_group))].copy()
        if len(later) < 50 or len(train) < 1000:
            raise ValueError(f'Insufficient separated price cohort: train {len(train)}, later {len(later)}')
        numeric, categorical = model['numeric'], model['categorical']
        tuned = evaluation['final_tuned']['lgbm_log_mae']
        tabular = make_tabular(numeric,categorical)
        fit_x = tabular.fit_transform(train)
        validation_x = tabular.transform(later)
        regressor = fit_lgbm_full(fit_x, train[TARGET], 'lgbm_log_mae',
                                  tuned['params'], int(np.median(tuned['iterations'])))
        original = predict_payload(model, later)
        updated = np.maximum(0,np.expm1(regressor.booster_.predict(validation_x)))
        y_later = later[TARGET].to_numpy(float)
        report['separated_refit'] = dict(
            method='same Model16 log-LightGBM configuration, no tuning on test',
            earlier=str(earlier),cutoff_stored=str(cutoff),training_rows=len(train),
            test_rows=len(later), test_groups=int(later.duplicate_group.nunique()),
            original=metrics(y_later,original), refit=metrics(y_later,updated),
            frozen_offset=metrics(y_later,np.maximum(0,original+offset)))
    output.mkdir(parents=True, exist_ok=False)
    if earlier:
        import joblib
        joblib.dump(dict(preprocessor=tabular, model=regressor,
                         features={'numeric':numeric,'categorical':categorical},
                         training_cutoff=str(cutoff),status='diagnostic_not_promoted'),
                    output/'lgbm_price_candidate.joblib',compress=3)
        later[['ticket_id','event_id',TARGET]].assign(
            model16=original, refit=updated).to_csv(output/'paired_predictions.csv',index=False)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--earlier',type=Path)
    args=parser.parse_args()
    run(args.snapshot,args.output,args.earlier)
