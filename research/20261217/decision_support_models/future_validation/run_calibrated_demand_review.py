"""Fit one fixed demand calibration on past OOF and replay a later diagnostic.

The diagnostic period has been used before and is not a blind acceptance test.
Base model, source snapshot, outcome labels and production configuration stay frozen.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, log_loss

from demand_refinement_worker import excluded_calibration_groups, fit_bundle, recover_raw_oof
from demand_refinement_metrics import ranking_at_fraction
from progress import Progress, atomic_json
from stage_cache import file_hash

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def run(training, review, output):
    model = training/'models/demand_state_model/demand_state.joblib'
    history = training/'prepared/demand_observed.joblib'
    normalized = training/'prepared/inputs/target'
    manuals = review/'manual_masters'
    prices = review/'fair_prices.csv'
    labels = review/'demand_endpoint_labels.csv'
    previous = review/'candidate/demand.csv'
    files = [model, history, prices, labels, previous, *manuals.glob('*.csv'),
             *normalized.glob('*_master.csv')]
    guards = {p: file_hash(p) for p in files}
    state = json.loads((training/'training_state.json').read_text(encoding='utf-8'))
    if state['stages']['demand']['outputs'].get(str(model)) != guards[model]:
        raise ValueError('Demand checkpoint differs from the completed training state')
    from snapshot_inputs import load_raw, canonical_frame, identity_map
    context = load_raw(normalized)
    context = canonical_frame(context, identity_map([context]))
    context = context[context.observation_state.eq('active')]
    output.mkdir(parents=True, exist_ok=False)
    progress = Progress(output/'progress.json')
    os.environ['DECISION_ARTIFACT_ROOT'] = str(training/'models')
    sys.path.insert(0, str(BASE/'demand_state_model'))
    import data_loader
    import inference
    from local_csv_review import inference_frame
    from probability_paths import PROJECTION_VERSION
    data_loader.MANUAL_DIR = manuals
    data_loader.FAIR_PRICE_CACHE = prices
    inference.load_tickets = lambda *a, **k: inference_frame(data_loader.load_tickets(*a, **k))
    try:
        payload = joblib.load(model)
        source_at = pd.Timestamp(payload['observation_cutoff'])
        historical = joblib.load(history)
        historical.attrs = {}
        excluded = excluded_calibration_groups(historical, context)
        raw, checkpoint_guards = recover_raw_oof(historical, payload, model.parent, progress)
        # The final training cutoff can equal the prediction origin. Calibration
        # uses only labels that have fully matured strictly before that instant.
        mature = raw.landmark_at + pd.to_timedelta(raw.horizon_days, unit='D') < source_at
        cutoff = source_at - pd.Timedelta(seconds=1)
        bundle, details, priors = fit_bundle(raw[mature], cutoff, model, excluded, source_at)
        atomic_json(output/'calibration_candidate.json', bundle)
        progress.phase('same-source baseline and calibrated inference')
        baseline = inference.predict(normalized, source_at)
        candidate = inference.predict(normalized, source_at,
                                     output/'calibration_candidate.json', True)
        report = {'status':'diagnostic_not_promoted', 'projection':PROJECTION_VERSION,
                  'model_sha256':guards[model], 'calibration':details,
                  'prediction_origin':str(source_at), 'test_labels_used_to_fit':False,
                  'scope':'Previously inspected 11/11, partial CSV endpoint outcomes only.',
                  'scores':{}}
        truth = pd.read_csv(labels, dtype={'ticket_id':str})
        old = pd.read_csv(previous, dtype={'ticket_id':str})
        for horizon in sorted(map(int, bundle['horizons'])):
            truth_h = truth[(truth.horizon_days == horizon) & truth.true_state.ge(0)]
            names = [f'p_{c}_{horizon}d' for c in ['active','sold','deleted']]
            common = set(truth_h.ticket_id) & set(old.ticket_id) & set(baseline.ticket_id) & set(candidate.ticket_id)
            if not common:
                raise ValueError(f'No common outcomes at {horizon}d')
            y = truth_h[truth_h.ticket_id.isin(common)].set_index('ticket_id').sort_index().true_state
            scores = {}
            for role, frame in [('archived_original',old),('corrected_inputs',baseline),('calibrated',candidate)]:
                p = frame.set_index('ticket_id').loc[y.index, names].to_numpy(float)
                scores[role] = {'log_loss':float(log_loss(y, p, labels=[0,1,2])),
                                'accuracy':float(accuracy_score(y, p.argmax(axis=1))),
                                'sold_ap':float(average_precision_score(y.eq(1), p[:,1])),
                                'sold_detected':int((y.eq(1).to_numpy() & (p.argmax(axis=1)==1)).sum())}
            scores['constant_prior_log_loss'] = float(log_loss(
                y, np.broadcast_to(priors[str(horizon)], (len(y),3)), labels=[0,1,2]))
            # Rank across the whole prediction population BEFORE looking at labels.
            for role, frame in [('corrected_inputs',baseline),('calibrated',candidate)]:
                rank = frame[['ticket_id','event_id','as_of',*names]].rename(
                    columns=dict(zip(['as_of',*names],['landmark_at','p_active','p_sold','p_deleted'])))
                rank['horizon_days'] = horizon
                rank['true_state'] = rank.ticket_id.map(y).fillna(-1).astype(int)
                rank['horizon_complete'] = True
                scores[role]['top_10_percent'] = ranking_at_fraction(rank,.10)
            report['scores'][str(horizon)] = dict(rows=len(y), sold=int(y.eq(1).sum()), **scores)
        for path, digest in {**guards, **{Path(p):d for p,d in checkpoint_guards.items()}}.items():
            if file_hash(path) != digest:
                raise ValueError('Input changed during diagnostic: '+str(path))
        baseline.to_csv(output/'baseline_predictions.csv', index=False)
        candidate.to_csv(output/'calibrated_predictions.csv', index=False)
        atomic_json(output/'report.json', report)
        progress.finish()
        print(json.dumps({h: {
            'rows': s['rows'],
            'log_loss': {k: s[k]['log_loss'] for k in ('archived_original','corrected_inputs','calibrated')},
            'constant_prior_log_loss': s['constant_prior_log_loss'],
            'top_10_percent_calibrated': s['calibrated']['top_10_percent'],
        } for h,s in report['scores'].items()}, indent=2), flush=True)
    except Exception as error:
        progress.fail(error)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training','review','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.training.resolve(), args.review.resolve(), args.output.resolve())
