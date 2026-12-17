"""Use a saved input snapshot, then independently join later outcome evidence."""
import argparse
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from observation import read_snapshot, snapshot_end, covered, coverage_records, arrival_records, observed_arrival_price
from snapshot_inputs import pair_identities
from alternative_labels import AlternativeLabels
from demand_observations import ActiveObservationIndex, label_with_active_evidence, LABEL_VERSION
from progress import Progress, atomic_json
from evaluation_scope import prediction_horizons, validate_prediction_time

BASE = Path(__file__).resolve().parents[1]


def prediction_scope(args, moment):
    if getattr(args, 'labels_only', False):
        if not args.export_frame:
            raise ValueError('--labels-only requires --export-frame')
        return None, ()
    from config import ARTIFACT_DIR
    payload = joblib.load(ARTIFACT_DIR / ('demand_state.joblib' if args.kind == 'demand' else 'alternative_arrival.joblib'))
    prediction_horizons(payload, getattr(args, 'horizons', None))
    # Joint reconciliation uses the same full set as deployed inference.
    # Asking to evaluate 1/3/5d must not change its 1d probabilities merely
    # because the 7d outcome is not mature yet. Predictions use source data
    # only; extra-horizon outcomes are never needed for reconciliation.
    horizons = prediction_horizons(payload)
    validate_prediction_time(payload['observation_cutoff'], moment,
                             getattr(args, 'allow_cutoff_origin', False))
    return payload, horizons


def project_and_select(frame, projector, requested=None):
    result = projector(frame)
    return result[result.horizon_days.isin(requested)].copy() if requested else result


def execute(args, progress):
    folder = BASE / (args.kind + ('_state_model' if args.kind == 'demand' else '_arrival_model'))
    sys.path.insert(0, str(folder))
    import data_loader
    if getattr(args, 'manual_dir', None):
        data_loader.MANUAL_DIR = args.manual_dir
    if args.kind == 'demand':
        data_loader.FAIR_PRICE_CACHE = args.prices
    from features import add_market_features
    from modeling import enforce_monotonic_horizons
    progress.phase(f'{args.kind}: load source and semantics')
    tickets = data_loader.load_tickets(args.source)
    # Snapshot evaluation does not call timeline expansion or consume loader
    # attrs. Evidence is read explicitly below; keep it out of pandas' per-row
    # metadata deepcopy path. No values/columns/model inputs are changed.
    tickets.attrs = {}
    progress.phase(f'{args.kind}: identity and outcome evidence')
    identities = pair_identities([args.source, args.target])
    raw = read_snapshot(args.source, identities)
    later = read_snapshot(args.target, identities).set_index('logical_id')
    moment = snapshot_end(raw)
    # Input preparation does not require trained decision weights or a
    # completed evaluation. Source features and mature label rules are shared.
    payload, horizons = prediction_scope(args, moment)
    # No fabricated daily landmarks. Include only listings confirmed in the
    # current acquisition window. Freshness is explicit and reported.
    fresh = moment - pd.Timedelta(hours=2)
    active = tickets[tickets.status.eq('listing') & tickets.last_observed_at.ge(fresh)
                     & (tickets.performance_at.isna() | tickets.performance_at.gt(moment))].copy()
    if 'observation_state' in active:
        active = active[active.observation_state.eq('active')].copy()
    active['landmark_at'] = moment
    active['days_since_listing'] = (moment-active.first_observed_at).dt.total_seconds()/86400
    active['days_until_event'] = (active.performance_at-moment).dt.total_seconds()/86400
    parts = []
    training_frame = pd.DataFrame()
    if not active.empty:
        progress.phase(f'{args.kind}: market features', len(active))
        frame = add_market_features(active, tickets, snapshot_as_of=moment, freshness_hours=2)
        training_frame = frame.copy()
        training_frame.attrs = {}
        if (frame.market_active_count <= 0).any():
            raise ValueError('Fresh source listings have an empty market inventory')
        print(f'[{args.kind}] current market inventory: median={frame.market_active_count.median():.0f}, '
              f'min={frame.market_active_count.min():.0f}; bounded 2h last-observation view', flush=True)
        progress.update(len(active), force=True)
        identifiers = raw.set_index('ticket_id').logical_id.to_dict()
        records = coverage_records([args.source, args.target])
        active_index = (ActiveObservationIndex(records, identities, cutoff=snapshot_end(later),
                                              wanted=set(identifiers.values()))
                        if args.kind == 'demand' else None)
        known = set(raw.logical_id)
        arrivals = later[~later.index.isin(known)].copy()
        if args.kind == 'alternative':
            progress.phase('alternative: load target and build candidate index')
            target_tickets = data_loader.load_tickets(args.target)
            target_tickets.attrs = {}
            candidate_ids = set(arrivals.ticket_id)
            candidates = target_tickets[target_tickets.ticket_id.isin(candidate_ids)].copy()
            first_sightings = arrival_records(args.target, identities)
            from config import MIN_SAVINGS_YEN, MIN_SAVINGS_PCT, SEMANTIC_COMPARABLE_FIELDS
            labeler = AlternativeLabels(candidates, arrivals, first_sightings, records, moment,
                ['quantity','ticket_type','name_type'] + list(SEMANTIC_COMPARABLE_FIELDS),
                MIN_SAVINGS_YEN, MIN_SAVINGS_PCT, progress)
            print(f'[alternative] source={len(frame):,}, new_candidates={len(candidates):,}, '
                  f'eligible_candidates={len(labeler.candidates):,}; all rows retained for evaluation', flush=True)
        for h in horizons:
            progress.phase(f'{args.kind} {h}d: frozen model prediction', len(frame))
            selected = payload['selected_features'][str(h)]
            x = frame[selected['numeric']+selected['categorical']]
            out = frame[[c for c in ['ticket_id','event_id','price','fair_price','market_price_median'] if c in frame]].copy()
            out['landmark_at'] = moment
            out['horizon_days'] = h
            out['fold'] = -1
            mature = snapshot_end(later) >= moment+pd.Timedelta(days=h)
            out['horizon_complete'] = mature
            if args.kind == 'demand':
                from modeling import aligned_probabilities, apply_temperature
                out[['p_active','p_sold','p_deleted']] = apply_temperature(aligned_probabilities(payload['models'][str(h)], x), payload['temperatures'][str(h)])
                progress.update(len(frame), force=True)
                progress.phase(f'demand {h}d: label matching', len(frame))
                labels = demand_labels(frame, identifiers, later, moment, h, progress, active_index)
                out['true_state'] = labels
                # Diagnostic evidence only. These outcome columns are added
                # AFTER prediction and are never passed to a model.
                out['exit_observed_at'] = [
                    str(later.loc[identifiers[row.ticket_id], 'sold_at']) if label == 1 else
                    str(later.loc[identifiers[row.ticket_id], 'last_observed_at']) if label == 2 else None
                    for (_, row), label in zip(frame.iterrows(), labels)]
                training_frame[f'state_{h}d'] = labels if mature else -1
            else:
                from modeling import predict_positive_probability, calibrate
                out['p_alternative'] = calibrate(payload['calibrators'][str(h)], predict_positive_probability(payload['models'][str(h)], x))
                progress.update(len(frame), force=True)
                # Candidate semantics come from the target snapshot; outcomes
                # never enter the source features. Unknown compatibility is
                # not treated as proven comparability in this strict evaluator.
                labels, savings = labeler.for_horizon(frame, h)
                out['true_alternative'] = labels
                out[f'potential_savings_{h}d'] = savings
                evidence = pd.DataFrame(labeler.opportunities[str(h)])
                for col in evidence:
                    out[col] = evidence[col].to_numpy()
                training_frame[f'alternative_{h}d'] = labels if mature else -1
                training_frame[f'potential_savings_{h}d'] = savings
            parts.append(out)
        if args.export_frame:
            # Older models have no 5d (and sometimes no 7d) weights. Export
            # evidence labels for refitting, but never fake their predictions.
            from config import HORIZONS_DAYS
            export_missing_labels(training_frame, args.kind, HORIZONS_DAYS, later,
                                  moment, identifiers,
                                  labeler if args.kind == 'alternative' else None, progress, active_index)
    progress.phase(f'{args.kind}: horizon projection and save')
    raw_result = pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
    if getattr(args, 'raw_output', None):
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)
        raw_result.to_csv(args.raw_output, index=False)
    result = project_and_select(raw_result, enforce_monotonic_horizons,
                                getattr(args, 'horizons', None)) if parts else pd.DataFrame()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary = args.output.with_suffix('.csv.tmp')
    try:
        result.to_csv(temporary,index=False)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    args.output.with_suffix('.audit.json').write_text(json.dumps({'source':str(args.source),'target':str(args.target),
        'prediction_time':str(moment),'freshness_hours':2,'fresh_tickets':len(active),'prediction_rows':len(result),
        'evaluation_horizons_days': list(getattr(args, 'horizons', None) or horizons),
        'demand_label_version': LABEL_VERSION if args.kind == 'demand' else None,
        'active_evidence_audit': active_index.audit if args.kind == 'demand' and not active.empty else {},
        'projection_horizons_days': list(horizons),
        'alternative_target':'first observed publicly priced comparable cheaper listing; proven price-on-request excluded, unknown price unresolved; explicit aliases excluded',
        'alternative_label_audit': labeler.audit if args.kind == 'alternative' and not active.empty else {},
        'manual_metadata':'current; historical versions unavailable; conditional retrospective evaluation'},indent=2),encoding='utf-8')
    if args.export_frame:
        training_frame.attrs = {'schema':'observed_cohort_v1', 'kind':args.kind,
            'demand_label_version': LABEL_VERSION if args.kind == 'demand' else None,
            'source_snapshot':str(args.source), 'target_snapshot':str(args.target),
            'observation_cutoff':str(snapshot_end(later)), 'snapshot_dir':str(args.source),
            'manual_metadata':'current; historical versions unavailable',
            'labels_fully_matured_only':True, 'no_daily_backfill':True}
        args.export_frame.parent.mkdir(parents=True, exist_ok=True)
        temporary_frame = args.export_frame.with_suffix('.joblib.tmp')
        try:
            joblib.dump(training_frame, temporary_frame)
            temporary_frame.replace(args.export_frame)
        finally:
            temporary_frame.unlink(missing_ok=True)
    progress.finish()


def demand_labels(frame, identifiers, later, moment, horizon, progress=None, active_index=None):
    """Evidence-only labels, independent of saved prediction model horizons."""
    values = []
    if progress:
        progress.phase(f'demand {horizon}d: export evidence labels', len(frame))
    for done, (_, row) in enumerate(frame.iterrows(), 1):
        key = identifiers.get(row.ticket_id)
        final = later.loc[key] if key in later.index else None
        label = label_with_active_evidence(row, final, moment, horizon, active_index, key)
        if pd.notna(row.performance_at) and row.performance_at <= moment + pd.Timedelta(days=horizon):
            label = -1
        values.append(label)
        if progress:
            progress.update(done)
    return values


def export_missing_labels(frame, kind, horizons, later, moment, identifiers,
                          labeler=None, progress=None, active_index=None):
    end = snapshot_end(later)
    for h in horizons:
        target = f'state_{h}d' if kind == 'demand' else f'alternative_{h}d'
        if target in frame:
            continue
        mature = end >= moment + pd.Timedelta(days=h)
        if kind == 'alternative':
            labels, savings = labeler.for_horizon(frame, h)
            frame[target] = labels if mature else -1
            frame[f'potential_savings_{h}d'] = savings
        else:
            frame[target] = demand_labels(frame, identifiers, later, moment, h, progress, active_index) if mature else -1
    return frame


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['demand','alternative'],required=True)
    for name in ['source','target','prices','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--export-frame', type=Path, help='Export source-only features and matured labels; never fits')
    p.add_argument('--labels-only', action='store_true', help='Prepare source features/labels without loading decision models')
    p.add_argument('--horizons', type=int, nargs='+', help='Evaluate only these trained horizons; export still retains all training labels')
    p.add_argument('--manual-dir', type=Path, help='Explicit frozen manual masters for diagnostic replay')
    p.add_argument('--raw-output', type=Path, help='Save pre-projection probabilities for same-input diagnostics; never fitting')
    p.add_argument('--allow-cutoff-origin', action='store_true', help='Exact-cutoff origin certified by the parent runner only')
    args = p.parse_args()
    progress = Progress(args.output.with_suffix('.progress.json'))
    try:
        execute(args, progress)
    except BaseException as error:
        progress.fail(error)
        raise
