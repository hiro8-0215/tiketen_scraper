"""Measure archived alternative-label sensitivity to when a snapshot was saved.

This diagnostic never replaces a sealed prediction origin. Git committer
times describe archived versions, not an independent proof of remote
publication or of when a prediction was computed.
"""
import argparse
import json
from pathlib import Path
import subprocess

import pandas as pd

from alternative_candidate import REQUIRED_CONDITIONS, source_features
from alternative_endpoints import from_verified_inputs
from endpoint_labels import WINDOWS, coverage_records, load_raw, local, proof
from registration import sha
from snapshot_inputs import canonical_frame

CLOCK_COLUMNS = ('state_checked_at', 'description_checked_at', 'content_checked_at')
REPOSITORY = 'https://github.com/hiro8-0215/tiketen_scraper'


def local_commit_clock(clone, commit):
    def git(*args):
        return subprocess.check_output(['git','-C',str(clone),*args],text=True).strip()
    if git('remote','get-url','origin').removesuffix('.git') != REPOSITORY:
        raise ValueError('Use the separate collection repository')
    identity, clock = git('show','--no-patch','--format=%H %cI',commit).split()
    result = pd.Timestamp(clock)
    if identity != commit or result.utcoffset() is None:
        raise ValueError('Expected the exact stored commit and its timezone')
    return result.tz_convert('Asia/Tokyo').tz_localize(None)


def summarize_source(features):
    no_fault = features.abstain_reason.eq('')
    delays_only = (features.abstain_reason.eq('content_not_known_by_origin')
                   & features[[f'{term}_known' for term in REQUIRED_CONDITIONS]].all(axis=1)
                   & features.public_ask_known)
    per_horizon = {}
    for h in WINDOWS:
        after = features.days_to_show.gt(h)
        per_horizon[str(h)] = {
            'source_rows':int(after.sum()),
            'all_terms_usable_before_outcomes':int((after & no_fault).sum()),
            'all_terms_present_but_clock_late':int((after & delays_only).sum()),
        }
    return {'active_source_rows':len(features),
            'rejection_counts':features.abstain_reason.mask(no_fault,'none').value_counts().to_dict(),
            'missing_terms_in_clock_eligible_rows':{
                key:int((~features[key]&features.abstain_reason.ne('content_not_known_by_origin')).sum())
                for key in [*(f'{term}_known' for term in REQUIRED_CONDITIONS),'public_ask_known']},
            'by_horizon':per_horizon}


def summarize_labels(labels, audit):
    return {str(h): {
        'known_negative':int(part.outcome.eq(0).sum()),
        'known_positive':int(part.outcome.eq(1).sum()),
        'unknown':int(part.outcome.eq(-1).sum()),
        'eligible_for_buy_proxy':int(part.prefix_certified_for_buy_proxy.sum()),
        'covered_events':audit['poll_covered_events'][str(h)],
        'top_level_reasons':audit['reasons'][str(h)],
    } for h in WINDOWS for part in [labels.loc[labels.horizon_days.eq(h)]]}


def evaluate(source,target,clone):
    source_path,source_sha,source_commit = proof(source)
    target_path,target_sha,target_commit = proof(target)
    saved = local_commit_clock(clone,source_commit)
    raw,final = load_raw(source),load_raw(target)
    polled,end = raw.last_observed_at.max(),final.last_observed_at.max()
    if not polled <= saved <= polled + pd.Timedelta(hours=2) or end <= saved:
        raise ValueError('Saved version outside the two-hour source freshness allowance or outcome archive')
    canonical = canonical_frame(raw)
    if any(raw[k].gt(saved).any() for k in CLOCK_COLUMNS):
        raise ValueError('Archived rows contain check timestamps after the recorded save clock')
    polls = coverage_records([target])
    checkpoint = json.loads(target_path.read_text(encoding='utf-8'))
    result = {}
    for name,origin in (('last_listing_observation',polled),('snapshot_git_commit',saved)):
        features = source_features(canonical,origin)
        if features.empty:
            raise ValueError('No fresh listing at the chosen documented clock')
        labels,audit = from_verified_inputs(raw,final,polls,target,checkpoint,origin,end,1,
                                            allow_partial_diagnostic=True)
        if labels.horizon_days.eq(1).sum() != len(features):
            raise ValueError('Archive feature and label risk sets differ')
        result[name] = {'origin_jst':local(origin).isoformat(),'source':summarize_source(features),
                        'labels':summarize_labels(labels,audit)}
        print(source.name,name,result[name]['source']['by_horizon']['7'],flush=True)
    if sha(source_path) != source_sha or sha(target_path) != target_sha:
        raise ValueError('Evidence changed during audit')
    return {'source_commit':source_commit,'target_commit':target_commit,
            'evidence_sha256':{'source':source_sha,'outcome':target_sha},
            'delay_to_recorded_commit_seconds':int((saved-polled).total_seconds()),
            'latest_recorded_outcome_jst':local(end).isoformat(),'comparison':result}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pair',type=Path,nargs=2,metavar=('SOURCE','TARGET'),action='append',required=True)
    cli.add_argument('--isolated-git',required=True,type=Path)
    cli.add_argument('--output',required=True,type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    reports = [evaluate(source,target,args.isolated_git) for source,target in args.pair]
    with args.output.open('x',encoding='utf-8') as out:
        json.dump({'scope':'archived_origin_timestamp_sensitivity_not_a_sealed_or_new_evaluation',
                   'reports':reports,'new_model_training':False,'production_modified':False},
                  out,ensure_ascii=False,indent=2,allow_nan=False)
