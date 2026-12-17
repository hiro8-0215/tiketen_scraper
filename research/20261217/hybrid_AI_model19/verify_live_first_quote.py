"""Bounded live integration check of the isolated upstream collection candidate.

Run the real patched collection entry for explicitly known small public events
twice. A network allowance prevents event expansion, pagination, or detail
requests. Original inputs and remote state are never written. Keep only
aggregate results; destroy the isolated working directory after the check.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from alternative_endpoints import TERM_FIELDS, first_quote, local, variant
from demand_inventory_evidence import complete_polls, poll_clock
from evidence_jsonl import read_records
from github_snapshot_evidence import git_blob_sha
from verify_upstream_first_quote import COMMIT, PATCH, patch_candidate
from verify_upstream_transport_retry import PATCH as TRANSPORT_PATCH, build_combined

DEPENDENCIES=('collection_evidence.py','collection_content.py','ticket_change_log.py','public_ticket_cache.py')
MAX_EVENTS=3
RUNS=2

# Run in a new interpreter from the scratch directory to ensure imports are
# from the pinned collection, not the workspace's modules of the same name.
CHILD=r"""
import io
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import scraper

root=Path.cwd().resolve()
if Path(scraper.__file__).resolve() != root/'scraper.py' or Path(scraper.DATA_DIR).resolve() != root/'data':
    raise RuntimeError('The collection path is not the isolation folder')
plan=json.loads((root/'event_plan.json').read_text(encoding='utf-8'))
known={f'/events/{slug}' for events in plan.values() for slug in events}
scraper.get_events=lambda performer: list(plan[performer])
actual_open=urllib.request.urlopen
remaining=[3*len(known)]
live_pages=[]

def bounded(request, *args, **kwargs):
    url=urllib.parse.urlparse(request.full_url)
    if (url.scheme!='https' or url.netloc!='ticketen.jp'
            or url.path.rstrip('/') not in known|{'/api/tickets/all'}):
        raise RuntimeError('Outside the read-only public observation scope')
    if remaining[0] <= 0 or request.get_method()!='GET':
        raise RuntimeError('Bounded collection request budget exhausted')
    remaining[0]-=1
    is_api=url.path=='/api/tickets/all'
    if is_api and urllib.parse.parse_qs(url.query).get('offset') != ['0']:
        raise RuntimeError('Only one complete API page per small event is allowed')
    with actual_open(request, *args, **kwargs) as response:
        if urllib.parse.urlparse(response.geturl()).netloc!='ticketen.jp':
            raise RuntimeError('Unexpected redirected host')
        blob=response.read(2000001)
    if len(blob)>2000000:
        raise RuntimeError('Unexpected public payload size')
    if is_api:
        payload=json.loads(blob)
        if type(payload.get('hasMore')) is not bool or payload['hasMore'] or not isinstance(payload.get('tickets'),list):
            raise RuntimeError('Not a full one-page public inventory')
        if len(payload['tickets'])>125:
            raise RuntimeError('Not within the small event bound')
        live_pages.append(len(payload['tickets']))
    return io.BytesIO(blob)

urllib.request.urlopen=bounded
scraper.main()
print('LOCAL_CHECK_SUMMARY='+json.dumps({'public_requests':3*len(known)-remaining[0],'raw_rows_per_list_page':live_pages}))
"""


def plan_from_args(values):
    plan={}
    for v in values:
        if not re.fullmatch(r'[a-z0-9-]{1,128}:[a-z0-9-]{1,128}',v):
            raise ValueError('Use performer:event-slug with public lowercase slugs')
        performer,event=v.split(':')
        plan.setdefault(performer,[]).append(event)
    known=[e for rows in plan.values() for e in rows]
    if not 1<=len(known)<=MAX_EVENTS or len(set(known))!=len(known):
        raise ValueError('Choose one to three different small events')
    return plan


def read_isolated(folder):
    observations=[r for path in sorted(folder.glob('observation_*.jsonl')) for r in read_records(path)]
    paths=sorted(folder.glob('ticket_changes_*.jsonl'))
    ledger=[r for path in paths for r in read_records(path)]
    return observations,ledger


def require(condition,message):
    if not condition:
        raise ValueError(message)


def observation_round(events, observations, before_observations, ledger, before_ledger, previous):
    require(observations[:len(before_observations)]==before_observations,'Observation history not append-only')
    require(ledger[:len(before_ledger)]==before_ledger,'Change history not append-only')
    new_observations=observations[len(before_observations):]
    new_records=ledger[len(before_ledger):]
    valid_clocks=[poll_clock(r.get('observed_at_utc')) for r in new_observations]
    require(len(valid_clocks)==len(events) and all(pd.notna(t) for t in valid_clocks),
            'Expect a new independently dated poll per selected event')
    inventory,conflicts,reasons=complete_polls(new_observations,events,max(valid_clocks))
    require(not any(conflicts.values()) and all(len(i)==1 for i in inventory.values()),
            'Not all events have a valid full active inventory')
    witness={e:next(iter(p.items())) for e,p in inventory.items()}
    totals={e:Counter() for e in events}
    observed_codes={e:set() for e in events}
    for record in new_records:
        if not record.get('newly_observed_listing'):
            require('first_api_quote' not in record,'A repeat, old alias or terminal row gained first evidence')
            continue
        item=record['after']
        event=item['event_id']
        require(event in events,'Unrequested event')
        code=record['ticket_id']
        at,ids=witness[event]
        previous_at,previous_ids=previous.get(event,(None,set()))
        require(code not in observed_codes[event] and code not in previous_ids,'Duplicate first quote')
        if previous_at is not None:
            require(previous_at<at,'Polls have not advanced')
        when,first,verified=first_quote(record,event,at,ids)
        require(verified and when==at,'First observation quote is not bound to its full public poll')
        observed_codes[event].add(code)
        counts=totals[event]
        counts['verified_first_quotes']+=1
        terms,price=variant(first)
        for key,value in zip(TERM_FIELDS,terms):
            counts[key]+=int(value is not None)
        counts['public_unit_quote']+=int(price is not None and np.isfinite(price))
        counts['explicit_price_on_request']+=int(price is not None and price==float('inf'))
        counts['all_terms_with_public_quote']+=int(None not in terms and price is not None and np.isfinite(price))
    for e,(at,ids) in witness.items():
        old_at,old_ids=previous.get(e,(None,set()))
        require(old_at is None or old_at<at,'Expected a later window')
        if not previous:
            require(observed_codes[e]==ids,'Empty-start observations failed to save each active code')
        totals[e]['observed_active_codes']=len(ids)
        totals[e]['previous_code_intersection']=len(ids&old_ids)
        totals[e]['not_present_in_previous_poll']=len(ids-old_ids)
        totals[e]['new_codes_without_verified_first_quote']=len(ids-old_ids-observed_codes[e])
        require(totals[e]['new_codes_without_verified_first_quote']==0,
                'An active code new to the second poll lacks first evidence (possibly a proved alias)')
    return {
        'event_observed_at_jst':{e:local(a).isoformat() for e,(a,_) in witness.items()},
        'event_counts':{e:dict(s) for e,s in totals.items()},
        'new_change_rows':len(new_records),'inventory_rejections':reasons,
    },witness


def run(clone,plan,*,with_transport=False):
    patched=build_combined(clone) if with_transport else patch_candidate(clone)
    events={e for group in plan.values() for e in group}
    with TemporaryDirectory(prefix='model19_live_collection_candidate_') as directory:
        base=Path(directory).resolve()
        (base/'scraper.py').write_bytes(patched)
        data=base/'data'
        data.mkdir()
        for name in DEPENDENCIES:
            blob=subprocess.check_output(['git','-C',str(clone),'cat-file','blob',f'{COMMIT}:{name}'])
            (base/name).write_bytes(blob)
        (base/'event_plan.json').write_text(json.dumps(plan),encoding='utf-8')
        (data/'targets.json').write_text(json.dumps(list(plan)),encoding='utf-8')
        safe={k:v for k,v in os.environ.items() if k.casefold() in
              {'systemroot','windir','path','temp','tmp','comspec','systemdrive','userprofile'}}
        safe.update(SCRAPE_MODE='api',PUBLIC_STATUS_CHECK_LIMIT='0',
                    PUBLIC_STATUS_RUNTIME_MINUTES='0',PUBLIC_STATUS_BACKLOG_RUNTIME_MINUTES='0')
        recordings=[]
        old_obs,old_ledger,previous=[],[],{}
        for index in range(RUNS):
            proc=subprocess.run([sys.executable,'-B','-X','utf8','-c',CHILD],cwd=base,env=safe,
                                check=False,capture_output=True,encoding='utf-8',timeout=100)
            if proc.returncode!=0:
                # Expected environmental diagnostics are printed without any
                # per-ticket responses or records (the isolated data is deleted).
                raise RuntimeError(f'Isolated pass {index+1} failed: '+(proc.stderr or proc.stdout)[-3500:])
            header='LOCAL_CHECK_SUMMARY='
            stats=json.loads(next(l[len(header):] for l in proc.stdout.splitlines() if l.startswith(header)))
            stats['transport_retries']=proc.stdout.count('[INVENTORY RETRY]')
            obs,ledger=read_isolated(data)
            readback,previous=observation_round(events,obs,old_obs,ledger,old_ledger,previous)
            old_obs,old_ledger=obs,ledger
            recordings.append({'round':index+1,**stats,**readback})
    return {'status':'isolated_live_collection_first_quote_verified','source_commit':COMMIT,
            'patch_sha256':sha256(PATCH.read_bytes()).hexdigest(),'candidate_scraper_git_blob':git_blob_sha(patched),
            'transport_patch_sha256':sha256(TRANSPORT_PATCH.read_bytes()).hexdigest() if with_transport else None,
            'isolated_empty_start':True,'rounds':recordings,'raw_saved_outside_isolation':False,
            'label_or_outcome_window_created':False,'public_detail_state_requests':0,
            'scheduled_workflow_or_production_modified':False}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--isolated-git',type=Path,required=True)
    cli.add_argument('--event',action='append',required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--with-transport-retry',action='store_true')
    args=cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result=run(args.isolated_git,plan_from_args(args.event),with_transport=args.with_transport_retry)
    with args.output.open('x',encoding='utf-8') as output:
        print(json.dumps(result,indent=2),file=output)
    print(json.dumps(result,indent=2),flush=True)
