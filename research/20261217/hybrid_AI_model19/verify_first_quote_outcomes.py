"""Replay a synthetic 7-day window through the pinned collector and labeler.

The child can only use synthetic API responses. All raw files live in a
temporary directory and only aggregate results are published.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from alternative_endpoints import buy_labels, from_verified_inputs
from endpoint_labels import outcome_tables
from capture_future_holdout import OBS, collect_arrivals, collect_snapshot
from evidence_jsonl import read_records
from github_snapshot_evidence import git_blob_sha
from snapshot_inputs import load_raw
from verify_live_first_quote import DEPENDENCIES, require
from verify_upstream_first_quote import COMMIT, patch_candidate
from verify_upstream_transport_retry import build_combined

CHILD = r"""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
from shutil import copytree
import urllib.error
import urllib.parse
from unittest.mock import patch
import scraper

root = Path.cwd().resolve()
if Path(scraper.__file__).resolve() != root / 'scraper.py' or Path(scraper.DATA_DIR).resolve() != root / 'data':
    raise RuntimeError('No worktree data may be used')

def ticket(key, identity, quantity, price, description='アリーナ席 同時入場', **extra):
    return dict(shareCode=key, createdAt=identity, pricePerTicket=price, quantity=quantity,
                eventId='fixture-public-event', eventDate='2027-01-31', eventStartTime='17:00',
                venue='fixture-hall', description=description, isPriceOnRequest=False,
                **({'status':'active'} | extra))

class Clock(datetime):
    current = datetime(2026, 12, 15, 0, 0, 0, 120000, tzinfo=timezone.utc)
    @classmethod
    def now(cls, tz=None):
        return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)

def event_rows(event_id, **unused):
    if event_id != 'fixture-public-event' or unused:
        raise ValueError('Unexpected inventory request')
    mark = Clock.current
    Clock.current += timedelta(seconds=1)
    sale = mark >= origin + timedelta(days=4)
    rows = [ticket('matched', '1796918400', 2, 20000, status='sold' if sale else 'active'),
            ticket('unmatched', '1796918401', 3, 20000),
            ticket('unknown', '1796918402', 1, 20000)]
    if mark >= origin + timedelta(hours=12):
        revised = mark >= origin + timedelta(hours=13)
        rows += [ticket('cheaper', '1797290003', 2, 30000 if revised else 17000),
                 ticket('first-seat-unknown', '1797290004', 1, 30000 if revised else 16000,
                        'アリーナ席 同時入場' if revised else '座席未定 同時入場')]
    # Proved code rotation of an existing physical listing, not another arrival.
    if mark >= origin + timedelta(hours=36):
        rows[1]['shareCode'] = 'unmatched-renamed'
    return rows

def offline(*args, **kwargs):
    raise AssertionError('Network use is forbidden in the synthetic replay')

origin = Clock.current
transport = os.environ.get('FIXTURE_TRANSPORT') == 'true'
permanent = os.environ.get('FIXTURE_PERMANENT_FAILURE') == 'true'
attempts = {}

def replay_url(req, timeout):
    route = urllib.parse.urlsplit(req.full_url)
    if route.scheme != 'https' or route.netloc != 'ticketen.jp' or req.get_method() != 'GET' or timeout != 15:
        raise AssertionError('Unexpected request in offline fixture')
    key = (hour, route.path)
    attempts[key] = attempts.get(key, 0) + 1
    if hour == 12 and attempts[key] == 1 and route.path in ('/events/fixture-concert', '/api/tickets/all'):
        raise urllib.error.URLError(ConnectionResetError(104, 'fixture reset'))
    if permanent and hour == 20 and route.path == '/api/tickets/all':
        raise urllib.error.URLError(TimeoutError('fixture timeout twice'))
    if route.path == '/performers/fixture':
        return io.BytesIO(b'<a href="/events/fixture-concert">event</a>')
    if route.path == '/events/fixture-concert':
        return io.BytesIO(b'{"event":{"id":"fixture-public-event","slug":"fixture-concert"}}')
    if route.path == '/api/tickets/all' and urllib.parse.parse_qs(route.query) == {
        'context':['event'], 'eventId':['fixture-public-event'], 'activeOnly':['0'],
        'limit':['1000'], 'offset':['0'],
    }:
        return io.BytesIO(json.dumps(dict(success=True,hasMore=False,
            tickets=event_rows('fixture-public-event'))).encode())
    raise AssertionError('Outside fixture endpoints')

with (patch('urllib.request.urlopen', replay_url if transport else offline),
      patch.object(scraper, 'sync_playwright', offline), patch.object(scraper.time, 'sleep', lambda _:None)):
    scraper.datetime = Clock
    if not transport:
        scraper.get_events = lambda _: ['fixture-concert']
        scraper.get_event_id_from_slug = lambda _: 'fixture-public-event'
        scraper.fetch_all_tickets = event_rows
    # Advance the writer clock while keeping the separately logged poll clock.
    native_save = scraper.save_master
    def save(*args, **kwargs):
        Clock.current += timedelta(seconds=7)
        return native_save(*args, **kwargs)
    scraper.save_master = save
    # Exercise the real numbered JSONL rotation with practical fixture sizes.
    append = scraper.append_changes
    scraper.append_changes = lambda *args: append(*args, max_bytes=12000)
    for hour in range(170):
        Clock.current = origin + timedelta(hours=hour)
        if transport:
            # A scheduled run normally gets a fresh Python process.
            scraper._inventory_recoveries = 0
        if permanent and hour == 21:
            Clock.current += timedelta(seconds=90)
        failure_poll = permanent and hour == 20
        previous = scraper.load_master('fixture') if failure_poll else None
        logs = io.StringIO()
        with redirect_stdout(logs):
            scraper.main()
        log = logs.getvalue()
        if failure_poll:
            if ('label-safe 0/1' not in log or '[INTEGRITY]' not in log
                    or previous != scraper.load_master('fixture')
                    or attempts[(hour,'/api/tickets/all')] != 2):
                raise ValueError('Exhausted retry must preserve all existing listing state')
        elif '[INTEGRITY]' in log or 'label-safe 1/1' not in log:
            raise ValueError(logs.getvalue()[-1500:])
        if transport and hour == 12 and (log.count('[INVENTORY RETRY]') != 2
                or attempts[(hour,'/events/fixture-concert')] != 2
                or attempts[(hour,'/api/tickets/all')] != 2):
            raise ValueError('Neither the event HTML nor inventory recovery was certified')
        if hour == 0:
            copytree(root / 'data', root / 'origin')
"""


def capture(folder, destination, *, omit=None):
    entries = {p.name:p for p in folder.iterdir() if p.is_file() and p.name != omit}
    def read(name):
        return entries[name].read_bytes()
    dates = sorted(datetime.strptime(match[1], '%Y%m%d').date() for name in entries
                   if (match := OBS.fullmatch(name)))
    collect_snapshot(destination, 'synthetic-fixture', entries, read, dates[0], dates[-1], workers=1)
    return collect_arrivals(destination, 'synthetic-fixture', entries, read, dates[0], dates[-1], workers=1)


def verify(base, *, permanent=False):
    captured = base / 'captured'
    capture(base / 'origin', base / 'captured_origin')
    metadata = capture(base / 'data', captured)
    empty_day = 'ticket_changes_20261217_001.jsonl'
    require((base / 'data' / empty_day).stat().st_size == 0, 'Expected a completed quiet-day part')
    try:
        capture(base / 'data', base / 'intentionally_incomplete', omit=empty_day)
    except ValueError as error:
        require(str(error) == "Missing dated evidence: ['20261217']",
                'Expected missing evidence rejection, not another failure: '+str(error))
    else:
        raise ValueError('A missing daily log was accepted as evidence of no change')
    initial, future = (load_raw(base / folder) for folder in ('captured_origin','captured'))
    polls = [r for file in sorted(captured.glob('observation_*.jsonl')) for r in read_records(file)]
    failed = [p for p in polls if p.get('api_fetch_complete') is not True]
    require(len(polls)==170 and len(failed)==int(permanent)
            and all(p.get('failure_reason')=='event_poll_failed' for p in failed),
            'Nonrecoverable response must be retained as failed evidence only')
    arrivals = list(read_records(captured / 'arrival_evidence.jsonl'))
    quotes = {row['ticket_id']:row for row in arrivals if 'first_api_quote' in row}
    require(len(quotes) == 5 and sum('first_api_quote' in r for r in arrivals) == 5,
            'Expected only five initial physical quotes, including across alias rotation')
    require('unmatched-renamed' not in quotes, 'Rotated code became a new physical arrival')
    first = quotes['cheaper']
    require(first['first_api_quote']['observed_at_utc'] < first['observed_at_utc'],
            'The fixture did not separate the observation and ledger write clocks')
    require(first['first_api_quote']['after']['price'] == 17000
            and future.loc[future.ticket_id.eq('cheaper'), 'price'].item() == '30000',
            'The original price did not survive a later update')
    require('座席未定' in quotes['first-seat-unknown']['first_api_quote']['after']['raw_description']
            and 'アリーナ' in future.loc[future.ticket_id.eq('first-seat-unknown'), 'raw_description'].item(),
            'The fixture did not preserve unknown initial seat provenance')
    require(any(p.name.endswith('_002.jsonl') for p in (base / 'data').glob('ticket_changes_*.jsonl')),
            'Numbered rotation not exercised')
    start = pd.Timestamp('2026-12-15 09:00:01')
    end = start + pd.Timedelta(days=7, hours=1)
    alt, audit = from_verified_inputs(initial,future,polls,captured,metadata,start,end,1)
    matrix = alt.pivot(index='ticket_id', columns='horizon_days', values='outcome')
    require(matrix.to_dict('index') == {
        'matched':{h:1 for h in (1,3,5,7)},
        'unmatched':{h:(-1 if permanent else 0) for h in (1,3,5,7)},
        'unknown':{h:-1 for h in (1,3,5,7)}}, 'Alternative labels are incorrect: '+str(matrix))
    require(alt.loc[alt.ticket_id.eq('matched'),'first_offer_savings'].eq(3000).all()
            and audit['verified_first_api_quote_records'] == 2, 'Missing or revised initial offer')
    _, demand, _ = outcome_tables(initial,future,polls,start,end,1)
    policy = buy_labels(demand.rename(columns={'outcome':'outcome_demand'}),
                        alt.rename(columns={'outcome':'outcome_alternative'}))
    first_policy = policy.loc[policy.ticket_id.eq('matched')].sort_values('horizon_days')
    require(first_policy.true_state.tolist() == [0,0,1,1], 'Expected observed sale from the five-day horizon')
    require(first_policy.first_offer_savings.tolist() == [3000.]*4
            and policy.loc[policy.ticket_id.eq('unknown'),'true_alternative'].eq(-1).all(),
            'Unverified first opportunities became purchase inputs')
    require(policy.loc[policy.ticket_id.eq('unmatched'),'true_alternative'].eq(-1 if permanent else 0).all(),
            'Unobserved intervals must not become negative purchase inputs')
    return {'fixture_polls':len(polls),'first_physical_quotes':len(quotes),
            'failed_fixture_polls':len(failed),
            'verified_arrivals_after_origin':audit['verified_first_api_quote_records'],
            'earliest_offer_savings_yen':3000,'alternative_outcome_at_each_horizon':
            {'verified_cheaper':1,'no_observed_match':-1 if permanent else 0,'missing_initial_seat':-1},
            'demand_sold_labels_by_1_3_5_7_days':first_policy.true_state.tolist(),
            'known_alternative_for_buy_proxy':int(policy.true_alternative.ge(0).sum()),
            'quiet_day_ingested_but_missing_day_rejected':True,
            'rotated_public_code_did_not_create_new_arrival':True}


def replay(clone,candidate, *, transport=False, permanent=False):
    with TemporaryDirectory(prefix='first_quote_outcome_fixture_') as work:
        base = Path(work)
        (base / 'scraper.py').write_bytes(candidate)
        data = base / 'data'
        data.mkdir()
        (data / 'targets.json').write_text('["fixture"]', encoding='utf-8')
        for name in DEPENDENCIES:
            (base / name).write_bytes(subprocess.check_output(
                ['git','-C',str(clone),'cat-file','blob',f'{COMMIT}:{name}']))
        env = {k:v for k,v in os.environ.items() if k.casefold() in
               {'systemroot','windir','path','temp','tmp','comspec','systemdrive','userprofile'}}
        env.update(SCRAPE_MODE='api', PUBLIC_STATUS_CHECK_LIMIT='0',
                   PUBLIC_STATUS_RUNTIME_MINUTES='0', PUBLIC_STATUS_BACKLOG_RUNTIME_MINUTES='0',
                   FIXTURE_TRANSPORT=str(transport).lower(),FIXTURE_PERMANENT_FAILURE=str(permanent).lower())
        subprocess.run([sys.executable,'-B','-X','utf8','-c',CHILD], cwd=base, env=env,
                       check=True, timeout=45)
        return verify(base,permanent=permanent)


def run(clone, *, transport=False):
    candidate = build_combined(clone) if transport else patch_candidate(clone)
    result = replay(clone,candidate,transport=transport)
    comparisons = {'recoverable':result, 'retry_exhausted':replay(clone,candidate,transport=True,permanent=True)
                   } if transport else result
    return {'scope':'synthetic_flow_not_live_performance','source_commit':COMMIT,
            'candidate_scraper_git_blob':git_blob_sha(candidate),'checks':comparisons,
            'tested_combined_transport_patch':transport,
            'raw_fixture_saved':False,'production_modified':False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-git', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--with-transport-retry', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.isolated_git,transport=args.with_transport_retry)
    with args.output.open('x', encoding='utf-8') as stream:
        print(json.dumps(report, indent=2), file=stream)
    print(json.dumps(report, indent=2))
