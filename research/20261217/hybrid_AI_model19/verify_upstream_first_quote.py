"""Check the candidate patch on the pinned upstream scraper, in a temp directory.

The edited scraper is never imported or run, and the original bytes, remote
and working tree remain untouched. Only selected functions run against fixtures.
"""
import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import pandas as pd

from alternative_endpoints import first_quote, variant
from collection_evidence import EVIDENCE_COLUMNS
from github_snapshot_evidence import REPOSITORY, git_blob_sha
from registration import HERE

COMMIT='16fcbc8023253419fae3c7776f71028dccfe083d'
SCRAPER_BLOB='bd04ab468dd29f2d22c6130b1397e49fcbde7084'
PATCH=HERE/'upstream_first_quote.patch'


def patch_candidate(clone):
    def read_git(*args):
        return subprocess.check_output(['git','-C',str(clone),*args])
    if read_git('remote','get-url','origin').decode().strip().removesuffix('.git') != f'https://github.com/{REPOSITORY}':
        raise ValueError('Provide the isolated collection repository with the pinned upstream commit')
    upstream=read_git('cat-file','blob',f'{COMMIT}:scraper.py')
    if git_blob_sha(upstream)!=SCRAPER_BLOB:
        raise ValueError('Unexpected upstream scraper bytes')
    with TemporaryDirectory(prefix='model19_collection_patch_') as tmp:
        source=Path(tmp)/'scraper.py'
        source.write_bytes(upstream)
        subprocess.run(['git','apply','--check',str(PATCH)],cwd=tmp,check=True)
        subprocess.run(['git','apply',str(PATCH)],cwd=tmp,check=True)
        proposed=source.read_bytes()
    compile(proposed,'scraper.py','exec')
    return proposed


def function_fixtures(proposed):
    if not __debug__:
        raise RuntimeError('Run without -O so fixture assertions cannot be skipped')
    tree=ast.parse(proposed)
    names={'_sanitized_row','sanitize_unicode','capture_initial_api_terms','save_ticket_changes'}
    selected=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assignments=[node for node in tree.body if isinstance(node,ast.Assign) and
                 any(isinstance(t,ast.Name) and t.id=='_SURROGATE_RE' for t in node.targets)]
    records=[]
    def append_fixture(directory,day,batch):
        if directory!='isolated_fixture_no_io':
            raise ValueError('Fixture cannot write external data')
        records.extend(batch)
    namespace=dict(append_changes=append_fixture,EVIDENCE_COLUMNS=EVIDENCE_COLUMNS,
                   DATA_DIR='isolated_fixture_no_io',json=json,datetime=datetime,timezone=timezone,re=re)
    exec(compile(ast.Module(body=assignments+selected,type_ignores=[]),'scraper_fixture','exec'),namespace)
    capture,write=(namespace[k] for k in ('capture_initial_api_terms','save_ticket_changes'))
    utc='2026-12-05T05:03:11.121212+00:00'
    later='2026-12-05T05:05:10.000000+00:00'
    raw=dict(eventId='public-e',status='active',shareCode='a',pricePerTicket=17000,quantity=2,
             eventDate='2027-01-31',eventStartTime='17:00',venue='venue',
             description='アリーナ席 同時入場',seatType={'value':'アリーナ','isSpecified':True},
             isPriceOnRequest=False)
    initial=capture(raw,'e','public-e',utc)
    initial_with_bad_unicode=capture(dict(raw,description='bad \ud83c'),'e','public-e',utc)
    assert initial_with_bad_unicode['after']['raw_description']=='bad \ufffd'
    asked=capture(dict(raw,pricePerTicket=0,isPriceOnRequest=True),'e','public-e',utc)
    assert variant(asked['after'])[1]==float('inf')
    unknown_quote=capture(dict(raw,pricePerTicket=False),'e','public-e',utc)
    assert 'price' not in unknown_quote['after']
    origin_fields=dict(first_observed_at='2026-12-05 05:03:11',first_observed_source='scrape_observed',
                       identity_first_observed_at='2026-12-05 05:03:11',observation_state='active',
                       event_id='e',status='listing')
    later_row={**origin_fields,'price':30000,'raw_description':'details changed'}
    write('performer',{'existing':origin_fields},
          {'a':later_row,'existing':later_row,
           'old_alias':{**origin_fields,'first_observed_source':'public_alias_observed'},
           'wrong_event':{**origin_fields,'event_id':'event-other'}},
          '2026-12-05 05:05:10',later,first_api_quotes={k:initial for k in ('a','existing','old_alias','wrong_event')})
    by_code={r['ticket_id']:r for r in records}
    assert set(by_code)=={'a','existing','old_alias','wrong_event'}
    assert [code for code,r in by_code.items() if 'first_api_quote' in r]==['a']
    rec=by_code['a']
    rec=json.loads(json.dumps(rec,ensure_ascii=True,allow_nan=False))
    polled=pd.Timestamp('2026-12-05 14:03:11')
    _,fields,verified=first_quote(rec,'e',polled,{'a'})
    assert verified and variant(fields)==((2,'arena','accompany','at_performance',
                                           ('2027-01-31','17:00','venue')),17000.)
    assert rec['after']['price']==30000 and rec['first_api_quote']==initial
    assert not first_quote(rec,'e',polled+pd.Timedelta(seconds=1),{'a'})[-1]
    assert not first_quote(rec,'e',polled,{'different'})[-1]
    # Existing detail-refresh call sites may omit new evidence entirely.
    records.clear()
    write('performer',{}, {'a':later_row},'2026-12-05 05:05:10',later)
    assert 'first_api_quote' not in records[0]
    return {'first_public_quote_round_trip':True,'observed_clock_bound_to_poll':True,
            'later_changed_quote_not_substituted':True,'alias_wrong_event_and_existing_do_not_gain_quote':True,
            'boolean_not_misclassified_as_price':True,'unicode_and_explicit_on_request_preserved':True,
            'legacy_call_compatible':True}


def run(clone):
    proposed=patch_candidate(clone)
    return {'status':'upstream_patch_applies_and_fixtures_pass','source_commit':COMMIT,
            'upstream_scraper_git_blob':SCRAPER_BLOB,'patch_sha256':sha256(PATCH.read_bytes()).hexdigest(),
            'candidate_scraper_git_blob':git_blob_sha(proposed),'checks':function_fixtures(proposed),
            'scheduled_collection_executed':False,'remote_updated':False}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--isolated-git',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data=run(args.isolated_git)
    with args.output.open('x',encoding='utf-8') as handle:
        print(json.dumps(data,indent=2),file=handle)
    print(json.dumps(data,indent=2))
