"""Verify the optional collection transport patch offline on the pinned scraper."""
import argparse
import ast
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import urllib.error
import urllib.parse
import urllib.request

from verify_upstream_first_quote import COMMIT, HERE, git_blob_sha, patch_candidate

PATCH = HERE/'upstream_transport_retry.patch'


def build_combined(clone):
    with TemporaryDirectory(prefix='collection_transport_fixture_') as tmp:
        source=Path(tmp)/'scraper.py'
        source.write_bytes(patch_candidate(clone))
        subprocess.run(['git','apply','--check',str(PATCH)],cwd=tmp,check=True)
        subprocess.run(['git','apply',str(PATCH)],cwd=tmp,check=True)
        contents=source.read_bytes()
    compile(contents,'scraper.py','exec')
    return contents


def load_functions(contents):
    tree=ast.parse(contents)
    names={'ScrapeIntegrityError','read_public_inventory','fetch_html','fetch_all_tickets'}
    defined=[n for n in tree.body if (isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names)
             or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and
                 t.id in ('_INVENTORY_RECOVERY_LIMIT','_inventory_recoveries') for t in n.targets))]
    state={'json':json,'SCRAPE_START_TIME':0,'MAX_RUNTIME_SECONDS':90,
           'PUBLIC_DETAIL_DEADLINE':90}
    exec(compile(ast.Module(body=defined,type_ignores=[]),'transport_fixture','exec'),state)
    return state


def verify(contents):
    def exercise(call, responses, *, recoveries=0, now=1, expected_attempts=1, fails=False):
        state=load_functions(contents)
        queue=iter(responses)
        opening=[]
        pauses=[]
        def open_fixture(req,timeout):
            opening.append((req.full_url,timeout))
            response=next(queue)
            if isinstance(response,BaseException):
                raise response
            return io.BytesIO(response)
        # Replace urlopen in this fixture's namespace only.
        state.update(_inventory_recoveries=recoveries,
                     urllib=SimpleNamespace(error=urllib.error,parse=urllib.parse,
                         request=SimpleNamespace(Request=urllib.request.Request,urlopen=open_fixture)),
                     time=SimpleNamespace(monotonic=lambda:now,sleep=pauses.append))
        try:
            result=call(state)
        except state['ScrapeIntegrityError']:
            if not fails:
                raise
            result=None
        else:
            if fails:
                raise ValueError('Invalid response was accepted')
        if len(opening)!=expected_attempts or any(timeout!=15 for _,timeout in opening):
            raise ValueError(f'Unexpected request pattern: {opening}')
        return result,pauses,opening

    reset=urllib.error.URLError(ConnectionResetError(104,'fixture connection reset'))
    timeout=urllib.error.URLError(TimeoutError('fixture handshake timed out'))
    def html(s):
        return s['fetch_html']('https://ticketen.jp/events/fixture')
    def tickets(s):
        return s['fetch_all_tickets']('fixture-event')
    available=b'{"success":true,"tickets":[{"status":"active"}],"hasMore":false}'
    if exercise(html,[reset,b'fixture'],expected_attempts=2)[:2]!=('fixture',[2]):
        raise ValueError('A single transient HTML failure should recover')
    observed,pauses,attempts=exercise(tickets,[timeout,available],expected_attempts=2)
    if observed!=[{'status':'active'}] or pauses!=[2,1] or attempts[0]!=attempts[1]:
        raise ValueError('Retry must keep the same inventory request and preserve existing pacing')
    first=b'{"success":true,"tickets":[{"id":"first"}],"hasMore":true,"nextOffset":1}'
    second=b'{"success":true,"tickets":[{"id":"second"}],"hasMore":false}'
    observed,_,attempts=exercise(tickets,[first,reset,second],expected_attempts=3)
    if observed!=[{'id':'first'},{'id':'second'}] or attempts[1]!=attempts[2]:
        raise ValueError('Retry must not duplicate or omit a paginated batch')
    exercise(tickets,[reset,timeout],expected_attempts=2,fails=True)
    exercise(html,[reset],recoveries=4,fails=True)
    exercise(html,[reset],now=75,fails=True)
    exercise(tickets,[b'{"success":true,"tickets":[],"hasMore":"false"}'],fails=True)
    exercise(tickets,[b'garbled response'],fails=True)
    for code in (401,403,404,429,503):
        exercise(html,[urllib.error.HTTPError('https://ticketen.jp/events/fixture',code,
                                             'fixture',{},None)],fails=True)
    return {'connection_reset_html_recovers_once':True,'inventory_timeout_recovers_once':True,
            'same_page_no_duplicate_or_lost_rows':True,
            'repeated_failure_exhausted_budget_and_deadline_fail_closed':True,
            'http_access_limits_missing_responses_and_schema_errors_not_retried':True}


def run(clone):
    candidate=build_combined(clone)
    return {'source_commit':COMMIT,'candidate_git_blob':git_blob_sha(candidate),
            'tests':verify(candidate),'production_modified':False,
            'real_transport_recovery_proven':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-git',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result=run(args.isolated_git)
    with args.output.open('x',encoding='utf-8') as out:
        print(json.dumps(result,indent=2),file=out)
    print(json.dumps(result,indent=2))
