"""Prepare two review-only patches for the pinned collection source.

This tool has no workflow, push, GitHub write or production install facility.
It applies only to the preserved scraper implementation used for testing.
"""
import argparse
import ast
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from verify_upstream_first_quote import COMMIT, SCRAPER_BLOB, git_blob_sha, patch_candidate
from verify_upstream_transport_retry import build_combined


def package_variant(before, after, name):
    diff=''.join(unified_diff(before.decode().splitlines(keepends=True),
                              after.decode().splitlines(keepends=True),
                              fromfile='a/scraper.py',tofile='b/scraper.py'))
    payload=('diff --git a/scraper.py b/scraper.py\n'+diff).encode('utf-8')
    with TemporaryDirectory(prefix='verified_collection_diff_') as transient:
        work=Path(transient)
        original=work/'scraper.py'
        original.write_bytes(before)
        candidate=work/name
        candidate.write_bytes(payload)
        def apply(*flags):
            return subprocess.check_output(
                ['git','-c','core.autocrlf=false','-c','core.eol=lf',
                 'apply',*flags,str(candidate)],cwd=work)
        stats=apply('--numstat').decode().strip().splitlines()
        if len(stats)!=1 or stats[0].split('\t')[-1]!='scraper.py':
            raise ValueError('Expected only the scraper file in the patch')
        apply('--check')
        apply()
        if original.read_bytes()!=after:
            raise ValueError('Candidate differs after applying the packaged diff')
        apply('--reverse','--check')
        apply('--reverse')
        if original.read_bytes()!=before:
            raise ValueError('Reverse patch did not restore the exact input bytes')
    introduced,removed,_=stats[0].split('\t')
    if int(introduced)>120 or int(removed)>30:
        raise ValueError('Unexpectedly broad patch; inspect line endings and generated changes')
    return payload,{'file':name,'modified_repository_paths':['scraper.py'],
                    'insertions':int(introduced),'deletions':int(removed),
                    'sha256':sha256(payload).hexdigest(),'expected_git_blob':git_blob_sha(after),
                    'byte_exact_apply_and_reverse':True}


def package(clone, destination, current_blob):
    if current_blob!=SCRAPER_BLOB:
        raise ValueError('Reported main scraper blob differs from the verified source; rebuild and retest')
    evidence=patch_candidate(clone)
    combined=build_combined(clone)
    before=subprocess.check_output(['git','-C',str(clone),'cat-file','blob',f'{COMMIT}:scraper.py'])
    if git_blob_sha(before)!=SCRAPER_BLOB or b'\r\n' in before:
        raise ValueError('Unexpected bytes in the isolated comparison version')
    deliverables={}
    for mode,content,filename in (
            ('first_observation_only',evidence,'first_observation_only.patch'),
            ('first_observation_and_transport',combined,'first_observation_and_transport.patch')):
        # Applying the fixture under Windows can yield a CRLF worktree. The
        # upstream blob is LF; package only intended source changes, not EOLs.
        canonical=content.replace(b'\r\n',b'\n')
        if ast.dump(ast.parse(canonical))!=ast.dump(ast.parse(content)):
            raise ValueError('Line-ending normalization changed executable syntax')
        payload,proof=package_variant(before,canonical,filename)
        deliverables[mode]=(payload,{**proof,'tested_worktree_git_blob':git_blob_sha(content),
                                      'only_line_endings_normalized_from_tested_source':True})
    report={'status':'local_review_only_neither_variant_deployed','observed_main_scraper_blob':current_blob,
            'pinned_source_commit':COMMIT,'reported_main_blob_requires_recheck_before_any_deployment':True,
            'alternatives_not_incremental':True,'production_modified':False,
            'patches':{mode:proof for mode,(_,proof) in deliverables.items()}}
    destination.mkdir(parents=False,exist_ok=False)
    for payload,proof in deliverables.values():
        with (destination/proof['file']).open('xb') as stream:
            stream.write(payload)
    with (destination/'manifest.json').open('x',encoding='utf-8') as stream:
        print(json.dumps(report,indent=2),file=stream)
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--isolated-git',type=Path,required=True)
    cli.add_argument('--observed-main-scraper-blob',required=True)
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args()
    print(json.dumps(package(a.isolated_git,a.output,a.observed_main_scraper_blob),indent=2))
