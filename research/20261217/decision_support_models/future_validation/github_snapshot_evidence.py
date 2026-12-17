"""Read an exact public Git snapshot without storing its multi-GB change ledger.

Network is used only by an explicit evidence/all launch. No git clone/fetch,
repository writes, model fitting, or credential discovery is performed.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from snapshot_storage import master_files, canonical_hashes
from prepare_snapshot_evidence import prepare
from run_retraining import check_target
from progress import atomic_json

REPOSITORY = 'hiro8-0215/tiketen_scraper'
API = 'https://api.github.com/repos/' + REPOSITORY


def fetch(url):
    """Bounded retries; keep a single blob in RAM, never a full Git pack."""
    request = Request(url, headers={'User-Agent': 'tiketen-snapshot-evidence',
                                   'Accept': 'application/vnd.github+json',
                                   'X-GitHub-Api-Version': '2026-03-10'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                data = io.BytesIO()
                count = 0
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    data.write(block)
                    count += len(block)
                    if count % (32 * 1024 * 1024) == 0:
                        print(f'  downloaded {count // (1024*1024)} MiB', flush=True)
                return data.getvalue()
        except HTTPError as error:
            if error.code in {403, 429}:
                raise ValueError('GitHub読取制限に達しました。時間を空けて証拠取込を再実行してください。') from error
            if error.code not in {500, 502, 503, 504} or attempt == 2:
                raise ValueError(f'GitHub読取失敗: HTTP {error.code}; 証拠は未完了です。') from error
        except (URLError, TimeoutError, ConnectionError) as error:
            if attempt == 2:
                raise ValueError('GitHubへの接続が完了しませんでした。接続確認後に再実行してください。') from error
        time.sleep(attempt + 1)


def git_blob_sha(data):
    digest = hashlib.sha1(b'blob ' + str(len(data)).encode('ascii') + b'\0')
    digest.update(data)
    return digest.hexdigest()


def local_blobs(source):
    result = {}
    with master_files(source) as paths:
        for path in paths:
            size = path.stat().st_size
            digest = hashlib.sha1(b'blob ' + str(size).encode('ascii') + b'\0')
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            result[path.name] = digest.hexdigest()
    return result


class GitHubReader:
    def __init__(self, commit, entries, get=fetch):
        if not re.fullmatch(r'[0-9a-f]{40}', commit):
            raise ValueError('固定した40桁のGit commitが必要です')
        self.commit, self.entries, self.get = commit, entries, get
        self.blobs_read = 0
        self.bytes_read = 0

    def __call__(self, *args):
        if args == ('rev-parse', self.commit):
            return (self.commit + '\n').encode('ascii')
        if args == ('ls-tree', '--name-only', self.commit + ':data'):
            return ('\n'.join(sorted(self.entries)) + '\n').encode('utf-8')
        if len(args) != 2 or args[0] != 'show' or not args[1].startswith(self.commit + ':data/'):
            raise ValueError('Unexpected remote Git read request')
        name = args[1].split(':data/', 1)[1]
        if name not in self.entries or '/' in name or '\\' in name:
            raise ValueError('Unexpected Git blob path')
        item = self.entries[name]
        data = self.get('https://raw.githubusercontent.com/' + REPOSITORY + '/' + self.commit + '/data/' + quote(name, safe=''))
        if len(data) != item['size'] or git_blob_sha(data) != item['sha']:
            raise ValueError('Git blob size/SHA mismatch: ' + name)
        self.blobs_read += 1
        self.bytes_read += len(data)
        return data


def tree(commit, get=fetch):
    value = json.loads(get(API + '/git/trees/' + commit + '?recursive=1'))
    if value.get('truncated'):
        raise ValueError('Git tree is truncated; refusing incomplete evidence')
    entries = {}
    for item in value.get('tree', []):
        path = item['path']
        if item['type'] == 'blob' and path.startswith('data/') and '/' not in path[5:]:
            if item.get('mode') not in {'100644', '100755'}:
                raise ValueError('Unsupported data blob mode')
            entries[path[5:]] = item
    return entries


def could_match(entries, expected):
    names = {name.removesuffix('.gz') for name in entries if name.endswith(('_master.csv', '_master.csv.gz'))}
    if names != set(expected):
        return False
    plain = [name for name in expected if name in entries]
    # Gzip identity is checked by the existing importer after decompression.
    # With all-gzip storage a caller must pin a ref, rather than guess a match.
    return bool(plain) and all(entries[name]['sha'] == expected[name] for name in plain)


def find_reader(source, day, ref=None, get=fetch, max_candidates=20):
    expected = local_blobs(source)
    if ref:
        value = json.loads(get(API + '/commits/' + quote(ref, safe='')))
        commit = value['sha']
        return GitHubReader(commit, tree(commit, get), get)
    start = datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone(timedelta(hours=9)))
    params = {'sha': 'main', 'path': 'data', 'since': (start-timedelta(days=1)).astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'until': (start+timedelta(days=1)).astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'per_page': 100}
    commits = json.loads(get(API + '/commits?' + urlencode(params)))
    if not isinstance(commits, list):
        raise ValueError('Unexpected GitHub commit response')
    for index, item in enumerate(commits[:max_candidates], 1):
        commit = item['sha']
        print(f'Git保存版の照合 {index}/{min(len(commits),max_candidates)}: {commit[:12]}', flush=True)
        entries = tree(commit, get)
        if could_match(entries, expected):
            return GitHubReader(commit, entries, get)
    raise ValueError('一致するGit保存版が検索範囲にありません。別版を混ぜず停止しました。'
                     '該当11/11保存コミットを --ref で明示して再実行してください。')


def prepare_remote(source, output, day, ref=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('原本は変更しません。別の隔離入力が必要です')
    # A completed exact copy is reusable, not a reason to scan the ledger again.
    if (output/'snapshot_evidence.json').exists():
        hashes, end = check_target(output)
        if hashes != canonical_hashes(source):
            raise ValueError('既存の隔離入力は今回のCSVと異なります。上書きしません')
        return {'status': 'reused', 'output': str(output), 'observation_cutoff_jst': str(end)}
    print('原本の全分割を検証し、同版Gitコミットを照合します。', flush=True)
    reader = find_reader(source, day, ref)
    print('固定commit: ' + reader.commit + '; 履歴はディスクに全展開しません。', flush=True)
    report = prepare(source, output, None, reader.commit, git_reader=reader)
    report.update(status='completed', repository=REPOSITORY,
                  verified_git_blobs=reader.blobs_read, downloaded_bytes=reader.bytes_read,
                  full_git_history_stored=False)
    atomic_json(output/'github_recovery_receipt.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--snapshot-date', required=True)
    parser.add_argument('--ref', help='Optional exact Git commit when automatic matching is insufficient')
    args = parser.parse_args()
    print(json.dumps(prepare_remote(args.source_dir, args.output_dir, args.snapshot_date, args.ref), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
