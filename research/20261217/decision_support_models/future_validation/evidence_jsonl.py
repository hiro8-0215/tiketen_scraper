"""Read physical JSONL records without splitting Unicode inside JSON strings."""
import io
import json
from pathlib import Path


def _records(lines, source):
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            # Keep malformed/truncated evidence fatal, with a useful location.
            raise json.JSONDecodeError(
                f'{source}: physical line {number}: {error.msg}',
                error.doc, error.pos) from error
        if not isinstance(record, dict):
            raise ValueError(f'{source}: physical line {number}: expected a JSON object')
        yield record


def read_records(path):
    path = Path(path)
    # JSONL uses LF (or CRLF); U+2028, U+2029 and U+0085 are valid text.
    with path.open(encoding='utf-8', newline='\n') as stream:
        yield from _records(stream, path)


def decode_records(data, source):
    with io.StringIO(data.decode('utf-8'), newline='\n') as stream:
        yield from _records(stream, source)


def arrival_record(record):
    if record.get('newly_observed_id') is not True or not record.get('observed_at_utc'):
        return None
    packed={k:record[k] for k in ('ticket_id','observed_at_utc','after')}
    if 'first_api_quote' in record:
        packed['first_api_quote']=record['first_api_quote']
    return packed
