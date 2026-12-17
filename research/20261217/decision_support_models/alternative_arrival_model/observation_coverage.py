"""Event collection evidence, independent of other model folders."""
import json
import numpy as np
import pandas as pd


def load_coverage(folder):
    records=[]
    for path in folder.glob('observation_*.jsonl'):
        with path.open(encoding='utf-8', newline='\n') as stream:
            for number,line in enumerate(stream,1):
                if not line.strip():
                    continue
                try:
                    record=json.loads(line)
                except json.JSONDecodeError as error:
                    raise json.JSONDecodeError(f'{path}: physical line {number}: {error.msg}',
                        error.doc,error.pos) from error
                if not isinstance(record,dict):
                    raise ValueError(f'{path}: physical line {number}: expected a JSON object')
                records.append(record)
    return records


def observed_windows(records,event,moments,deadlines):
    def local_time(r):
        if r.get('observed_at_utc'):
            return pd.Timestamp(r['observed_at_utc']).tz_convert('Asia/Tokyo').tz_localize(None).floor('s')
        return pd.Timestamp(r['observed_at'])
    times=np.array(sorted(set(local_time(r).to_datetime64() for r in records
        if r.get('complete') is True and r.get('event_id')==event)),dtype='datetime64[ns]')
    valid=np.zeros(len(moments),dtype=bool)
    if len(times)<2: return valid
    gaps=np.r_[0,np.cumsum(np.diff(times)>np.timedelta64(2,'h'))]
    left=np.searchsorted(times,moments,side='right')-1
    right=np.searchsorted(times,deadlines,side='left')
    within=(left>=0)&(right<len(times))
    valid[within]=gaps[left[within]]==gaps[right[within]]
    return valid
