"""Reconstruct the *first observed* cheaper compatible offer, independently."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date
from itertools import product
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from endpoint_labels import WINDOWS, current_price, local
from demand_inventory_evidence import complete_polls
from evidence_jsonl import read_records
from holdout_endpoint_audit import fresh_active
from observation import price_on_request
from snapshot_inputs import canonical_frame, identity_map

MIN_YEN, MIN_FRACTION = 2000, .05
GAP = pd.Timedelta(hours=2)
MAX_LOG_LAG = pd.Timedelta(minutes=2)
# If a complete poll replaces most of both rosters while size stays nearly
# stable, a previously unseen public code alone does not establish a new offer.
# This is a censoring diagnostic, not an alias match or a sale label.
MIN_BALANCED_REPLACEMENTS = 10
MIN_REPLACED_SHARE = .50
MAX_ROSTER_SIZE_CHANGE = .10
TERM_FIELDS = ('quantity','seat_tier','handover_channel','handover_timing','performance')
COMPARISON_TERMS = {'strict':(0,1,2,3,4), 'public_show':(0,4), 'public_event_series':(0,)}
SEAT = {'arena':r'アリーナ', 'stand':r'スタンド', 'balcony':r'バルコニー',
        'A':r'(?<![A-Z0-9])A席', 'B':r'(?<![A-Z0-9])B席',
        'S':r'(?<![A-Z0-9])S席', 'SS':r'(?<![A-Z0-9])SS席',
        'standing':r'立見|立ち見', 'restricted':r'見切れ|機材開放|制作開放|注釈[付付]?[き]?',
        'reserved':r'指定席|座席指定', 'unreserved':r'自由席'}
CHANNEL = {'accompany':r'同行|同時入場', 'account':r'ログイン(?:情報|ID)|アカウント共有',
           'qr':r'QR(?:コード|共有|分配|毎|ごと)',
           'transfer':r'分配URL|分配リンク|ぴあ.{0,8}分配|電子チケット.{0,4}分配',
           'mail':r'郵送|レターパック|レタパ', 'hand':r'手渡[し]?',
           'pickup':r'発券番号|払込票番号|引換番号'}
TIMING = {'same_day':r'当日', 'previous_day':r'前日|1日前',
          'immediate':r'即時|即日|すぐ',
          'after_payment':r'(?:入金|購入)(?:確認)?後'}
RISK = r'ランダム配布|番号下[0-9]+桁|[0-9]+番手|すり替え'
STRICT_CHANNEL = {**CHANNEL,'accompany':r'同行(?!者)|同時入場|一緒に入場'}
# These are public delivery commitments. A nearby day mentioned for payment,
# identity registration or review is not a handover date.
TIMED_ACTIONS = {
    'mail':r'(?:郵送|発送|投函|レターパックで発送)',
    'hand':r'(?:手渡し?|受け渡し|お渡し)',
    'qr':r'(?:QRコード(?:を)?(?:分配|共有|送付)|QR(?:を)?(?:分配|共有|送付))',
    'transfer':r'(?:(?:チケット|分配リンク|分配URL)(?:を)?(?:分配|送付)|分配|送付)',
    'account':r'(?:ログイン情報(?:を)?(?:送付|共有)|アカウント(?:を)?共有)',
    'pickup':r'(?:(?:払込票番号|発券番号|引換番号)(?:を)?(?:送付|共有))',
}
PENDING_SEAT = r'(?:座席|席種|席)(?:は|が)?(?:未定|不明|未確定|未発表|未表示|非公開)|(?:アリーナ|スタンド|指定席|立見)(?:希望|予想|かも|とは限)'


def normalized(value):
    return unicodedata.normalize('NFKC', str(value or '')).strip()


def seat_text(value):
    if isinstance(value, str) and value.lstrip().startswith('{'):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return ''
    if isinstance(value, dict):
        value = value.get('value','') if value.get('isSpecified') is True else ''
    return normalized(value)


def marker(patterns, text):
    hits = {k for k, pat in patterns.items() if re.search(pat, text, flags=re.I)}
    if len(hits)>1:
        return None
    return next(iter(hits), None)


def performance(fields):
    """The crawler event ID can cover an entire tour, not a performance."""
    day=normalized(fields.get('perf_date'))
    time=normalized(fields.get('perf_time'))
    venue=' '.join(normalized(fields.get('venue')).casefold().split())
    ymd=re.fullmatch(r'(\d{4})[-/](\d{1,2})[-/](\d{1,2})',day)
    clock=re.fullmatch(r'(\d{1,2}):(\d{2})(?::00)?',time)
    if not (ymd and clock and venue) or not (0<=int(clock[1])<24 and 0<=int(clock[2])<60):
        return None
    try:
        calendar=date(*map(int,ymd.groups())).isoformat()
    except ValueError:
        return None
    return calendar,f'{int(clock[1]):02d}:{int(clock[2]):02d}',venue


def confirmed_timing(method, delivery, text):
    if method=='accompany':
        return 'at_performance'
    action=TIMED_ACTIONS.get(method)
    if action is None:
        return None
    # Keep "by N days before" separate from "on N days before". Postal
    # wording is an advertised dispatch condition, not delivery confirmation.
    event=r'(?:公演(?:日)?(?:の)?\s*)'
    prefix=event+'?' if method=='hand' else event
    explicit={'at_performance':prefix+r'当日','previous_day':prefix+r'(?:前日|1日前)',
              'immediate':r'(?:即時|即日|すぐ)','after_payment':r'(?:入金|購入)(?:確認)?後'}
    hits=set()
    for fragment in (delivery,text):
        if re.search(r'(?:当日|前日|[0-9]+日前|即日)\s*(?:か|または|又は|もしくは|[・/〜~])\s*'
                     r'(?:当日|前日|[0-9]+日前|即日)',fragment):
            return None
        for when,pattern in explicit.items():
            # The simple 当日/前日 form is usable for public handover;
            # a postal/electronic timing must tie it to the event explicitly.
            if re.search(pattern+r'\s*(?:に|は|で|より)?\s*(?:直接)?'+action,fragment,flags=re.I):
                hits.add(when)
        ranges = re.finditer(
            r'公演(?:日)?(?:の)?\s*(\d{1,2})\s*日前\s*(までに|まで|に)\s*'+action,fragment,flags=re.I)
        for m in ranges:
            n=int(m[1])
            if 1<=n<=30 and not (n==1 and m[2]=='に'):
                hits.add(f'{"by" if m[2].startswith("まで") else "on"}_event_minus_{n}')
    return next(iter(hits)) if len(hits)==1 else None


def qualified(fields, *, strict_timing=True):
    """Unknown and multi-option descriptions are not exact matches."""
    text = normalized(fields.get('raw_description'))
    delivery = normalized(fields.get('delivery_method'))
    seat = marker(SEAT, seat_text(fields.get('seat_type'))+' '+text)
    channel = marker(STRICT_CHANNEL if strict_timing else CHANNEL, delivery+' '+text)
    timing = (confirmed_timing(channel,delivery,text) if strict_timing else
              'at_performance' if channel=='accompany' else marker(TIMING, delivery+' '+text))
    number = pd.to_numeric(fields.get('quantity'), errors='coerce')
    quantity = int(number) if pd.notna(number) and np.isfinite(number) and number>=1 and number%1==0 else None
    # A negated option or wording about random allocation/rank can conflict with
    # the literal marker. Treat the comparative fields as unknown, not equal.
    negative=r'(?:同行|入場|手渡し|郵送|QR|ログイン|立ち?見|指定席)(?:は|が|の)?(?:不可|なし|ではない|できません)'
    if re.search(RISK+'|'+negative, delivery+' '+text):
        seat = channel = timing = None
    if strict_timing and re.search(PENDING_SEAT, seat_text(fields.get('seat_type'))+' '+text):
        seat=None
    return quantity, seat, channel, timing, performance(fields)


def stamp(value):
    if not value:
        return pd.NaT
    parsed = pd.Timestamp(value)
    return (parsed.tz_localize('UTC') if parsed.tzinfo is None else parsed).tz_convert(
        'Asia/Tokyo').tz_localize(None).floor('s')


def date_scope(metadata, start, latest):
    scope=metadata.get('arrival_scope')
    if not isinstance(scope,dict) or 'arrival_evidence.jsonl' not in metadata.get('evidence_hashes',{}):
        return False
    return (date.fromisoformat(scope['from_utc_date']) <= local(start).tz_convert('UTC').date()
            and date.fromisoformat(scope['through_utc_date']) >= local(latest).tz_convert('UTC').date())


def bound_poll(times, start, deadline, conflicts=()):
    left=bisect_right(times,start)-1
    right=bisect_left(times,deadline)
    return bool(left>=0 and right<len(times)
                and not any(times[left] <= at <= times[right] for at in conflicts)
                and all(times[j+1]-times[j] <= GAP for j in range(left,right)))


def unresolved_code_turnover(inventories, conflicts, physical, start, latest):
    """Identify first-seen physical keys in rapid, balanced inventory swaps.

    Only proved aliases are collapsed. An unresolved code from such a poll
    remains a possible comparable arrival, including when its quote is known.
    Nothing here declares that two listings are the same or that an old one
    sold. Do not quarantine entire tours or alter independent later arrivals.
    """
    uncertain, affected = set(), []
    for event, polls in inventories.items():
        previous_at, previous, witnessed = None, set(), set()
        disputed=sorted(conflicts[event])
        for at,tickets in sorted(polls.items()):
            if at>latest:
                break
            current={physical(event,t) for t in tickets}
            if previous_at is not None and start<at and at-previous_at<=GAP and current and previous:
                at_conflict=bisect_right(disputed,previous_at)
                if at_conflict==len(disputed) or disputed[at_conflict]>at:
                    removed, added = previous-current, current-previous
                    balanced=(abs(len(current)-len(previous)) <= MAX_ROSTER_SIZE_CHANGE*max(len(current),len(previous))
                              and min(len(removed),len(added))>=MIN_BALANCED_REPLACEMENTS
                              and len(removed)>=MIN_REPLACED_SHARE*len(previous)
                              and len(added)>=MIN_REPLACED_SHARE*len(current))
                    if balanced:
                        unresolved=added-witnessed
                        uncertain.update((event,key) for key in unresolved)
                        affected.append({'event_id':event,'observed_at_jst':local(at).isoformat(),
                                         'before':len(previous),'after':len(current),
                                         'removed':len(removed),'added':len(added),
                                         'first_poll_witness_for_keys':len(unresolved)})
            witnessed.update(current)
            previous_at,previous=at,current
    return uncertain,affected


def variant(fields):
    qty,*comparison = qualified(fields)
    px = pd.to_numeric(fields.get('price'),errors='coerce')
    if price_on_request(fields) and px==0:
        price = np.inf
    elif (pd.notna(px) and np.isfinite(px) and px>0
          and str(fields.get('is_price_on_request','')).strip().lower() not in {'true','1'}
          and fields.get('price_source')!='on_request'):
        price = float(px)
    else:
        price = None
    return (qty,*comparison), price


def initial_poll_fields(fields, witness, first):
    """Recover structured fields only from an independently dated first-poll row.

    A later detail request can change the venue/time without updating the API
    last-seen time. Require state and content provenance as well as the price.
    """
    if (witness.get('first_observed_source')!='scrape_observed'
            or witness.get('status')!='listing' or witness.get('observation_state')!='active'
            or witness.get('status_source')!='event_api'
            or not all(witness.get(k)==first for k in
                       ('first_observed_at','identity_first_observed_at','last_observed_at','state_checked_at'))
            or any(k not in witness or (pd.notna(witness[k]) and witness[k]>first)
                   for k in ('content_checked_at','description_checked_at'))
            or not witness.get('public_event_id')
            or witness['public_event_id']!=fields.get('public_event_id')
            or not normalized(fields.get('raw_description'))
            or fields.get('raw_description')!=witness.get('raw_description')):
        return fields
    for key in ('price','quantity'):
        a,b=(pd.to_numeric(v.get(key),errors='coerce') for v in (fields,witness))
        if not (pd.notna(a) and a==b):
            return fields
    if performance(witness) is None:
        return fields
    # Never overwrite valid first-log terms with independently saved terms.
    structured=('perf_date','perf_time','venue','delivery_method')
    if any(normalized(fields.get(k)) and normalized(fields[k])!=normalized(witness.get(k)) for k in structured):
        return fields
    return {**fields,**{k:witness.get(k,'') for k in structured if not normalized(fields.get(k))}}


def first_quote(record, event, first_polled_at, first_site_ids):
    """Distinguish facts observed during the API poll from the later ledger write."""
    written=stamp(record.get('observed_at_utc'))
    if 'first_api_quote' not in record:
        return written,record['after'],False
    checked=record['first_api_quote']
    if isinstance(checked,dict) and checked.get('schema_version')=='first_active_api_quote_v1':
        fields=checked.get('after')
        try:
            actual=pd.Timestamp(checked.get('observed_at_utc'))
            observed=stamp(checked.get('observed_at_utc'))
        except (ValueError,TypeError,OverflowError):
            actual=observed=pd.NaT
        if (isinstance(fields,dict) and pd.notna(actual) and actual.utcoffset()==pd.Timedelta(0)
                and pd.notna(written) and observed<=written and observed==first_polled_at
                and record['ticket_id'] in first_site_ids and fields.get('event_id')==event
                and fields.get('identity_first_observed_at')==checked.get('observed_at_utc')
                and fields.get('observation_state')=='active' and fields.get('status_source')=='event_api'):
            return observed,fields,True
    # Keep the unresolved arrival in the risk set rather than silently dropping
    # it or substituting a later quote from the master.
    return first_polled_at if first_polled_at is not None else written,{'event_id':event},False


def price_frontier(rows):
    """Chronological price minima; earliest time wins, then lowest at that time."""
    costs, points = [], []
    for at, price in sorted(rows):
        if not costs or price < -costs[-1]:
            costs.append(-price)
            points.append((at,price))
    return costs, points


def first_below(frontier, cutoff):
    costs,points=frontier
    i=bisect_left(costs,-cutoff)
    if i==len(points):
        return None
    at,_=points[i]
    while i+1<len(points) and points[i+1][0]==at:
        i+=1
    return points[i]


def group_arrivals(rows, indices):
    groups=defaultdict(lambda: ([],[],None))
    for at,attrs,price,turnover in rows:
        key=tuple(attrs[i] for i in indices)
        exact,review,unpriced=groups[key]
        if price is None:
            if unpriced is None or at<unpriced:
                groups[key]=(exact,review,at)
        elif np.isfinite(price):
            (review if turnover or None in key else exact).append((at,price))
    return {k:(price_frontier(exact),price_frontier(review),unpriced)
            for k,(exact,review,unpriced) in groups.items()}


def public_first(groups, fixed, threshold):
    options=(tuple({value,None}) for value in fixed)
    hit, uncertain = None,None
    for key in product(*options):
        if key not in groups:
            continue
        exact,review,unpriced=groups[key]
        proven=first_below(exact,threshold)
        ambiguous=first_below(review,threshold)
        if proven is not None and (hit is None or proven<hit):
            hit=proven
        for when in (unpriced,ambiguous[0] if ambiguous is not None else None):
            if when is not None and (uncertain is None or when<uncertain):
                uncertain=when
    detail={'possible_match_without_proven_public_terms_or_identity':uncertain} if uncertain is not None else {}
    return hit,uncertain,detail


def alternatives(initial, future, polls, changes, start, end, slot, metadata, *,
                 allow_partial_diagnostic=False, comparison='strict'):
    if comparison not in COMPARISON_TERMS:
        raise ValueError('Unknown alternative definition')
    indices=COMPARISON_TERMS[comparison]
    if end<start+pd.Timedelta(days=max(WINDOWS)) and not allow_partial_diagnostic:
        raise ValueError('The alternative evaluation requires a complete seven-day follow-up')
    source=fresh_active(canonical_frame(initial),start)
    source.attrs={}
    ids=identity_map([initial,future])
    def physical(event,ticket):
        key=f'{event}|ticket:{ticket}'
        return ids.get(key,key)
    events=set(source.event_id)
    seen={physical(e,t) for e,t in zip(initial.event_id,initial.ticket_id)}
    latest=min(end,start+pd.Timedelta(days=max(WINDOWS)))
    scope_by_h={h:date_scope(metadata,start,start+pd.Timedelta(days=h)) and start+pd.Timedelta(days=h)<=end
                for h in WINDOWS}
    scope=any(scope_by_h.values())
    first_poll, first_poll_codes = {}, {}
    inventories, conflicts, poll_audit = complete_polls(polls,events,end,earliest=start-GAP)
    poll_times={e:sorted(t) for e,t in inventories.items()}
    uncertain_keys,turnover=unresolved_code_turnover(inventories,conflicts,physical,start,latest)
    for event, event_polls in inventories.items():
        for at, tickets in event_polls.items():
            for ticket in tickets:
                key=physical(event,ticket)
                if key not in seen:
                    outkey=(event,key)
                    prior=first_poll.get(outkey)
                    if prior is None or at<prior:
                        first_poll[outkey]=at
                        first_poll_codes[outkey]={ticket}
                    elif at==prior:
                        first_poll_codes[outkey].add(ticket)
    outcomes=canonical_frame(future,ids)
    outcomes=outcomes.loc[outcomes.event_id.isin(events)&~outcomes.logical_id.isin(seen)]
    # Use direct original site keys only, never a derived canonical/alias row.
    original=future.loc[future.event_id.isin(events)&future.status.eq('listing')
             &future.observation_state.eq('active')&future.first_observed_at.gt(start)
             &future.first_observed_at.le(latest)&future.first_observed_at.eq(future.last_observed_at)]
    exact=defaultdict(list)
    for witness in original.itertuples(index=False):
        exact[witness.event_id,witness.ticket_id].append(witness._asdict())
    candidates={}
    for item in outcomes.itertuples(index=False):
        at=item.first_observed_at
        if pd.notna(at) and start<at<=latest:
            candidates[item.event_id,item.logical_id]=(at,item.first_observed_source=='scrape_observed')
    first_changes=defaultdict(list)
    verified_first_api_quotes=0
    unresolved_first_api_quotes=0
    for record in changes:
        fields=record['after']
        event=fields.get('event_id')
        if event not in events:
            continue
        key=physical(event,record['ticket_id'])
        if key in seen:
            continue
        keypair=event,key
        at,fields,verified=first_quote(record,event,first_poll.get(keypair),first_poll_codes.get(keypair,()))
        if pd.notna(at) and start<at<=latest:
            first_changes[keypair].append((at,fields,record['ticket_id']))
            if 'first_api_quote' in record:
                verified_first_api_quotes+=int(verified)
                unresolved_first_api_quotes+=int(not verified)
    by_event=defaultdict(list)
    arrival_evidence=Counter()
    arrival_missing=Counter()
    arrival_patterns=Counter()
    missing_candidate_performance=0
    recovered_same_poll=0
    for event,key in set(candidates)|set(first_poll)|set(first_changes):
        origin=candidates.get((event,key))
        poll=first_poll.get((event,key))
        observed=first_changes.get((event,key),[])
        first_record=min((item[0] for item in observed),default=None)
        at=min((t for t in (origin[0] if origin else None,poll,first_record) if t is not None))
        if at>latest:
            continue
        # An earlier active poll or different onset in the endpoint means a
        # later price cannot stand in for the initial public quote.
        original_fields=[(fields,ticket) for t,fields,ticket in observed if t==first_record]
        first=[fields for fields,_ in original_fields]
        instants=[stamp(f.get('identity_first_observed_at')) for f in first]
        known=bool(scope and first and date_scope(metadata,start,first_record) and all(
            f.get('observation_state')=='active' and pd.notna(st) and start<st<=first_record
            and st not in conflicts[event]
            and first_record-st<=MAX_LOG_LAG and (origin is None or (origin[1] and st==origin[0]))
            and (poll is None or st<=poll) for f,st in zip(first,instants)))
        recovered=0
        if known:
            enriched=[]
            for (value,ticket),instant in zip(original_fields,instants):
                confirmed=[]
                for other in exact.get((event,ticket),()):
                    value2=initial_poll_fields(value,other,instant)
                    if value2 is not value:
                        confirmed.append(value2)
                enriched.extend(confirmed or [value])
                recovered|=int(bool(confirmed) and performance(value) is None)
            first=enriched
        variants={variant(x) for x in first} if known else set()
        if len(variants)==1:
            attrs, quote=variants.pop()
            recovered_same_poll+=recovered
            missing_candidate_performance+=int(attrs[-1] is None)
            if quote==np.inf:
                arrival_evidence['confirmed_nonpublic_price']+=1
            else:
                missing=tuple(name for name,value in zip(TERM_FIELDS,attrs) if value is None)
                arrival_missing.update(missing)
                arrival_patterns['+'.join(missing) or 'none']+=1
                arrival_evidence['dated_terms_usable_public_price' if quote is not None
                                 else 'dated_terms_price_unverified']+=1
        else:
            attrs,quote=(None,)*5,None
            if not first:
                failure='no_first_change_record_within_scope'
            elif not known:
                failure='first_change_provenance_insufficient'
            else:
                failure='conflicting_first_change_terms'
            arrival_evidence[failure]+=1
        # A fact in a later log cannot be scored earlier than its evidence.
        unverified_identity=(event,key) in uncertain_keys
        # The first log can precede the poll. Keep the uncertainty at the
        # earliest evidence rather than making a false negative in between.
        by_event[event].append((first_record if quote is not None and not unverified_identity else at,
                                attrs,quote,unverified_identity))
    for event in by_event:
        by_event[event].sort(key=lambda item:item[0])
    public_groups=({event:group_arrivals(rows,indices) for event,rows in by_event.items()}
                   if comparison!='strict' else {})
    mature={(e,h):bound_poll(poll_times[e],start,start+pd.Timedelta(days=h),conflicts[e])
            for e in events for h in WINDOWS}
    rows=[]
    source_parts=Counter()
    reasons={str(h):Counter() for h in WINDOWS}
    unresolved_by_horizon={str(h):Counter() for h in WINDOWS}
    for item in source.itertuples(index=False):
        fields=item._asdict()
        late=any(pd.notna(fields.get(k)) and fields[k]>start for k in
                 ('state_checked_at','content_checked_at','description_checked_at'))
        fixed=qualified(fields) if not late else (None,)*5
        source_parts.update(TERM_FIELDS[i] for i in indices if fixed[i] is None)
        fixed=tuple(fixed[i] for i in indices)
        price=current_price(item)
        threshold=price-max(MIN_YEN,price*MIN_FRACTION) if np.isfinite(price) else np.nan
        hits=[]
        uncertain=None
        unresolved_earliest={}
        eligible=all(v is not None for v in fixed) and np.isfinite(price) and threshold>0
        if eligible and comparison!='strict':
            first,uncertain,unresolved_earliest=public_first(public_groups.get(item.event_id,{}),fixed,threshold)
            if first is not None:
                hits.append((first[0],price-first[1]))
        elif eligible:
            for at, attrs, quote, unverified_identity in by_event[item.event_id]:
                if any(value is not None and value!=key for value,key in zip(attrs,fixed)):
                    continue
                if quote is not None and quote>threshold:
                    continue
                if attrs==fixed and quote is not None and not unverified_identity:
                    hits.append((at,price-quote))
                else:
                    if uncertain is None:
                        uncertain=at
                    kind=('unverified_arrival_identity_during_code_turnover' if unverified_identity else
                          'observed_cheaper_missing_comparison_terms' if quote is not None else
                          'confirmed_comparison_terms_missing_public_price' if attrs==fixed else
                          'neither_price_nor_comparison_complete')
                    unresolved_earliest.setdefault(kind,at)
        first=min(hits,key=lambda k:(k[0],-k[1])) if hits else None
        for horizon in WINDOWS:
            deadline=start+pd.Timedelta(days=horizon)
            result, when, saving, checked = -1, pd.NaT, np.nan, False
            if deadline>end:
                reason='horizon_not_mature'
            elif pd.notna(item.performance_at) and item.performance_at<=deadline:
                reason='performance_not_after_horizon'
            elif not scope_by_h[horizon]:
                reason='arrival_log_scope_not_proven'
            elif late:
                reason='source_content_not_known_by_origin'
            elif not np.isfinite(price) or any(v is None for v in fixed):
                reason='source_price_or_conditions_unverified'
            elif first is not None and first[0]<=deadline:
                result, when, saving=1,first[0],first[1]
                checked=bound_poll(poll_times[item.event_id],start,when,conflicts[item.event_id]) and (
                    uncertain is None or uncertain>when)
                reason='proven_cheaper_match'
            elif not mature[item.event_id,horizon]:
                reason='incomplete_inventory_poll_coverage'
            elif uncertain is not None and uncertain<=deadline:
                reason='unresolved_potentially_cheaper_arrival'
                unresolved_by_horizon[str(horizon)].update(
                    kind for kind,at in unresolved_earliest.items() if at<=deadline)
            else:
                result, when, saving, checked=0,deadline,0.,True
                reason='covered_no_matching_offer'
            reasons[str(horizon)][reason]+=1
            rows.append({'slot':slot,'event_id':item.event_id,'ticket_id':item.ticket_id,
                         'horizon_days':horizon,'outcome':result,
                         'observed_outcome_at':local(when) if pd.notna(when) else pd.NaT,
                         'first_offer_savings':saving,'prefix_certified_for_buy_proxy':checked})
    return pd.DataFrame(rows), {
        'arrival_evidence_scope_valid':all(scope_by_h.values()),
        'arrival_evidence_scope_by_horizon':{str(h):v for h,v in scope_by_h.items()},
        'basis':'first_observed_public_quote_not_a_purchase',
        'minimum_savings_yen':MIN_YEN,'minimum_savings_fraction':MIN_FRACTION,
        'required_conditions':(['event','performance_date_time_venue','quantity','seat_tier',
                               'handover_channel','handover_timing'] if comparison=='strict'
                               else ['event',*[TERM_FIELDS[i] for i in indices]]),
        'source_missing_by_field':dict(source_parts),
        'dated_first_quote_rows_missing_performance':missing_candidate_performance,
        'performance_recovered_from_same_first_poll_rows':recovered_same_poll,
        'verified_first_api_quote_records':verified_first_api_quotes,
        'unresolved_first_api_quote_records':unresolved_first_api_quotes,
        'inventory_poll_audit':poll_audit,
        'balanced_code_turnover':{'affected_polls':turnover,'detected_first_polled_keys':len(uncertain_keys),
                                  'minimum_replacements_each_side':MIN_BALANCED_REPLACEMENTS,
                                  'minimum_replaced_share_each_side':MIN_REPLACED_SHARE,
                                  'maximum_relative_inventory_size_change':MAX_ROSTER_SIZE_CHANGE},
        'event_physical_arrival_evidence':dict(arrival_evidence),
        'dated_arrival_missing_terms_excluding_explicitly_nonpublic_quote':dict(arrival_missing),
        'dated_arrival_missing_term_patterns_excluding_explicitly_nonpublic_quote':dict(arrival_patterns),
        'unresolved_source_rows_with_at_least_one_candidate_by_reason':
            {h:dict(counts) for h,counts in unresolved_by_horizon.items()},
        'reasons':{h:dict(x) for h,x in reasons.items()},
        'poll_covered_events':{str(h):sum(mature[e,h] for e in events) for h in WINDOWS}}


def from_verified_inputs(initial,future,polls,target,metadata,start,end,slot,*,allow_partial_diagnostic=False):
    path=target/'arrival_evidence.jsonl'
    rows=read_records(path) if 'arrival_evidence.jsonl' in metadata['evidence_hashes'] else ()
    return alternatives(initial,future,polls,rows,start,end,slot,metadata,
                        allow_partial_diagnostic=allow_partial_diagnostic)


def buy_labels(demand, alternative):
    """Proxy requires an evidenced first opportunity, not a later best price."""
    keys=['slot','event_id','ticket_id','horizon_days']
    x=demand.merge(alternative,on=keys,how='outer',validate='one_to_one',indicator=True,
                   suffixes=('_demand','_alternative'))
    if not x._merge.eq('both').all():
        raise ValueError('Demand and alternative cohorts must match exactly')
    alt=x.outcome_alternative.where(x.prefix_certified_for_buy_proxy,-1)
    td=pd.to_datetime(x.observed_outcome_at_demand,utc=True)
    ta=pd.to_datetime(x.observed_outcome_at_alternative,utc=True)
    observed=td.where(ta.isna()|td.ge(ta),ta)
    return x[keys].assign(true_state=x.outcome_demand,true_alternative=alt,
        observed_outcome_at=observed.where(x.outcome_demand.ge(0)&alt.ge(0)),
        first_offer_savings=x.first_offer_savings.where(alt.ge(0)))
