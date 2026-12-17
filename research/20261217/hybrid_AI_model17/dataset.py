"""Conservative, observable-time data preparation for Model17."""
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_ROOT, TARGET, MIN_PRICE, MAX_PRICE, NOISE_DESCRIPTION_PATTERN, EXCLUDE_GROUPS
from legacy_loader import load_snapshot, prepare_dataset_from_snapshot
from data_loader import engineer


def identity(frame):
    created = frame.get('created_at_unix', pd.Series('', index=frame.index)).astype('string').fillna('').str.strip().str.replace(r'\.0$', '', regex=True)
    event = frame.event_id.astype('string').fillna('').str.strip()
    return ('ticket:' + frame.ticket_id.astype(str)).where(
        created.eq('') | event.eq(''), 'created:' + event + '|' + created)


def basic_clean(frame):
    price = pd.to_numeric(frame.price, errors='coerce')
    text = frame.raw_description.fillna('').astype(str)
    keep = frame.status.eq('sold') & price.between(MIN_PRICE, MAX_PRICE)
    keep &= text.str.strip().str.len().ge(5) & ~text.str.contains(NOISE_DESCRIPTION_PATTERN, regex=True)
    if 'group_slug' in frame:
        keep &= ~frame.group_slug.isin(EXCLUDE_GROUPS)
    keep &= frame.event_id.notna() & frame.event_id.astype(str).str.strip().ne('')
    return frame.loc[keep].assign(price=price[keep]).copy()


def snapshots():
    frames = []
    for directory in sorted(DATA_ROOT.glob('data_*')):
        if not directory.is_dir() or not any(directory.glob('*_master.csv')):
            continue
        frame = load_snapshot(directory)
        frame['logical_id'] = identity(frame)
        # Only timestamps recorded in rows are used, never folder mtimes.
        frame['_observed'] = pd.to_datetime(frame.last_observed_at, errors='coerce')
        frame['_first'] = pd.to_datetime(frame.first_observed_at, errors='coerce')
        frames.append(frame)
    if not frames:
        raise ValueError('No usable snapshot history found')
    return canonical_history(pd.concat(frames, ignore_index=True))


def canonical_history(raw):
    """Earliest saved features with an explicit availability timestamp.

    Row observation times are evidence from the scraper, not proof of when
    the archive file itself was saved. Sold-first records remain retrospective.
    """
    raw = raw.dropna(subset=['_observed', '_first'])
    raw = raw.copy()
    raw['_tie_priority'] = raw.status.map({'listing': 0, 'sold': 1, 'deleted': 2}).fillna(3)
    # Use the earliest available version of buyer-visible fields. A sold-only
    # first snapshot is retained but explicitly flagged as retrospective.
    initial = raw.sort_values(['_observed', '_tie_priority', 'ticket_id'], kind='stable').drop_duplicates('logical_id').copy()
    sold = raw[raw.status.eq('sold')].sort_values(['_observed', 'ticket_id'], kind='stable').drop_duplicates('logical_id')
    labels = sold[['logical_id', 'price', '_observed']].rename(columns={'_observed': 'label_observed_at', 'price': '_sold_price'})
    result = initial.merge(labels, on='logical_id', how='left', validate='one_to_one')
    result['first_observed_at'] = result['_first']
    result['feature_observed_at'] = result['_observed']
    result['prediction_at'] = result['feature_observed_at']
    result['seen_listing'] = initial.set_index('logical_id').status.reindex(result.logical_id).to_numpy() == 'listing'
    result['seen_listing'] &= result.prediction_at.lt(result.label_observed_at)
    result['price'] = pd.to_numeric(result['_sold_price'], errors='coerce')
    result['status'] = np.where(result.label_observed_at.notna(), 'sold', 'listing')
    result['timestamp_valid'] = (
        result.prediction_at.ge(result.first_observed_at)
        & result.label_observed_at.ge(result.prediction_at)
    )
    result = result.drop(columns=['_tie_priority'])
    result.attrs['raw_snapshot_rows'] = len(raw)
    result.attrs['logical_rows'] = len(result)
    return result, raw['_observed'].max()


def boundaries(train):
    grouped = train.groupby('event_id').price
    return pd.concat([grouped.quantile(.05).rename('low'), grouped.quantile(.98).rename('high')], axis=1)


def apply_boundaries(frame, bounds):
    joined = frame.join(bounds, on='event_id')
    # Unseen events retain the fixed global range, rather than estimating
    # quantiles from their validation labels.
    return joined.loc[joined.price.ge(joined.low.fillna(MIN_PRICE)) & joined.price.le(joined.high.fillna(MAX_PRICE))].drop(columns=['low', 'high'])


def features(rows, universe, prediction_clock='available'):
    rows = rows.copy()
    for col in ['event_listings_seen_before', 'event_prior_sold_count']:
        rows[col] = 0
    for col in ['event_prior_sold_mean', 'event_prior_sold_median', 'event_prior_sold_logmean', 'recent_sold_shrunk_mean', 'recent_sold_count']:
        rows[col] = np.nan
    history = basic_clean(universe)
    history = history[history.timestamp_valid]
    for event, idx in rows.groupby('event_id').groups.items():
        h = history[history.event_id.eq(event)]
        listing = universe[universe.event_id.eq(event)]
        for i in idx:
            clock = 'prediction_at' if prediction_clock == 'available' and 'prediction_at' in rows else 'first_observed_at'
            t = rows.at[i, clock]
            prior = h[h.label_observed_at.lt(t) & h.logical_id.ne(rows.at[i, 'logical_id'])]
            listing_clock = 'prediction_at' if prediction_clock == 'available' and 'prediction_at' in listing else 'first_observed_at'
            rows.at[i, 'event_listings_seen_before'] = int(listing[listing_clock].lt(t).sum())
            rows.at[i, 'event_prior_sold_count'] = len(prior)
            recent = prior[prior.label_observed_at.ge(t - pd.Timedelta(days=14))]
            rows.at[i, 'recent_sold_count'] = len(recent)
            if len(prior):
                rows.at[i, 'event_prior_sold_mean'] = prior.price.mean()
                rows.at[i, 'event_prior_sold_median'] = prior.price.median()
                rows.at[i, 'event_prior_sold_logmean'] = np.log1p(prior.price).mean()
                # Shrink sparse recent history toward all earlier sales.
                rows.at[i, 'recent_sold_shrunk_mean'] = (recent.price.sum() + 10 * prior.price.median()) / (len(recent) + 10)
    result = engineer(prepare_dataset_from_snapshot(universe, prepared=rows))
    if prediction_clock == 'available' and 'prediction_at' in result:
        result['days_until_event'] = (result.perf_date - result.prediction_at).dt.total_seconds() / 86400
        result['days_since_lottery'] = (result.prediction_at - result.lottery_date).dt.total_seconds() / 86400
    return result


def partitions(universe, cutoff, end):
    clean = basic_clean(universe)
    clock = clean['prediction_at'] if 'prediction_at' in clean else clean.first_observed_at
    train = clean[clean.timestamp_valid & clean.label_observed_at.le(cutoff) & clock.le(cutoff)]
    bounds = boundaries(train)
    train = apply_boundaries(train, bounds)
    future = clean[clean.timestamp_valid & clock.gt(cutoff) & clock.le(end) & clean.label_observed_at.le(end)]
    return train, future, apply_boundaries(future, bounds), bounds
