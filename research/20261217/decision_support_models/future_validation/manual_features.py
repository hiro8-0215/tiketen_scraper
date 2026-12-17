"""Manual features for new model candidates; historical loaders are unchanged."""
import pandas as pd


TOUR_KEY = ['event_id', 'venue', 'artist_id']
TOUR_FEATURES = ['base_price', 'lottery_date', 'seat_rule', 'first_day', 'last_day', 'total_stages']


def join_manual_features(frame, masters):
    """Prefer the listed artist; otherwise use only agreed event-level facts.

    A shared performance can have different tour attributes for each artist.
    Do not borrow another artist's audience size or artist-specific tour dates.
    """
    result = frame.copy()
    result['artist_id'] = result['group_slug']
    tour = masters['tour'][TOUR_KEY + TOUR_FEATURES].drop_duplicates()
    if tour.duplicated(TOUR_KEY).any():
        raise ValueError('Ambiguous tour metadata for the same event, venue and artist')
    result = result.merge(tour.assign(_manual_exact=True), on=TOUR_KEY, how='left',
                          validate='many_to_one', sort=False)
    shared_key = ['event_id', 'venue']
    shared = tour.groupby(shared_key, sort=False)
    # Only common venue/event attributes can be used without an artist match.
    # Seat policies and tour dates/counts may be different across artists.
    fallback = ['base_price', 'lottery_date']
    common = shared[fallback].first().where(shared[fallback].nunique(dropna=False).eq(1))
    result = result.merge(common, on=shared_key, how='left', validate='many_to_one',
                          sort=False, suffixes=('', '_consensus'))
    for column in fallback:
        result[column] = result[column].where(result._manual_exact.eq(True), result.pop(column+'_consensus'))
    result = result.drop(columns='_manual_exact')
    result = result.merge(masters['venue'][['venue', 'capacity']], on='venue', how='left',
                          validate='many_to_one', sort=False)
    return result.merge(masters['artist'][['artist_id', 'fc_members']], on='artist_id',
                        how='left', validate='many_to_one', sort=False)
