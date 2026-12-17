"""Indexed equivalent of the strict first-observed alternative label rules."""
import numpy as np
import pandas as pd
from observation import covered, observed_arrival_offers, explicitly_unpriced_arrival, arrival_uncertainty_bounds


class AlternativeLabels:
    def __init__(self, candidates, arrivals, first_sightings, records, moment,
                 fields, min_yen, min_pct, progress):
        self.moment, self.records = moment, records
        self.fields, self.min_yen, self.min_pct = fields, min_yen, min_pct
        self.progress = progress
        self.first_sightings = first_sightings
        self.coverage = {}
        self.audit = {}
        self.opportunities = {}
        self.candidates = candidates.copy()
        # pandas 2.3 deep-copies attrs on every column/row/slice. Loader attrs
        # contain thousands of coverage dictionaries, but they are not label
        # inputs: all evidence is supplied explicitly via records/sightings.
        self.candidates.attrs = {}
        self.candidates = self.candidates.reset_index(drop=True)
        if arrivals.ticket_id.duplicated().any():
            raise ValueError('Ambiguous arrival ticket IDs across logical identities')
        by_ticket = arrivals.set_index('ticket_id')
        provenance = by_ticket.get('first_observed_source', pd.Series('', index=by_ticket.index))
        observed = self.candidates.ticket_id.map(by_ticket.first_observed_at)
        created = self.candidates.ticket_id.map(by_ticket.get('created_at_unix', pd.Series('', index=by_ticket.index)))
        numeric_created = pd.to_numeric(created, errors='coerce')
        # Convert present values only. Float-unit conversion raised an overflow
        # in this Windows/pandas runtime for missing creation-time values;
        # avoid sending missing slots through numeric timestamp arithmetic.
        # Missing stays NaT; malformed/out-of-range present timestamps are not
        # silently accepted. Do not modify the process-wide NumPy error policy.
        created = pd.Series(pd.NaT, index=numeric_created.index, dtype='datetime64[ns]')
        present = numeric_created.notna()
        if present.any():
            created.loc[present] = pd.to_datetime(numeric_created.loc[present], unit='ms', utc=True).dt.tz_convert('Asia/Tokyo').dt.tz_localize(None)
        reliable = self.candidates.ticket_id.map(provenance).eq('scrape_observed')
        eligible = reliable & (created.isna() | created.gt(moment)) & observed.gt(moment)
        self.candidates = self.candidates.loc[eligible].copy()
        self.candidates['_observed_at'] = observed.loc[eligible]
        # Do not certify negatives if a newly seen offer was dropped by the
        # target loader (invalid price / unknown sale time / missing metadata).
        available = set(candidates.ticket_id)
        self.unresolved_arrivals = arrivals[
            arrivals.first_observed_at.gt(moment) & ~arrivals.ticket_id.isin(available)]
        if 'event_id' not in self.unresolved_arrivals:
            self.unresolved_arrivals = self.unresolved_arrivals.assign(event_id=pd.NA)
        # Preserve the legacy asymmetric missing-value rule exactly:
        # candidate NaN -> '__missing__', source NaN -> str(NaN).
        keys = self.candidates[fields].fillna('__missing__').astype(str)
        self.keys = dict(zip(self.candidates.index,
                             zip(self.candidates.event_id, *[keys[c] for c in fields])))

    def for_horizon(self, frame, horizon):
        frame = frame.copy(deep=False)
        frame.attrs = {}
        deadline = self.moment + pd.Timedelta(days=horizon)
        candidates = self.candidates[self.candidates._observed_at.le(deadline)]
        missing = self.unresolved_arrivals[self.unresolved_arrivals.first_observed_at.le(deadline)]
        excluded = missing.apply(lambda row: explicitly_unpriced_arrival(
            row, self.first_sightings, self.moment, deadline), axis=1) if len(missing) else pd.Series(False, index=missing.index)
        # A price-on-request listing is not a publicly priced cheaper offer.
        # Unknown zero prices and missing sale/metadata evidence still block
        # negatives; do not turn arbitrary loader exclusions into negatives.
        unresolved_arrivals = missing.loc[~excluded].copy()
        unresolved_arrivals['_bounds'] = unresolved_arrivals.apply(lambda row: arrival_uncertainty_bounds(
            row, self.first_sightings, self.moment, deadline), axis=1) if len(unresolved_arrivals) else pd.Series(dtype=object)
        self.audit[str(horizon)] = {'dropped_arrivals_in_window': len(missing),
            'explicit_price_on_request_excluded': int(excluded.sum()),
            'unresolved_arrivals': len(unresolved_arrivals)}
        groups, uncertain_prices, dated_offers = {}, {}, {}
        self.progress.phase(f'alternative {horizon}d: initial-price evidence', len(candidates))
        for done, (index, candidate) in enumerate(candidates.iterrows(), 1):
            offers = observed_arrival_offers(candidate, self.first_sightings, self.moment, deadline)
            price = min(p for _, p in offers) if offers else np.nan
            if pd.notna(candidate.event_id):
                minimum = groups.get(self.keys[index], np.inf)
                groups[self.keys[index]] = min(minimum, price) if pd.notna(price) else minimum
                dated_offers.setdefault(self.keys[index], []).extend(offers)
                if pd.isna(price):
                    # Changed/unknown initial text can belong to a different
                    # compatibility group: keep uncertainty event-wide, but
                    # only for offers whose evidenced price could be cheaper.
                    origin = candidate.copy()
                    origin['first_observed_at'] = candidate._observed_at
                    origin['first_observed_source'] = 'scrape_observed'
                    bounds = arrival_uncertainty_bounds(origin, self.first_sightings, self.moment, deadline)
                    uncertain_prices.setdefault(candidate.event_id, []).extend(bounds)
            self.progress.update(done)
        self.audit[str(horizon)]['uncertain_compatibility_events'] = len(uncertain_prices)
        self.audit[str(horizon)]['uncertain_price_floor_by_event'] = {
            str(event): min([float(price) for _, price in bounds], default=np.inf)
            for event, bounds in uncertain_prices.items()}
        self.audit[str(horizon)]['uncertain_price_floor_by_event'] = {
            event: price if np.isfinite(price) else ('unknown' if price < 0 else 'unpriced')
            for event, price in self.audit[str(horizon)]['uncertain_price_floor_by_event'].items()}
        self.progress.phase(f'alternative {horizon}d: label matching', len(frame))
        labels, savings, opportunities = [], [], []
        for done, (_, row) in enumerate(frame.iterrows(), 1):
            key = (row.event_id, *[str(row[c]) for c in self.fields])
            minimum = groups.get(key, np.inf)
            threshold = row.price-max(self.min_yen, row.price*self.min_pct)
            quantity = pd.to_numeric(row.quantity, errors='coerce')
            def could_match(bounds):
                # The target requires a positive public price. With a 2,000
                # yen saving requirement a <=2,000 yen source cannot have a
                # qualifying cheaper offer, regardless of unknown seating.
                # Poll coverage and event maturity are still checked below.
                if threshold <= 0:
                    return False
                return any((qty is None or pd.isna(quantity) or qty == quantity) and floor <= threshold
                           for qty, floor in bounds)
            unresolved = could_match(uncertain_prices.get(row.event_id, []))
            # No group must not become a positive for an infinite input price.
            cheaper = key in groups and minimum <= threshold
            coverage_key = (row.event_id, horizon)
            if coverage_key not in self.coverage:
                missing = unresolved_arrivals[unresolved_arrivals.event_id.eq(row.event_id)]
                self.coverage[coverage_key] = (covered(self.records, row.event_id, self.moment, deadline, purpose='inventory'),
                    [bound for bounds in missing._bounds for bound in bounds])
            coverage, dropped_bounds = self.coverage[coverage_key]
            label = 1 if cheaper else (0 if coverage and not unresolved and not could_match(dropped_bounds) else -1)
            if pd.notna(row.performance_at) and row.performance_at < deadline:
                label = -1
            labels.append(label)
            savings.append(max(0., row.price-minimum) if cheaper else 0.)
            eligible = [(t, p) for t, p in dated_offers.get(key, []) if p <= threshold]
            if label == 1 and eligible:
                first_time, first_price = min(eligible)
                best_price, best_time = min((p, t) for t, p in eligible)
                opportunities.append({'first_alternative_observed_at': str(first_time),
                    'first_alternative_savings': max(0., row.price-first_price),
                    'best_alternative_observed_at': str(best_time),
                    'best_alternative_savings': max(0., row.price-best_price)})
            else:
                opportunities.append({'first_alternative_observed_at': None,
                    'first_alternative_savings': np.nan,
                    'best_alternative_observed_at': None, 'best_alternative_savings': np.nan})
            self.progress.update(done)
        self.opportunities[str(horizon)] = opportunities
        return labels, savings
