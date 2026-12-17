"""Select policy coefficients on chronological training OOF and hold out the tail."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import ALTERNATIVE_OOF, ARTIFACT_DIR, DEMAND_OOF, GRID, PIPELINE_VERSION, PROFILES, HORIZONS_DAYS
from data_loader import load_oof
from decision import apply_policy, summarize


def _candidates():
    # The optimizer may keep a trivial baseline when no learned rule improves
    # it. Never force selection of a complicated heuristic by excluding it.
    for action in ('wait', 'buy_now', 'uncertain'):
        yield {'policy_type': 'constant', 'action': action}
    for threshold in (0.0, 0.05, 0.10):
        yield {'policy_type': 'price_only', 'buy_threshold': threshold}
    names = list(GRID)
    for values in itertools.product(*(GRID[name] for name in names)):
        yield dict(zip(names, values))


def _mean_regret(frame, policy, profile):
    if policy.get('policy_type', 'score') != 'score':
        return summarize(apply_policy(frame, policy), profile)['mean_regret_yen']
    discount = frame.discount_ratio.to_numpy(float)
    disappearance = frame.disappearance_probability.to_numpy(float)
    alternative = frame.p_alternative.to_numpy(float)
    score = (
        discount
        + policy["disappear_weight"] * disappearance
        - policy["alternative_weight"] * alternative
    )
    buy = score >= policy["buy_threshold"]
    wait = (~buy) & (alternative >= policy["wait_threshold"])
    savings = (
        pd.to_numeric(frame.potential_savings, errors="coerce")
        .fillna(0).clip(lower=0).to_numpy(float)
    )
    sold_miss = frame.true_state.eq(1).to_numpy(float) * profile["sold_miss_penalty"]
    deleted_miss = (
        frame.true_state.eq(2).to_numpy(float)
        * profile["sold_miss_penalty"]
        * profile["deleted_multiplier"]
    )
    wait_regret = (sold_miss + deleted_miss) * (
        1 - frame.true_alternative.clip(0, 1).to_numpy(float)
    )
    values = np.where(
        buy, savings, np.where(wait, wait_regret, (savings + wait_regret) / 2)
    )
    return float(np.mean(values))


def _atomic_json(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _chronological_partitions_by_horizon(frame):
    """Create an independent chronological holdout for each horizon."""
    partitions = {}
    for horizon in sorted(frame.horizon_days.unique()):
        part = frame[frame.horizon_days.eq(horizon)].copy()
        dates = part.landmark_at.sort_values().drop_duplicates().reset_index(drop=True)
        if len(dates) < 5:
            raise ValueError(
                f"At least five distinct landmark timestamps are needed for "
                f"{int(horizon)}d; got {len(dates)}"
            )
        boundary = dates.iloc[max(1, int(len(dates) * 0.70) - 1)]
        validation = part[part.landmark_at.gt(boundary)]
        validation_start = validation.landmark_at.min()
        training = part[part.landmark_at.le(boundary)
                        & (part.landmark_at + pd.Timedelta(days=int(horizon)) < validation_start)]
        if training.empty or validation.empty:
            raise ValueError(
                f"Chronological holdout is empty for {int(horizon)}d after label-window purge"
            )
        partitions[int(horizon)] = (training, validation)
    return partitions


def train(demand_path: Path = DEMAND_OOF, alternative_path: Path = ALTERNATIVE_OOF):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_oof(demand_path, alternative_path)
    if set(frame.horizon_days.unique()) != set(HORIZONS_DAYS):
        raise ValueError(f'New policy requires aligned OOF for all horizons {HORIZONS_DAYS}; '
                         f'got {sorted(frame.horizon_days.unique())}')
    partitions = _chronological_partitions_by_horizon(frame)
    holdout_starts = {
        str(horizon): str(validation.landmark_at.min())
        for horizon, (_, validation) in partitions.items()
    }
    selected, report = {}, {
        "pipeline_version": PIPELINE_VERSION,
        "supported_horizons": list(HORIZONS_DAYS),
        "loss_definition": "legacy_proxy_v1; assumes observed replacement is obtainable",
        "trivial_baselines_in_candidate_set": True,
        "label_windows_purged_before_holdout": True,
        "holdout_start_by_horizon": holdout_starts,
        "rows_by_horizon": {
            str(horizon): {
                "training": int(len(training)),
                "chronological_holdout": int(len(validation)),
                "limited_evidence": bool(len(training) < 200 or len(validation) < 50),
            }
            for horizon, (training, validation) in partitions.items()
        },
        "profiles": {},
    }
    for name, profile in PROFILES.items():
        selected[name], report["profiles"][name] = {}, {}
        for horizon, (train_part, valid_part) in partitions.items():
            best_policy, best_loss = None, float("inf")
            for candidate in _candidates():
                loss = _mean_regret(train_part, candidate, profile)
                if loss < best_loss:
                    best_loss, best_policy = loss, candidate
            selected[name][str(int(horizon))] = best_policy
            report["profiles"][name][str(int(horizon))] = {
                "policy": best_policy,
                "training": summarize(apply_policy(train_part, best_policy), profile),
                "chronological_holdout": summarize(apply_policy(valid_part, best_policy), profile),
            }
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "supported_horizons": list(HORIZONS_DAYS),
        "holdout_start_by_horizon": holdout_starts,
        "profiles": selected,
    }
    _atomic_json(payload, ARTIFACT_DIR / "policy.json")
    _atomic_json(report, ARTIFACT_DIR / "training_report.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demand-oof", type=Path, default=DEMAND_OOF)
    parser.add_argument("--alternative-oof", type=Path, default=ALTERNATIVE_OOF)
    args = parser.parse_args()
    print(json.dumps(train(args.demand_oof, args.alternative_oof), ensure_ascii=False, indent=2))
