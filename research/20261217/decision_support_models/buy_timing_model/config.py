"""Standalone configuration for the decision policy layer."""
import os
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = (Path(os.environ["DECISION_ARTIFACT_ROOT"]) / MODEL_DIR.name
                if os.environ.get("DECISION_ARTIFACT_ROOT") else MODEL_DIR / "artifacts")
INPUT_DIR = (ARTIFACT_DIR / "inputs" if os.environ.get("DECISION_ARTIFACT_ROOT")
             else MODEL_DIR / "inputs")

DEMAND_OOF = INPUT_DIR / "demand_oof.csv"
ALTERNATIVE_OOF = INPUT_DIR / "alternative_oof.csv"
PIPELINE_VERSION = "buy_timing_policy_v3_horizons_1_3_5_7"
HORIZONS_DAYS = (1, 3, 5, 7)

PROFILES = {
    # Opportunity loss when a listing disappears before a cheaper replacement.
    "safety": {"sold_miss_penalty": 15000.0, "deleted_multiplier": 0.50},
    "balanced": {"sold_miss_penalty": 7500.0, "deleted_multiplier": 0.35},
    "savings": {"sold_miss_penalty": 2500.0, "deleted_multiplier": 0.20},
}

GRID = {
    "disappear_weight": (0.10, 0.25, 0.50, 0.75),
    "alternative_weight": (0.10, 0.25, 0.50, 0.75),
    "buy_threshold": (-0.05, 0.00, 0.05, 0.10, 0.20),
    "wait_threshold": (0.25, 0.40, 0.55, 0.70),
}
