"""Train and evaluate two calibrated scores on reproducible synthetic claims."""

import argparse
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits


INTAKE = ("claim_value", "report_delay", "policy_age_months", "recent_claims")
REVIEW = ("document_gaps", "estimate_difference")
STAGES = {"T0": INTAKE, "T1": INTAKE + REVIEW}
FORBIDDEN = {"synthetic_id", "day", "label", "closed_as_fraud"}
SPLIT_DAYS = {"train": (0, 180), "calibrate": (180, 240), "test": (240, 365)}


def synthetic_claims(seed=42, rows=6000):
    if rows < 500:
        raise ValueError("At least 500 synthetic claims are needed")
    random = np.random.default_rng(seed)
    day = random.integers(0, 365, rows)
    amount = random.lognormal(7.9, 0.75, rows).round()
    delay = random.integers(0, 20, rows)
    age = random.integers(1, 120, rows)
    recent = random.poisson(0.7, rows)
    latent = random.normal(0, 1, rows)
    gaps = random.poisson(np.exp(-0.28 + 0.37 * latent))
    difference = np.clip(0.14 + 0.11 * latent + random.normal(0, 0.12, rows), 0, 0.9)
    log_odds = (-2.95 + 0.52 * np.log1p(amount / 2000) + 0.06 * delay
                + 0.24 * recent - 0.007 * age + 1.35 * latent + day / 900)
    label = random.binomial(1, 1 / (1 + np.exp(-log_odds)))
    return pd.DataFrame({
        "synthetic_id": np.arange(rows), "day": day, "claim_value": amount,
        "report_delay": delay, "policy_age_months": age, "recent_claims": recent,
        "document_gaps": gaps, "estimate_difference": difference,
        "label": label, "closed_as_fraud": label,
    })


def features(frame, stage, *, strict=False):
    allowed = STAGES[stage]
    if frame.columns.has_duplicates:
        raise ValueError("Duplicate column names are forbidden")
    if strict:
        extra = set(frame.columns) - set(allowed)
        if extra:
            raise ValueError("Unexpected fields: " + ", ".join(sorted(extra)))
    absent = set(allowed) - set(frame.columns)
    if absent:
        raise ValueError("Missing fields: " + ", ".join(sorted(absent)))
    result = frame.loc[:, list(allowed)].apply(pd.to_numeric, errors="raise")
    values = result.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("All features must be finite and nonnegative")
    if stage == "T1" and (result["estimate_difference"] > 1).any():
        raise ValueError("estimate_difference must be between 0 and 1")
    return result


def logit(probability):
    bounded = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(bounded / (1 - bounded)).reshape(-1, 1)


@dataclass
class StageModel:
    stage: str
    estimator: HistGradientBoostingClassifier
    calibrator: LogisticRegression

    def predict(self, frame, *, strict=False):
        raw = self.estimator.predict_proba(features(frame, self.stage, strict=strict))[:, 1]
        calibrated = self.calibrator.predict_proba(logit(raw))[:, 1]
        return raw, calibrated


@threadpool_limits.wrap(limits=2, user_api="openmp")
def train(seed=42, rows=6000):
    data = synthetic_claims(seed, rows)
    parts = {name: data.loc[data["day"].between(start, end - 1)]
             for name, (start, end) in SPLIT_DAYS.items()}
    training, calibration, holdout = (parts[name] for name in SPLIT_DAYS)
    models = {}
    for stage, fields in STAGES.items():
        if FORBIDDEN.intersection(fields):
            raise ValueError(f"Leakage fields declared for {stage}")
        model = HistGradientBoostingClassifier(
            max_iter=90, max_leaf_nodes=12, l2_regularization=0.6, random_state=seed
        )
        model.fit(features(training, stage), training["label"])
        raw = model.predict_proba(features(calibration, stage))[:, 1]
        calibration_model = LogisticRegression().fit(logit(raw), calibration["label"])
        models[stage] = StageModel(stage, model, calibration_model)
    return models, parts


def evaluate(labels, scores, threshold, *, missed_cost=5, review_cost=1):
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(scores) >= threshold
    tp = int(np.sum(flagged & labels))
    fp = int(np.sum(flagged & ~labels))
    fn = int(np.sum(~flagged & labels))
    tn = int(np.sum(~flagged & ~labels))
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "brier": float(brier_score_loss(labels, scores)),
        "flag_rate": float(flagged.mean()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "scenario_cost": fp * review_cost + fn * missed_cost,
    }


def report(seed=42, rows=6000):
    models, parts = train(seed, rows)
    holdout = parts["test"]
    comparison = {}
    for stage, model in models.items():
        raw, calibrated = model.predict(holdout)
        comparison[stage] = {
            "raw": evaluate(holdout["label"], raw, 1 / 6),
            "calibrated": evaluate(holdout["label"], calibrated, 1 / 6),
        }
    return {"seed": seed, "rows": rows, "threshold": 1 / 6,
            "split_sizes": {name: len(part) for name, part in parts.items()},
            "data": "synthetic", "stages": comparison}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=6000)
    args = parser.parse_args()
    print(json.dumps(report(args.seed, args.rows), indent=2))
