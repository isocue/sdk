"""Standalone Apache-2.0 `lane0-audit` CLI: speaker-cluster k-fold CV confound auditing (vectorized numpy).

Numerically identical (<= 1e-6) to the private reference evaluator's Lane-0: same deterministic cluster folds
(sorted unique ids in native order, dealt round-robin), the same centered ridge normal equations solved with
`np.linalg.solve`, and exact tie-aware AUC. Inputs that are ragged, non-numeric or NaN/inf fail closed.
"""

from __future__ import annotations

import argparse
import json
import math
import operator
import sys
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from isocue import __version__

METRIC_KINDS = ("r2", "auc", "acc")


def _finite(values: Any, name: str, ndim: int) -> np.ndarray:
    """float64 array of exactly `ndim` dims; ragged, non-numeric or NaN/inf input fails closed (never imputed)."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"'{name}' must be rectangular numeric data: {exc}") from None
    if arr.ndim != ndim:
        shape = "a list of numbers per row" if ndim == 2 else "one number per row"
        raise ValueError(f"'{name}' must be {shape} (got array shape {arr.shape})")
    if not np.isfinite(arr).all():
        raise ValueError(f"'{name}' contains NaN/inf: drop unreadable rows upstream (lane0-audit never imputes)")
    return arr


def _assign_folds(cluster_ids: Sequence[Hashable], k_folds: int) -> tuple[np.ndarray, int]:
    """Deterministic speaker-cluster folds: sorted unique ids (native order, never stringified) dealt round-robin."""
    try:
        unique = sorted(set(cluster_ids))
    except TypeError as exc:
        raise ValueError(f"cluster_id values must be hashable and of one orderable type (all str or all int): {exc}") from None
    n_folds = min(k_folds, len(unique))
    if n_folds < 2:
        raise ValueError("lane0-audit requires at least 2 distinct speaker clusters")
    fold_of = {cid: idx % n_folds for idx, cid in enumerate(unique)}
    return np.fromiter((fold_of[c] for c in cluster_ids), dtype=np.intp, count=len(cluster_ids)), n_folds


def _oof_predictions(x: np.ndarray, y: np.ndarray, folds: np.ndarray, n_folds: int, ridge: float) -> np.ndarray:
    """Out-of-fold ridge predictions with an unpenalized intercept (never in-sample).

    Solves (Xc^T Xc + ridge*I) w = Xc^T yc on fold-centered data, intercept = mean(y) - mean(x) @ w: the same
    unique minimizer as the augmented [1, X] system penalized by diag(0, ridge, ..., ridge), better conditioned.
    """
    oof = np.empty_like(y)
    for fold in range(n_folds):
        held = folds == fold
        x_tr, y_tr = x[~held], y[~held]
        x_mean, y_mean = x_tr.mean(axis=0), y_tr.mean()
        xc = x_tr - x_mean
        gram = xc.T @ xc
        gram[np.diag_indices_from(gram)] += ridge
        coef = np.linalg.solve(gram, xc.T @ (y_tr - y_mean))
        oof[held] = y_mean + (x[held] - x_mean) @ coef
    return oof


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Pairwise (Mann-Whitney) AUC with half credit for ties, counted exactly in O(n log n)."""
    is_pos = y_true >= 0.5
    pos, neg = y_score[is_pos], np.sort(y_score[~is_pos])
    if pos.size == 0 or neg.size == 0:
        return 0.5
    below = np.searchsorted(neg, pos, side="left")
    ties = np.searchsorted(neg, pos, side="right") - below
    return float(below.sum() + 0.5 * ties.sum()) / (pos.size * neg.size)


def _score(y: np.ndarray, pred: np.ndarray, metric_kind: str) -> float:
    if metric_kind == "r2":
        centered = y - y.mean()
        sst = float(centered @ centered)
        if sst <= 1e-12:
            return 0.0
        resid = y - pred
        return 1.0 - float(resid @ resid) / sst
    if metric_kind == "auc":
        return _roc_auc(y, pred)
    return float(np.mean((pred >= 0.5) == (y >= 0.5)))


def _cv_score(x: np.ndarray, y: np.ndarray, folds: np.ndarray, n_folds: int, metric_kind: str, ridge: float) -> float:
    oof = _oof_predictions(x, y, folds, n_folds, ridge)
    score = _score(y, oof, metric_kind)
    if not (np.isfinite(oof).all() and math.isfinite(score)):
        raise ValueError("lane0-audit produced non-finite predictions (feature-scale overflow): rescale features")
    return score


def audit_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric_kind: str = "r2",
    k_folds: int = 5,
    ridge: float = 1.0,
    allow_row_fallback: bool = False,
) -> dict[str, float | int | str]:
    """Speaker-cluster CV Lane-0 triad (all / who_only / within_group) over {behavior, who, target, cluster_id} rows.

    `within_group` is the out-of-fold lift of behavior over static `who` cues (never clamped). Fails closed on a
    missing `cluster_id` unless `allow_row_fallback=True` (then every row is its own cluster), on k_folds < 2,
    ridge <= 0, and on ragged or non-finite inputs.
    """
    if metric_kind not in METRIC_KINDS:
        raise ValueError(f"Unknown metric '{metric_kind}' (expected one of {METRIC_KINDS})")
    try:
        k_folds = operator.index(k_folds)
    except TypeError:
        raise ValueError(f"k_folds must be an integer >= 2, got {k_folds!r}") from None
    if k_folds < 2:
        raise ValueError(f"k_folds must be an integer >= 2, got {k_folds!r}")
    ridge = float(ridge)
    if not (math.isfinite(ridge) and ridge > 0.0):
        raise ValueError(f"ridge must be finite and > 0 (keeps every fold's normal equations definite), got {ridge}")
    if not rows:
        raise ValueError("lane0-audit needs a non-empty list of rows")
    try:
        behavior = _finite([r["behavior"] for r in rows], "behavior", ndim=2)
        who = _finite([r["who"] for r in rows], "who", ndim=2)
        y = _finite([r["target"] for r in rows], "target", ndim=1)
        cluster_ids = [r.get("cluster_id") for r in rows]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"every row must be an object with 'behavior', 'who' and 'target' (problem: {exc!r})") from None

    if any(cid is None for cid in cluster_ids):
        if not allow_row_fallback:
            raise ValueError(
                "Missing 'cluster_id' on one or more rows. Pass --allow-row-fallback only if every row is an independent speaker."
            )
        print("[WARN] Missing 'cluster_id' on input rows; falling back to row-level CV (--allow-row-fallback).", file=sys.stderr)
        cluster_ids = [f"row_{i}" for i in range(len(rows))]

    folds, n_folds = _assign_folds(cluster_ids, k_folds)
    score_all = _cv_score(np.hstack((behavior, who)), y, folds, n_folds, metric_kind, ridge)
    score_who = _cv_score(who, y, folds, n_folds, metric_kind, ridge)
    return {
        "metric_kind": metric_kind,
        "cv_folds": n_folds,
        "all": round(score_all, 6),
        "who_only": round(score_who, 6),
        "within_group": round(score_all - score_who, 6),
        "n_rows": len(rows),
        "n_clusters": len(set(cluster_ids)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lane0-audit",
        description="Speaker-cluster k-fold CV auditor exposing static 'who' (room/appearance/camera) shortcuts.",
    )
    parser.add_argument("input_json", type=Path, help="JSON list of {behavior, who, target, cluster_id} objects.")
    parser.add_argument("--metric", choices=METRIC_KINDS, default="r2")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument(
        "--allow-row-fallback",
        action="store_true",
        help="Explicitly allow row-level CV when cluster_id is absent (logs warning to stderr).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)
    try:
        rows = json.loads(args.input_json.read_text(encoding="utf-8"))
        result = audit_rows(
            rows,
            metric_kind=args.metric,
            k_folds=args.folds,
            ridge=args.ridge,
            allow_row_fallback=args.allow_row_fallback,
        )
    except (OSError, ValueError) as exc:
        print(f"lane0-audit: error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
