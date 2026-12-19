"""Standalone Apache-2.0 `lane0-audit` CLI: speaker-cluster k-fold CV confound auditing."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence


def _solve_ridge(x: Sequence[Sequence[float]], y: Sequence[float], ridge: float = 1.0) -> list[float]:
    n = len(y)
    xm = [[1.0, *row] for row in x]
    p = len(xm[0])
    a = [[sum(xm[k][i] * xm[k][j] for k in range(n)) for j in range(p)] for i in range(p)]
    b = [sum(xm[k][i] * y[k] for k in range(n)) for i in range(p)]
    for i in range(1, p):
        a[i][i] += ridge
    mat = [a[i][:] + [b[i]] for i in range(p)]
    for i in range(p):
        piv_row = max(range(i, p), key=lambda r: abs(mat[r][i]))
        mat[i], mat[piv_row] = mat[piv_row], mat[i]
        piv = mat[i][i]
        if abs(piv) < 1e-12:
            continue
        for j in range(i, p + 1):
            mat[i][j] /= piv
        for r in range(p):
            if r != i:
                fac = mat[r][i]
                for j in range(i, p + 1):
                    mat[r][j] -= fac * mat[i][j]
    return [mat[i][p] for i in range(p)]


def _roc_auc(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    pos = [s for y, s in zip(y_true, y_score) if y >= 0.5]
    neg = [s for y, s in zip(y_true, y_score) if y < 0.5]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _cv_score(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    metric_kind: str = "r2",
    k_folds: int = 5,
    ridge: float = 1.0,
) -> float:
    unique_clusters = sorted(set(cluster_ids))
    n_folds = min(k_folds, len(unique_clusters))
    if n_folds < 2:
        raise ValueError("lane0-audit requires at least 2 distinct speaker clusters")
    c2f = {cid: idx % n_folds for idx, cid in enumerate(unique_clusters)}
    oof = [0.0] * len(targets)
    for f in range(n_folds):
        tr = [i for i, c in enumerate(cluster_ids) if c2f[c] != f]
        va = [i for i, c in enumerate(cluster_ids) if c2f[c] == f]
        beta = _solve_ridge([features[i] for i in tr], [targets[i] for i in tr], ridge=ridge)
        for i in va:
            row = features[i]
            oof[i] = beta[0] + sum(beta[j + 1] * row[j] for j in range(len(row)))
    if metric_kind == "r2":
        mean_y = sum(targets) / len(targets)
        sst = sum((y - mean_y) ** 2 for y in targets)
        if sst <= 1e-12:
            return 0.0
        val = 1.0 - sum((y - p) ** 2 for y, p in zip(targets, oof)) / sst
    elif metric_kind == "auc":
        val = _roc_auc(targets, oof)
    elif metric_kind == "acc":
        val = sum(1 for y, p in zip(targets, oof) if (p >= 0.5) == (y >= 0.5)) / len(targets)
    else:
        raise ValueError(f"Unknown metric '{metric_kind}'")
    return 0.0 if math.isnan(val) else val


def audit_rows(
    rows: list[dict],
    *,
    metric_kind: str = "r2",
    k_folds: int = 5,
    ridge: float = 1.0,
    allow_row_fallback: bool = False,
) -> dict[str, float | int | str]:
    """Compute speaker-cluster CV Lane-0 (all / who_only / within_group) over {behavior, who, target, cluster_id}."""
    behavior = [r["behavior"] for r in rows]
    who = [r["who"] for r in rows]
    targets = [float(r["target"]) for r in rows]

    missing_cluster = any("cluster_id" not in r or r["cluster_id"] is None for r in rows)
    if missing_cluster:
        if not allow_row_fallback:
            raise ValueError(
                "Missing 'cluster_id' on one or more rows. Pass --allow-row-fallback only if every row is an independent speaker."
            )
        print(
            "[WARN] Missing 'cluster_id' on input rows; falling back to row-level CV (--allow-row-fallback).",
            file=sys.stderr,
        )
        clusters = [str(r.get("cluster_id", f"row_{i}")) for i, r in enumerate(rows)]
    else:
        clusters = [str(r["cluster_id"]) for r in rows]

    combined = [list(b) + list(w) for b, w in zip(behavior, who, strict=True)]

    score_all = _cv_score(combined, targets, clusters, metric_kind=metric_kind, k_folds=k_folds, ridge=ridge)
    score_who = _cv_score(who, targets, clusters, metric_kind=metric_kind, k_folds=k_folds, ridge=ridge)
    return {
        "metric_kind": metric_kind,
        "cv_folds": min(k_folds, len(set(clusters))),
        "all": round(score_all, 6),
        "who_only": round(score_who, 6),
        "within_group": round(score_all - score_who, 6),
        "n_rows": len(rows),
        "n_clusters": len(set(clusters)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lane0-audit",
        description="Speaker-cluster k-fold CV auditor exposing static 'who' (room/appearance/camera) shortcuts.",
    )
    parser.add_argument("input_json", type=Path, help="JSON list of {behavior, who, target, cluster_id} objects.")
    parser.add_argument("--metric", choices=["r2", "auc", "acc"], default="r2")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument(
        "--allow-row-fallback",
        action="store_true",
        help="Explicitly allow row-level CV when cluster_id is absent (logs warning to stderr).",
    )
    args = parser.parse_args(argv)

    rows = json.loads(args.input_json.read_text(encoding="utf-8"))
    result = audit_rows(
        rows,
        metric_kind=args.metric,
        k_folds=args.folds,
        ridge=args.ridge,
        allow_row_fallback=args.allow_row_fallback,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
