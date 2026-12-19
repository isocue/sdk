"""lane0-audit: speaker-cluster CV, fail-closed inputs, golden parity with the reference evaluator, and speed."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pytest

from isocue.cli_lane0 import audit_rows, main


def test_lane0_cli_cv_blocks_noise_inflation_and_missing_cluster_id(tmp_path: Path, capsys) -> None:
    rng = random.Random(99)
    rows = [
        {
            "cluster_id": f"spk_{i // 4}",
            "behavior": [rng.gauss(0.0, 1.0) for _ in range(6)],
            "who": [float(i // 4)],
            "target": 2.0 * float(i // 4) + rng.gauss(0.0, 0.1),
        }
        for i in range(40)
    ]
    p = tmp_path / "sample.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    assert main([str(p), "--metric", "r2", "--folds", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["who_only"] > 0.95
    assert out["within_group"] <= 0.02
    assert out["n_clusters"] == 10

    direct = audit_rows(rows)
    assert direct["n_rows"] == 40

    # Fail closed when cluster_id is missing unless --allow-row-fallback is explicitly passed
    no_cluster_rows = [{k: v for k, v in r.items() if k != "cluster_id"} for r in rows]
    with pytest.raises(ValueError, match="Missing 'cluster_id'"):
        audit_rows(no_cluster_rows)

    p_nc = tmp_path / "no_cluster.json"
    p_nc.write_text(json.dumps(no_cluster_rows), encoding="utf-8")
    assert main([str(p_nc), "--allow-row-fallback"]) == 0
    captured = capsys.readouterr()
    assert "WARN" in captured.err
    assert json.loads(captured.out)["n_clusters"] == 40


def _golden_rows(seed: int, *, binary: bool = False, int_ids: bool = False) -> list[dict]:
    """Stdlib `random.random()` data (stream-stable across Python versions) for pinned golden values."""
    rng = random.Random(seed)
    who_by_cluster = [[rng.random() * 2 - 1 for _ in range(2)] for _ in range(12)]
    rows = []
    for i in range(120):
        c = i % 12
        b = [rng.random() * 2 - 1 for _ in range(5)]
        w = who_by_cluster[c]
        noise = rng.random() - 0.5
        target = (1.0 if b[0] + w[0] + noise > 0 else 0.0) if binary else 1.5 * b[0] - 0.8 * b[1] + 2.0 * w[0] + 0.5 * noise
        rows.append({"cluster_id": c if int_ids else f"spk_{c:02d}", "behavior": b, "who": w, "target": target})
    return rows


@pytest.mark.parametrize(
    ("metric", "seed", "binary", "int_ids", "expected"),
    [
        # (all, who_only, within_group) from the pure-Python reference Lane-0 evaluator (Gauss-Jordan ridge).
        ("r2", 7, False, False, (0.990203, 0.683675, 0.306527)),
        ("r2", 7, False, True, (0.990203, 0.683675, 0.306527)),  # int ids fold in native order, never as str
        ("auc", 11, True, False, (0.942801, 0.80971, 0.133092)),
        ("acc", 13, True, False, (0.85, 0.716667, 0.133333)),
    ],
)
def test_lane0_golden_parity_with_reference_evaluator(metric, seed, binary, int_ids, expected) -> None:
    out = audit_rows(_golden_rows(seed, binary=binary, int_ids=int_ids), metric_kind=metric)
    for key, want in zip(("all", "who_only", "within_group"), expected, strict=True):
        assert abs(out[key] - want) <= 1e-6, (key, out[key], want)


def test_lane0_vectorized_n2000_d64_under_half_second() -> None:
    rng = np.random.default_rng(0)
    clusters = np.arange(2000) % 50
    who = rng.standard_normal((50, 4))[clusters]
    behavior = rng.standard_normal((2000, 64))
    target = behavior[:, 0] + 1.5 * who[:, 0] + 0.5 * rng.standard_normal(2000)
    for metric, y in (("r2", target), ("auc", (target > 0).astype(float))):
        rows = [
            {"cluster_id": f"spk_{c:03d}", "behavior": b.tolist(), "who": w.tolist(), "target": float(t)}
            for c, b, w, t in zip(clusters, behavior, who, y, strict=True)
        ]
        t0 = time.perf_counter()
        out = audit_rows(rows, metric_kind=metric)  # timed end to end, including row -> array conversion
        assert time.perf_counter() - t0 < 0.5, metric
        assert out["n_rows"] == 2000 and out["n_clusters"] == 50 and out["within_group"] > 0.0


def test_lane0_fails_closed_on_invalid_inputs(tmp_path: Path, capsys) -> None:
    rows = _golden_rows(7)
    bad_cases = [
        ({"ridge": 0.0}, "ridge"),
        ({"k_folds": 1}, "k_folds"),
        ({"metric_kind": "f1"}, "Unknown metric"),
    ]
    for kwargs, match in bad_cases:
        with pytest.raises(ValueError, match=match):
            audit_rows(rows, **kwargs)
    with pytest.raises(ValueError, match="NaN/inf"):
        audit_rows([{**rows[0], "behavior": [float("nan")] * 5}, *rows[1:]])
    with pytest.raises(ValueError, match="rectangular"):
        audit_rows([{**rows[0], "behavior": [1.0]}, *rows[1:]])
    with pytest.raises(ValueError, match="one orderable type"):
        audit_rows([{**r, "cluster_id": i if i % 2 else f"s{i}"} for i, r in enumerate(rows)])
    with pytest.raises(ValueError, match="at least 2 distinct"):
        audit_rows([{**r, "cluster_id": "same"} for r in rows])
    with pytest.raises(ValueError, match="'behavior', 'who' and 'target'"):
        audit_rows([{"cluster_id": "a"}])

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{**r, "cluster_id": None} for r in rows]), encoding="utf-8")
    assert main([str(bad)]) == 2
    assert "Missing 'cluster_id'" in capsys.readouterr().err
    huge = tmp_path / "huge.json"
    huge.write_text(json.dumps([{**rows[0], "target": 10**400}, *rows[1:]]), encoding="utf-8")
    assert main([str(huge)]) == 2  # clean error, never a traceback
    assert "rectangular numeric" in capsys.readouterr().err
    assert audit_rows(rows, k_folds=np.int64(3))["cv_folds"] == 3  # numpy ints accepted, like the reference
