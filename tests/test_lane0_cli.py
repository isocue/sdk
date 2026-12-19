"""Unit tests for the standalone Apache-2.0 speaker-cluster CV lane0-audit CLI."""

from __future__ import annotations

import json
import random
from pathlib import Path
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
