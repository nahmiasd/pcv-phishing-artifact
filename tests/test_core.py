"""Unit tests verifying canonicalization, rubric schemas, pessimistic scoring, calibration, and manifests."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pcv.config import ENSEMBLE_MODELS, KGS_DIR, MANIFESTS_DIR, PCV_KEYS, SYNTHETIC_DIR  # noqa: E402
from pcv.metrics import (  # noqa: E402
    clopper_pearson_ci_pct,
    delong_roc_test,
    krippendorff_alpha_interval,
    oracle_tpr_at_fpr,
    pessimistic_scores,
    select_heldout_threshold,
)
from pcv.prompts import PCV_SCHEMA, VARIANTS  # noqa: E402
from pcv.text_clean import clean_email_symmetric, extract_format_features, has_http_url  # noqa: E402


def test_canonicalizer_preserves_href_and_deplaceholders() -> None:
    html = '<p>Please <a href="https://sso.alderwick.example/reset">verify now</a>.</p>'
    out = clean_email_symmetric("Subject: Action Needed", html)
    assert out.startswith("Subject: Action Needed\n\n")
    assert "verify now (https://sso.alderwick.com/reset)" in out
    assert has_http_url(out)


def test_format_features_shape_and_finite() -> None:
    X = extract_format_features(["Subject: Hello\n\nSimple body!", "Subject: Urgent?\n\n12345"])
    assert X.shape == (2, 12)
    assert np.all(np.isfinite(X))


def test_rubric_schema_exact_nine_keys() -> None:
    props = PCV_SCHEMA["json_schema"]["schema"]["properties"]
    assert list(props.keys()) == list(PCV_KEYS)
    assert len(PCV_KEYS) == 9
    assert len(ENSEMBLE_MODELS) == 3
    for k in PCV_KEYS:
        assert props[k]["enum"] == [0, 1, 2, 3]
        assert k in VARIANTS["pcv"].system_prompt
        assert k in VARIANTS["direct_rubric_1d"].system_prompt


def test_pessimistic_scoring_and_threshold() -> None:
    y = np.array([1, 1, 0, 0])
    s = np.array([0.8, np.nan, 0.2, np.nan])
    adj, n_pos, n_neg = pessimistic_scores(y, s)
    assert (n_pos, n_neg) == (1, 1)
    assert adj[1] < adj[2] and adj[3] > adj[0]

    neg = np.linspace(0.0, 0.99, 1000)
    thr = select_heldout_threshold(neg, 0.01)
    assert np.mean(neg >= thr) <= 0.01 + 1e-12

    tpr, fpr, fp = oracle_tpr_at_fpr(np.array([0.995, 0.5]), neg, 0.01)
    assert fpr <= 0.01 + 1e-12 and fp <= 10 and tpr == 0.5


def test_krippendorff_alpha_and_stats() -> None:
    perfect = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=float)
    assert abs(krippendorff_alpha_interval(perfect) - 1.0) < 1e-9
    lo, hi = clopper_pearson_ci_pct(0, 100)
    assert lo == 0.0 and 0.0 < hi < 5.0
    diff, pval = delong_roc_test(np.array([1, 1, 1, 0, 0, 0]), np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]), np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]))
    assert diff == 0.0 and pval == 1.0


def test_artifact_manifests_kgs_and_synthetic_counts() -> None:
    assert (KGS_DIR / "alderwick_systems_xl.json").exists()
    assert (KGS_DIR / "streamvibe_corporatebench.json").exists()
    assert (KGS_DIR / "synthorg10_kgs.json").exists()

    with gzip.open(MANIFESTS_DIR / "dataset_manifest.jsonl.gz", "rt", encoding="utf-8") as fh:
        mf = [json.loads(l) for l in fh if l.strip()]
    assert len(mf) == 45888
    assert all("text" not in r for r in mf)

    for fname, expected_n in [
        ("paired_workflows_3882.jsonl.gz", 3882),
        ("synthorg10_2000.jsonl.gz", 2000),
        ("recon_kg_334.jsonl.gz", 334),
    ]:
        with gzip.open(SYNTHETIC_DIR / fname, "rt", encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        assert len(rows) == expected_n, f"{fname}: expected {expected_n}, got {len(rows)}"
