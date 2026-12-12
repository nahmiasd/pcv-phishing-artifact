"""Lightweight local classification heads (LogReg, GBDT) and TF-IDF baseline matching Appendix B."""

from __future__ import annotations

import numpy as np
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from pcv.config import SEED


def make_logreg(c: float = 1.0, seed: int = SEED) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed),
    )


def make_catboost(seed: int = SEED, monotone: bool = False, n_features: int | None = None) -> CatBoostClassifier:
    kwargs: dict = dict(
        iterations=350,
        learning_rate=0.05,
        depth=5,
        auto_class_weights="Balanced",
        random_seed=seed,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    if monotone and n_features is not None:
        kwargs["monotone_constraints"] = [1] * n_features
    return CatBoostClassifier(**kwargs)


def make_tfidf_lr(seed: int = SEED) -> Pipeline:
    vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True, min_df=2)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True, min_df=3)),
        ]
    )
    return make_pipeline(
        vec,
        LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", random_state=seed),
    )


def fit_and_score_head(
    head_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval_dict: dict[str, np.ndarray],
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Fit a tabular head ('lr' = LogReg, 'catboost' = GBDT) and return P(y=1) per split.
    Preserves all-NaN rows as NaN so pessimistic scoring penalizes completely failed items."""
    dtype = np.float32 if X_train.shape[1] > 128 else np.float64
    X_tr = np.asarray(X_train, dtype=dtype)
    y_tr = np.asarray(y_train, dtype=int)
    valid_tr = ~np.all(~np.isfinite(X_tr), axis=1)
    X_tr_fit, y_tr_fit = X_tr[valid_tr], y_tr[valid_tr]

    if head_name == "lr":
        if X_tr.shape[1] > 128:
            clf = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed),
            )
        else:
            clf = make_logreg(c=1.0, seed=seed)
        clf.fit(X_tr_fit, y_tr_fit)
    elif head_name == "catboost":
        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_tr_fit)
        proj = PCA(n_components=128, random_state=seed) if X_tr_imp.shape[1] > 128 else None
        if proj is not None:
            X_tr_imp = proj.fit_transform(X_tr_imp)
        cb = make_catboost(seed=seed)
        cb.fit(X_tr_imp, y_tr_fit)
        clf = (imp, proj, cb)
    else:
        raise ValueError(f"Unknown head_name={head_name!r}")

    preds: dict[str, np.ndarray] = {}
    for split_name, X_ev in X_eval_dict.items():
        X_e = np.asarray(X_ev, dtype=dtype)
        all_nan = np.all(~np.isfinite(X_e), axis=1)
        out = np.full(len(X_e), np.nan, dtype=np.float64)
        ok_idx = ~all_nan
        if np.any(ok_idx):
            if isinstance(clf, tuple):
                imp, proj, cb = clf
                X_sub = imp.transform(X_e[ok_idx])
                if proj is not None:
                    X_sub = proj.transform(X_sub)
                out[ok_idx] = cb.predict_proba(X_sub)[:, 1]
            else:
                out[ok_idx] = clf.predict_proba(X_e[ok_idx])[:, 1]
        preds[split_name] = out
    return preds
