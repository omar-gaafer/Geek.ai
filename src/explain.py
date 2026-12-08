"""
explain.py
==========
SHAP explanations for the tuned tree model. Used by the Phase 2 notebook and the demo.

The pipeline one-hot encodes the TLD into many columns (tld_com, tld_xyz, ...). For people,
those columns are summed back into ONE "tld" contribution, so every explanation has exactly
the 13 features of feature_extractor.py.

    ex = HostExplainer(pipeline)
    e  = ex.explain(X)            # shap.Explanation, values in log-odds
    ex.reasons(e[0])              # plain-English top reasons for one row
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from feature_extractor import HOST_NUMERIC_FEATURES, HOST_CATEGORICAL_FEATURES

FEATURE_NAMES = HOST_NUMERIC_FEATURES + HOST_CATEGORICAL_FEATURES

READABLE = {
    "host_length": "domain length",
    "num_labels": "number of dot-separated parts",
    "num_hyphens": "number of hyphens",
    "num_digits": "number of digits",
    "digit_ratio": "share of digits",
    "vowel_ratio": "share of vowels",
    "entropy": "randomness (entropy)",
    "longest_label": "longest part length",
    "is_ip": "IP address instead of a name",
    "has_punycode": "punycode (xn--) look-alike",
    "num_sensitive_words": "words like login/verify/secure",
    "is_free_hosting": "free hosting platform",
    "tld": "top-level domain",
}


class HostExplainer:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        names = list(self.prep.get_feature_names_out())
        self.num_idx = [names.index(f"num__{f}") for f in HOST_NUMERIC_FEATURES]
        self.cat_idx = [i for i, n in enumerate(names) if n.startswith("cat__")]
        self.tree = shap.TreeExplainer(self.model)
        ev = self.tree.expected_value
        self.base_value = float(np.ravel(ev)[-1])

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.prep.transform(X[FEATURE_NAMES])
        if hasattr(Xt, "toarray"):
            # XGBoost treats zeros of a sparse matrix as missing, so explaining a densified copy
            # would explain a different model path. The pipeline must output dense data.
            raise ValueError("Preprocessor returns a sparse matrix; build it with sparse_threshold=0")
        return np.asarray(Xt)

    def explain(self, X: pd.DataFrame) -> shap.Explanation:
        Xt = self._transform(X)
        sv = np.asarray(self.tree.shap_values(Xt))
        if sv.ndim == 3:                       # some versions return one array per class
            sv = sv[..., -1]
        values = np.column_stack([sv[:, self.num_idx], sv[:, self.cat_idx].sum(axis=1)])
        data = np.column_stack([X[HOST_NUMERIC_FEATURES].to_numpy(dtype=float),
                                np.full(len(X), np.nan)])           # numeric (for colouring)
        display = np.column_stack([X[HOST_NUMERIC_FEATURES].round(3).to_numpy(dtype=object),
                                   X["tld"].to_numpy(dtype=object)])  # shown in waterfall
        return shap.Explanation(values=values, base_values=np.full(len(X), self.base_value),
                                data=data, display_data=display, feature_names=FEATURE_NAMES)

    def margin(self, X: pd.DataFrame) -> np.ndarray:
        """The full pipeline's prediction in log-odds (what the SHAP values must add up to)."""
        p = np.clip(self.pipeline.predict_proba(X[FEATURE_NAMES])[:, 1], 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    @staticmethod
    def reasons(row: shap.Explanation, top: int = 3) -> list[str]:
        """Plain-English reasons for one explained row, strongest first."""
        order = np.argsort(-np.abs(row.values))[:top]
        out = []
        for i in order:
            name = row.feature_names[i]
            shown = row.display_data[i] if row.display_data is not None else row.data[i]
            if name == "tld":
                shown = f".{shown}"
            direction = "towards PHISHING" if row.values[i] > 0 else "towards SAFE"
            out.append(f"{READABLE.get(name, name)} = {shown}  →  {direction} ({row.values[i]:+.2f})")
        return out
