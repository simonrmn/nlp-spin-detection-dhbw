import re
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spin.data import ROOT, SUFFIX

RESULTS_DIR = ROOT / f"results{SUFFIX}"

FitPredict = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (train_idx, eval_idx) -> P(y=1) for eval_idx

# Cue lists adapted from BioScope hedge cues and Yu et al. 2019 claim-strength cues.
HEDGES = ["may", "might", "could", "suggest", "suggests", "suggested", "appear", "appears", "appeared",
          "potential", "potentially", "possible", "possibly", "trend", "likely", "seem", "seems"]
BENEFIT = ["improved", "improves", "improvement", "effective", "efficacious", "superior", "significantly",
           "reduced", "reduces", "reduction", "beneficial", "benefit", "benefits", "successful", "safe"]
NULL = ["did not", "does not", "no significant", "no difference", "not significant", "not superior",
        "failed", "similar", "ineffective", "no benefit", "no effect"]


def _cue_regex(cues: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(map(re.escape, cues)) + r")\b", re.IGNORECASE)


CUE_REGEXES = [_cue_regex(cues) for cues in (HEDGES, BENEFIT, NULL)]


def lexicon_features(texts: list[str]) -> np.ndarray:
    # shortcut: "not superior" also counts as BENEFIT via "superior", add negation handling if errors show it
    return np.array(
        [[len(r.findall(t)) / max(len(re.findall(r"\w+", t)), 1) for r in CUE_REGEXES] for t in texts]
    )


def lexicon_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def fit_predict(X_train, y_train, X_eval) -> np.ndarray:
    return lexicon_model().fit(X_train, y_train).predict_proba(X_eval)[:, 1]


def run_method(dataset: pd.DataFrame, fit_predict: FitPredict, method: str) -> None:
    """Out-of-fold scores for training rows, final-model scores for test rows -> results/preds_<method>.csv."""
    folds_dir = RESULTS_DIR / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    is_train = (dataset["split"] == "train").to_numpy()
    fold = dataset["fold"].to_numpy()
    parts = []
    for k in sorted(set(fold[is_train])):
        path = folds_dir / f"{method}_fold{k}.csv"
        if not path.exists():
            eval_idx = np.flatnonzero(is_train & (fold == k))
            scores = fit_predict(np.flatnonzero(is_train & (fold != k)), eval_idx)
            pd.DataFrame({"id": dataset["id"].to_numpy()[eval_idx], "score": scores}).to_csv(path, index=False)
            print(f"{method}: fold {k} done")
        parts.append(pd.read_csv(path))
    test_idx = np.flatnonzero(dataset["split"].to_numpy() == "test")
    scores = fit_predict(np.flatnonzero(is_train), test_idx)
    parts.append(pd.DataFrame({"id": dataset["id"].to_numpy()[test_idx], "score": scores}))
    pd.concat(parts, ignore_index=True).to_csv(RESULTS_DIR / f"preds_{method}.csv", index=False)
