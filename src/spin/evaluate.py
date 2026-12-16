import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score, roc_auc_score

from spin.data import TASK


def spin_pred(score, y, task: str = TASK) -> np.ndarray:
    """significance: spin = sounds successful (score >= 0.5) although the trial was not significant (y == 0).
    spin: the score already is P(spin), so spin = score >= 0.5."""
    flagged = np.asarray(score, dtype=float) >= 0.5
    return flagged if task == "spin" else flagged & (np.asarray(y, dtype=int) == 0)


def nonsig(df: pd.DataFrame, task: str = TASK) -> pd.Series:
    """Rows of nonsignificant trials. In the spin task every row is one (y is the spin label there)."""
    return pd.Series(True, index=df.index) if task == "spin" else df["y"] == 0


def _auc_f1(rows: pd.DataFrame) -> tuple[float, float]:
    # --limit dry runs and small folds can leave a single class, where both metrics are undefined
    if rows["y"].nunique() < 2:
        return float("nan"), float("nan")
    return roc_auc_score(rows["y"], rows["score"]), f1_score(rows["y"], rows["score"] >= 0.5, average="macro")


def metrics_cv(df: pd.DataFrame) -> dict:
    """AUC and macro-F1 per fold on scored training rows, then mean and SD over folds."""
    train = df[(df["split"] == "train") & df["score"].notna()]
    per_fold = pd.DataFrame([_auc_f1(fold) for _, fold in train.groupby("fold")], columns=["auc", "f1"])
    return {
        "cv_auc_mean": per_fold["auc"].mean(), "cv_auc_sd": per_fold["auc"].std(),
        "cv_f1_mean": per_fold["f1"].mean(), "cv_f1_sd": per_fold["f1"].std(),
        "cv_n": len(train),
    }


def metrics_test(df: pd.DataFrame) -> dict:
    test = df[df["split"] == "test"]
    scored = test.dropna(subset=["score"])
    auc, f1 = _auc_f1(scored)
    return {"test_auc": auc, "test_f1": f1, "test_n": len(test), "test_n_missing": len(test) - len(scored)}


def _gold_rows(df: pd.DataFrame, task: str = TASK) -> pd.DataFrame:
    """Nonsignificant test rows: the only trials where the human `spin` label and 'sounds successful' agree in meaning."""
    return df[(df["split"] == "test") & nonsig(df, task)]


def metrics_gold(df: pd.DataFrame, task: str = TASK) -> dict:
    gold = _gold_rows(df, task)
    labelled = gold[gold["spin"].notna()]
    scored = labelled.dropna(subset=["score"])
    result = {"gold_n": len(labelled), "gold_n_unlabelled": len(gold) - len(labelled)}
    if scored.empty:
        return result | dict.fromkeys(["gold_precision", "gold_recall", "gold_f1", "gold_kappa"], float("nan"))
    human = scored["spin"].astype(int)
    predicted = (scored["score"] >= 0.5).astype(int)
    return result | {
        "gold_precision": precision_score(human, predicted, zero_division=0),
        "gold_recall": recall_score(human, predicted, zero_division=0),
        "gold_f1": f1_score(human, predicted, zero_division=0),
        "gold_kappa": cohen_kappa_score(human, predicted),
    }


def gold_errors(df: pd.DataFrame, task: str = TASK) -> pd.DataFrame:
    """The rows metrics_gold scores, where the model disagrees with the human label."""
    rows = _gold_rows(df, task).dropna(subset=["spin", "score"])
    columns = ["id", "nct_id", "conclusion", "p_value", "score", "spin"] + [c for c in ["strategies"] if c in df.columns]
    return rows.loc[(rows["score"] >= 0.5).astype(int) != rows["spin"].astype(int), columns]


def annotator_kappa(gold: pd.DataFrame) -> float | None:
    if not {"spin_a", "spin_b"} <= set(gold.columns):
        return None
    both = gold.dropna(subset=["spin_a", "spin_b"])
    return float(cohen_kappa_score(both["spin_a"].astype(int), both["spin_b"].astype(int)))


def join_registry(df: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    registry = registry.assign(nct_id=registry["nct_id"].astype(str).str.strip())
    return df.merge(registry, on="nct_id", how="left", validate="many_to_one")


def spin_rates(df: pd.DataFrame, by: str | None = None, task: str = TASK) -> pd.DataFrame:
    """Predicted spin rate among nonsignificant scored trials, per split and group, next to the labelled rate:
    human on test, and in the spin task the hand label rate on train."""
    scored = df[nonsig(df, task) & df["score"].notna()]
    rows = []
    for split, rows_in_split in scored.groupby("split"):
        groups = [("all", rows_in_split)] + (list(rows_in_split.groupby(by, dropna=False)) if by else [])
        for group, g in groups:
            labelled = g["spin"].dropna().astype(int)
            rows.append({
                "split": split,
                "group": str(group),
                "n_nonsig": len(g),
                "predicted_spin_rate": spin_pred(g["score"], g["y"], task).mean(),
                "human_spin_rate": labelled.mean() if split == "test" and len(labelled) else float("nan"),
                "label_spin_rate": labelled.mean() if split == "train" and len(labelled) else float("nan"),
            })
    return pd.DataFrame(rows, columns=["split", "group", "n_nonsig", "predicted_spin_rate", "human_spin_rate",
                                       "label_spin_rate"])
