"""Statistics for RQ1 and RQ2 on every results/preds_*.csv.

RQ1: spin rate among nonsignificant trials, with a 95% Wilson interval, per method and split
     (plus the human rate on the hand-labelled test set).
With SPIN_TASK=spin it reads results_spin/ and adds the hand labels of the training trials as a reference row.
RQ2: industry vs. non-industry: rates, difference with a 95% Newcombe interval, odds ratio,
     chi-square test (Fisher's exact test if an expected cell count is < 5), Holm-adjusted p across methods.
Gold: 95% bootstrap intervals for F1 and Cohen's kappa against the human labels (n = 50).

Output: results[_spin]/stats_rq1.csv, stats_rq2.csv, stats_gold.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, norm
from sklearn.metrics import cohen_kappa_score, f1_score

from spin.data import REGISTRY_PATH, TASK, load_dataset
from spin.evaluate import join_registry, nonsig, spin_pred
from spin.features import RESULTS_DIR

parser = argparse.ArgumentParser(description="Confidence intervals and tests for RQ1/RQ2.")
parser.add_argument("--by", default="sponsor_type", help="registry column with exactly two groups")
parser.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for gold F1/kappa")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

Z = norm.ppf(0.975)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return centre - half, centre + half


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """95% interval for p1 - p2 from the two Wilson intervals (Newcombe 1998, method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    m = p.notna().sum()
    adjusted, running = pd.Series(np.nan, index=p.index), 0.0
    for i, idx in enumerate(order):
        if pd.isna(p[idx]):
            continue
        running = max(running, min(1.0, (m - i) * p[idx]))
        adjusted[idx] = running
    return adjusted


def two_group_test(table: np.ndarray) -> tuple[str, float, float]:
    """Returns (test name, p value, odds ratio with 0.5 added to every cell if one is zero)."""
    expected = chi2_contingency(table, correction=False)[3]
    if (expected < 5).any():
        name, p = "fisher", fisher_exact(table)[1]
    else:
        name, p = "chi2", chi2_contingency(table, correction=False)[1]
    t = table + 0.5 if (table == 0).any() else table
    return name, p, (t[0, 0] * t[1, 1]) / (t[0, 1] * t[1, 0])


paths = sorted(RESULTS_DIR.glob("preds_*.csv"))
if not paths:
    sys.exit("No results/preds_*.csv found. Run scripts 02-04 first.")

dataset = load_dataset()
dataset["nct_id"] = dataset["nct_id"].astype(str)
registry = pd.read_csv(REGISTRY_PATH)
if args.by not in registry.columns:
    sys.exit(f"{REGISTRY_PATH} has no column {args.by!r}.")
dataset = join_registry(dataset, registry)
groups = sorted(dataset[args.by].dropna().unique())
if len(groups) != 2:
    sys.exit(f"--by {args.by} needs exactly two groups, found {groups}.")
g1, g2 = groups

# (method, split) -> 0/1 spin per nonsignificant scored trial, plus the human labels on test
series = []
for path in paths:
    method = path.stem.removeprefix("preds_")
    df = pd.read_csv(path).merge(dataset, on="id")
    for split, s in df[nonsig(df) & df["score"].notna()].groupby("split"):
        series.append((method, split, s[args.by], pd.Series(spin_pred(s["score"], s["y"]).astype(int), index=s.index)))
human = dataset[(dataset["split"] == "test") & nonsig(dataset) & dataset["spin"].notna()]
series.insert(0, ("human", "test", human[args.by], human["spin"].astype(int)))
if TASK == "spin":  # the hand spin labels of the training trials: a direct measurement, not a model
    labels = dataset[dataset["split"] == "train"]
    series.insert(1, ("hand_labels", "train", labels[args.by], labels["spin"].astype(int)))
REFERENCES = {"human", "hand_labels"}

rq1, rq2 = [], []
for method, split, group, spin in series:
    k, n = int(spin.sum()), len(spin)
    lo, hi = wilson(k, n)
    rq1.append({"method": method, "split": split, "n": n, "spin": k, "rate": k / n, "ci_low": lo, "ci_high": hi})

    a, b = spin[group == g1], spin[group == g2]
    k1, n1, k2, n2 = int(a.sum()), len(a), int(b.sum()), len(b)
    table = np.array([[k1, n1 - k1], [k2, n2 - k2]])
    test, p, odds = two_group_test(table)
    d_lo, d_hi = newcombe(k1, n1, k2, n2)
    rq2.append({
        "method": method, "split": split,
        f"n_{g1}": n1, f"rate_{g1}": k1 / n1, f"n_{g2}": n2, f"rate_{g2}": k2 / n2,
        "diff": k1 / n1 - k2 / n2, "diff_ci_low": d_lo, "diff_ci_high": d_hi,
        "odds_ratio": odds, "test": test, "p": p,
    })

rq1, rq2 = pd.DataFrame(rq1), pd.DataFrame(rq2)
rq2["p_holm"] = np.nan
for split, idx in rq2[~rq2["method"].isin(REFERENCES)].groupby("split").groups.items():
    rq2.loc[idx, "p_holm"] = holm(rq2.loc[idx, "p"])

# bootstrap F1 and kappa on the gold rows (nonsignificant, human-labelled test trials)
rng = np.random.default_rng(args.seed)
gold = []
for path in paths:
    method = path.stem.removeprefix("preds_")
    df = pd.read_csv(path).merge(dataset, on="id")
    rows = df[(df["split"] == "test") & nonsig(df) & df["spin"].notna() & df["score"].notna()]
    h, m = rows["spin"].astype(int).to_numpy(), (rows["score"] >= 0.5).astype(int).to_numpy()
    f1s, kappas = [], []
    for _ in range(args.boot):
        i = rng.integers(0, len(h), len(h))
        if len(set(h[i])) < 2:
            continue
        f1s.append(f1_score(h[i], m[i], zero_division=0))
        kappas.append(cohen_kappa_score(h[i], m[i]))
    gold.append({
        "method": method, "n": len(h),
        "f1": f1_score(h, m, zero_division=0), "f1_ci_low": np.percentile(f1s, 2.5), "f1_ci_high": np.percentile(f1s, 97.5),
        "kappa": cohen_kappa_score(h, m), "kappa_ci_low": np.percentile(kappas, 2.5), "kappa_ci_high": np.percentile(kappas, 97.5),
    })
gold = pd.DataFrame(gold)

RESULTS_DIR.mkdir(exist_ok=True)
for name, table in [("rq1", rq1), ("rq2", rq2), ("gold", gold)]:
    table.to_csv(RESULTS_DIR / f"stats_{name}.csv", index=False)
    print(f"\n== {name} ==")
    print(table.round(3).to_string(index=False))
