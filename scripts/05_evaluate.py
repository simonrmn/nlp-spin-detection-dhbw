import argparse
import sys

import pandas as pd

from spin.data import REGISTRY_PATH, load_dataset
from spin.evaluate import annotator_kappa, gold_errors, join_registry, metrics_cv, metrics_gold, metrics_test, spin_rates
from spin.features import RESULTS_DIR

parser = argparse.ArgumentParser(description="Metrics and error lists for every results/preds_*.csv.")
parser.add_argument("--by", help="registry column to break spin rates down by, e.g. sponsor_type")
args = parser.parse_args()

paths = sorted(RESULTS_DIR.glob("preds_*.csv"))
if not paths:
    sys.exit("No results/preds_*.csv found. Run scripts 02-04 first.")

dataset = load_dataset()
dataset["nct_id"] = dataset["nct_id"].astype(str)
registry = pd.read_csv(REGISTRY_PATH) if REGISTRY_PATH.exists() else None
if args.by and (registry is None or args.by not in registry.columns):
    sys.exit(f"--by {args.by} needs {REGISTRY_PATH} with a column {args.by!r}.")
if registry is not None:
    unmatched = (~dataset["nct_id"].isin(registry["nct_id"].astype(str).str.strip())).sum()
    print(f"{unmatched} of {len(dataset)} rows found no match in {REGISTRY_PATH.name}")
    dataset = join_registry(dataset, registry)

rows, rates = [], []
for path in paths:
    method = path.stem.removeprefix("preds_")
    df = pd.read_csv(path).merge(dataset, on="id")
    rows.append({"method": method} | metrics_cv(df) | metrics_test(df) | metrics_gold(df))
    rates.append(spin_rates(df, args.by).assign(method=method))
    gold_errors(df).to_csv(RESULTS_DIR / f"errors_{method}.csv", index=False)

pd.DataFrame(rows).to_csv(RESULTS_DIR / "metrics.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
columns = ["method", "split", "group", "n_nonsig", "predicted_spin_rate", "human_spin_rate", "label_spin_rate"]
rates = pd.concat(rates, ignore_index=True)[columns]
rates.to_csv(RESULTS_DIR / "spin_rates.csv", index=False)
print(rates.to_string(index=False))
print(f"annotator_kappa: {annotator_kappa(dataset[dataset['split'] == 'test'])}")
