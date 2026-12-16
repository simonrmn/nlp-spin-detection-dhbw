import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 5
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
# Approach 1 "significance" (default): y = primary endpoint significant, spin is derived afterwards.
# Approach 2 "spin": y = the spin label itself; training rows are nonsignificant trials labelled by the
# rule-based KI labelling (data/training_spin.csv), test rows use the human `spin` label.
# Set with the environment variable SPIN_TASK; each approach has its own dataset, results and LLM cache.
TASKS = ("significance", "spin")
TASK = os.environ.get("SPIN_TASK", "significance")
if TASK not in TASKS:
    sys.exit(f"SPIN_TASK must be one of {TASKS}, got {TASK!r}")
SUFFIX = "" if TASK == "significance" else f"_{TASK}"
DATASET_PATH = DATA_DIR / f"dataset{SUFFIX}.csv"
REGISTRY_PATH = DATA_DIR / "registry.csv"
TRAINING_FILE = f"training{SUFFIX}.csv"
SPIN = "spin"
TRAINING_COLUMNS = ["nct_id", "conclusion", "p_value"] + ([SPIN] if TASK == "spin" else [])
TEST_COLUMNS = ["nct_id", "conclusion", "p_value", "spin"]
TEST_OPTIONAL = ["spin_a", "spin_b", "strategies"]
# Optional 0/1 column in training.csv and test.csv. If present, it defines y instead of p < 0.05,
# so registry entries such as "<0.05" (stored as p_value = 0.05) count as significant.
SIGNIFICANT = "significant"


def read_raw(name: str, columns: list[str]) -> pd.DataFrame:
    """Read data/<name>, or exit with a message naming the file and its columns."""
    path = DATA_DIR / name
    expected = f"Expected columns: {', '.join(columns)}"
    if not path.exists():
        sys.exit(f"Missing input file: {path}\n{expected}")
    df = pd.read_csv(path)
    if missing := [c for c in columns if c not in df.columns]:
        sys.exit(f"{path} lacks columns {missing}\n{expected}")
    return df


def _clean(df: pd.DataFrame, columns: list[str], name: str, task: str = TASK) -> pd.DataFrame:
    df = df[columns].copy()
    is_text = df["conclusion"].map(lambda t: isinstance(t, str) and t.strip() != "")
    p = pd.to_numeric(df["p_value"], errors="coerce")
    valid = is_text & p.between(0, 1)
    if task == "spin":
        valid &= pd.to_numeric(df[SPIN], errors="coerce").isin([0, 1])
    print(f"{name}: dropped {(~valid).sum()} invalid rows")
    df = df[valid].assign(p_value=p[valid].astype(float))
    df["conclusion"] = df["conclusion"].str.strip()
    df["nct_id"] = df["nct_id"].astype(str).str.strip()
    if task == "spin":
        df[SPIN] = df[SPIN].astype(float).astype(int)
        df["y"] = df[SPIN]
        df = df.drop(columns=[c for c in [SIGNIFICANT] if c in df.columns])
    elif SIGNIFICANT in df.columns:
        df["y"] = df[SIGNIFICANT].astype(str).str.strip().str.lower().isin(["1", "1.0", "true"]).astype(int)
        df = df.drop(columns=SIGNIFICANT)
    else:
        df["y"] = (df["p_value"] < 0.05).astype(int)
    return df


def build_dataset(training: pd.DataFrame, test: pd.DataFrame, task: str = TASK) -> pd.DataFrame:
    """task "spin": y is the spin label, so test rows without a human label are dropped."""
    columns = ["nct_id", "conclusion", "p_value"] + ([SPIN] if task == "spin" else [])
    train = _clean(training, columns + [c for c in [SIGNIFICANT] if c in training.columns], "training", task)
    optional = [c for c in TEST_OPTIONAL if c in test.columns]
    test = _clean(test, TEST_COLUMNS + optional + [c for c in [SIGNIFICANT] if c in test.columns], "test", task)
    test = test.reset_index(drop=True)

    labels_per_text = train.groupby("conclusion")["y"].transform("nunique")
    conflicting = labels_per_text > 1
    n_conflicting = train.loc[conflicting, "conclusion"].nunique()
    train = train[~conflicting]
    n_before = len(train)
    train = train.drop_duplicates("conclusion")
    print(f"training: dropped all copies of {n_conflicting} texts with conflicting labels")
    print(f"training: removed {n_before - len(train)} duplicate copies with agreeing labels")

    leaked = train["nct_id"].isin(test["nct_id"]) | train["conclusion"].isin(test["conclusion"])
    print(f"training: dropped {leaked.sum()} rows that also appear in test")
    train = train[~leaked].reset_index(drop=True)
    assert not set(train["nct_id"]) & set(test["nct_id"]), "nct_id shared between training and test"
    assert not set(train["conclusion"]) & set(test["conclusion"]), "conclusion shared between training and test"

    train["split"], test["split"] = "train", "test"
    train["fold"], test["fold"] = -1, -1
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, eval_idx) in enumerate(folds.split(train, train["y"])):
        train.loc[eval_idx, "fold"] = k

    df = pd.concat([train, test], ignore_index=True)
    df["id"] = [f"C{i:04d}" for i in range(1, len(df) + 1)]
    return df[["id", "nct_id", "conclusion", "p_value", "y", "split", "fold", "spin"] + optional]


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH)


def safe_name(model: str) -> str:
    # ":" (llama3.1:70b) is not allowed in Windows filenames
    return model.replace("/", "__").replace(":", "__")
