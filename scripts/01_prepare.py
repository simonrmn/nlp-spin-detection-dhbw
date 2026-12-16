import argparse
import sys

from spin.data import DATASET_PATH, TASK, TEST_COLUMNS, TRAINING_COLUMNS, TRAINING_FILE, build_dataset, read_raw

parser = argparse.ArgumentParser(description="Build data/dataset.csv (SPIN_TASK=spin: data/dataset_spin.csv) and its folds.")
parser.add_argument("--force", action="store_true", help="overwrite an existing dataset.csv")
args = parser.parse_args()

if DATASET_PATH.exists() and not args.force:
    sys.exit(f"{DATASET_PATH} already exists and holds the experiment's folds. Use --force to overwrite.")

print(f"task: {TASK}")
training = read_raw(TRAINING_FILE, TRAINING_COLUMNS)
test = read_raw("test.csv", TEST_COLUMNS)
dataset = build_dataset(training, test)
dataset.to_csv(DATASET_PATH, index=False)
print(dataset.groupby("split")["y"].agg(n="size", share_y="mean"))
print(dataset[dataset["split"] == "train"].groupby("fold")["y"].agg(n="size", share_y="mean"))
