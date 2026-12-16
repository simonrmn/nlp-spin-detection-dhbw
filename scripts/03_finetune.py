import argparse

from spin.data import load_dataset, safe_name
from spin.features import run_method
from spin.finetune import GENERAL_MODEL, finetune_predict

parser = argparse.ArgumentParser(description="Method B: fine-tuned encoder, 5-fold CV plus a final fit (needs a GPU).")
parser.add_argument("--model", default=GENERAL_MODEL)
args = parser.parse_args()

dataset = load_dataset()
texts = dataset["conclusion"].to_numpy()
y = dataset["y"].to_numpy()
run_method(
    dataset,
    lambda train_idx, eval_idx: finetune_predict(list(texts[train_idx]), y[train_idx], list(texts[eval_idx]), args.model),
    f"ft_{safe_name(args.model.split('/')[-1])}",
)
