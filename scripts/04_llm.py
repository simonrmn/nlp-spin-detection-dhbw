import argparse

import pandas as pd

from spin.data import load_dataset, safe_name
from spin.features import RESULTS_DIR
from spin.llm import answer_rows, cache_path, pick_examples, read_cache

parser = argparse.ArgumentParser(description="Method C: few-shot prompted LLM (costs money, cached per id).")
parser.add_argument("--model", required=True)
parser.add_argument("--split", choices=["test", "train"], default="test",
                    help="test: the hand-labelled trials; train: training trials, for spin rates")
parser.add_argument("--limit", type=int, help="only the first N rows of that split")
parser.add_argument("--default-temperature", action="store_true",
                    help="omit temperature (for reasoning models that reject temperature=0)")
args = parser.parse_args()

dataset = load_dataset()
train = dataset[dataset["split"] == "train"]
examples = pick_examples(train)
rows = dataset[(dataset["split"] == args.split) & ~dataset["id"].isin(examples["id"])]
assert not set(examples["conclusion"]) & set(rows["conclusion"]), "few-shot example among the scored rows"
if args.limit:
    rows = rows.head(args.limit)

from openai import OpenAI

path = cache_path(args.model)
answer_rows(OpenAI(), args.model, rows, examples, path, None if args.default_temperature else 0)

RESULTS_DIR.mkdir(exist_ok=True)
pd.DataFrame(read_cache(path).items(), columns=["id", "score"]).to_csv(
    RESULTS_DIR / f"preds_llm_{safe_name(args.model)}.csv", index=False
)
