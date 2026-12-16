import argparse

from spin.data import load_dataset
from spin.features import fit_predict, lexicon_features, run_method

argparse.ArgumentParser(description="Method A: lexicon features + scaled logistic regression, 5-fold CV.").parse_args()

dataset = load_dataset()
X = lexicon_features(dataset["conclusion"].tolist())
y = dataset["y"].to_numpy()
run_method(dataset, lambda train_idx, eval_idx: fit_predict(X[train_idx], y[train_idx], X[eval_idx]), "lexicon")
