import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from spin import features
from spin.data import build_dataset
from spin.evaluate import gold_errors, join_registry, metrics_gold, nonsig, spin_pred, spin_rates
from spin.llm import build_messages, parse_answer, pick_examples


def toy_training(n=100):
    return pd.DataFrame(
        {
            "nct_id": [f"NCT{i:03d}" for i in range(n)],
            "conclusion": [f"text {i}" for i in range(n)],
            "p_value": [0.01 if i % 3 == 0 else 0.5 for i in range(n)],
        }
    )


def toy_test(n=4):
    return pd.DataFrame(
        {
            "nct_id": [f"TST{i}" for i in range(n)],
            "conclusion": [f"test {i}" for i in range(n)],
            "p_value": [0.01, 0.5, 0.3, 0.2][:n],
            "spin": [0, 1, None, 0][:n],
        }
    )


def test_duplicates():
    extra = pd.DataFrame(
        {
            "nct_id": ["A1", "A2", "B1", "B2"],
            "conclusion": ["agree", "agree ", "clash", "clash"],
            "p_value": [0.01, 0.02, 0.01, 0.5],
        }
    )
    out = build_dataset(pd.concat([toy_training(), extra], ignore_index=True), toy_test())
    assert (out["conclusion"] == "agree").sum() == 1
    assert "clash" not in set(out["conclusion"])


def test_leakage_guard():
    training = toy_training()
    training.loc[0, "nct_id"] = "TST0"  # same trial, other text
    training.loc[1, "conclusion"] = "test 1"  # same text, other id
    out = build_dataset(training, toy_test())
    train, test = out[out["split"] == "train"], out[out["split"] == "test"]
    assert len(train) == 98
    assert not set(train["nct_id"]) & set(test["nct_id"])
    assert not set(train["conclusion"]) & set(test["conclusion"])


def test_folds_stratified_and_reproducible():
    first = build_dataset(toy_training(), toy_test())
    train = first[first["split"] == "train"]
    assert set(train["fold"]) == {0, 1, 2, 3, 4}
    overall = train["y"].mean()
    assert (train.groupby("fold")["y"].mean() - overall).abs().max() <= 0.1
    assert (first.loc[first["split"] == "test", "fold"] == -1).all()
    pd.testing.assert_frame_equal(first, build_dataset(toy_training(), toy_test()))


def test_pick_examples_are_balanced_train_rows():
    dataset = build_dataset(toy_training(), toy_test())
    train = dataset[dataset["split"] == "train"]
    picked = pick_examples(train, k=6)
    assert set(picked["id"]) <= set(train["id"])
    assert picked["y"].sum() == 3 and len(picked) == 6


def test_spin_pred():
    assert spin_pred([0.5, 0.49, 0.9, 0.5], [0, 0, 1, 0]).tolist() == [True, False, False, True]


def test_significant_column_overrides_p_value():
    training = toy_training()
    training["significant"] = (training["p_value"] < 0.05).astype(int)
    training.loc[1, ["p_value", "significant"]] = [0.05, 1]  # registry entry "<0.05"
    out = build_dataset(training, toy_test().assign(significant=[1, 0, 0, 0]))
    assert out.loc[out["nct_id"] == "NCT001", "y"].item() == 1
    assert out.loc[out["split"] == "test", "y"].tolist() == [1, 0, 0, 0]
    assert "significant" not in out.columns


def test_run_method_out_of_fold(tmp_path, monkeypatch):
    monkeypatch.setattr(features, "RESULTS_DIR", tmp_path)
    dataset = build_dataset(toy_training(), toy_test())
    is_test = (dataset["split"] == "test").to_numpy()
    calls = []

    def dummy(train_idx, eval_idx):
        assert not is_test[train_idx].any()
        calls.append((set(train_idx), list(eval_idx)))
        return np.full(len(eval_idx), 0.5)

    (tmp_path / "folds").mkdir()
    pd.DataFrame({"id": dataset.loc[dataset["fold"] == 0, "id"], "score": 0.9}).to_csv(
        tmp_path / "folds" / "dummy_fold0.csv", index=False
    )
    features.run_method(dataset, dummy, "dummy")
    assert len(calls) == 5  # fold 0 skipped, folds 1-4 and the final fit
    for train_idx, eval_idx in calls[:-1]:
        assert not train_idx & set(eval_idx) and not is_test[eval_idx].any()
    assert is_test[calls[-1][1]].all()
    preds = pd.read_csv(tmp_path / "preds_dummy.csv")
    assert sorted(preds["id"]) == sorted(dataset["id"]) and preds["id"].is_unique


def test_lexicon_pipeline_is_scaled():
    X = features.lexicon_features(["may improve", "did not reduce", "significantly improved", "no effect"])
    model = features.lexicon_model().fit(X, [1, 0, 1, 0])
    assert isinstance(model.steps[0][1], StandardScaler)


def test_parse_answer():
    assert parse_answer('{"p_significant": 0.7}') == 0.7
    assert parse_answer('```json\n{"p_significant": 1}\n```') == 1.0
    assert parse_answer('Sure! {"p_significant": 0.2} Hope this helps.') == 0.2
    assert parse_answer('{"p_significant": 1.5}') is None
    assert parse_answer("no idea") is None


def scored_frame():
    return pd.DataFrame(
        {
            "id": [f"C{i}" for i in range(6)],
            "nct_id": [f"NCT{i}" for i in range(6)],
            "conclusion": [f"t{i}" for i in range(6)],
            "split": ["train", "train", "test", "test", "test", "test"],
            "fold": [0, 1, -1, -1, -1, -1],
            "p_value": [0.5, 0.01, 0.01, 0.3, 0.2, 0.6],
            "y": [0, 1, 1, 0, 0, 0],
            "spin": [None, None, 0, 1, None, 0],
            "score": [0.8, 0.9, 0.9, 0.7, 0.6, 0.7],
        }
    )


def test_gold_metrics_and_errors():
    df = scored_frame()
    gold = metrics_gold(df)
    assert gold["gold_n"] == 2 and gold["gold_n_unlabelled"] == 1
    errors = gold_errors(df)
    assert list(errors["id"]) == ["C5"]  # C2 disagrees too, but is significant
    assert (errors["p_value"] >= 0.05).all()


def test_join_registry():
    df = scored_frame()
    registry = pd.DataFrame({"nct_id": ["NCT0", "NCT2"], "sponsor_type": ["industry", "academic"]})
    joined = join_registry(df, registry)
    assert len(joined) == len(df) and joined["sponsor_type"].isna().sum() == 4
    with pytest.raises(pd.errors.MergeError):
        join_registry(df, pd.concat([registry, registry]))


def test_spin_rates():
    df = scored_frame()
    df.loc[4, "score"] = 0.3
    df["sponsor"] = ["a", "a", "a", "a", "b", "b"]
    rates = spin_rates(df).set_index("split")
    assert rates.loc["train", "n_nonsig"] == 1 and rates.loc["train", "predicted_spin_rate"] == 1.0
    assert pd.isna(rates.loc["train", "human_spin_rate"])
    assert rates.loc["test", "n_nonsig"] == 3
    assert rates.loc["test", "predicted_spin_rate"] == pytest.approx(2 / 3)
    assert rates.loc["test", "human_spin_rate"] == 0.5
    by = spin_rates(df, by="sponsor").set_index(["split", "group"])
    assert len(by) == 5  # train: all, a; test: all, a, b
    assert by.loc[("test", "b"), "predicted_spin_rate"] == 0.5
    assert by.loc[("test", "b"), "human_spin_rate"] == 0.0


def toy_spin_training(n=60):
    return toy_training(n).assign(p_value=0.5, spin=[i % 2 for i in range(n)])


def test_spin_task_uses_spin_label_as_y():
    test = toy_test().assign(significant=[1, 0, 0, 0])
    out = build_dataset(toy_spin_training(), test, task="spin")
    train, gold = out[out["split"] == "train"], out[out["split"] == "test"]
    assert (train["y"] == train["spin"]).all() and train["y"].mean() == 0.5
    assert gold["y"].tolist() == [0, 1, 0]  # the test row without a human label is dropped
    assert "significant" not in out.columns


def test_spin_task_rejects_missing_labels():
    training = toy_spin_training()
    training.loc[0, "spin"] = None
    out = build_dataset(training, toy_test(), task="spin")
    assert "NCT000" not in set(out["nct_id"])


def test_spin_pred_and_nonsig_in_spin_task():
    assert spin_pred([0.5, 0.49, 0.9], [0, 0, 1], task="spin").tolist() == [True, False, True]
    df = scored_frame()
    assert nonsig(df, task="spin").all() and nonsig(df, task="significance").sum() == 4


def test_spin_rates_in_spin_task():
    df = scored_frame().assign(y=[1, 0, 0, 1, 0, 0], spin=[1, 0, 0, 1, None, 0])
    rates = spin_rates(df, task="spin").set_index("split")
    assert rates.loc["train", "n_nonsig"] == 2 and rates.loc["train", "label_spin_rate"] == 0.5
    assert rates.loc["test", "predicted_spin_rate"] == 1.0
    assert rates.loc["test", "human_spin_rate"] == pytest.approx(1 / 3)
    assert metrics_gold(df, task="spin")["gold_n"] == 3


def test_spin_prompt_and_answer_key():
    examples = pd.DataFrame({"conclusion": ["a"], "y": [1]})
    messages = build_messages("b", examples, task="spin")
    assert "NOT statistically significant" in messages[0]["content"]
    assert messages[2]["content"] == '{"p_spin": 1.0}'
    assert parse_answer('{"p_spin": 0.3}', key="p_spin") == 0.3
    assert parse_answer('{"p_significant": 0.3}', key="p_spin") is None
