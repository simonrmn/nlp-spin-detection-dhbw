# Selling Failure as Success? Spin detection in RCT abstracts

DHBW project in Natural Language Processing by Omisa Kamath and Simon Riemann (lecturer: Dr. Oliver Sampson).

When a randomized controlled trial (RCT) misses its primary endpoint, the conclusion of its abstract should
say so. *Spin* is a conclusion that still highlights a benefit (Boutron et al., 2010). This repository
compares models that detect spin in the conclusions of trials with a non-significant primary endpoint.

- **RQ1:** How well can spin be detected automatically, and how do lexicon-based models, fine-tuned
  encoders and LLMs compare?
- **RQ2:** How often does spin appear, and does it differ between industry and non-industry sponsored trials?

## Data

Registry data from AACT (ClinicalTrials.gov) is joined with PubMed abstracts via the PubMed ID. All files
are in `data/`:

| File | Rows | Columns | Content |
|---|---|---|---|
| `training_spin.csv` | 372 | `nct_id`, `conclusion`, `p_value`, `spin` (0/1), `annotator` | Non-significant trials, hand-labelled for spin, split between both annotators |
| `test.csv` | 50 | `nct_id`, `conclusion`, `p_value`, `spin` (0/1) | Gold test set, labelled by both annotators |
| `agreement.csv` | 100 | `set`, `nct_id`, `conclusion`, `label_simon`, `label_omisa` (0/1) | Trials labelled by both annotators |
| `registry.csv` | 1,326 | `nct_id`, `sponsor_type`, `field`, `agency_class`, `phase`, `enrollment` | Registry fields for RQ2 |
| `training.csv` | 1,276 | `nct_id`, `conclusion`, `p_value`, `significant` (0/1) | All training trials with a conclusion (only for the significance baseline, see below) |

Labels follow a framework based on Boutron et al. (2010); the model sees only the conclusion. The final
labels of both annotators agree in 94 of 100 trials (Cohen's κ = 0.88):

```bash
python -c "import pandas as pd; from sklearn.metrics import cohen_kappa_score as k; a = pd.read_csv('data/agreement.csv'); print((a.label_simon == a.label_omisa).sum(), k(a.label_simon, a.label_omisa))"
```

## Methods

Every model reads the conclusion and returns a spin probability; a score of at least 0.5 counts as spin.

| | Method | Training |
|---|---|---|
| A | Lexicon: shares of hedge, benefit and null cues, scaled, + logistic regression | 5-fold CV, then refit on all training rows |
| B | Fine-tuned encoders: `answerdotai/ModernBERT-base` vs `thomas-sounack/BioClinical-ModernBERT-base` | Same as A |
| C | Few-shot LLMs: GPT-4o (OpenAI API) and Qwen2.5-14B (Ollama) | Not trained; 3 spin and 3 no-spin training examples in the prompt |

The two encoders share the architecture, so comparing them isolates the effect of biomedical pre-training.
Encoder hyperparameters are fixed: max length 256, 3 epochs, learning rate 2e-5, batch size 16, weight
decay 0.01, warmup ratio 0.1, seed 42.

**Evaluation:** AUC and macro-F1 per fold on the training set; F1 and Cohen's κ on the 50 gold trials, with
95 % bootstrap intervals. Training rows that share an `nct_id` or conclusion with the test set are removed.

## Setup

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Fine-tuning needs a GPU in practice. The LLM script reads `OPENAI_API_KEY` and, for a local
OpenAI-compatible server such as Ollama, `OPENAI_BASE_URL` (the key can then be any dummy value).

## Running

Set `SPIN_TASK=spin` for every script:

```bash
export SPIN_TASK=spin
python scripts/01_prepare.py                                          # dataset and 5 folds (seed 42)
python scripts/02_lexicon.py                                          # A
python scripts/03_finetune.py --model answerdotai/ModernBERT-base     # B
python scripts/03_finetune.py --model thomas-sounack/BioClinical-ModernBERT-base
python scripts/04_llm.py --model gpt-4o                               # C, test set
python scripts/04_llm.py --model gpt-4o --split train                 # C, training set (spin rates)
OPENAI_BASE_URL=http://localhost:11434/v1 python scripts/04_llm.py --model qwen2.5:14b
OPENAI_BASE_URL=http://localhost:11434/v1 python scripts/04_llm.py --model qwen2.5:14b --split train
python scripts/05_evaluate.py --by sponsor_type                       # metrics, error lists, spin rates
python scripts/06_stats.py                                            # confidence intervals and tests
pytest -q
```

| Script | Output |
|---|---|
| `01_prepare.py` | `data/dataset_spin.csv` (the experiment; not overwritten without `--force`) |
| `02`–`04` | `results_spin/preds_<method>.csv`: out-of-fold scores for training rows, final-model scores for test rows |
| `04_llm.py` | Every answer is cached in `data/llm_spin/<model>.jsonl` (temperature 0), so a rerun costs nothing |
| `05_evaluate.py` | `results_spin/metrics.csv`, `errors_<method>.csv` (input for the error analysis), `spin_rates.csv` |
| `06_stats.py` | `results_spin/stats_rq1.csv` (spin rates, Wilson CI), `stats_rq2.csv` (industry vs non-industry, Newcombe CI, χ² or Fisher test with Holm correction), `stats_gold.csv` (F1 and κ with bootstrap CI) |

In filenames, `/` and `:` in model names are replaced by `__`.

### Significance baseline

Without `SPIN_TASK`, the same scripts run our first approach: models predict from `training.csv` whether a
conclusion sounds significant, and spin is derived as "sounds significant although p ≥ 0.05". We dropped it
because it misses conclusions that admit the failure but still highlight a secondary result. Its outputs go
to `data/dataset.csv`, `results/` and `data/llm/`.

## Layout

```
data/          input CSVs; generated dataset and LLM caches
results_spin/  predictions, metrics, error lists, statistics (generated)
src/spin/      data.py, features.py, finetune.py, llm.py, evaluate.py
scripts/       entry points 01–06
tests/         test_spin.py
```

## References

Boutron, I., Dutton, S., Ravaud, P., & Altman, D. G. (2010). Reporting and interpretation of randomized
controlled trials with statistically nonsignificant results for primary outcomes. *JAMA, 303*(20), 2058–2064.
