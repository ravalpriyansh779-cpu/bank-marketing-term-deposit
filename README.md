# Bank Marketing – Term Deposit Propensity (Set E)

Predicts whether a customer will subscribe to a term deposit **before** the call is made. `duration` is never used.

## Requirements & setup
Python 3.10+ (tested on 3.12), no GPU. `pip install -r requirements.txt`

## Dataset
UCI Bank Marketing, `bank-additional.csv` (4,119 rows, 20 inputs, `;`-delimited, target `y`; 451 yes / 3,668 no = 10.9% yes).
Source: https://archive.ics.uci.edu/dataset/222/bank+marketing — Moro, Cortez & Rita (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems.

## Files
- `training.ipynb` – fully executed walkthrough of all 6 tasks with plots and explanations (start here)
- `train.py` – same pipeline as a script (writes everything to `outputs/`)
- `predict.py` – CLI inference; `app.py` – FastAPI bonus; `common.py` – shared pre-call cleanup

## How to run
```
pip install -r requirements.txt
python train.py --data bank-additional.csv --out outputs      # ~2 min (includes nested-CV grid search)
python predict.py --json example_input.json                    # new prediction
python predict.py --json "{...all 19 fields...}" --threshold 0.4
uvicorn app:app --reload                                       # bonus API, docs at http://127.0.0.1:8000/docs
```
Outputs in `outputs/`: `model.joblib`, `model_meta.json`, `cv_results.csv`, `test_results.csv`, `threshold_analysis.csv`, `misclassified_examples.csv`, `permutation_importance.csv`, `results.md` (full log), `figures/`.

## 1. EDA findings
- 4,119 rows, no true nulls, but "unknown" is used as a missing code: `default` 803, `education` 167, `housing`/`loan` 105, `job` 39, `marital` 11. Kept as its own category (unknown-default customers subscribe at 6.1% vs 12.1% for "no", so "unknown" itself is informative).
- `pdays=999` means "never contacted before" for 96.1% of rows. It is a sentinel, not a real number of days, so it is converted to NaN plus a `previously_contacted` flag.
- Class imbalance: 10.9% yes. Plots: `class_distribution.png`, `rate_by_job.png`, `rate_by_month.png`, `rate_by_poutcome.png`, `rate_by_contact.png`.
- Subscription rate by group: previous campaign success 64.8% vs failure 14.8% vs nonexistent 8.3%; cellular 14.1% vs telephone 5.2%; students 23.2% and retired 22.9% vs blue-collar 6.9%. Months with few calls (mar, sep, oct, dec) have very high rates (36–58%) but small samples (22–69 rows); May has 1,378 calls at only 6.5%.
- Customers who subscribed had lower euribor3m on average (2.15 vs 3.80) and fewer employed in the economy (nr.employed 5093 vs 5175), so macro conditions matter strongly.
- Outliers: `campaign` up to 35 contacts, `duration` up to 3,643 s. Subscription rate drops after 4 contacts (12.4% at 1 contact vs 3% at 6+).
- **Leakage discussion:** `duration` (corr with y = 0.42) is only known after the call ends, and a call with duration 0 is always "no". It is removed. `campaign` includes the current call, so it is partly post-event and is a mild limitation, but it is kept since the planned number of contacts is partly known when planning outreach. `month`/`day_of_week` are the planned contact time, so they are allowed. The macro indicators are public and known before the call.

## 2. Preprocessing
- `duration` dropped inside the pipeline (so even if supplied at inference it is ignored).
- 80/20 stratified split, `random_state=42` (train 3,295 / test 824, ~10.9% yes in both). Test set used once for final evaluation.
- `ColumnTransformer`: numeric = median imputer + StandardScaler (scaler only for logistic regression); categorical = `OneHotEncoder(handle_unknown="ignore")`. All learned transforms live inside a `Pipeline`, so they are refit per CV fold (no leakage).

## 3. Models & cross-validation
5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training set. Models: Dummy (most frequent), Logistic Regression (`class_weight=balanced`), Random Forest (`balanced_subsample`), and a tuned Random Forest (grid over `min_samples_leaf` and `max_depth`, evaluated with **nested CV** so tuning does not leak into the score).

| model | accuracy | precision | recall | F1 | ROC-AUC | avg precision |
|---|---|---|---|---|---|---|
| dummy | 0.890 | 0.000 | 0.000 | 0.000 | 0.500 | 0.110 |
| logreg | 0.815 | 0.321 | 0.615 | 0.421 | 0.766 | 0.430 |
| random forest | 0.873 | 0.441 | 0.563 | 0.493 | 0.766 | 0.442 |
| **random forest (tuned)** | 0.857 | 0.398 | 0.593 | 0.475 | 0.781 | **0.445** |

**Effect of imbalance:** with only ~11% positives, the dummy scores 89% accuracy while finding zero buyers. Accuracy is therefore misleading, so models are compared on average precision (and precision/recall/F1 for "yes"). Class weighting trades accuracy for recall: logistic regression loses accuracy (0.815) but catches more buyers (recall 0.615).
**Honest note:** the three real models are close (avg precision 0.430–0.445, fold-to-fold noise is of similar size), so differences are small; tuned RF has the best average precision and ROC-AUC.

## 4. Final held-out test results (threshold 0.5)
| model | accuracy | precision (yes) | recall (yes) | F1 (yes) | avg precision |
|---|---|---|---|---|---|
| dummy | 0.891 | 0.000 | 0.000 | 0.000 | 0.109 |
| logreg | 0.834 | 0.344 | 0.578 | 0.432 | 0.409 |
| random forest | 0.883 | 0.470 | 0.522 | 0.495 | 0.424 |
| **random forest (tuned) – selected** | 0.874 | 0.440 | 0.567 | 0.495 | 0.437 |

Confusion matrix of the selected model (rows = actual no/yes, cols = predicted no/yes): `[[669, 65], [39, 51]]` (`figures/confusion_matrix.png`).

**Why "predict no for everyone" is useless:** it reaches 89% accuracy but contacts nobody and finds 0 of the 90 real subscribers, so the bank gets no new deposits. Business value comes from finding buyers (recall) without wasting calls (precision).

**Model choice:** tuned Random Forest, chosen on cross-validated average precision (not accuracy, not the test set). Top drivers (permutation importance on test): `nr.employed`, `euribor3m`, `emp.var.rate`, `poutcome`, `contact`, `pdays` (`figures/feature_importance.png`).

**Threshold vs outreach workload (824 test customers):**
| threshold | customers called | precision | recall |
|---|---|---|---|
| 0.3 | 481 (58%) | 0.17 | 0.90 |
| 0.4 | 221 (27%) | 0.27 | 0.67 |
| 0.5 | 116 (14%) | 0.44 | 0.57 |
| 0.6 | 87 (11%) | 0.48 | 0.47 |
| 0.7 | 71 (9%) | 0.48 | 0.38 |

Lowering the threshold means calling many more people to catch more buyers; raising it gives a short, high-quality call list but misses buyers. The right value depends on cost per call vs value of a deposit; 0.5 is a balanced default (about 14% of customers called, ~4x better than random calling).

**Error analysis (examples in `outputs/results.md`, list in `misclassified_examples.csv`):**
- *False positive (prob 0.91, actually no):* 25-year-old with a previous **success**, cellular contact, in September with a very low euribor3m (0.81). Every strong signal the model learned pointed to yes (past success, cellular, low rates, a high-rate month), but this customer simply did not subscribe. With ~10% base rate even a 90% score is wrong sometimes.
- *False negative (prob 0.22, actually yes):* never-contacted customer, telephone, June, 10 contacts in this campaign, high euribor (4.96). The model sees all the "low-propensity" signals (telephone, no past campaign, high rates, many contacts), but this customer subscribed anyway; nothing in the allowed features distinguishes them. Without call-time information, this kind of miss is unavoidable.

## 5. Serialization & inference
`outputs/model.joblib` stores the full fitted pipeline (cleanup → imputer/scaler/one-hot → model). `predict.py` takes one customer as JSON (path or string), returns `{"prediction": "yes"|"no", "probability_yes": ..., "threshold": ...}`. Unseen categories (e.g. a new job) are ignored by the encoder rather than crashing; missing fields give a clear error; `duration` is not required and is ignored if supplied (`example_input.json` has no `duration`).

## 6. Bonus: FastAPI
`uvicorn app:app --reload`, then `POST /predict?threshold=0.5` with the same JSON (see `/docs`). `GET /health` for status. Missing fields return HTTP 422.

## Limitations
- Small data (4,119 rows, 451 positives); test set has only 90 positives so test metrics are noisy and model differences are small.
- Random split, not time-based: `euribor3m`/`nr.employed` act as time-period proxies, so performance on a later period would likely be lower.
- Months with very few rows (mar, sep, oct, dec) give unstable rates.
- `campaign` partly reflects the current contact; the model is not calibrated; no fairness review (age/job used); results are from one split with seed 42.
- No `duration` means ROC-AUC ~0.77, a realistic rather than inflated score.

## Special reasoning question
A feature that is **correlated with the target** is statistically informative in historical data. A feature that is **unavailable at prediction time** is one whose value does not exist (or is not final) at the moment the decision must be made. They are different tests, and a feature can pass the first and fail the second: `duration` is strongly correlated with subscription precisely because it is a consequence of the call (a customer who is interested talks longer; duration 0 means "no"). Using it gives inflated offline scores and a model that cannot be run before dialling. Correlation tells you whether a feature is useful; availability tells you whether it is *allowed*. Features should be kept only if they pass both.

## AI assistance disclosure
This solution was built with substantial AI assistance (Claude). I reviewed the code and results and can explain the solution.
