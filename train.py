"""Train, cross-validate, evaluate and serialize the bank term-deposit propensity model.
Usage: python train.py --data bank-additional.csv --out outputs
"""
import argparse, json, os
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, precision_recall_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from common import TARGET, add_features, load_data

SEED = 42
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="outputs")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
fig_dir = os.path.join(args.out, "figures"); os.makedirs(fig_dir, exist_ok=True)
log = []
def say(s=""):
    print(s); log.append(str(s))

# ---------------- Task 1: EDA ----------------
df = load_data(args.data)
y = (df[TARGET].str.strip().str.lower() == "yes").astype(int)
say(f"## Data\nShape: {df.shape}")
say(f"Dtypes:\n{df.dtypes.to_string()}")
say(f"\nTrue nulls: {int(df.isna().sum().sum())}")
say(f"Target counts:\n{df[TARGET].value_counts().to_string()}")
say(f"Positive rate: {y.mean():.3%}")
obj = df.select_dtypes(["object","string"]).columns.drop(TARGET)
unk = {c: int((df[c] == "unknown").sum()) for c in obj if (df[c] == "unknown").any()}
say(f"'unknown' counts per categorical column: {unk}")
for c in ["pdays", "campaign", "previous", "duration"]:
    if c in df:
        say(f"{c}: min={df[c].min()} median={df[c].median()} max={df[c].max()}")
if "pdays" in df:
    say(f"pdays sentinel (never contacted) share: {df['pdays'].isin([999,-1]).mean():.1%}")

fig, ax = plt.subplots(figsize=(4, 3.5))
df[TARGET].value_counts().plot.bar(ax=ax, color=["#4c72b0", "#dd8452"])
ax.set_title("Class distribution"); ax.set_ylabel("count"); plt.tight_layout()
plt.savefig(f"{fig_dir}/class_distribution.png", dpi=130); plt.close()

def rate_plot(col, order=None):
    if col not in df: return
    r = y.groupby(df[col]).mean()
    r = r.reindex(order) if order else r.sort_values()
    r = r.dropna()
    fig, ax = plt.subplots(figsize=(7, 4)); r.plot.bar(ax=ax, color="#4c72b0")
    ax.axhline(y.mean(), color="red", ls="--", label="overall"); ax.legend()
    ax.set_ylabel("subscription rate"); ax.set_title(f"Subscription rate by {col}")
    plt.tight_layout(); plt.savefig(f"{fig_dir}/rate_by_{col}.png", dpi=130); plt.close()
for c in ["job", "poutcome", "contact"]:
    rate_plot(c)
rate_plot("month", ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"])
if "duration" in df:
    say(f"\nLeakage check: corr(duration, y)={np.corrcoef(df['duration'], y)[0,1]:.3f} -> strongest signal, but known only after the call.")

# ---------------- Task 2: split + preprocessing ----------------
X = df.drop(columns=[TARGET])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
say(f"\nTrain {X_tr.shape}, test {X_te.shape}; train pos rate {y_tr.mean():.3%}, test pos rate {y_te.mean():.3%}")

sample = add_features(X_tr.head(50))
num_cols = sample.select_dtypes("number").columns.tolist()
cat_cols = sample.select_dtypes(exclude="number").columns.tolist()
say(f"Numeric features: {num_cols}\nCategorical features: {cat_cols}")

def make_pipe(model, scale):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])
    return Pipeline([("features", FunctionTransformer(add_features)), ("pre", pre), ("model", model)])

models = {
    "dummy": make_pipe(DummyClassifier(strategy="most_frequent"), True),
    "logreg": make_pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), True),
    "random_forest": make_pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), False),
}

# ---------------- Task 3: CV ----------------
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
# tuned RF: grid search is evaluated with NESTED CV (inner search runs inside each outer fold)
models["random_forest_tuned"] = GridSearchCV(
    make_pipe(RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=SEED), False),
    {"model__min_samples_leaf": [3, 10, 25], "model__max_depth": [6, None]},
    scoring="average_precision", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=1)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
           "roc_auc": "roc_auc", "avg_precision": "average_precision"}
rows = []
for name, p in models.items():
    r = cross_validate(p, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
    row = {"model": name}
    for k in scoring:
        row[f"{k}_mean"] = r[f"test_{k}"].mean(); row[f"{k}_std"] = r[f"test_{k}"].std()
    rows.append(row)
cvdf = pd.DataFrame(rows).set_index("model")
cvdf.to_csv(f"{args.out}/cv_results.csv")
say("\n## 5-fold CV (train only)\n" + cvdf[[c for c in cvdf if c.endswith("_mean")]].round(3).to_markdown())

# ---------------- Task 4: held-out evaluation ----------------
best = cvdf.drop("dummy")["avg_precision_mean"].idxmax()
say(f"\nSelected model (best CV average precision, excluding dummy): **{best}**")
test_rows, fitted = [], {}
for name, p in models.items():
    p.fit(X_tr, y_tr); fitted[name] = p
    prob = p.predict_proba(X_te)[:, 1]; pred = (prob >= 0.5).astype(int)
    test_rows.append({"model": name, "accuracy": accuracy_score(y_te, pred),
        "precision_yes": precision_score(y_te, pred, zero_division=0),
        "recall_yes": recall_score(y_te, pred), "f1_yes": f1_score(y_te, pred),
        "avg_precision": average_precision_score(y_te, prob)})
tdf = pd.DataFrame(test_rows).set_index("model"); tdf.to_csv(f"{args.out}/test_results.csv")
say("\n## Held-out test (threshold 0.5)\n" + tdf.round(3).to_markdown())

final = fitted[best]
if hasattr(final, "best_estimator_"):
    say(f"Best hyperparameters: {final.best_params_}")
    final = final.best_estimator_
prob = final.predict_proba(X_te)[:, 1]; pred = (prob >= 0.5).astype(int)
cm = confusion_matrix(y_te, pred)
say(f"\nConfusion matrix [[TN FP],[FN TP]] for {best}:\n{cm}")

# threshold vs outreach workload
n = len(y_te); base_rate = y_te.mean(); trow = []
for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    pr = prob >= t
    tp = int((pr & (y_te.values == 1)).sum())
    trow.append({"threshold": t, "customers_called": int(pr.sum()), "pct_called": pr.mean(),
                 "precision": tp / max(pr.sum(), 1), "recall": tp / y_te.sum(),
                 "lift_vs_random": (tp / max(pr.sum(), 1)) / base_rate})
thr = pd.DataFrame(trow); thr.to_csv(f"{args.out}/threshold_analysis.csv", index=False)
say("\n## Threshold vs outreach workload (test set)\n" + thr.round(3).to_markdown(index=False))

p_, r_, _ = precision_recall_curve(y_te, prob)
fig, ax = plt.subplots(figsize=(5, 4)); ax.plot(r_, p_); ax.axhline(base_rate, color="grey", ls="--")
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title(f"PR curve ({best})")
plt.tight_layout(); plt.savefig(f"{fig_dir}/pr_curve.png", dpi=130); plt.close()

# error analysis: most confident misclassifications
err = X_te.copy(); err["actual"] = y_te.values; err["prob_yes"] = prob.round(3); err["pred"] = pred
err[err.actual != err.pred].sort_values("prob_yes", ascending=False).head(10)\
    .to_csv(f"{args.out}/misclassified_examples.csv", index=False)

# confusion matrix figure
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(ax=ax, colorbar=False)
ax.set_title(f"Confusion matrix ({best}, t=0.5)"); plt.tight_layout()
plt.savefig(f"{fig_dir}/confusion_matrix.png", dpi=130); plt.close()

# permutation importance (on held-out test, average precision)
pi = permutation_importance(final, X_te, y_te, scoring="average_precision", n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=X_te.columns).drop("duration", errors="ignore").sort_values(ascending=False)
imp.to_csv(f"{args.out}/permutation_importance.csv", header=["drop_in_avg_precision"])
say("\n## Top features (permutation importance, test)\n" + imp.head(8).round(4).to_string())
fig, ax = plt.subplots(figsize=(6, 4)); imp.head(10)[::-1].plot.barh(ax=ax, color="#4c72b0")
ax.set_xlabel("drop in average precision when shuffled"); plt.tight_layout()
plt.savefig(f"{fig_dir}/feature_importance.png", dpi=130); plt.close()

# concrete error analysis: most confident false positive and false negative
fp = err[(err.actual == 0) & (err.pred == 1)].sort_values("prob_yes", ascending=False).head(1)
fn = err[(err.actual == 1) & (err.pred == 0)].sort_values("prob_yes").head(1)
say("\n## Error analysis examples")
for lbl, r in [("Most confident FALSE POSITIVE (predicted yes, actually no)", fp),
               ("Most confident FALSE NEGATIVE (predicted no, actually yes)", fn)]:
    say(lbl + ":\n" + r.drop(columns=["duration"], errors="ignore").iloc[0].to_string())

# ---------------- Task 5: serialize ----------------
joblib.dump(final, f"{args.out}/model.joblib")
example = X_te.iloc[0].drop(labels=["duration"], errors="ignore").to_dict()
example = {k: (v.item() if hasattr(v, "item") else v) for k, v in example.items()}
if not os.path.exists("example_input.json"):
    json.dump(example, open("example_input.json", "w"), indent=2)
json.dump({"required_features": [c for c in X.columns if c != "duration"], "threshold": 0.5, "model": best},
          open(f"{args.out}/model_meta.json", "w"), indent=2)
open(f"{args.out}/results.md", "w").write("\n".join(log))
say(f"\nSaved model to {args.out}/model.joblib")
