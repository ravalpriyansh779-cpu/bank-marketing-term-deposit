"""Predict term-deposit subscription for ONE customer.
Usage: python predict.py --json example_input.json
       python predict.py --json '{"age": 40, "job": "admin.", ...}'
duration is not needed (ignored if supplied).
"""
import argparse, json, os, sys
import joblib, pandas as pd
import common  # noqa: F401  (needed to unpickle add_features)

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--json", required=True, help="path to JSON file or a JSON string")
ap.add_argument("--model", default=os.path.join(here, "outputs", "model.joblib"))
ap.add_argument("--threshold", type=float, default=0.5)
a = ap.parse_args()

raw = open(a.json).read() if os.path.exists(a.json) else a.json
rec = json.loads(raw)
meta = json.load(open(os.path.join(os.path.dirname(a.model), "model_meta.json")))
missing = [c for c in meta["required_features"] if c not in rec]
if missing:
    sys.exit(f"Missing required fields: {missing}")
rec.pop("duration", None)  # never used
X = pd.DataFrame([{c: rec[c] for c in meta["required_features"]}])
prob = float(joblib.load(a.model).predict_proba(X)[0, 1])  # unseen categories are ignored by OneHotEncoder
print(json.dumps({"prediction": "yes" if prob >= a.threshold else "no",
                  "probability_yes": round(prob, 4), "threshold": a.threshold}))
