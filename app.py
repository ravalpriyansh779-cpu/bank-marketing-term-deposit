"""FastAPI bonus endpoint.  Run: uvicorn app:app --reload   then open http://127.0.0.1:8000/docs"""
import json, os
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
import common  # noqa: F401  (needed to unpickle add_features)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(HERE, "outputs", "model.joblib"))
META = json.load(open(os.path.join(HERE, "outputs", "model_meta.json")))
FEATURES = META["required_features"]

class Customer(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")  # extra (e.g. duration) is ignored
    age: int
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int
    pdays: int
    previous: int
    poutcome: str
    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")

app = FastAPI(title="Bank term-deposit propensity")

@app.get("/health")
def health():
    return {"status": "ok", "model": META["model"]}

@app.post("/predict")
def predict(c: Customer, threshold: float = 0.5):
    rec = c.model_dump(by_alias=True)
    try:
        X = pd.DataFrame([{k: rec[k] for k in FEATURES}])
        p = float(MODEL.predict_proba(X)[0, 1])
    except Exception as e:
        raise HTTPException(500, str(e))
    return {"prediction": "yes" if p >= threshold else "no",
            "probability_yes": round(p, 4), "threshold": threshold}
