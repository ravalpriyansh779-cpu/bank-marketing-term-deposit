## Data
Shape: (4119, 21)
Dtypes:
age                 int64
job                   str
marital               str
education             str
default               str
housing               str
loan                  str
contact               str
month                 str
day_of_week           str
duration            int64
campaign            int64
pdays               int64
previous            int64
poutcome              str
emp.var.rate      float64
cons.price.idx    float64
cons.conf.idx     float64
euribor3m         float64
nr.employed       float64
y                     str

True nulls: 0
Target counts:
y
no     3668
yes     451
Positive rate: 10.949%
'unknown' counts per categorical column: {'job': 39, 'marital': 11, 'education': 167, 'default': 803, 'housing': 105, 'loan': 105}
pdays: min=0 median=999.0 max=999
campaign: min=1 median=2.0 max=35
previous: min=0 median=0.0 max=6
duration: min=0 median=181.0 max=3643
pdays sentinel (never contacted) share: 96.1%

Leakage check: corr(duration, y)=0.419 -> strongest signal, but known only after the call.

Train (3295, 20), test (824, 20); train pos rate 10.956%, test pos rate 10.922%
Numeric features: ['age', 'campaign', 'pdays', 'previous', 'emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed', 'previously_contacted']
Categorical features: ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'day_of_week', 'poutcome']

## 5-fold CV (train only)
| model               |   accuracy_mean |   precision_mean |   recall_mean |   f1_mean |   roc_auc_mean |   avg_precision_mean |
|:--------------------|----------------:|-----------------:|--------------:|----------:|---------------:|---------------------:|
| dummy               |           0.89  |            0     |         0     |     0     |          0.5   |                0.11  |
| logreg              |           0.815 |            0.321 |         0.615 |     0.421 |          0.766 |                0.43  |
| random_forest       |           0.873 |            0.441 |         0.563 |     0.493 |          0.766 |                0.442 |
| random_forest_tuned |           0.857 |            0.398 |         0.593 |     0.475 |          0.781 |                0.445 |

Selected model (best CV average precision, excluding dummy): **random_forest_tuned**

## Held-out test (threshold 0.5)
| model               |   accuracy |   precision_yes |   recall_yes |   f1_yes |   avg_precision |
|:--------------------|-----------:|----------------:|-------------:|---------:|----------------:|
| dummy               |      0.891 |           0     |        0     |    0     |           0.109 |
| logreg              |      0.834 |           0.344 |        0.578 |    0.432 |           0.409 |
| random_forest       |      0.883 |           0.47  |        0.522 |    0.495 |           0.424 |
| random_forest_tuned |      0.874 |           0.44  |        0.567 |    0.495 |           0.437 |
Best hyperparameters: {'model__max_depth': 6, 'model__min_samples_leaf': 10}

Confusion matrix [[TN FP],[FN TP]] for random_forest_tuned:
[[669  65]
 [ 39  51]]

## Threshold vs outreach workload (test set)
|   threshold |   customers_called |   pct_called |   precision |   recall |   lift_vs_random |
|------------:|-------------------:|-------------:|------------:|---------:|-----------------:|
|         0.2 |                813 |        0.987 |       0.111 |    1     |            1.014 |
|         0.3 |                481 |        0.584 |       0.168 |    0.9   |            1.542 |
|         0.4 |                221 |        0.268 |       0.271 |    0.667 |            2.486 |
|         0.5 |                116 |        0.141 |       0.44  |    0.567 |            4.025 |
|         0.6 |                 87 |        0.106 |       0.483 |    0.467 |            4.42  |
|         0.7 |                 71 |        0.086 |       0.479 |    0.378 |            4.384 |

## Top features (permutation importance, test)
nr.employed       0.0307
euribor3m         0.0283
emp.var.rate      0.0269
poutcome          0.0261
contact           0.0235
pdays             0.0173
cons.price.idx    0.0154
cons.conf.idx     0.0100

## Error analysis examples
Most confident FALSE POSITIVE (predicted yes, actually no):
age                              25
job                          admin.
marital                      single
education         university.degree
default                          no
housing                         yes
loan                             no
contact                    cellular
month                           sep
day_of_week                     thu
campaign                          1
pdays                             1
previous                          1
poutcome                    success
emp.var.rate                   -3.4
cons.price.idx               92.379
cons.conf.idx                 -29.8
euribor3m                     0.809
nr.employed                  5017.5
actual                            0
prob_yes                      0.909
pred                              1
Most confident FALSE NEGATIVE (predicted no, actually yes):
age                        43
job                    admin.
marital               married
education         high.school
default                    no
housing                    no
loan                       no
contact             telephone
month                     jun
day_of_week               fri
campaign                   10
pdays                     999
previous                    0
poutcome          nonexistent
emp.var.rate              1.4
cons.price.idx         94.465
cons.conf.idx           -41.8
euribor3m               4.959
nr.employed            5228.1
actual                      1
prob_yes                0.224
pred                        0