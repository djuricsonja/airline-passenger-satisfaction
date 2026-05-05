# Airline Passenger Satisfaction — Classification & Feature Importance

Binary classification project predicting airline passenger satisfaction using five supervised learning algorithms, with a focus on understanding *which features drive satisfaction* through three complementary importance methods.

**Dataset:** [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (Kaggle, modified subset) — 3,247 passengers × 24 features. Target variable: `satisfied` vs `neutral or dissatisfied`.

*Built as part of the Workshop: Software Tools for Machine Learning course at the University of Milan (Prof. Thierry Ralph Nieus).*

---

## Project structure

| File | Description |
|---|---|
| `airline_satisfaction.ipynb` | Main notebook — cleaning, EDA, modeling, feature importance |
| `EDA_full.ipynb` | Detailed exploratory analysis with full feature distributions and all investigative steps |
| `dataset_3.csv` | Dataset |
| `requirements.txt` | Package dependencies |

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook airline_satisfaction.ipynb
```

---

## Results

Five models compared using GridSearchCV with 5-fold cross-validation. Final evaluation on a held-out 30% test set.

| Model | Test Accuracy |
|---|---|
| XGBoost | 92.1% |
| SVM (RBF kernel) | 91.8% |
| Random Forest | 91.4% |
| Decision Tree | 88.6% |
| Logistic Regression | 84.5% |

XGBoost trained on the 13 RFECV-selected features (out of 23) reached **93.4%** — a slight improvement over the full feature set.

---

## Key findings

- **Type of Travel is the dominant predictor.** Personal travelers are dissatisfied at 89.5% vs 40.1% for business travelers — a 9:1 ratio that makes travel purpose the single most informative feature.
- **Online boarding and Inflight wifi are the strongest service-level predictors**, consistently ranking top 3 across all importance methods.
- **Delays barely predict satisfaction.** Both delay columns were eliminated by RFECV and showed near-zero permutation importance — counterintuitive given how much airlines focus on punctuality.
- **Built-in vs permutation importance disagreed at the top.** XGBoost's gain metric ranked Online boarding #1 (importance 0.31); permutation importance ranked Type of Travel #1 (0.104). The discrepancy illustrates the known gain bias toward frequently-split features — permutation and RFECV results carry more weight as they evaluate on held-out data.
- **Feature reduction improved performance.** Removing 10 irrelevant features (including both delay columns, Flight Distance, Age, and Food & drink) via RFECV reduced noise and improved test accuracy by 1.25 percentage points.
