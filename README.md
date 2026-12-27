# RetailIQ Complete

**Predict purchase inactivity · understand customer segments · plan retention**

A reproducible customer-intelligence project combining the independent-expert router from V4 with the segmentation, explainability and retention-planning capabilities of V3, rebuilt for the **REES46 electronics purchase history**. The target is **90-day purchase inactivity**, a measurable proxy for churn.

## At a glance

| Component | Result |
| --- | --- |
| Source | 2,633,521 historical transaction rows (2020) |
| Customer cohort | 83,934 eligible customers |
| Supervised experiment | 50,000 customers; 16 input features |
| Independent experts | Logistic regression + RBF SVM, 15,000 disjoint customers each |
| Learned router | Random Soft MoE selected by validation |
| Selected router holdout | Balanced accuracy 60.63%; ROC-AUC 0.6601 |
| Segmentation | K-means: 5 clusters; validation silhouette 0.3611 |
| Alternative segmentation | GMM: 2 components; validation silhouette 0.3553 |
| Campaign planning | 10,000 historical holdout scores; assumption-based simulation |

**The dashboard** includes local expert routing, hard and soft outputs, global and local model explanations, what-if comparisons, clustering profiles, model evaluation, and budget-aware retention scenarios.

```mermaid
flowchart TD
  D[REES46 transactions] --> F[Historical customer features]
  F --> P[Independent 15k + 15k expert partitions]
  P --> LR[Logistic regression]
  P --> SVM[RBF SVM]
  LR --> C[Independent calibration]
  SVM --> C
  C --> G[Gate learns relative expert loss]
  G --> H[Hard route]
  G --> S[Soft mixture]
  F --> K[K-means and GMM]
  H --> X[Risk and interpretation]
  S --> X
  K --> X
  X --> R[Retention recommendations and campaign scenario]
```

![Held-out model comparison](results/figures/balanced_accuracy.png)

![Validation segmentation comparison](results/figures/segmentation_validation.png)


## Start on Windows (PowerShell)

Extract the ZIP, open its RetailIQ-Complete folder in VS Code, and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --default-timeout=120 --retries 10 -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser. No need to activate the virtual environment. Use Python 3.11 or 3.12. The packaged models were serialized with scikit-learn 1.8.0; keep that version. If the port is occupied, use --port 8001 and open that port instead.

The archive includes the processed snapshot, trained models, evaluation results, segmentation models and graphical dashboard. No retraining required to run it. No API keys, database, internet connection or front-end build are required after dependency installation.

### macOS / Linux

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --default-timeout=120 --retries 10 -r requirements.txt
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Reproduce the experiment

```powershell
.\.venv\Scripts\python.exe -m src.features
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.visualize
.\.venv\Scripts\python.exe -m src.intelligence
.\.venv\Scripts\python.exe -m src.visualize_intelligence
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first command downloads the approximately 50 MB public compressed transaction data (unless already present). To rebuild from an existing file: `python -m src.features --raw path/to/purchases.csv.gz`. Training can take minutes depending on CPU and RAM. Re-running train overwrites the local experimental artifacts; keep a copy of the published result if comparing variants. Do not tune new model variants using the published test set.

## Data and target

Source: REES46 Marketing Platform, [official download](https://data.rees46.com/datasets/electronics-purchases/purchases.csv.gz), [data listing](https://data.rees46.com/), [Kaggle dataset](https://www.kaggle.com/datasets/mkechinov/ecommerce-purchase-history-from-electronics-store). Credit: Michael Kechinov / REES46 / Open CDP. The archive contains a derived educational snapshot rather than the original raw archive.

The actual file has 2,633,521 purchased-item records, 2,069,352 missing user identifiers, 675 exact duplicates, and 511,235 rows after duplicate, date and identifier filtering. These identify 222,139 customers across the observed period. We use 83,934 customers with purchase history before **2020-08-01 00:00 UTC**. Historical features only use events before that timestamp. Inactive=1 if no recorded purchase by that identifier occurs in the following 90 days (until 2020-10-30 00:00 UTC, exclusive); otherwise 0. This is a proxy, not proof of permanent churn. There are 67,402 inactive and 16,532 active customers in the full snapshot. The horizon was chosen as a domain assumption relative to durable goods, not by test performance. The 30/60/90-day rates are recorded in data_audit.json.

Tenure is observed history since first recorded purchase, not signup age. Aggregate spend is observed item price. An unavailable inter-order interval is missing rather than zero and imputed within each expert pipeline. Exact duplicate removal may also remove indistinguishable legitimate repeated items; no quantity field is available. Missing customer IDs prevent knowing all purchases and can bias the cohort and labels. No session/complaint/customer demographic information is present.

### Features (16)

Recency, Tenure, Orders, Items, ProductDiversity, CategoryDiversity, BrandDiversity, Monetary, AverageOrderValue, AverageItemValue, OrdersLast30, OrdersLast60, SpendLast30, SpendLast60, OrderInterval, IsRepeatCustomer. CustomerID and Inactive are never input columns. Currency is as provided in the source; we do not assume it is GBP/USD/EGP. Monetary and averages use item values; order count uses distinct order IDs.

## Experimental design

50,000 stratified customer rows, reproducibly sampled (seed 42) from the full snapshot for compute. Remaining 33,934 were not used in this experiment.

* Expert pool: 30,000 customers.
* Calibration: 3,000 independent customers (sigmoid fitted on expert decision scores).
* Router: 4,000 independent customers (learn expert advantage).
* Validation: 3,000 independent customers (choose threshold maximizing balanced accuracy; choose best design).
* Final test: 10,000 independent customers. Models, thresholds, and selection frozen first.

Random design: two disjoint stratified 15,000-customer subsets. Specialized design: order-count then observed-tenure sorting splits the same 30,000 into disjoint low-history and higher-history groups (15,000 each). The specialized LR training group has a mean 1.00 orders, SVM group 1.99. Standalone LR and SVM baselines receive the entire 30,000, so they are not artificially data-limited. These are separate partitions of a single source, not distinct source datasets. Same target and feature schema for all. Within each design the two experts have zero shared training IDs. All models use median imputation with missing indicators, scaling, and class-balanced objectives. RBF SVC uses C=1 and gamma=scale; no hyperparameter sweep was conducted.

The gate is a weighted logistic classifier trained on features and a target derived from each expert's **independent** router-set log loss. If SVM loss is lower, label=1; otherwise label=0; weight=absolute loss difference. Its score g represents a weighted preference, not an independently calibrated probability that SVM is correct. Hard chooses SVM if g >= 0.5, LR otherwise; soft computes (1-g)*p_LR + g*p_SVM. Hard production inference can invoke just the selected expert. The UI additionally calls both for comparison. Gate contribution explanations are standardized feature × logistic coefficient, not causal explanations.

## Evaluation and honest conclusions

Validation chose **Random Soft MoE** as the best router, with balanced accuracy 0.610587. Random LR was the overall validation winner (0.610938), so the router is not superior by the predeclared selection criterion. The validation-selected Random Soft MoE test balanced accuracy is 0.606297 and ROC-AUC 0.660056. Standalone LR test balanced accuracy is 0.613681 (ROC-AUC 0.656346); Standalone SVM is 0.612707 (ROC-AUC 0.653688). Random Hard MoE reached 0.620550 balanced accuracy on the test set; this is a descriptive comparison, **not** a valid post-hoc selection of a new winner. The differences are small; no significance claim. Test accuracy alone is misleading, since the majority inactive baseline has 80.3% accuracy and 50% balanced accuracy. The data has limited behavioral signals, and predicting inactivity remains difficult. This project demonstrates the architecture and evaluates the hypothesis; it does not claim strong production-ready prediction or that MoE guarantees improvement.

One fixed historical snapshot plus disjoint customer holdout establishes customer-level separation, not generalization to later dates or a different retailer. For a later experiment, use temporally separated snapshots, independently held-out customers, and new untouched test data. Target definition and observed activity coverage matter.

## Segmentation, explanations and retention

* **K-means and GMM:** the same RFM features (Recency, distinct Orders, Monetary), log1p transformation, median imputation and standard scaling. Fit only on the 30,000 expert-training customers. Compare K=2–6 on the 3,000 validation customers; require at least 2% of validation customers in each cluster. Select by silhouette, not target labels. GMM uses diagonal covariance; its BIC is reported as supporting context, not the selection metric. The chosen five-cluster K-means solution has slightly better silhouette than the two-component GMM solution; both have moderate overlap. Profiles use training history; held-out inactivity rates are retrospective descriptions only.
* **Global importance:** one permutation per feature on a deterministic 1,200-row validation subset, measured as ROC-AUC decrease for the validation-selected router. This is a descriptive measure, not a causal result, and correlated features can affect it.
* **Local explanations:** one-at-a-time replacement with training medians, reporting original risk minus modified risk in percentage points. The gate contributions separately explain the LR/SVM preference. GMM confidence is a component membership posterior, not model prediction accuracy.
* **What-if:** save a prediction, change historical input values, compare the new estimate with the same routing design. Edited values may not represent feasible customers; comparisons are hypothetical.
* **Recommendations:** rule-based, using predicted risk and purchase history (onboarding, win-back, loyalty, relevant product reminder). No actual response or campaign-treatment labels are available.
* **Campaign simulator:** rank frozen held-out risks and select within budget, either above the validation threshold or across all holdout customers. Default inputs are 30,000 budget, 25 per contact, 30% assumed success, and 250 contribution per saved customer (hypothetical monetary units). Expected saved = sum of selected risks × assumed success; net benefit = expected saved × contribution − cost. This is not observed profit, causal uplift or a deployment-ready decision system.

![Global permutation importance](results/figures/feature_importance.png)

![Campaign sensitivity](results/figures/campaign_sensitivity.png)

## Project layout

- app.py: FastAPI routes for dashboard, evaluation and inference.
- static/: self-contained responsive HTML, CSS and JavaScript.
- src/features.py: downloadable raw source, cleaning, historical feature construction and future labeling.
- src/train.py: experiment split, independent expert training, separate calibration, learned gate, validation thresholds and frozen test evaluation.
- src/router.py: gating labels, calibrated probabilities, hard/soft prediction and gate contribution explanation.
- src/visualize.py: reproducible supervised-learning charts.
- src/intelligence.py: K-means/GMM, explanations, rule-based actions and campaign simulation.
- src/visualize_intelligence.py: segmentation, importance and campaign charts.
- data/processed/customer_snapshot.csv.gz: all 83,934 eligible customers.
- models/retailiq_v4.joblib: trained experts, calibrators, gates and standalone baselines.
- models/customer_intelligence.joblib: fitted clustering models, training reference values and segment profiles.
- results/: audit, split manifest, per-expert training ID manifests, metrics, test predictions, logs, config and figures.
- tests/: independent splits, gate equations, API predictions, snapshot integrity, segmentation and campaign calculations.
- docs/: technical model/data notes and archived V4 router study guide.
- .github/workflows/ci.yml: automated tests on pushes and pull requests.

## Discussion

Why split? Each expert learns from different customer rows; the router learns relative competence from unseen rows instead of reusing training labels. Why calibration? Decision scores from LR and SVM are not directly comparable. Why two approaches? Hard routing selects a single expert; soft routing interpolates probabilities. Why evaluate standalone models? To determine whether the router actually adds value. Why balanced accuracy? It gives both classes equal importance despite imbalance. Why a separate gate set? In-sample model predictions would give the router misleading evidence.

## GitHub publishing

Create an empty repository (do not add a conflicting initial README). From this folder:

```bash
git init
git add .
git commit -m "Release RetailIQ Complete"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

The historical data is credited to REES46; check its applicable terms before publicly redistributing derived records. The repository includes derived customer-level aggregates and pseudonymous IDs, not the original raw transactions. Choose your own code license before public release. Do not treat third-party dataset rights as your code license. Only load the included trusted joblib artifacts, not untrusted user-uploaded model files.
