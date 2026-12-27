# Technical architecture

RetailIQ Complete has four independent layers:

1. **Data preparation** (`src/features.py`): transaction deduplication, date and identifier filtering, pre-cutoff customer statistics, and post-cutoff binary inactivity labeling.
2. **Supervised modeling** (`src/train.py`, `src/router.py`): disjoint LR/SVM training subsets, independent calibration, gate training via relative log loss, threshold selection on validation, and final locked test metrics. Standalone models train on all 30,000 expert-pool rows.
3. **Customer intelligence** (`src/intelligence.py`): train-only RFM preprocessing, K-means and GMM, validation configuration selection, training profiles, independent risk explanations and rule-based actions. The campaign uses frozen test risk scores without outcome labels.
4. **Local application** (`app.py` and `static/`): FastAPI serves model artifacts, inference, sample records, evaluation summaries, segment comparisons, explanations and campaign calculations. The browser sends 16 numeric features; no data is sent to an external service.

## API
| Method | Path | Purpose |
| --- | --- | --- |
| GET | / | Dashboard |
| GET | /api/overview | Data audit, model metrics, routing counts |
| GET | /api/sample?index=0 | Held-out sample and observed outcome |
| POST | /api/predict | Design, all 16 features, optional risk_mode |
| GET | /api/intelligence | Segment profiles, validation metrics, feature importance |
| POST | /api/campaign | Budget, cost, success fraction, profit, strategy |

Interactive API schema: http://127.0.0.1:8000/docs.

## Reproduction order
features → train → visualize → intelligence → visualize_intelligence → tests. The supervised result is inherited from the V4 REES46 experiment, while segmentation and campaign artifacts are newly produced. Keep the frozen test and use new data for further tuning.

The archived V4 PDF is useful for explaining independent expert training and the gate. It describes the older router-only release, not the additional modules in this release.
