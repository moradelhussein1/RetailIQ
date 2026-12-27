# Model card

**Intended use:** educational comparison of independently trained binary classifiers and a learned mixture-of-experts gate, with descriptive customer segmentation and illustrative retention planning.

**Not intended:** real-time production churn decisions, causal intervention predictions, customer surveillance, eligibility decisions, or inference on unrelated dataset schemas. Historical inactivity is not permanent churn.

## Supervised evidence
Validation-selected router: Random Soft MoE. Test balanced accuracy 0.6063, ROC-AUC 0.6601, accuracy 0.7227, inactive recall 0.7984. Standalone LR: BA 0.6137; SVM: 0.6127. The router is not established as superior. Random Hard MoE scored 0.6205 BA on the holdout, but is not a newly selected model. Disjoint training partitions are verified per design.

## Unsupervised evidence
K-means K=5: validation silhouette 0.3611, DB 0.9612. GMM diagonal covariance K=2: silhouette 0.3553, DB 1.2453. Silhouette is not accuracy; model selection uses purchase behavior and no churn labels. GMM confidence reflects component posterior, not correctness. Training data fit includes only the 30k expert pool.

## Limitations
High inactivity prevalence, sparse histories, missing identifiers, a single historical cutoff, no causal treatment data, no calibrated guarantee for novel populations, and possible off-manifold counterfactuals. The financial outputs are scenarios calculated from user assumptions and model estimates, not observed returns. A live retailer would require later-period evaluation, fresh data, operational controls and randomized validation of campaign effects.
