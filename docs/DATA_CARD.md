# Data card

**Source:** REES46 electronics purchase history — https://data.rees46.com/datasets/electronics-purchases/purchases.csv.gz  
**Catalog:** https://data.rees46.com/ and https://www.kaggle.com/datasets/mkechinov/ecommerce-purchase-history-from-electronics-store

The source is a historical 2020 event dataset, not a live or current sales feed. 2,633,521 purchased-item records; 83,934 identifiable customers with purchase history before 2020-08-01 UTC. The original archive is downloaded by the feature-building script, not bundled. See `results/data_audit.json` for exact observed counts and missing values.

| Feature | Meaning before the cutoff |
| --- | --- |
| Recency | Days since last recorded order |
| Tenure | Days since first recorded order |
| Orders | Distinct order IDs |
| Items | Recorded purchased-item rows |
| ProductDiversity | Distinct product IDs |
| CategoryDiversity | Distinct category IDs |
| BrandDiversity | Distinct recorded brands |
| Monetary | Sum of observed item prices |
| AverageOrderValue | Monetary / distinct orders |
| AverageItemValue | Average observed item price |
| OrdersLast30 | Orders in previous 30 days |
| OrdersLast60 | Orders in previous 60 days |
| SpendLast30 | Observed spend in previous 30 days |
| SpendLast60 | Observed spend in previous 60 days |
| OrderInterval | Days between first and last order divided by orders minus one |
| IsRepeatCustomer | Whether more than one distinct order is observed |

**Target:** Inactive is 1 if no recorded purchase follows within 90 days of the cutoff (else 0). CustomerID identifies rows but is never a model feature. The high missing identifier rate can distort the target. No complaint, demographics, true tenure, cancellation or margin fields are available. Source monetary units are not inferred.

**Responsible use:** This is a derived educational snapshot. Data attribution is not a blanket grant to redistribute or exploit records; check the provider's terms before public publication. Do not attempt to re-identify customers or use it for actual outreach.
