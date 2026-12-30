# Results and Discussion Template

## Dataset and target
Describe the UCI source, number of records/features after loading, missing values, and binary target mapping.

## Preprocessing
Explain median/mode imputation, one-hot encoding, and standardization. Mention that transformations are fitted on training data only.

## PCA
Report the number of components required to retain at least 95% of training variance. Explain that PCA is unsupervised and components are combinations of original variables.

## Feature selection
Compare Random Forest importance, RFE, and Chi-square rankings. Explain that rankings are associations in this dataset, not causal medical factors.

## Classification
Insert the measured values from `evaluation_metrics.csv`. Discuss precision/recall trade-offs and ROC-AUC. Avoid claiming one model is universally best.

## Clustering
Discuss silhouette scores and cluster-vs-label crosstabs. Clusters are exploratory, not diagnoses.

## Limitations and ethics
Small dataset, potential sampling bias, historical data, coding/measurement limitations, no external validation, and no clinical use.
