# FraudSense grouped evaluation

Full dataset: 200,000 rows; 195,948 unique feature vectors.
Training: 159,955 rows; untouched holdout: 40,045 rows.
Seed 42; 5-fold stratified group cross-validation; one numerical thread per model.
Identical feature vectors stay together across every split. Duplicate multiplicities remain within partitions.
Scaling and resampling are fitted only inside each training fold. Final artifacts use training rows only.

| Model | Holdout precision | Recall | F1 | ROC AUC | Average precision | CV AP mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 96.7039% | 99.6361% | 98.1481% | 0.998359 | 0.996781 | 0.995775 ± 0.002030 |
| Gradient Boost | 99.0356% | 99.6361% | 99.3349% | 0.998876 | 0.993984 | 0.995239 ± 0.001425 |
| Neural Network | 88.9551% | 99.6361% | 93.9931% | 0.999667 | 0.995489 | 0.993536 ± 0.001089 |

## Holdout errors

Matrices use actual/predicted class order [0, 1].

- Random Forest: TN=38,340, FP=56, FN=6, TP=1,643; unique-vector F1=96.4245%.
- Gradient Boost: TN=38,380, FP=16, FN=6, TP=1,643; unique-vector F1=98.7013%.
- Neural Network: TN=38,192, FP=204, FN=6, TP=1,643; unique-vector F1=88.8417%.

## Reproduce and inspect

```bash
python train.py --folds 5 --seed 42 --output evaluation/repeat-seed42
```

The CLI trains sequentially by default. This evaluation used separate per-model runs to overlap two single-thread workers.
The JSON report contains fold audits, full metrics, hyperparameters, package versions, hashes, warnings, and artifact paths.
Split assignments and per-model holdout predictions permit independent metric reconstruction.
The source directory preserves the exact training code and requirements used for this run.

## Interpretation limits

- Group isolation prevents identical-feature leakage; account/event identifiers are unavailable.
- This is a random grouped holdout, not temporal or external validation.
- Repeated test vectors retain multiplicity; unique-vector metrics are reported separately.
- Oversampling in engineered feature space does not establish probability calibration or causal validity.
- Serving models were preserved and were not selected or promoted by this run.
- Historical notebook metrics used a different, leakage-prone protocol and are not directly comparable.

## Artifacts

- Random Forest: [rfc_adasyn_pipeline.pkl](random-forest/rfc_adasyn_pipeline.pkl)
- Gradient Boost: [gbc_smote_pipeline.pkl](gradient-boost/gbc_smote_pipeline.pkl)
- Neural Network: [mlp_smotetomek_pipeline.pkl](neural-network/mlp_smotetomek_pipeline.pkl)
