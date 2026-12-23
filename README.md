# maintainai
An explainable machine learning and fuzzy logic system for industrial machine failure risk assessment and intelligent maintenance prioritization.

## Machine Learning Performance

MaintainAI evaluates four classification models on the AI4I 2020 Predictive Maintenance dataset.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 96.60% | 0.00% | 0.00% | 0.00% | 0.5000 |
| Logistic Regression | 85.85% | 17.91% | 88.24% | 29.78% | 0.9385 |
| Decision Tree | 94.55% | 36.94% | 85.29% | 51.56% | 0.8825 |
| Random Forest | 97.90% | 65.12% | 82.35% | 72.73% | 0.9830 |

### Domain-Specific Feature Engineering

Three engineered features were introduced:

- Temperature difference
- Mechanical rotational power
- Tool wear–torque interaction

Feature engineering improved the Random Forest F1-score from 61.82% to 72.73% and reduced false positives from 46 to 30.

### Evaluation Limitations

These are preliminary results obtained using a stratified 80:20 split of a synthetic industrial dataset. They do not establish real-world predictive reliability. Further validation, probability calibration and threshold optimization are planned.