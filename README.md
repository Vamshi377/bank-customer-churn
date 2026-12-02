# Bank Customer Churn Prediction

Predicts which bank customers are likely to leave, using 10,000 customer records
(credit score, geography, gender, age, tenure, balance, products, activity, salary).

## Run
```
pip install scikit-learn pandas matplotlib
python churn_model.py
```

## Steps
1. EDA: churn rate by geography, gender, activity and number of products
2. Feature engineering: balance-to-salary ratio, zero-balance flag, age groups
3. Stratified 80/20 split; scaling + one-hot encoding in a scikit-learn Pipeline
4. Compared Logistic Regression, Random Forest, Gradient Boosting
5. Decision threshold set to 0.35 to catch more churners

## Results (test set, 2,000 customers)
| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 58.4% | 86.0% | 0.46 | 0.795 |
| Random Forest | 73.3% | 80.8% | 0.55 | 0.858 |
| **Gradient Boosting** | **85.8%** | 60.9% | **0.64** | **0.870** |

## Key findings
- Overall churn rate: 20.4%
- German customers churn about twice as often (32.4%) as French or Spanish customers (about 16%)
- Inactive members churn at 26.9% vs 14.3% for active members
- Top churn drivers: Age, Number of Products, Active Membership, Balance
