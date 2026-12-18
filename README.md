# Credit-card-fraud-detection

A machine learning project that spots fraudulent credit card transactions.

## The problem

Fraud is rare. In this dataset only **492 out of 284,807** transactions (0.17%) are fraud. So a lazy model that always says "not fraud" would be 99.8% accurate and still catch nothing. That's why I didn't use accuracy to judge my models.

## Data

[Credit Card Fraud dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): `Time`, `Amount`, and 28 anonymized features (`V1`–`V28`). No missing values. The CSV is too big for GitHub, so download it from Kaggle and put it in the project folder.

## What I did

1. **Explored the data** and found the big imbalance.
2. **Split it 80/20**, keeping the same fraud ratio in both parts (stratified).
3. **Built a simple baseline** (Decision Tree) to have something to beat.
4. **Compared 3 models** with 5-fold cross-validation, using class weights so the model pays attention to the rare fraud cases.
5. **Tuned the best one** (Random Forest) with a random search.
6. **Tested once** on data the model had never seen.

## Results

| Model | CV PR-AUC |
|---|---|
| Decision Tree | 0.54 |
| Hist Gradient Boosting | 0.75 |
| **Random Forest** | **0.85** (after tuning) |

On the test set, the final model got:

- **Precision 0.96**: when it says "fraud", it's right 96% of the time
- **Recall 0.76**: it catches about 3 out of 4 real frauds

## Why these metrics?

- **Accuracy** is misleading when 99.8% of the data is one class.
- **Precision** = of everything I flagged, how much was really fraud?
- **Recall** = of all real fraud, how much did I catch?
- **PR-AUC** = one score that summarizes the precision/recall tradeoff, which is better than accuracy for rare events.

## Limitations

- It still misses about 1 in 4 frauds. Next step: tune the decision threshold to trade a bit of precision for more recall.
- I found 1,081 duplicate rows but didn't remove them.
- The split is random, not time-based, so it may not reflect how fraud changes over time.
- Features are anonymized, so I can't explain *why* a transaction was flagged.

## Tech

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn
