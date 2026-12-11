# House Price Prediction

Predicts median house value for California districts from the 1990 census,
using scikit-learn.

## Approach
- Data: California housing CSV from Aurélien Géron's *Hands-On Machine Learning*
  (20,640 districts, 9 features, target capped at $500,000)
- Preprocessing: median imputation for `total_bedrooms`, one-hot encoding for
  `ocean_proximity`, built into a `Pipeline` so it is refit inside each CV fold
- Compared LinearRegression and RandomForestRegressor with 5-fold cross-validation
- Tuned the forest with RandomizedSearchCV (n_estimators, max_depth, min_samples_leaf)

## Results
| Model | CV RMSE |
|---|---|
| Linear regression | (fill in) |
| Random forest (default) | (fill in) |
| Random forest (tuned) | $49,686 |

Final test set (evaluated once): R² 0.819, RMSE $48,934, MAE $31,910

## Run it
pip install -r requirements.txt
python main.py

## Notes
Each row is a district, not a single house, and the data is from 1990, so this
is a learning project, not a tool for current prices.

dataset.py is a side script to view the dataset and examine information on it.