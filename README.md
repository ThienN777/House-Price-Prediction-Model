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
| Linear regression | $68,017 |
| Random forest (default) | $50,878 |
| Random forest (tuned) | $50,628 |

Final test set (evaluated once): R² 0.810, RMSE $50,076, MAE $32,361

## Conclusion
Random Forest Regression Model performs better than Linear Regression due to House Prices being more based on location.
This is less linear so a decision tree performs better here.
The fine tuned model does not perform too much better than the default one.
It explains 81% of variation in prices, has a $50,076 error on average (accounting heavily for outliers), otherwise only a $32,361 error.

## Run it
pip install -r requirements.txt
python main.py

## Notes
Each row is a district, not a single house, and the data is from 1990, so this
is a learning project, not a tool for current prices.

dataset.py is a side script to view the dataset and examine information on it, as well as used for feature engineering