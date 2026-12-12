'''
Taking input from house data	Load the CSV with Pandas
Analyzing it	Explore it, then clean it (missing values, text column)
Training a model	fit on the training split
Predicting	predict on the test split, and later on any new row with the same columns
'''

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from scipy.stats import randint
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from dataset import add_optimized_features

#California housing CSV from Aurélien Géron’s Hands-On Machine Learning
url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
housing = pd.read_csv(url) 

# Features and target
X = housing.drop("median_house_value", axis=1) # The feature is everything in the dataset besides median_house_value
y = housing["median_house_value"] # The target is only median_house_value

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)


# Add in the optimized dataframe
optimized_df = add_optimized_features(X_train)

# Before cross validating, turn ocean-proximity into numerical values, and fill in any NaN values

num_cols = optimized_df.select_dtypes(include="number").columns
string_cols = optimized_df.select_dtypes(exclude="number").columns

clean = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols), # Fills in any missing values with median of that column
    ("string", OneHotEncoder(handle_unknown="ignore"), string_cols) # Turns String values into encoded integers
])

# Linear Regression Model

lr_pipe = make_pipeline(FunctionTransformer(add_optimized_features), clean, LinearRegression())
lr_result = cross_validate(lr_pipe, X_train, y_train, scoring=["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"])

lr_rmse = -lr_result["test_neg_root_mean_squared_error"]
lr_mae = -lr_result["test_neg_mean_absolute_error"]

print("Linear Regression Model Results:\n")
print(f"R_squared: {lr_result["test_r2"].mean().round(2)} variance")
print(f"RMSE: ${lr_rmse.mean().round(2)} error avg")
print(f"MAE: ${lr_mae.mean().round(2)} error avg")

# Random Forest Regression Model

rf_pipe = make_pipeline(FunctionTransformer(add_optimized_features), clean, RandomForestRegressor(random_state=0))
rf_result = cross_validate(rf_pipe, X_train, y_train, scoring=["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"])

rf_rmse = -rf_result["test_neg_root_mean_squared_error"]
rf_mae = -rf_result["test_neg_mean_absolute_error"]

print("Random Forest Regressor Model Results:\n")
print(f"R_squared: {rf_result["test_r2"].mean().round(2)} variance")
print(f"RMSE: ${rf_rmse.mean().round(2)} error avg")
print(f"MAE: ${rf_mae.mean().round(2)} error avg")


# RF performs better than LR, so tune RF for even better results with RandomizedSearchCV

param_distributions = {
    "randomforestregressor__n_estimators" : randint(100, 300),
    "randomforestregressor__max_depth" : randint(10, 30),
    "randomforestregressor__min_samples_leaf" : randint(1, 5),
}

search = RandomizedSearchCV(
    rf_pipe,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="neg_root_mean_squared_error",
    cv = 5,
    random_state=0,
    n_jobs=-1
)

search.fit(X_train, y_train)

print(search.best_params_)
print(-search.best_score_)

test_preds = search.predict(X_test)
print(f"Test R_squared:   {r2_score(y_test, test_preds):.3f}")
print(f"Test RMSE: ${root_mean_squared_error(y_test, test_preds):,.0f}")
print(f"Test MAE:  ${mean_absolute_error(y_test, test_preds):,.0f}")

new_district = pd.DataFrame([{
    "longitude": -122.23, "latitude": 37.88, "housing_median_age": 41,
    "total_rooms": 880, "total_bedrooms": 129, "population": 322,
    "households": 126, "median_income": 8.3252, "ocean_proximity": "NEAR BAY",
}])

print(search.predict(new_district))   # predicted median house value in dollars

