import pandas as pd

# Optimizes the data frame to have better data predictions
def add_optimized_features(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  df["rooms_per_household"] = df["total_rooms"] / df["households"]
  df["bedrooms_ratio"] = df["total_bedrooms"] / df["total_rooms"]
  df["population_per_household"] = df["population"] / df["households"]
  return df

# Execute this if run directly
if __name__ == "__main__":
  # California housing CSV from Aurélien Géron’s Hands-On Machine Learning
  url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
  housing = pd.read_csv(url)

  print(housing.head(3))
  print(housing.describe())

  housing.info()
  total_cleanup = housing["total_bedrooms"].isnull().sum()
  print(f"Total Null total_bedrooms: {total_cleanup}")

  new_housing = add_optimized_features(housing)
  print(new_housing.info())

  sample = pd.DataFrame([
      {
          "total_rooms": 880,
          "total_bedrooms": 129,
          "population": 322,
          "households": 126,
      }
  ])
  print(add_optimized_features(sample))