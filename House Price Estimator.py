import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Loading 'housing.csv' locally to ensure stability and bypass 403 errors.
# This ensures the project works offline and is more stable for other users.
file_path = "housing.csv"

if not os.path.exists(file_path):
    print("Error: 'housing.csv' not found. Please place it in this folder.")
else:
    housing_data = pd.read_csv(file_path)

    # We create an income category to ensure our split is balanced across wealth levels.
    housing_data["income_category"] = pd.cut(housing_data["median_income"], 
                                        bins=[0., 1.5, 3.0, 4.5, 6., np.inf], 
                                        labels=[1, 2, 3, 4, 5])
    
    X = housing_data.drop("median_house_value", axis=1)
    y = housing_data["median_house_value"]

    # Using StratifiedShuffleSplit instead of a regular split because This ensures that both the training and test sets have 
    # the same proportion of income levels.
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(X, housing_data["income_category"]):
        X_train, X_test = X.iloc[train_index].copy(), X.iloc[test_index].copy()
        y_train, y_test = y.iloc[train_index].copy(), y.iloc[test_index].copy()

    # We remove 'income_category' from our features so the model doesn't use it.
    for set_ in (X_train, X_test):
        set_.drop("income_category", axis=1, inplace=True)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.drop("ocean_proximity", axis=1))
    X_test_scaled = scaler.transform(X_test.drop("ocean_proximity", axis=1))

    # I am using One-Hot Encoder instead of Ordinal Encoder for 'ocean_proximity'.
    # As Ordinal Encoding will give a fake mathematical rank (0, 1, 2), while 
    # One-Hot Encoding treats each location as distinct and equal.
    # This prevents the AI from thinking one location is 'numerically greater' than another.
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    encoded_value_train = encoder.fit_transform(X_train[["ocean_proximity"]])
    encoded_value_test = encoder.transform(X_test[["ocean_proximity"]])
    new_col = encoder.get_feature_names_out(["ocean_proximity"])
    X_train_df = pd.DataFrame(encoded_value_train, columns=new_col, index=X_train.index)
    X_test_df = pd.DataFrame(encoded_value_test, columns=new_col, index=X_test.index)

    X_train_final = pd.concat([
        pd.DataFrame(X_train_scaled, columns=X_train.drop("ocean_proximity", axis=1).columns, index=X_train.index), 
        X_train_df
    ], axis=1)

    X_test_final = pd.concat([
        pd.DataFrame(X_test_scaled, columns=X_test.drop("ocean_proximity", axis=1).columns, index=X_test.index), 
        X_test_df
    ], axis=1)

    # --- MODEL 1: LINEAR REGRESSION ---
    # I tested Linear Regression first, but it was too simple for complex data.
    # It failed to capture the non-linear relationships in this specific housing data.
    # lin_reg = LinearRegression()
    # lin_reg.fit(X_train_final, y_train)
    # lr_rmse = np.sqrt(mean_squared_error(y_test, lin_reg.predict(X_test_final)))
    # print("Linear Regression RMSE: ", float(lr_rmse))

    # --- MODEL 2: RANDOM FOREST REGRESSOR ---
    # This model performs better as it captures non-linear relationships in housing data.
    # It is particularly good at identifying spatial patterns like proximity to the bay.
    forest_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    forest_reg.fit(X_train_final, y_train)

    final_predictions = forest_reg.predict(X_test_final)
    final_rmse = np.sqrt(mean_squared_error(y_test, final_predictions))
    print("Random Forest RMSE: ", float(final_rmse))

    # POSSIBLE HYPERPARAMETER TUNING:
    # To improve accuracy, I could use 'GridSearchCV' to find the optimal
    # 'n_estimators' or 'max_features' for the Random Forest model.
    # This would fine-tune the model to get the lowest possible error.


# --- DESIGN NOTES ---
# I intentionally avoided using 'Pipeline'  for this specific project 
# because my primary goal was to learn the mechanics of Scikit-Learn at a basic level.