# California House Price Estimator

### Project Overview
This project predicts median house values using **Random Forest Regression**. I deliberately chose a **manual preprocessing** approach over automated Scikit-Learn pipelines to master the underlying data transformation lifecycle.

> **Final Model Accuracy:** RMSE of **$47,291**

---

### Key Technical Features

* **Stratified Data Splitting**: Utilized `StratifiedShuffleSplit` to maintain income distribution across sets.
*  Implemented manual scaling with `StandardScaler` and categorical encoding with `OneHotEncoder`.
* **Spatial Analysis**: Leveraged `RandomForestRegressor` to capture complex non-linear spatial relationships between location (ocean proximity) and housing prices.

---

### Why I Built It This Way (Design Notes)
As a student of Computer Systems, I avoided the `Pipeline` class to focus on "under-the-hood" mechanics. By executing each step—scaling, encoding, and merging—manually, I gained a deep understanding of the mathematical transformations required before data reaches the model.

---

### How to Run

1. **Prepare Data**: Ensure `housing.csv` is in the root directory.
2. **Install Dependencies**:
   ```bash
   pip install pandas numpy scikit-learn
