```
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# -------------------------------
# Step 1: Generate synthetic multivariate time series data
# -------------------------------
np.random.seed(42)
n_samples = 200
time = np.arange(n_samples)

# Multivariate inputs (e.g., weather-like signals)
temp = np.sin(time / 5) + np.random.normal(0, 0.2, n_samples)
humidity = np.cos(time / 10) + np.random.normal(0, 0.1, n_samples)
wind = np.sin(time / 15) + np.random.normal(0, 0.1, n_samples)

df = pd.DataFrame({
    "temp": temp,
    "humidity": humidity,
    "wind": wind
})

# -------------------------------
# Step 2: Create lag features (past 3 timesteps)
# -------------------------------
n_lags = 3
for col in df.columns:
    for lag in range(1, n_lags + 1):
        df[f"{col}_lag{lag}"] = df[col].shift(lag)

df = df.dropna()

# Target: predict current temperature
X = df.drop(columns=["temp"])
y = df["temp"]

# -------------------------------
# Step 3: TimeSeriesSplit evaluation
# -------------------------------
tscv = TimeSeriesSplit(n_splits=5)
model = DecisionTreeRegressor(random_state=42)

mse_scores = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mse_scores.append(mse)
    print(f"Fold {fold+1}: MSE = {mse:.4f}")

print("\nAverage MSE:", np.mean(mse_scores))
```

```
from sklearn.model_selection import GridSearchCV

# -------------------------------
# Step 4: Define the parameter grid and CV strategy
# -------------------------------
param_grid = {
    "max_depth": [2, 3, 5, 7, 10],
    "min_samples_split": [2, 5, 10],
}

tscv = TimeSeriesSplit(n_splits=5)
dtree = DecisionTreeRegressor(random_state=42)

# -------------------------------
# Step 5: Time series-aware cross-validation
# -------------------------------
grid_search = GridSearchCV(
    estimator=dtree,
    param_grid=param_grid,
    scoring="neg_mean_squared_error",
    cv=tscv,
    n_jobs=-1
)

grid_search.fit(X, y)

print("Best parameters:", grid_search.best_params_)
print("Best CV MSE:", -grid_search.best_score_)

# -------------------------------
# Step 6: Evaluate final model
# -------------------------------
best_model = grid_search.best_estimator_

y_pred_full = best_model.predict(X)
plt.figure(figsize=(10, 4))
plt.plot(y.values, label="True Temp", alpha=0.7)
plt.plot(y_pred_full, label="Predicted Temp", alpha=0.7)
plt.legend()
plt.title("Decision Tree Predictions vs True Temperature")
plt.show()
```

```
import matplotlib.pyplot as plt
import numpy as np

# Assume `best_model` and `X` are from the previous example
importances = best_model.feature_importances_
feature_names = X.columns

# Sort by importance for clarity
indices = np.argsort(importances)[::-1]

# Plot
plt.figure(figsize=(10, 5))
plt.bar(range(len(importances)), importances[indices], align="center")
plt.xticks(range(len(importances)), feature_names[indices], rotation=45, ha='right')
plt.title("Feature Importances (Decision Tree)")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()
```