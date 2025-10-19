
# Decision Trees for Predicting Equity Returns and Price Moves

This summary provides a **structured, self-contained reference** for using decision trees in financial prediction tasks — including regression (predicting returns) and classification (predicting price moves). Each section outlines **methodology**, **approach**, and **code snippets** for clarity and learning.

---

## 1. Setup & Imports

### Purpose
Prepare environment, import required packages, and set visualization style.

### Code Snippet
```python
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_graphviz
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.metrics import roc_auc_score, mean_squared_error, make_scorer
import statsmodels.api as sm, graphviz
sns.set_style('white')
```

---

## 2. Data Loading & Preprocessing

### Purpose
Load equity data from HDF5, clean missing values, and prepare lagged returns.

### Approach
- Use two lagged returns (`t-1`, `t-2`) to predict next month’s return.
- Drop missing values.

### Code Snippet
```python
with pd.HDFStore('data.h5') as store:
    data = store['us/equities/monthly']

X2 = data[['target', 'return_1m']].rename(columns={'target': 'y', 'return_1m': 't-1'})
X2['t-2'] = data.groupby(level='ticker').return_1m.shift()
X2 = X2.dropna()
y2, X2 = X2['y'], X2.drop('y', axis=1)
```

---

## 3. Regression Trees for Returns

### Purpose
Model continuous target (returns) using non-linear splits on lagged data.

### Approach
- Configure and train a decision tree regressor.
- Compare with linear regression (OLS and sklearn).

### Key Parameters
| Parameter | Description |
|------------|--------------|
| `criterion='mse'` | Minimizes mean-squared error |
| `max_depth=6` | Limits recursive splits |
| `min_samples_leaf=50` | Prevents overfitting |

### Code Snippet
```python
reg_tree_t2 = DecisionTreeRegressor(max_depth=6, min_samples_leaf=50, random_state=42)
reg_tree_t2.fit(X2, y2)
```

### Comparison with OLS
```python
ols_model = sm.OLS(y2, sm.add_constant(X2)).fit()
print(ols_model.summary())
```

### Visualization
```python
dot_data = export_graphviz(reg_tree_t2, feature_names=X2.columns, filled=True, max_depth=2)
graphviz.Source(dot_data)
```

---

## 4. Classification Trees for Price Direction

### Purpose
Predict up/down movement as binary classification.

### Loss Functions
- **Gini impurity** (faster)
- **Cross-entropy** (more sensitive to node purity)

### Code Snippet
```python
clf_tree_t2 = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
y_binary = (y2 > 0).astype(int)
clf_tree_t2.fit(X2, y_binary)
```

### Compare with Logistic Regression
```python
log_reg = LogisticRegression().fit(X2, y_binary)
```

### Visualization
```python
dot_data = export_graphviz(clf_tree_t2, feature_names=X2.columns, class_names=['Down','Up'], filled=True)
graphviz.Source(dot_data)
```

---

## 5. Full-Feature Regression & Classification Trees

### Approach
Use all encoded features (dummies included) to predict `target`.

### Code Snippet
```python
X = pd.get_dummies(data.drop('target', axis=1))
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

reg_tree = DecisionTreeRegressor(max_depth=5, random_state=42)
reg_tree.fit(X_train, y_train)
```

### Evaluation
```python
y_pred = reg_tree.predict(X_test)
np.sqrt(mean_squared_error(y_test, y_pred))
```

### Classification Example
```python
clf = DecisionTreeClassifier(max_depth=5, random_state=42)
clf.fit(X_train, (y_train > 0).astype(int))
roc_auc_score((y_test > 0).astype(int), clf.predict_proba(X_test)[:, 1])
```

---

## 6. Overfitting, Regularization, and Hyperparameter Tuning

### Regularization Parameters
| Parameter | Description |
|------------|--------------|
| `max_depth` | Max number of splits |
| `min_samples_leaf` | Minimum samples in leaf |
| `max_features` | Number of features to consider |
| `min_impurity_decrease` | Minimum gain required to split |

### Grid Search Example
```python
param_grid = {'max_depth': [2, 5, 8, 10], 'min_samples_leaf': [5, 50, 100], 'max_features': ['sqrt', 'auto']}
gridsearch = GridSearchCV(DecisionTreeRegressor(random_state=42),
                          param_grid=param_grid,
                          scoring=make_scorer(spearmanr),
                          cv=5, n_jobs=-1)
gridsearch.fit(X, y)
gridsearch.best_params_, gridsearch.best_score_
```

---

## 7. Cross-Validation & Learning Curves

### Purpose
Visualize bias-variance tradeoff as training size increases.

### Code Snippet
```python
train_sizes, train_scores, val_scores = learning_curve(
    gridsearch.best_estimator_, X, y, cv=5, scoring='roc_auc', n_jobs=-1)

sns.lineplot(x=train_sizes, y=val_scores.mean(axis=1))
```

---

## 8. Feature Importance

### Purpose
Identify which features contributed most to model performance.

### Code Snippet
```python
importances = pd.Series(gridsearch.best_estimator_.feature_importances_, index=X.columns)
importances.nlargest(15).plot(kind='barh')
```

---

## 9. Key Insights

- **Decision Trees** capture **non-linear** relationships missed by linear models.  
- **Classification trees** outperform logistic regression when relationships are **non-monotonic**.  
- **Regularization** via depth and leaf constraints prevents overfitting.  
- **Cross-validation** ensures unbiased performance estimates.  
- **Feature importance** highlights which predictors drive predictions.

---

**End of Summary.**
