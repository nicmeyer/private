# HFT-Focused Machine Learning Cheatsheet (scikit-learn, statsmodels, SciPy, XGBoost, CatBoost, embeddings, PyTorch)

> **Scope:** Quick, practical references for modeling pipelines geared toward **high-frequency trading (HFT)**: low-latency inference, robust time-series CV, leakage-aware validation, outlier handling, parameter tuning, model ensembling/weighting, and diagnostics.  
> **Language/Stack:** Python 3.x, pandas, NumPy, scikit-learn, statsmodels, SciPy, XGBoost, CatBoost, PyTorch.

---

## 0) General HFT Tips

- **Latency:** Prefer models with small inference graphs (linear, tree boosters with small depth, distilled nets). Pre-compile (ONNX, TorchScript), pin CPU affinity, warm up model.
- **Leakage control:** Use **time-based splits** (walk-forward), **purged/embargoed** CV, and lag all features relative to target.
- **Stationarity:** Difference, log-returns, rolling z-scores. Consider **online/streaming** feature updates with rolling windows.
- **Feature freshness:** Use **rolling aggregations** (ema/sma/vol) with `min_periods` and strictly causal windows.
- **Evaluation:** Favor **precision in the tails** (top-k precision), economic metrics (PnL, turnover, slippage), and **calibration**.
- **Regularization:** Strong L1/L2, early stopping. Penalize complexity for latency and stability.
- **Deployment:** Pre-allocate arrays, avoid Python loops at tick time, use vectorized ops or C++ extensions for hot paths.

---

## 1) scikit-learn Essentials

### 1.1 Imports
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import Ridge, Lasso, ElasticNet, SGDRegressor, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest, StackingRegressor, StackingClassifier
from sklearn.svm import OneClassSVM, SVR, SVC
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, roc_auc_score, precision_recall_curve, classification_report
```

### 1.2 Fit / Predict / Parameters
```python
X_train, y_train = ...
X_test  = ...

model = Ridge(alpha=1.0, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Useful internals
coef = model.coef_
intercept = model.intercept_
params = model.get_params()
```

### 1.3 Pipelines (scaling + model)
```python
pipe = Pipeline([
    ("scaler", StandardScaler(with_mean=False)),  # with_mean=False for sparse
    ("reg", ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000))
])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
```

### 1.4 Time-Series CV (walk-forward)
```python
tscv = TimeSeriesSplit(n_splits=5, test_size=None)  # or use fixed test windows

for fold, (tr, va) in enumerate(tscv.split(X_train)):
    X_tr, X_va = X_train[tr], X_train[va]
    y_tr, y_va = y_train[tr], y_train[va]
    pipe.fit(X_tr, y_tr)
    print(f"Fold {fold} RMSE:", mean_squared_error(y_va, pipe.predict(X_va), squared=False))
```

> **Leakage Guard:** If labels use future returns over horizon `H`, **shift y back by H** and **start features at least H ahead**.

### 1.5 Hyperparameter Search
```python
param_grid = {"reg__alpha": [1e-4, 1e-3, 1e-2, 1e-1], "reg__l1_ratio": [0.1, 0.5, 0.9]}
gcv = GridSearchCV(pipe, param_grid, cv=tscv, scoring="neg_mean_squared_error", n_jobs=-1)
gcv.fit(X_train, y_train)
best_model = gcv.best_estimator_
best_params = gcv.best_params_
```

```python
from scipy.stats import loguniform
param_dist = {"reg__alpha": loguniform(1e-5, 1e1), "reg__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}
rcv = RandomizedSearchCV(pipe, param_dist, n_iter=30, cv=tscv, scoring="neg_mean_squared_error", n_jobs=-1, random_state=42)
rcv.fit(X_train, y_train)
```

### 1.6 Outlier Detection (to filter training data or create features)
```python
# Isolation Forest
iso = IsolationForest(n_estimators=200, max_samples="auto", contamination=0.01, random_state=42)
iso.fit(X_train)
mask_inlier = iso.predict(X_train) == 1
X_train_filtered, y_train_filtered = X_train[mask_inlier], y_train[mask_inlier]

# Local Outlier Factor (fit_predict only; unsupervised)
lof = LocalOutlierFactor(n_neighbors=35, contamination=0.01)
lof_labels = lof.fit_predict(X_train)  # 1 inlier, -1 outlier

# Elliptic Envelope (Gaussian assumption)
ell = EllipticEnvelope(contamination=0.01, random_state=42).fit(X_train)
ell_labels = ell.predict(X_train)
```

---

## 2) statsmodels (Classical Time Series & Regression)

### 2.1 Imports
```python
import statsmodels.api as sm
import statsmodels.tsa.api as tsa
import statsmodels.formula.api as smf
```

### 2.2 OLS / WLS (with HAC/Newey–West errors)
```python
X = sm.add_constant(X_train)  # adds intercept
ols = sm.OLS(y_train, X).fit(cov_type="HAC", cov_kwds={"maxlags":5})
print(ols.summary())

# Key outputs
params = ols.params
pvalues = ols.pvalues
conf_int = ols.conf_int()
```

### 2.3 Rolling OLS / State Space (Kalman)
```python
rols = sm.OLS(y_train, X).fit()
# For state space / time-varying beta:
ssm = sm.tsa.statespace.SARIMAX(y_train, order=(0,0,0), trend="c")  # scaffold
res = ssm.filter([0.1])  # example
```

### 2.4 ARIMA / SARIMAX, VAR
```python
sarimax = tsa.SARIMAX(endog=y_train, exog=X_train, order=(1,0,1), seasonal_order=(0,0,0,0), enforce_stationarity=False)
sarimax_res = sarimax.fit(disp=False)
forecast = sarimax_res.forecast(steps=len(X_test), exog=X_test)

# Diagnostics
acf_vals = sm.tsa.stattools.acf(sarimax_res.resid, fft=True, nlags=50)
pacf_vals = sm.tsa.stattools.pacf(sarimax_res.resid, nlags=50)
```

### 2.5 Inference & Plots
```python
import matplotlib.pyplot as plt

# Residual ACF
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
plot_acf(sarimax_res.resid.dropna(), lags=50)
plt.show()

# Q-Q plot
sm.qqplot(ols.resid, line="s")
plt.show()
```

---

## 3) SciPy (Stats, Filters, Distance)

### 3.1 Imports & Common Tools
```python
from scipy import stats, signal, spatial
z = stats.zscore(x)  # standardize
tstat, p = stats.ttest_ind(a, b, equal_var=False)
ks, p = stats.ks_2samp(a, b)
dist = spatial.distance.cdist(Xa, Xb, metric="euclidean")
filtered = signal.savgol_filter(series, window_length=11, polyorder=2)
```

### 3.2 Robust Outlier Rules (Hampel, MAD)
```python
def hampel(x, k=7, nsigma=3):
    med = pd.Series(x).rolling(k, center=True).median()
    mad = 1.4826 * pd.Series(x).rolling(k, center=True).apply(lambda s: np.median(np.abs(s - np.median(s))), raw=False)
    diff = np.abs(x - med)
    return diff > nsigma * mad  # boolean mask
```

---

## 4) XGBoost

### 4.1 Imports
```python
import xgboost as xgb
```

### 4.2 Regressor / Classifier
```python
xg_reg = xgb.XGBRegressor(
    n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, reg_alpha=0.0, random_state=42, n_jobs=-1
)
xg_reg.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
pred = xg_reg.predict(X_test)

xg_clf = xgb.XGBClassifier(
    n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, use_label_encoder=False, eval_metric="auc", random_state=42, n_jobs=-1
)
xg_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
proba = xg_clf.predict_proba(X_test)[:,1]
```

### 4.3 Useful Params & Feature Importance
```python
best_score = xg_reg.score(X_val, y_val)
booster = xg_reg.get_booster()
fscore = xg_reg.feature_importances_  # gain-based by default
```

### 4.4 Plotting (trees & importance)
```python
import matplotlib.pyplot as plt
xgb.plot_importance(xg_reg)
plt.show()

# Single tree visualization (for small trees)
xgb.plot_tree(xg_reg, num_trees=0)
plt.show()
```

### 4.5 Time-Series CV + Early Stopping
```python
tscv = TimeSeriesSplit(n_splits=5)
best = None
for tr, va in tscv.split(X_train):
    dtr = xgb.DMatrix(X_train[tr], label=y_train[tr])
    dva = xgb.DMatrix(X_train[va], label=y_train[va])
    params = {"objective":"reg:squarederror","eta":0.05,"max_depth":4,"subsample":0.8,"colsample_bytree":0.8}
    bst = xgb.train(params, dtr, num_boost_round=2000, evals=[(dva,"val")], early_stopping_rounds=50, verbose_eval=False)
    best = bst if (best is None or bst.best_score < best.best_score) else best
```

---

## 5) CatBoost (handles categorical features well)

### 5.1 Imports
```python
from catboost import CatBoostRegressor, CatBoostClassifier, Pool
```

### 5.2 Basic Usage
```python
cat_reg = CatBoostRegressor(
    depth=6, learning_rate=0.05, iterations=1000, loss_function="RMSE",
    l2_leaf_reg=3.0, random_state=42, verbose=False
)
cat_reg.fit(X_train, y_train, eval_set=(X_val, y_val))
pred = cat_reg.predict(X_test)

cat_clf = CatBoostClassifier(
    depth=6, learning_rate=0.05, iterations=1000, loss_function="Logloss",
    random_state=42, verbose=False
)
cat_clf.fit(X_train, y_train, eval_set=(X_val, y_val))
proba = cat_clf.predict_proba(X_test)[:,1]
```

### 5.3 Categorical Columns
```python
cat_features = [0, 3, 7]  # column indices of categoricals
train_pool = Pool(X_train, y_train, cat_features=cat_features)
val_pool   = Pool(X_val, y_val, cat_features=cat_features)
model = CatBoostRegressor(iterations=2000, depth=6, learning_rate=0.03, loss_function="RMSE", random_state=42, verbose=False)
model.fit(train_pool, eval_set=val_pool)
```

### 5.4 Feature Importance & Plots
```python
imp = model.get_feature_importance(type="LossFunctionChange")
import matplotlib.pyplot as plt
plt.bar(range(len(imp)), imp)
plt.title("CatBoost Importance")
plt.show()
```

---

## 6) Embedding Models (Tabular & Categorical)

### 6.1 scikit-learn / Numeric Embeddings
- **PCA:** low-latency linear embeddings.
- **TruncatedSVD:** works for sparse.
- **UMAP:** non-linear (slower for inference, pre-compute coords offline).

```python
from sklearn.decomposition import PCA, TruncatedSVD
pca = PCA(n_components=32, random_state=42).fit(X_train)
Z_train = pca.transform(X_train); Z_test = pca.transform(X_test)
```

### 6.2 PyTorch Entity/Categorical Embeddings (for IDs)
```python
import torch
import torch.nn as nn

num_symbols = 50000
emb_dim = 16
embed = nn.Embedding(num_symbols, emb_dim)
ids = torch.randint(0, num_symbols, (1024,))
vecs = embed(ids)  # (1024, 16)
```

### 6.3 Autoencoder for Feature Compression (offline)
```python
class AE(nn.Module):
    def __init__(self, d_in=200, d_latent=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in,128), nn.ReLU(), nn.Linear(128,d_latent))
        self.dec = nn.Sequential(nn.Linear(d_latent,128), nn.ReLU(), nn.Linear(128,d_in))
    def forward(self, x): 
        z = self.enc(x); xhat = self.dec(z); return xhat, z
```

> For HFT, pre-compute embeddings offline and keep the **forward** path tiny.

---

## 7) Choosing/Optimizing Model Weights (Ensembling)

### 7.1 Simple Blending
```python
preds = 0.5 * pred_modelA + 0.5 * pred_modelB
```

### 7.2 Constrained Least Squares (non-negative, sum-to-one)
```python
import numpy as np
from sklearn.linear_model import LinearRegression

P = np.column_stack([pred_A, pred_B, pred_C])  # shape (n, k)
y = y_val

# Unconstrained:
w = LinearRegression(fit_intercept=False).fit(P, y).coef_

# Constrained (nnls)
from scipy.optimize import nnls
w_nnls, _ = nnls(P, y)
w = w_nnls / w_nnls.sum()  # normalize
blend = P @ w
```

### 7.3 Stack Models (Meta-learner)
```python
estimators = [
    ('rf', RandomForestRegressor(n_estimators=200, random_state=42)),
    ('ridge', Ridge(alpha=1.0))
]
stack = StackingRegressor(estimators=estimators, final_estimator=Ridge(alpha=0.1), passthrough=True, cv=TimeSeriesSplit(5))
stack.fit(X_train, y_train)
pred = stack.predict(X_test)
```

> **HFT Note:** Keep `k` small, and ensure **meta-learner only uses out-of-fold predictions** (respect time order).

---

## 8) PyTorch Models (Regression & Classification)

### 8.1 Regression MLP
```python
import torch
import torch.nn as nn
import torch.optim as optim

class MLPReg(nn.Module):
    def __init__(self, d_in, d_hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

model = MLPReg(d_in=X_train.shape[1])
opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
loss_fn = nn.MSELoss()

for epoch in range(50):
    model.train()
    xb = torch.tensor(X_train, dtype=torch.float32)
    yb = torch.tensor(y_train, dtype=torch.float32)
    opt.zero_grad(); pred = model(xb); loss = loss_fn(pred, yb); loss.backward(); opt.step()

model.eval()
y_pred = model(torch.tensor(X_test, dtype=torch.float32)).detach().numpy()
```

### 8.2 Classification MLP
```python
class MLPClf(nn.Module):
    def __init__(self, d_in, d_hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)

model = MLPClf(d_in=X_train.shape[1])
opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
loss_fn = nn.BCEWithLogitsLoss()

for epoch in range(30):
    model.train()
    xb = torch.tensor(X_train, dtype=torch.float32)
    yb = torch.tensor(y_train, dtype=torch.float32)
    opt.zero_grad(); logit = model(xb); loss = loss_fn(logit, yb); loss.backward(); opt.step()

model.eval()
proba = torch.sigmoid(model(torch.tensor(X_test, dtype=torch.float32))).detach().numpy()
```

### 8.3 Speed Up / Deploy
```python
# TorchScript
scripted = torch.jit.script(model)
scripted.save("model.pt")

# ONNX export
dummy = torch.randn(1, X_train.shape[1])
torch.onnx.export(model, dummy, "model.onnx", input_names=["x"], output_names=["y"])
```

---

## 9) Time-Series Specific Functionality

### 9.1 Feature Engineering (strictly causal)
```python
df = df.sort_values("timestamp")
df["ret_1"] = df["price"].pct_change(1)
df["ema_10"] = df["price"].ewm(span=10, adjust=False).mean().shift(1)
df["vol_100"] = df["ret_1"].rolling(100, min_periods=50).std().shift(1)
df["zscore_50"] = (df["price"] - df["price"].rolling(50).mean()) / df["price"].rolling(50).std()
df["zscore_50"] = df["zscore_50"].shift(1)  # causal
```

### 9.2 Walk-Forward / Expanding Window Backtest
```python
def walk_forward_indices(n, train_size, test_size, step):
    i = 0
    while i + train_size + test_size <= n:
        yield slice(i, i+train_size), slice(i+train_size, i+train_size+test_size)
        i += step

for tr_idx, te_idx in walk_forward_indices(len(df), 20000, 5000, 5000):
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
```

### 9.3 Purging/Embargo (label lookahead H, embargo E)
```python
def embargo_indices(n, test_start, test_end, embargo=1000):
    s = max(0, test_start - embargo)
    e = min(n, test_end + embargo)
    train_mask = np.ones(n, dtype=bool)
    train_mask[s:e] = False
    return train_mask
```

---

## 10) Parameter Optimization (Optuna example)

```python
import optuna
def objective(trial):
    alpha = trial.suggest_float("alpha", 1e-5, 1e-1, log=True)
    l1r  = trial.suggest_float("l1_ratio", 0.0, 1.0)
    pipe = Pipeline([("scaler", RobustScaler()), ("reg", ElasticNet(alpha=alpha, l1_ratio=l1r, max_iter=5000))])
    tscv = TimeSeriesSplit(5)
    scores = []
    for tr, va in tscv.split(X_train):
        pipe.fit(X_train[tr], y_train[tr])
        pred = pipe.predict(X_train[va])
        scores.append(mean_squared_error(y_train[va], pred, squared=False))
    return np.mean(scores)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50)
best_params = study.best_params
```

---

## 11) Diagnostics & Plots

```python
import matplotlib.pyplot as plt

# Residuals vs Prediction
res = y_val - pred_val
plt.scatter(pred_val, res, s=2)
plt.axhline(0)
plt.xlabel("Predicted")
plt.ylabel("Residual")
plt.title("Residuals vs Predicted")
plt.show()

# Precision-Recall Curve (classification)
from sklearn.metrics import precision_recall_curve, average_precision_score
prec, rec, thr = precision_recall_curve(y_val, proba_val)
aps = average_precision_score(y_val, proba_val)
plt.plot(rec, prec)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR Curve (AP={aps:.3f})")
plt.show()
```

---

## 12) Quick Reference: Common Imports

```python
# Data
import numpy as np, pandas as pd

# sklearn
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

# Models
from sklearn.linear_model import Ridge, Lasso, ElasticNet, SGDRegressor, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest, StackingRegressor, StackingClassifier
from sklearn.svm import OneClassSVM, SVC, SVR
from sklearn.neighbors import LocalOutlierFactor

# statsmodels
import statsmodels.api as sm
import statsmodels.tsa.api as tsa

# SciPy
from scipy import stats, signal, spatial

# XGBoost / CatBoost
import xgboost as xgb
from catboost import CatBoostRegressor, CatBoostClassifier

# PyTorch
import torch, torch.nn as nn, torch.optim as optim
```

---

## 13) Minimal End-to-End Template (Leakage-aware, walk-forward, blending)

```python
# Split
tscv = TimeSeriesSplit(5)
oof_pred_a = np.zeros(len(X_train))
oof_pred_b = np.zeros(len(X_train))
test_pred_a = np.zeros(len(X_test))
test_pred_b = np.zeros(len(X_test))

mdl_a = xgb.XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
mdl_b = Ridge(alpha=0.5)

for tr, va in tscv.split(X_train):
    mdl_a.fit(X_train[tr], y_train[tr], eval_set=[(X_train[va], y_train[va])], verbose=False)
    mdl_b.fit(X_train[tr], y_train[tr])
    oof_pred_a[va] = mdl_a.predict(X_train[va])
    oof_pred_b[va] = mdl_b.predict(X_train[va])

# Constrained weights (nnls) on OOF
from scipy.optimize import nnls
W, _ = nnls(np.column_stack([oof_pred_a, oof_pred_b]), y_train)
W = W / W.sum()

# Final fit on all training and predict test
mdl_a.fit(X_train, y_train, verbose=False)
mdl_b.fit(X_train, y_train)
test_pred = W[0]*mdl_a.predict(X_test) + W[1]*mdl_b.predict(X_test)
```

---

### Notes
- Replace placeholders (`X_train`, `X_val`, `X_test`, etc.) with your arrays/dataframes.
- For nan-heavy tick data, consider robust scalers and median imputations with **causal** fill.