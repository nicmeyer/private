```
from scipy.stats import spearmanr
r, p = spearmanr(y_pred, y_test)
print(f'{r*100:.2f} (p-value={p:.2%})')
```

```
from sklearn.metrics import mean_squared_error
np.sqrt(mean_squared_error(y_pred=y_pred, y_true=y_test))
```