import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class GroupMedianRegressor(RegressorMixin, BaseEstimator):
    """Referencia de taller: la mediana de las órdenes con la misma reparación,
    marca, pieza y gravedad, como una tabla de precios hecha a mano.

    Si la combinación no aparece en el entrenamiento, usa la mediana global.
    """

    def __init__(self, columns=("repair", "brand", "part", "severity")):
        self.columns = columns

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        keys = X[list(self.columns)].reset_index(drop=True)
        targets = pd.DataFrame(y, columns=range(y.shape[1]))
        self.medians_ = (
            pd.concat([keys, targets], axis=1).groupby(list(self.columns)).median()
        )
        self.fallback_ = np.median(y, axis=0)
        return self

    def predict(self, X):
        found = self.medians_.reindex(
            pd.MultiIndex.from_frame(X[list(self.columns)])
        ).to_numpy()
        return np.where(np.isnan(found), self.fallback_, found)
