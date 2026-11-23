"""
Piezas reutilizables para los modelos del grupo.

- crear_variables(): variables nuevas que salen del análisis (se aplica igual a train y test).
- RegresionLog: entrena sobre log(price) y devuelve euros con la corrección de smearing.
- Mezcla: media ponderada de varios modelos (ensemble sencillo).
- mejor_modelo(): el mejor modelo actual del grupo (ahora mismo, el de E06).
- modelo_lightgbm(): el LightGBM de E04, para quien quiera seguir probando mezclas.

Todas siguen la interfaz de sklearn (fit / predict), así que funcionan con validar().
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

# brand_tier no está: se deduce de brand (E02)
CATEGORICAS = ["category", "brand", "material", "season", "channel", "country"]


def crear_variables(df):
    """Devuelve una copia de df con las variables del preprocesado (sin id ni price)."""
    X = df.drop(columns=["id", "price"], errors="ignore").copy()
    X["material"] = X["material"].fillna("Desconocido")
    X["log_reviews"] = np.log1p(X["reviews"])
    # E03: log(peso + 0,5). Se mantiene para poder reproducir E03 y E04.
    X["log_peso"] = np.log(X["weight_kg"] + 0.5)
    # E06: con log(1 + peso) el efecto del peso sobre log(price) es una línea recta.
    X["log1p_peso"] = np.log1p(X["weight_kg"])
    # E05: única "regla oculta" encontrada: en verano, los productos en promoción
    # son un 5–6 % más caros de lo que les correspondería por su descuento.
    X["verano_promo"] = ((X["season"] == "Verano") & (X["is_promo"] == 1)).astype(int)
    return X


class RegresionLog(BaseEstimator, RegressorMixin):
    """
    Entrena `modelo` para predecir log(price) y deshace el logaritmo.

    Problema: exp(predicción del log) da la MEDIANA del precio, no la MEDIA,
    y el RMSE se minimiza con la media → las predicciones salen bajas.
    Solución (smearing de Duan): multiplicar por la media de exp(residuo).

    grupo:    columna por la que se calcula el factor de smearing (p. ej. "brand"),
              porque el ruido no es igual en todas las marcas (E03). None = un factor global.
    ponderar: si es True, ajusta en dos pasos (mínimos cuadrados ponderados, E06):
              1) ajuste normal, 2) se mide el ruido de cada grupo y se reajusta
              dando menos peso a los grupos con más ruido (peso = 1 / varianza).
    """

    def __init__(self, modelo, grupo=None, ponderar=False):
        self.modelo = modelo
        self.grupo = grupo
        self.ponderar = ponderar

    def _ajustar(self, X, log_y, pesos=None):
        modelo = clone(self.modelo)
        if pesos is None:
            return modelo.fit(X, log_y)
        if hasattr(modelo, "steps"):  # es un Pipeline: los pesos son para su último paso
            return modelo.fit(X, log_y, **{modelo.steps[-1][0] + "__sample_weight": pesos})
        return modelo.fit(X, log_y, sample_weight=pesos)

    def fit(self, X, y):
        if self.ponderar and self.grupo is None:
            raise ValueError("ponderar=True necesita un grupo (p. ej. grupo='brand')")
        log_y = np.log(np.asarray(y, dtype=float))
        modelo = self._ajustar(X, log_y)
        if self.ponderar:
            residuo = pd.Series(log_y - modelo.predict(X))
            sigma = residuo.groupby(np.asarray(X[self.grupo])).transform("std").values
            modelo = self._ajustar(X, log_y, pesos=1 / sigma**2)
        self.modelo_ = modelo

        factor = np.exp(log_y - self.modelo_.predict(X))
        self.factor_global_ = float(factor.mean())
        if self.grupo is not None:
            self.factor_grupo_ = pd.Series(factor).groupby(np.asarray(X[self.grupo])).mean()
        return self

    def predict(self, X):
        pred = np.exp(self.modelo_.predict(X))
        if self.grupo is None:
            return pred * self.factor_global_
        factor = pd.Series(np.asarray(X[self.grupo])).map(self.factor_grupo_).fillna(self.factor_global_)
        return pred * factor.values


class Mezcla(BaseEstimator, RegressorMixin):
    """Media ponderada de las predicciones de varios modelos."""

    def __init__(self, modelos, pesos=None):
        self.modelos = modelos
        self.pesos = pesos

    def fit(self, X, y):
        self.modelos_ = [clone(m).fit(X, y) for m in self.modelos]
        return self

    def predict(self, X):
        pesos = self.pesos or [1 / len(self.modelos_)] * len(self.modelos_)
        return sum(p * m.predict(X) for p, m in zip(pesos, self.modelos_))


# ---------------------------------------------------------------------------
# Mejor modelo actual del grupo (E06). Si alguien lo mejora, se actualiza aquí.
# Se usa sobre X = crear_variables(train).
# ---------------------------------------------------------------------------

def mejor_modelo():
    """
    Regresión lineal ponderada sobre log(price) (E03 + E05 + E06). RMSE CV ≈ 52,40.

    - Categóricas en one-hot (sin brand_tier).
    - rating, discount, log(reviews), log(1 + peso) y verano_promo, tal cual.
    - shipping_cost y margin con splines (su efecto es curvo).
    - Smearing por marca y ajuste ponderado por el ruido de cada marca.
    """
    preprocesado = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("num", StandardScaler(), ["rating", "discount", "log_reviews", "log1p_peso", "verano_promo"]),
        ("spl", Pipeline([("esc", StandardScaler()), ("spl", SplineTransformer(n_knots=5))]),
         ["shipping_cost", "margin"]),
    ])
    return RegresionLog(Pipeline([("prep", preprocesado), ("modelo", LinearRegression())]),
                        grupo="brand", ponderar=True)


def modelo_lightgbm():
    """LightGBM con objetivo tweedie (E04). En E06 su mezcla con mejor_modelo() fue un empate."""
    from lightgbm import LGBMRegressor  # se importa aquí para que el resto funcione sin LightGBM

    preprocesado = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("num", "passthrough", ["weight_kg", "rating", "reviews", "shipping_cost", "margin", "discount"]),
    ])
    lgbm = LGBMRegressor(objective="tweedie", tweedie_variance_power=1.2, n_estimators=1000,
                         learning_rate=0.01, num_leaves=8, min_child_samples=50, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
    return Pipeline([("prep", preprocesado), ("modelo", lgbm)])

