"""
Piezas reutilizables para los modelos del grupo.

- crear_variables(): variables nuevas que salen del EDA (se aplica igual a train y test).
- RegresionLog: entrena sobre log(price) y devuelve euros con la corrección de smearing.
- Mezcla: media ponderada de varios modelos (ensemble sencillo).

Todas siguen la interfaz de sklearn (fit / predict), así que funcionan con validar().
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone


def crear_variables(df):
    """Devuelve una copia de df con las variables del preprocesado (sin id ni price)."""
    X = df.drop(columns=["id", "price"], errors="ignore").copy()
    X["material"] = X["material"].fillna("Desconocido")
    X["log_reviews"] = np.log1p(X["reviews"])
    # El efecto del peso no es lineal ni puramente logarítmico: con +0,5 kg los
    # productos muy ligeros dejan de tener un efecto exagerado (ver E03).
    X["log_peso"] = np.log(X["weight_kg"] + 0.5)
    return X


class RegresionLog(BaseEstimator, RegressorMixin):
    """
    Entrena `modelo` para predecir log(price) y deshace el logaritmo.

    Problema: exp(predicción del log) da la MEDIANA del precio, no la MEDIA,
    y el RMSE se minimiza con la media → las predicciones salen bajas.
    Solución (smearing de Duan): multiplicar por la media de exp(residuo).
    Si `grupo` se indica (p. ej. "brand"), el factor se calcula por grupo,
    porque el ruido no es igual en todas las marcas (ver E03).
    """

    def __init__(self, modelo, grupo=None):
        self.modelo = modelo
        self.grupo = grupo

    def fit(self, X, y):
        log_y = np.log(np.asarray(y, dtype=float))
        self.modelo_ = clone(self.modelo).fit(X, log_y)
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
