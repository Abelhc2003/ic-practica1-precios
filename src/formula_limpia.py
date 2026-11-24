"""
Fórmula limpia (E16): la misma idea multiplicativa de E03-E07, pero identificada por verosimilitud.

- FormulaLimpia: regresión de log(price) con 21 coeficientes (E07 tiene 35), ajustada por máxima
  verosimilitud con un ruido de dos componentes: normal (distinto en cada gama) + precios disparatados.
- NivelContraido: corrige el nivel por marca y material, contraído hacia 1 para no perseguir el azar.
- mezcla_e16(): 80 % NivelContraido + 20 % boosting_aditivo().

E17 añade dos opciones (por defecto, desactivadas): exponente del margen y material contraído.

Se usa sobre X = crear_variables(train). No cambia mejor_modelo(): ver notebooks/E16_formula_por_verosimilitud.ipynb.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

from src.modelos import Mezcla, boosting_aditivo


class FormulaLimpia(BaseEstimator, RegressorMixin):
    """
    log(price) = categoría + gama + estación + país + verano_promo
                 + a·log(1 + peso) + b·rating + c·log(1 + reviews) + d·descuento
                 + e·raíz(margen) + f·raíz(min(envío, 5,6)) + ruido

    ruido = normal de desviación σ(gama), salvo una pequeña proporción de precios disparatados.
    Se ajusta con el algoritmo EM: cada producto recibe una probabilidad de ser disparatado y cuenta
    menos cuanto mayor es. El nivel en euros se calcula al final con TODOS los productos.

    exp_margen:    exponente del margen (0.5 = raíz).   tope: tope del envío.
    tau_material:  si no es None, añade material contraído hacia 0 (desviación a priori tau_material).
    """

    def __init__(self, cats=("category", "brand_tier", "season", "country"), exp_margen=0.5, tope=5.6, tau_material=None):
        self.cats, self.exp_margen, self.tope, self.tau_material = cats, exp_margen, tope, tau_material

    def _matriz(self, X):
        M = [np.ones(len(X))]
        for c in self.cats:
            M += [(X[c].values == v).astype(float) for v in self.niveles_[c][1:]]
        M += [((X["season"].values == "Verano") & (X["is_promo"].values == 1)).astype(float),
              np.log1p(X["weight_kg"].values), X["rating"].values - 4, np.log1p(X["reviews"].values) - 4,
              X["discount"].values, X["margin"].values ** self.exp_margen, np.sqrt(np.minimum(X["shipping_cost"].values, self.tope))]
        if self.tau_material is not None:
            M += [(X["material"].values == v).astype(float) for v in self.materiales_]
        return np.column_stack(M)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        z, n = np.log(y), len(y)
        self.niveles_ = {c: sorted(X[c].unique()) for c in self.cats}
        self.gamas_ = sorted(X["brand_tier"].unique())
        self.materiales_ = sorted(X["material"].unique()) if self.tau_material is not None else []
        g = np.searchsorted(self.gamas_, X["brand_tier"].values)
        D = self._matriz(X)
        freno = np.full(D.shape[1], 1e-9)
        if self.materiales_:
            freno[-len(self.materiales_):] = 1 / self.tau_material ** 2
        sigma, w, prob = np.full(len(self.gamas_), 0.25), np.ones(n) / 0.0625, np.zeros(n)
        pi, m, s, anterior = 0.015, 0.7, 0.4, -np.inf
        for it in range(60):
            W = D * w[:, None]                                             # paso M: regresión ponderada
            self.coef_ = np.linalg.solve(D.T @ W + np.diag(freno), W.T @ z)
            r = z - D @ self.coef_
            for j in range(len(sigma)):
                q = g == j
                sigma[j] = np.sqrt(((1 - prob[q]) * r[q] ** 2).sum() / (1 - prob[q]).sum())
            f0 = (1 - pi) * np.exp(-0.5 * (r / sigma[g]) ** 2) / sigma[g]  # paso E: ¿normal o disparatado?
            f1 = pi * np.exp(-0.5 * ((r - m) / s) ** 2) / s
            logL = np.log(f0 + f1).sum()
            prob = f1 / (f0 + f1)
            pi = np.clip(prob.mean(), 0.001, 0.05)
            m = max((prob @ r) / prob.sum(), 0.3)
            s = np.clip(np.sqrt(prob @ (r - m) ** 2 / prob.sum()), 0.2, 0.6)
            w = (1 - prob) / sigma[g] ** 2
            if abs(logL - anterior) < 1e-5 and it > 4:
                break
            anterior = logL
        self.logL_, self.sigma_, self.disparatados_, self.prob_ = logL, sigma, (pi, m, s), prob
        normal = np.exp(sigma ** 2 / 2)
        self.nivel_ = normal * np.mean(y / (np.exp(z - r) * normal[g]))    # corrección común, con todos los productos
        return self

    def log_precio(self, X):
        return self._matriz(X) @ self.coef_

    def predict(self, X):
        return np.exp(self.log_precio(X)) * self.nivel_[np.searchsorted(self.gamas_, X["brand_tier"].values)]


class NivelContraido(BaseEstimator, RegressorMixin):
    """Corrección de nivel por marca y por material, contraída hacia 1 como si hubiera k productos más sin corrección."""

    def __init__(self, modelo=None, k=2000, columnas=("brand", "material")):
        self.modelo, self.k, self.columnas = modelo, k, columnas

    def fit(self, X, y):
        self.modelo_ = clone(self.modelo or FormulaLimpia()).fit(X, y)
        p = self.modelo_.predict(X)
        cociente, peso = np.asarray(y, dtype=float) / p, p ** 2 / np.mean(p ** 2)     # peso: error en euros
        self.factor_ = {}
        for c in self.columnas:
            t = pd.DataFrame({"g": X[c].values, "a": peso * cociente, "b": peso}).groupby("g").sum()
            self.factor_[c] = (t["a"] + self.k) / (t["b"] + self.k)
            cociente = cociente / X[c].map(self.factor_[c]).values
        return self

    def predict(self, X):
        p = self.modelo_.predict(X)
        for c in self.columnas:
            p = p * X[c].map(self.factor_[c]).fillna(1).values
        return p


def mezcla_e16():
    """80 % fórmula limpia con nivel contraído + 20 % boosting aditivo. Es el modelo de la entrega (decisión del 24/11)."""
    return Mezcla([NivelContraido(), boosting_aditivo()], pesos=[0.8, 0.2])
