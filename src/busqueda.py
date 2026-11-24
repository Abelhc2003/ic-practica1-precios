"""
Búsqueda de hiperparámetros por familias de modelos (E08).

Para cada familia se define un espacio de búsqueda y se prueban N configuraciones al azar
(RandomizedSearchCV de sklearn) con los mismos 5 folds que la primera repetición de validar(),
así que el RMSE de la búsqueda es comparable con validar(..., n_repeticiones=1).
Como tarda mucho, cada familia guarda sus resultados en resultados/busqueda/<familia>.csv:
si el fichero existe, se lee en vez de recalcular (para repetir la búsqueda, basta con borrarlo).

Uso:  from src.busqueda import FAMILIAS, buscar
      tabla = buscar("lightgbm_tweedie", X, y)

Desde la terminal, en la raíz del repo (sin nombres, lanza todas las familias que falten):
      python -m src.busqueda lightgbm_tweedie xgboost_log
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, TweedieRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVR

from src.modelos import CATEGORICAS, RegresionLog
from src.utils import RAIZ, SEED

CARPETA = RAIZ / "resultados" / "busqueda"

# Variables para los modelos de árboles (les da igual la escala y el logaritmo)
NUM_ARBOL = ["weight_kg", "rating", "reviews", "shipping_cost", "margin", "discount", "is_promo", "verano_promo"]
# Variables para el resto (las mismas transformaciones que el modelo lineal de E06)
NUM_LINEAL = ["rating", "discount", "log_reviews", "log1p_peso", "verano_promo"]
NUM_SUAVE = NUM_LINEAL + ["shipping_cost", "margin"]


def prep_arbol():
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
                              ("num", "passthrough", NUM_ARBOL)])


def prep_suave():
    """One-hot + numéricas estandarizadas (para vecinos, SVM, kernel y redes)."""
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
                              ("num", StandardScaler(), NUM_SUAVE)])


def prep_lineal():
    """El preprocesado del modelo de E06 (con splines en envío y margen)."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
        ("num", StandardScaler(), NUM_LINEAL),
        ("spl", Pipeline([("esc", StandardScaler()), ("spl", SplineTransformer(n_knots=5))]), ["shipping_cost", "margin"]),
    ])


def prep_interacciones():
    """El preprocesado de E06 + todos los productos de dos variables (categoría x numérica, numérica x numérica...)."""
    productos = Pipeline([("prep", prep_suave()),
                          ("inter", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
                          ("esc", StandardScaler())])
    return FeatureUnion([("base", prep_lineal()), ("productos", productos)])


def directo(prep, modelo):
    """El modelo predice el precio (o usa un objetivo con enlace log propio)."""
    return Pipeline([("prep", prep), ("modelo", modelo)])


def en_log(prep, modelo):
    """El modelo predice log(price); se vuelve a euros con smearing por marca (como en E03)."""
    return RegresionLog(Pipeline([("prep", prep), ("modelo", modelo)]), grupo="brand")


def _lgbm(**kw):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(random_state=SEED, verbose=-1, subsample_freq=1, **kw)


def _xgb(**kw):
    from xgboost import XGBRegressor
    return XGBRegressor(random_state=SEED, tree_method="hist", verbosity=0, **kw)


def _cat(**kw):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(random_seed=SEED, verbose=0, thread_count=2, bootstrap_type="Bernoulli",
                             allow_writing_files=False, **kw)


# 28 columnas one-hot (sin restricción) + peso, rating, reviews, envío y margen (el precio sube con ellas),
# descuento (baja) e is_promo y verano_promo (sin restricción)
MONOTONIA = [0] * 28 + [1, 1, 1, 1, 1, -1, 0, 0]

_ARBOLES_LGBM = {
    "modelo__n_estimators": [200, 400, 800, 1200, 2000, 3000],
    "modelo__learning_rate": loguniform(0.003, 0.1),
    "modelo__num_leaves": [2, 3, 4, 6, 8, 12, 16, 24, 31, 48],
    "modelo__min_child_samples": [5, 10, 20, 40, 80, 150, 300],
    "modelo__subsample": uniform(0.5, 0.5),
    "modelo__colsample_bytree": uniform(0.4, 0.6),
    "modelo__reg_lambda": loguniform(0.01, 100),
    "modelo__reg_alpha": [0, 0.1, 1, 10],
}
_ARBOLES_XGB = {
    "modelo__n_estimators": [200, 400, 800, 1200, 2000, 3000],
    "modelo__learning_rate": loguniform(0.003, 0.1),
    "modelo__max_depth": [1, 2, 3, 4, 5, 6, 8],
    "modelo__min_child_weight": [1, 3, 10, 30, 100],
    "modelo__subsample": uniform(0.5, 0.5),
    "modelo__colsample_bytree": uniform(0.4, 0.6),
    "modelo__reg_lambda": loguniform(0.01, 100),
    "modelo__gamma": [0, 0.01, 0.1, 1],
}
_BOSQUE = {
    "modelo__max_features": [0.2, 0.33, 0.5, 0.75, 1.0],
    "modelo__min_samples_leaf": [1, 2, 3, 5, 10, 20, 40],
    "modelo__max_depth": [None, 6, 8, 12, 16],
}


def _prefijo(espacio, prefijo="modelo__"):
    """Añade un prefijo a los nombres de los parámetros (para los modelos envueltos en RegresionLog)."""
    return {prefijo + k: v for k, v in espacio.items()}


# familia -> (descripción, modelo base, espacio de búsqueda, nº de configuraciones)
FAMILIAS = {
    "lightgbm_tweedie": ("LightGBM con objetivo tweedie / gamma / poisson (enlace log)",
        directo(prep_arbol(), _lgbm(objective="tweedie")),
        [{**_ARBOLES_LGBM, "modelo__objective": ["tweedie"], "modelo__tweedie_variance_power": uniform(1.0, 0.9)},
         {**_ARBOLES_LGBM, "modelo__objective": ["gamma", "poisson"]}], 70),
    "lightgbm_log": ("LightGBM sobre log(price) + smearing",
        en_log(prep_arbol(), _lgbm()), _prefijo(_ARBOLES_LGBM), 40),
    "lightgbm_euros": ("LightGBM directo sobre el precio (error cuadrático)",
        directo(prep_arbol(), _lgbm()), _ARBOLES_LGBM, 25),
    "lightgbm_monotono": ("LightGBM tweedie obligado a respetar el sentido de cada variable (monotonía)",
        directo(prep_arbol(), _lgbm(objective="tweedie", monotone_constraints=MONOTONIA)),
        {**_ARBOLES_LGBM, "modelo__tweedie_variance_power": uniform(1.0, 0.9)}, 30),
    "lightgbm_lineal": ("LightGBM con una regresión lineal en cada hoja (linear_tree), sobre log(price)",
        en_log(prep_arbol(), _lgbm(linear_tree=True)),
        _prefijo({**_ARBOLES_LGBM, "modelo__num_leaves": [2, 3, 4, 6, 8], "modelo__linear_lambda": loguniform(0.01, 100)}), 25),
    "lightgbm_fino": ("Segunda vuelta de LightGBM alrededor de lo mejor de la primera: tweedie + monotonía, árboles pequeños y más entrenamiento",
        directo(prep_arbol(), _lgbm(objective="tweedie", monotone_constraints=MONOTONIA)),
        {"modelo__n_estimators": [300, 600, 1000, 1500, 2500, 4000], "modelo__learning_rate": loguniform(0.01, 0.12),
         "modelo__num_leaves": [2, 3, 4, 5, 6, 8], "modelo__min_child_samples": [5, 10, 20, 40, 80],
         "modelo__subsample": uniform(0.5, 0.5), "modelo__colsample_bytree": uniform(0.4, 0.6),
         "modelo__reg_lambda": loguniform(0.01, 30), "modelo__reg_alpha": [0, 0.1, 1],
         "modelo__tweedie_variance_power": uniform(1.0, 0.6)}, 40),
    "xgboost_tweedie": ("XGBoost con objetivo tweedie / gamma (enlace log)",
        directo(prep_arbol(), _xgb(objective="reg:tweedie")),
        [{**_ARBOLES_XGB, "modelo__objective": ["reg:tweedie"], "modelo__tweedie_variance_power": uniform(1.0, 0.9)},
         {**_ARBOLES_XGB, "modelo__objective": ["reg:gamma"]}], 50),
    "xgboost_log": ("XGBoost sobre log(price) + smearing",
        en_log(prep_arbol(), _xgb()), _prefijo(_ARBOLES_XGB), 30),
    "xgboost_aditivo": ("Segunda vuelta de XGBoost: solo árboles de 1 corte (modelo aditivo, sin interacciones), sobre log(price)",
        en_log(prep_arbol(), _xgb(max_depth=1)),
        _prefijo({"modelo__n_estimators": [1000, 2000, 3000, 5000], "modelo__learning_rate": loguniform(0.02, 0.2),
                  "modelo__min_child_weight": [1, 3, 10, 30], "modelo__subsample": uniform(0.5, 0.5),
                  "modelo__colsample_bytree": uniform(0.4, 0.6), "modelo__reg_lambda": loguniform(0.01, 100),
                  "modelo__monotone_constraints": [None, tuple(MONOTONIA)]}), 30),
    "catboost_log": ("CatBoost sobre log(price) + smearing",
        en_log(prep_arbol(), _cat()),
        _prefijo({"modelo__iterations": [400, 800, 1500], "modelo__learning_rate": loguniform(0.01, 0.15),
                  "modelo__depth": [1, 2, 3, 4, 6], "modelo__l2_leaf_reg": loguniform(0.5, 50),
                  "modelo__subsample": uniform(0.5, 0.5), "modelo__rsm": uniform(0.4, 0.6)}), 30),
    "catboost_tweedie": ("CatBoost con objetivo tweedie",
        directo(prep_arbol(), _cat()),
        {"modelo__iterations": [400, 800, 1500], "modelo__learning_rate": loguniform(0.01, 0.15),
         "modelo__depth": [1, 2, 3, 4, 6], "modelo__l2_leaf_reg": loguniform(0.5, 50),
         "modelo__subsample": uniform(0.5, 0.5), "modelo__rsm": uniform(0.4, 0.6),
         "modelo__loss_function": ["Tweedie:variance_power=1.2", "Tweedie:variance_power=1.5", "Tweedie:variance_power=1.8"]}, 20),
    "histgb": ("HistGradientBoosting de sklearn (poisson / gamma / log)",
        directo(prep_arbol(), HistGradientBoostingRegressor(random_state=SEED)),
        {"modelo__loss": ["poisson", "gamma"], "modelo__max_iter": [200, 400, 800, 1500],
         "modelo__learning_rate": loguniform(0.005, 0.2), "modelo__max_leaf_nodes": [3, 4, 6, 8, 16, 31],
         "modelo__min_samples_leaf": [10, 20, 40, 80, 150], "modelo__l2_regularization": loguniform(0.01, 100)}, 40),
    "random_forest": ("Random Forest sobre log(price) + smearing",
        en_log(prep_arbol(), RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED)), _prefijo(_BOSQUE), 18),
    "extra_trees": ("Extra Trees sobre log(price) + smearing",
        en_log(prep_arbol(), ExtraTreesRegressor(n_estimators=300, n_jobs=-1, random_state=SEED)), _prefijo(_BOSQUE), 18),
    "knn": ("Vecinos más cercanos (kNN) sobre log(price) + smearing",
        en_log(prep_suave(), KNeighborsRegressor()),
        _prefijo({"modelo__n_neighbors": [3, 5, 8, 12, 20, 30, 50, 80, 120], "modelo__weights": ["uniform", "distance"], "modelo__p": [1, 2]}), 36),
    "svr": ("Máquina de vectores soporte (SVR, kernel RBF) sobre log(price) + smearing",
        en_log(prep_suave(), SVR(kernel="rbf")),
        _prefijo({"modelo__C": loguniform(0.1, 30), "modelo__epsilon": [0.01, 0.05, 0.1, 0.2], "modelo__gamma": loguniform(0.002, 0.2)}), 24),
    "kernel_ridge": ("Regresión kernel ridge (RBF) sobre log(price) + smearing: equivale a la media de un proceso gaussiano",
        en_log(prep_suave(), KernelRidge(kernel="rbf")),
        _prefijo({"modelo__alpha": loguniform(0.01, 10), "modelo__gamma": loguniform(0.001, 0.1)}), 20),
    "kernel_ridge_fino": ("Segunda vuelta de kernel ridge: el óptimo de la primera estaba en la esquina (kernel muy ancho, poca regularización)",
        en_log(prep_suave(), KernelRidge(kernel="rbf")),
        _prefijo({"modelo__alpha": loguniform(0.001, 0.06), "modelo__gamma": loguniform(0.0003, 0.004)}), 16),
    "red_neuronal": ("Red neuronal (MLP) sobre log(price) + smearing",
        en_log(prep_lineal(), MLPRegressor(max_iter=300, early_stopping=True, random_state=SEED)),
        _prefijo({"modelo__hidden_layer_sizes": [(8,), (16,), (32,), (64,), (16, 8), (32, 16), (64, 32), (128, 64), (64, 32, 16)],
                  "modelo__alpha": loguniform(1e-5, 1), "modelo__learning_rate_init": [0.001, 0.003, 0.01],
                  "modelo__activation": ["relu", "tanh"], "modelo__batch_size": [64, 128, 256]}), 40),
    "interacciones_elasticnet": ("Modelo de E06 + TODAS las interacciones de dos variables, con ElasticNet eligiendo cuáles sirven",
        en_log(prep_interacciones(), ElasticNet(max_iter=5000)),
        _prefijo({"modelo__alpha": loguniform(3e-4, 0.1), "modelo__l1_ratio": [0.1, 0.5, 0.9, 1.0]}), 24),
    "glm_tweedie": ("GLM tweedie (enlace log) con el preprocesado de E06",
        directo(prep_lineal(), TweedieRegressor(link="log", max_iter=3000)),
        {"modelo__power": [0, 1, 1.25, 1.5, 1.75, 2, 2.5, 3], "modelo__alpha": [0, 1e-5, 1e-4, 1e-3, 1e-2]}, 30),
}


def buscar(familia, X, y, verbose=True):
    """Devuelve la tabla de configuraciones probadas (ordenada de mejor a peor). Usa el CSV guardado si existe."""
    ruta = CARPETA / f"{familia}.csv"
    if ruta.exists():
        return _ordenar(pd.read_csv(ruta))
    descripcion, modelo, espacio, n_iter = FAMILIAS[familia]
    inicio = time.time()
    busqueda = RandomizedSearchCV(modelo, espacio, n_iter=n_iter, scoring="neg_root_mean_squared_error",
                                  cv=KFold(5, shuffle=True, random_state=SEED), random_state=SEED,
                                  n_jobs=1, refit=False, error_score=np.nan)
    busqueda.fit(X, y)
    r = busqueda.cv_results_
    tabla = pd.DataFrame(list(r["params"]))
    tabla.columns = [c.replace("modelo__", "") for c in tabla.columns]
    tabla.insert(0, "rmse", -r["mean_test_score"])
    for i in range(5):
        tabla[f"fold{i + 1}"] = -r[f"split{i}_test_score"]
    tabla["segundos"] = r["mean_fit_time"] * 5
    tabla["params"] = [repr(p) for p in r["params"]]
    tabla = _ordenar(tabla)
    CARPETA.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(ruta, index=False)
    if verbose:
        print(f"{familia}: {n_iter} configuraciones en {(time.time() - inicio) / 60:.1f} min · mejor RMSE = {tabla['rmse'].iloc[0]:.3f}")
    return tabla


def _ordenar(tabla):
    """
    RMSE de cada configuración juntando los 5 folds (como hace validar()), y tabla ordenada de mejor a peor.
    sklearn da la media de los RMSE de cada fold, que sale ~0,15 más baja y no es comparable con validar().
    """
    folds = tabla[[f"fold{i}" for i in range(1, 6)]]
    tabla["rmse"] = np.sqrt((folds ** 2).mean(axis=1))
    return tabla.sort_values("rmse").reset_index(drop=True)


def mejor_configuracion(familia, X, y, puesto=0):
    """Devuelve el modelo de la familia con los parámetros de la configuración que quedó en ese puesto."""
    from sklearn.base import clone
    tabla = buscar(familia, X, y, verbose=False)
    params = eval(tabla["params"].iloc[puesto], {"np": np, "__builtins__": {}})
    return clone(FAMILIAS[familia][1]).set_params(**params)


if __name__ == "__main__":
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    from src.modelos import crear_variables
    from src.utils import cargar_datos
    train, _ = cargar_datos()
    X, y = crear_variables(train), train["price"]
    for familia in (sys.argv[1:] or FAMILIAS):
        buscar(familia, X, y)
