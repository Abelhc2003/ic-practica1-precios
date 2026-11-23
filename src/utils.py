"""
Funciones comunes del grupo.

REGLA: todos validamos con `validar()` de este fichero. Así los RMSE de
distintas personas y notebooks son comparables (mismos folds, misma semilla).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
SUBMISSIONS = RAIZ / "submissions"

SEED = 42
TARGET = "price"
CAT_COLS = ["category", "brand", "brand_tier", "material", "season", "channel", "country"]
NUM_COLS = ["weight_kg", "rating", "reviews", "shipping_cost", "margin", "discount", "is_promo"]


def cargar_datos():
    """Devuelve (train, test) tal cual vienen en los CSV."""
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    return train, test


def rmse(y_real, y_pred):
    y_real, y_pred = np.asarray(y_real, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_real - y_pred) ** 2)))


def validar(modelo, X, y, n_repeticiones=3, n_folds=5):
    """
    Validación cruzada K-fold repetida (por defecto 5 folds x 3 repeticiones).

    Repetimos con semillas distintas porque el RMSE de un solo split varía
    bastante (los productos muy caros pesan mucho en el error).

    Devuelve un dict con:
      - rmse:     media del RMSE out-of-fold de cada repetición (la cifra que apuntamos)
      - std:      desviación de ese RMSE entre repeticiones
      - folds:    RMSE de cada fold individual (para ver la variabilidad)
      - oof:      predicción out-of-fold media de cada fila (sirve para analizar errores)
      - oof_rep:  predicción out-of-fold de cada repetición (la usa validar_mezcla)
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float))
    oof = np.zeros((n_repeticiones, len(y)))
    folds = []
    for r in range(n_repeticiones):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=SEED + r)
        for idx_tr, idx_va in kf.split(X):
            m = clone(modelo).fit(X.iloc[idx_tr], y.iloc[idx_tr])
            pred = m.predict(X.iloc[idx_va])
            oof[r, idx_va] = pred
            folds.append(rmse(y.iloc[idx_va], pred))
    por_repeticion = [rmse(y, oof[r]) for r in range(n_repeticiones)]
    return {
        "rmse": float(np.mean(por_repeticion)),
        "std": float(np.std(por_repeticion)),
        "folds": folds,
        "oof": oof.mean(axis=0),
        "oof_rep": oof,
    }


def validar_mezcla(resultados, pesos, y, n_folds=5):
    """
    Evalúa la mezcla (media ponderada) de varios modelos YA validados con validar(),
    sin volver a entrenarlos: combina sus predicciones out-of-fold.

    Los resultados tienen que venir de validar() con el mismo número de repeticiones.
    Devuelve lo mismo que validar(), así que el resultado sirve para comparar().
    """
    y = np.asarray(y, dtype=float)
    oof = sum(p * r["oof_rep"] for p, r in zip(pesos, resultados))
    folds = []
    for r in range(oof.shape[0]):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=SEED + r)  # mismos folds que validar()
        for _, idx_va in kf.split(y):
            folds.append(rmse(y[idx_va], oof[r, idx_va]))
    por_repeticion = [rmse(y, oof[r]) for r in range(oof.shape[0])]
    return {
        "rmse": float(np.mean(por_repeticion)),
        "std": float(np.std(por_repeticion)),
        "folds": folds,
        "oof": oof.mean(axis=0),
        "oof_rep": oof,
    }


def comparar(r_antes, r_despues):
    """
    Compara dos resultados de validar() fold a fold (son los mismos folds en ambos).

    Regla del grupo: el cambio SE QUEDA si mejora en al menos 2 de cada 3 folds
    (10 de 15 con la validación por defecto). Si mejora en menos, es EMPATE:
    la diferencia media puede ser casualidad.
    """
    antes, despues = np.array(r_antes["folds"]), np.array(r_despues["folds"])
    mejoras = int((despues < antes).sum())
    n = len(antes)
    veredicto = "SE QUEDA" if mejoras >= round(n * 2 / 3) and r_despues["rmse"] < r_antes["rmse"] else (
        "EMPEORA" if mejoras <= round(n / 3) else "EMPATE")
    print(f"RMSE {r_antes['rmse']:.3f} → {r_despues['rmse']:.3f} "
          f"(diferencia {r_despues['rmse'] - r_antes['rmse']:+.3f}) · mejora en {mejoras}/{n} folds → {veredicto}")
    return veredicto


def guardar_submission(ids, predicciones, nombre):
    """
    Guarda submissions/<nombre>.csv con las columnas id,prediction
    y comprueba lo que pide el enunciado (una fila por id del test, sin nulos).
    """
    _, test = cargar_datos()
    sub = pd.DataFrame({"id": np.asarray(ids), "prediction": np.asarray(predicciones, dtype=float)})
    assert len(sub) == len(test), "Tiene que haber una fila por cada id del test"
    assert set(sub["id"]) == set(test["id"]), "Los ids no coinciden con test.csv"
    assert sub["prediction"].notna().all(), "Hay predicciones vacías"
    SUBMISSIONS.mkdir(exist_ok=True)
    ruta = SUBMISSIONS / f"{nombre}.csv"
    sub.to_csv(ruta, index=False)
    print(f"Guardado {ruta} ({len(sub)} filas)")
    return ruta
