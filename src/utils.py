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


def validar(modelo, X, y, n_repeticiones=3, n_folds=5, semilla=SEED):
    """
    Validación cruzada K-fold repetida (por defecto 5 folds x 3 repeticiones).

    Repetimos con semillas distintas porque el RMSE de un solo split varía
    bastante (los productos muy caros pesan mucho en el error).
    `semilla` cambia los folds: sirve para confirmar un resultado con folds
    que no se han usado en ninguna decisión (E07).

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
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=semilla + r)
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


def validar_guardando(nombre, modelo, X, y, n_repeticiones=3, semilla=SEED):
    """
    Como validar(), pero guarda el resultado en resultados/validacion/<nombre>.npz y,
    si ya existe, lo lee en vez de recalcular. Pensado para los modelos lentos (E08, E09).
    Para repetir el cálculo, basta con borrar el fichero.
    """
    ruta = RAIZ / "resultados" / "validacion" / f"{nombre}.npz"
    if ruta.exists():
        d = np.load(ruta)
        return {"rmse": float(d["rmse"]), "std": float(d["std"]), "folds": list(d["folds"]),
                "oof": d["oof_rep"].mean(axis=0), "oof_rep": d["oof_rep"]}
    r = validar(modelo, X, y, n_repeticiones=n_repeticiones, semilla=semilla)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, rmse=r["rmse"], std=r["std"], folds=np.array(r["folds"]),
                        oof_rep=r["oof_rep"].astype("float32"))
    return r


def validar_mezcla(resultados, pesos, y, n_folds=5, semilla=SEED):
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
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=semilla + r)  # mismos folds que validar()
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


def comparar(r_antes, r_despues, mostrar=True):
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
    if mostrar:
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
    sub.to_csv(SUBMISSIONS / f"{nombre}.csv", index=False)
    print(f"Guardado submissions/{nombre}.csv ({len(sub)} filas)")
