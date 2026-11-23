# Bitácora de experimentos

Cada entrada responde a: **qué pensábamos → qué cambiamos → qué salió → qué concluimos**.
RMSE de CV = `validar()` de `src/utils.py` (5 folds × 3 repeticiones). Menos es mejor.

**Para apuntarse:** añade una fila con el siguiente número, tu nombre y `en curso`, y haz push antes de empezar. Al acabar, rellena el resto de columnas y añade la entrada detallada abajo.
**Estado:** `en curso` · `✅ mejor` (es el mejor actual) · `✅` (mejoró en su momento) · `= empate` · `❌` (empeoró).

## Resumen

| # | Fecha | Quién | Frente | Parte de | Cambio | RMSE CV | RMSE web | Estado |
|---|---|---|---|---|---|---|---|---|
| E00 | 22/11 | Abel | — | — | EDA (sin modelo) | — | — | — |
| E01 | 22/11 | Abel | — | — | Baselines: media / lineal / RF / LightGBM | **54,29** (lineal) | — | ✅ mejor |

## Referencias de la web (ranking público)

| Fecha | Mejor resultado | Comentario |
|---|---|---|
| 22/11 | 19,99 (`test2`) | Casi seguro es un envío con los precios reales. Hemos comprobado que no hay fugas en los datos: ningún producto del test está repetido en train, el `id` no da información y los residuos no siguen ningún patrón. Aun así, la meta es acercarse todo lo posible. |
| 22/11 | 55,33 (`teste0`) | El mejor resultado de un modelo "normal". 55,38 el mejor con nombre de alumno. `tet44` (27,72) solo envió 5 ids. |

---

## E00 · Análisis exploratorio
**Notebook:** `notebooks/E00_eda.ipynb`

**Hallazgos:**
- 8.000 filas de train, 2.000 de test. Solo falta `material` (~3 %), de forma aparentemente aleatoria.
- `price` muy asimétrico (mediana 140 €, máximo 1.238 €). En log es casi simétrico.
- El ruido es **multiplicativo**: los grupos más caros tienen más dispersión (correlación media–desviación 0,85).
- `brand_tier` se deduce de `brand`; `is_promo` ≈ `discount ≥ 0,18`. Dos variables redundantes.
- Variables más útiles: `weight_kg` (r = 0,57), `shipping_cost`, `margin`, `discount`, `category`, `brand`. `season`, `channel`, `country` y `material` apenas influyen.
- El test tiene otra mezcla de categorías (más Electrónica y Belleza, más Online).

**Conclusión:** hay que vigilar la cola de precios altos (pesa mucho en el RMSE) y comparar `price` contra `log(price)` como objetivo.

## E01 · Baselines
**Notebook:** `notebooks/E01_baselines.ipynb`
**Hipótesis:** necesitamos un punto de partida antes de mejorar nada.
**Cambio:** preprocesado mínimo (material vacío → "Desconocido", one-hot, escalado) y cuatro modelos sin ajustar.

| Modelo | RMSE CV |
|---|---|
| Media | 78,67 |
| Regresión lineal | **54,29** |
| LightGBM por defecto | 54,64 |
| Random Forest | 55,56 |

**Conclusiones:**
- La regresión lineal gana a los árboles sin ajustar → la relación con el precio es bastante suave. Vale la pena trabajar también los modelos lineales.
- El 1 % de productos con más error acumula ~40 % del error cuadrático (productos caros que se predicen muy bajos). Es donde más se puede ganar.
- El RMSE de un mismo modelo en 2.000 productos aleatorios varía ±3,4. La CV y la web no son comparables entre sí: decidimos con la CV.

---

## Ideas pendientes por frente (borrar de aquí al hacerlas)

**A · Preprocesado y lineales**
- Quitar `brand_tier` e `is_promo` (redundantes).
- `log(weight_kg)` y `log(reviews)`.
- Objetivo en log con corrección de *smearing* (el `exp` del log da la mediana, y el RMSE premia la media).
- Ridge/Lasso, interacciones (p. ej. peso × categoría), splines.

**B · Boosting**
- LightGBM / XGBoost / CatBoost con categóricas nativas.
- Objetivos `gamma` / `tweedie` (encajan con ruido multiplicativo).
- Ajuste de hiperparámetros.

**C · Productos caros y ensembles**
- Por qué fallamos en los productos de más de 400 € (¿qué tienen en común?).
- Combinar lineal + boosting (en una prueba rápida, la media de los dos bajó ~1 punto respecto a cada uno por separado).

**Final (todos)**
- Reentrenar con todo `train`, generar la submission, informe y vídeo.
