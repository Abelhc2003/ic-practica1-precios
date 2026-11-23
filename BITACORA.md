# Bitácora de experimentos

Cada entrada responde a: **qué pensábamos → qué cambiamos → qué salió → qué concluimos**.
RMSE de CV = `validar()` de `src/utils.py` (5 folds × 3 repeticiones). Menos es mejor.
**Regla para decidir:** `comparar(antes, después)` de `src/utils.py`. Un cambio **se queda** si mejora en al menos 10 de los 15 folds; si no, es empate y no se cambia nada.

**Para apuntarse:** añade una fila con el siguiente número, tu nombre y `en curso`, y haz push antes de empezar. Al acabar, rellena el resto de columnas y añade la entrada detallada abajo.
**Estado:** `en curso` · `✅ mejor` (es el mejor actual) · `✅` (mejoró en su momento) · `= empate` · `❌` (empeoró).

## Resumen

| # | Fecha | Quién | Frente | Parte de | Cambio | RMSE CV | RMSE web | Estado |
|---|---|---|---|---|---|---|---|---|
| E00 | 22/11 | Abel | — | — | EDA (sin modelo) | — | — | — |
| E01 | 22/11 | Abel | — | — | Baselines: media / lineal / RF / LightGBM | 54,29 (lineal) | — | ✅ |
| E02 | 23/11 | Abel | A | E01 | Quitar redundantes + `log(reviews)` + `log(peso)` | 53,83 | — | ✅ |
| E03 | 23/11 | Abel | A | E02 | Objetivo `log(price)` + smearing + `log(peso+0,5)` + splines + smearing por marca | **52,51** | _pendiente_ | ✅ mejor |
| E04 | 23/11 | Abel | B, C | E03 | LightGBM (regularizado, tweedie, búsqueda) y mezcla con E03 | 53,31 · mezcla 52,49 | — | = empate |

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

## E02 · Preprocesado del modelo lineal
**Notebook:** `notebooks/E02_preprocesado.ipynb`
**Hipótesis:** quitar variables redundantes no empeora, y pasar a log las variables con cola larga ayuda a un modelo que solo dibuja rectas.

| Paso | RMSE CV |
|---|---|
| 0. Lineal E01 | 54,29 |
| 1. Sin `brand_tier` ni `is_promo` | 54,28 (empate → se queda por simplicidad) |
| 2. + `log(reviews)` | 54,06 |
| 3. + `log(peso)` | **53,83** |
| 3b. Solo `log(peso)`, sin el peso en kg | 56,47 ❌ |

**Conclusión:** las transformaciones log ayudan. Pero el modelo necesita a la vez el peso en kg y en log: ninguna recta captura bien la relación peso–precio. Eso apunta a que el precio es multiplicativo.

## E03 · Modelo multiplicativo: objetivo en log, forma del peso y splines
**Notebook:** `notebooks/E03_objetivo_log.ipynb`
**Hipótesis:** el precio se forma multiplicando factores (el ruido crece con el precio), así que predecir `log(price)` debería encajar mejor.

| Paso | RMSE CV | Decisión |
|---|---|---|
| 0. E02 | 53,83 | |
| 1. Objetivo `log(price)` con las mismas variables | 55,59 | ❌ el peso en kg dentro de un exp dispara los productos pesados (21 kg → 1.468 € predichos, 520 € reales) |
| 2. Peso solo en log | 54,51 | se sigue: es lo coherente con el modelo multiplicativo |
| 3. + corrección de smearing (×1,039) | 53,97 | 15/15 folds. `exp(log)` da la mediana, no la media |
| 4. `log(peso + 0,5)` (c elegido por CV entre 0 y 2) | 52,83 | 15/15 folds. Ya gana a E02 |
| 5. Splines en envío, margen y peso (`SplineTransformer`) | 52,55 | 12/15 folds |
| 6. Smearing por marca (Premium tiene más ruido que Budget) | **52,51** | 11/15 folds |
| Ajuste: `n_knots` 3–10 | 3 → 52,48 | empate (9/15). Se queda 5. Con 10 se dispara (sobreajuste) |
| Comprobación: GLM Poisson con las mismas variables | 52,56 | mismo resultado por otro camino |

**Conclusión:** nuevo mejor modelo, más de 1 punto por debajo de E02. Las claves: modelo multiplicativo, corregir la vuelta a euros y la forma correcta del peso. El 1 % de productos con más error sigue acumulando ~38 % del error cuadrático, pero en porcentaje el error es simétrico y sin patrones.
**Submission:** `submissions/E03_log_lineal_splines.csv`, entrenado con todo train. _Pendiente de subir a la web._

## E04 · Boosting y mezcla
**Notebook:** `notebooks/E04_boosting_y_mezcla.ipynb`
**Hipótesis:** los árboles encuentran interacciones que el lineal no ve; si es así, ganarán al lineal o aportarán al mezclarlos.

| Paso | RMSE CV | Decisión |
|---|---|---|
| 0. LightGBM por defecto | 54,76 | |
| 1. Regularizado (lr 0,01, 1.000 árboles, 8 hojas, subsample) | 53,62 | 13/15 |
| 2. + objetivo tweedie | 53,31 | 11/15 |
| 3. RandomizedSearchCV (20 combinaciones) | 53,31 | empate. En la búsqueda parecía 53,13: suerte del reparto |
| 4. Mezcla 90 % E03 + 10 % LightGBM | 52,49 | empate con E03 (8/15) |

**Conclusión:** E03 sigue siendo el mejor. Dos familias de modelos muy distintas llegan a la misma zona y mezclarlas no aporta: queda poca señal por sacar. Simulando un modelo perfecto con ruido normal, el RMSE no bajaría de ~47. A partir de aquí, las mejoras serán de décimas.
**Lección:** la puntuación de `RandomizedSearchCV` es optimista. Decidimos con `validar()`.

---

## Ideas pendientes por frente (borrar de aquí al hacerlas)

**A · Lineales**
- Interacciones concretas en el modelo de E03 (peso × categoría, envío × canal, margen × marca).
- Ridge (regularización) sobre E03: con splines y one-hot hay muchos coeficientes.
- ¿Quitar `season`, `channel`, `country`, `material`? Casi no influyen.

**B · Boosting**
- CatBoost / XGBoost con objetivo tweedie o gamma.
- LightGBM que parta de la predicción de E03 (`init_score`) para aprender solo lo que falta.

**C · Productos caros y ensembles**
- ¿Tienen algo en común los productos que cuestan 2–3 veces lo esperado?
- Probar la mezcla con un boosting mejor si el frente B lo consigue.

**Final (todos)**
- Reentrenar con todo `train`, generar la submission, informe y vídeo.
