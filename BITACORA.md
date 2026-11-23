# Bitácora de experimentos

Cada entrada responde a: **qué pensábamos → qué cambiamos → qué salió → qué concluimos**.
RMSE de CV = `validar()` de `src/utils.py` (5 folds × 3 repeticiones). Menos es mejor.
**Regla para decidir:** `comparar(antes, después)` de `src/utils.py`. Un cambio **se queda** si mejora en al menos 2 de cada 3 folds (10 de 15); si no, es empate y no se cambia nada. Cuando las diferencias son de centésimas, se valida con `n_repeticiones=10` (50 folds).

**Para apuntarse:** añade una fila con el siguiente número, tu nombre y `en curso`, y haz push antes de empezar. Al acabar, rellena el resto de columnas y añade la entrada detallada abajo.
**Estado:** `en curso` · `✅ mejor` (es el mejor actual) · `✅` (mejoró en su momento) · `= empate` · `❌` (empeoró).

## Resumen

| # | Fecha | Quién | Frente | Parte de | Cambio | RMSE CV | RMSE web | Estado |
|---|---|---|---|---|---|---|---|---|
| E00 | 22/11 | Abel | — | — | EDA (sin modelo) | — | — | — |
| E01 | 22/11 | Abel | — | — | Baselines: media / lineal / RF / LightGBM | 54,29 (lineal) | — | ✅ |
| E02 | 23/11 | Abel | A | E01 | Quitar redundantes + `log(reviews)` + `log(peso)` | 53,83 | — | ✅ |
| E03 | 23/11 | Abel | A | E02 | Objetivo `log(price)` + smearing + `log(peso+0,5)` + splines + smearing por marca | 52,51 | — | ✅ |
| E04 | 23/11 | Abel | B, C | E03 | LightGBM (regularizado, tweedie, búsqueda) y mezcla con E03 | 53,31 · mezcla 52,49 | — | = empate |
| E05 | 23/11 | Abel | C | E03 | Investigación a fondo: origen del 19,99, fugas, reglas ocultas, anatomía del ruido y suelo | — (suelo ≈ 52,3) | — | — |
| E06 | 23/11 | Abel | A, B, C | E03 | `verano_promo` + `log(1 + peso)` lineal + ajuste ponderado por marca | **52,39** (52,40 con 50 folds) | _pendiente_ | ✅ mejor |

## Referencias de la web (ranking público)

| Fecha | Mejor resultado | Comentario |
|---|---|---|
| 22/11 | 19,99 (`test2`) | **No es alcanzable con `train.csv`** (E05). Un Random Forest evaluado sobre productos cuyo precio ya ha visto saca ≈ 21 (≈ 56 sobre productos nuevos): el 19,99 es lo que da un modelo que conoce las respuestas del test. No hay fugas entre train y test, y el suelo real de estos datos es ≈ 52,3. Además, el enunciado fija la nota máxima con los resultados de los **grupos**. |
| 22/11 y 23/11 | 55,33 (`teste0`) | El mejor resultado de un grupo, y la referencia real (el ranking no ha cambiado entre el 22 y el 23). 55,38 el mejor con nombre de alumno; 55,81 la prueba del profesor (`test`). Es la zona de los modelos sin ajustar (E06). `tet44` (27,72) solo envió 5 ids. |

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

## E05 · ¿Se puede bajar mucho más? Investigación a fondo
**Notebook:** `notebooks/E05_investigacion_a_fondo.ipynb`
**Pregunta:** en la web hay un 19,99 y nosotros estamos en 52,5. ¿Hay algo en los datos que se nos escapa?

| Qué miramos | Resultado |
|---|---|
| ¿De dónde sale el 19,99? | Random Forest sobre productos nuevos: 55,8. Sobre productos que **ya ha visto**: 21,0. El 19,99 es un modelo que conoce los precios del test |
| ¿Fugas entre train y test? | Ningún producto repetido ni "casi igual"; el error no depende del `id`. El test tiene otra mezcla a propósito (más Online y Electrónica, menos Moda) |
| ¿Queda señal en los errores? | LightGBM prediciendo el error de E03: R² = −0,008. Nada |
| ¿Reglas ocultas? (~1.500 combinaciones de dos variables) | Solo una: **verano + promoción** (+5–6 % de precio, t ≈ 5). Con ella dentro, nada más destaca |
| ¿Cómo es el ruido? | Normal en log, con desviación 0,21 / 0,24 / 0,31 según gama (Budget / Media / Premium), más un 0,5 % de precios disparatados (×2 a ×6, solo hacia arriba) |
| ¿Se pueden anticipar los disparatados? | No: repartidos sin patrón, clasificador con AUC ≈ 0,6. Son 40 productos y acumulan el 24 % del error cuadrático (sin ellos, RMSE ≈ 46) |
| Productos "gemelos" (comprobación sin modelo) | Dos productos casi idénticos difieren un 26 % de precio (mediana): lo mismo que predice el ruido medido |
| Suelo | Error dentro de la muestra 52,06 · CV 52,48 → **el modelo perfecto sacaría ≈ 52,3** |

**Conclusión:** no existe una mejora grande. Quedan, como mucho, un par de décimas. Corrige una decisión de E02: `is_promo` sola no aporta, pero combinada con la estación sí.
**Para E06:** variable `verano_promo`; ponderar por el ruido de cada marca; validar con más repeticiones.

## E06 · El modelo al límite
**Notebook:** `notebooks/E06_modelo_al_limite.ipynb`
**Hipótesis:** aplicar las tres ideas de E05 y comprobar que no queda nada más. Validado con 50 folds (`n_repeticiones=10`).

| Paso | RMSE CV (50 folds) | Decisión |
|---|---|---|
| 0. E03 | 52,52 | |
| 1. + `verano_promo` | 52,49 | 31/50 (empate por folds). Se queda: el contraste de E05 es concluyente y es una sola variable |
| 2. Peso como `log(1 + peso)`, sin spline | 52,43 | 28/50. Se queda: es una simplificación (el efecto es una recta) y no empeora |
| 3. Ajuste ponderado por marca (peso = 1 / varianza del error) | **52,40** | 39/50. Se queda |
| Total E03 → E06 | 52,52 → 52,40 | 35/50. Se queda |

**Lo que no ha mejorado** (todo comparado con el paso 3):

| Variante | Diferencia | Veredicto |
|---|---|---|
| Gama (`brand_tier`) en vez de marca | 0,00 | empate: la marca solo importa por su gama |
| Sin `material` | +0,03 | empate |
| Añadir `is_promo` | +0,01 | empate |
| `log(1 − descuento)` en vez de `discount` | 0,00 | empate |
| Splines también en `discount` y `rating` | +0,03 | empate |
| Envío y margen con fórmula cerrada, sin splines | +0,07 | empeora |
| Splines con 3 / 8 nudos | −0,01 / +0,02 | empate / empeora |
| Smearing y pesos por gama | +0,01 | empeora |
| Ridge (`alpha` de 0,01 a 100) | −0,02 con 5 nudos, peor con 3 | no es robusto: se descarta |
| GLM de Poisson · red neuronal · LightGBM | +0,09 · +0,86 · +0,90 | peores |
| Mezcla con 10–20 % de LightGBM | −0,03 | en el filo (30–34 de 50 folds): empate, no se usa |

**Conclusión:** nuevo mejor modelo, a ≈ 0,1 del suelo (52,28). Es una única regresión lineal sobre `log(price)`, guardada como `mejor_modelo()` en `src/modelos.py`. Por la vía del modelo ya no queda margen que merezca la pena.
**En la web:** el valor absoluto depende de la muestra (entre ~47 y ~59 para el mismo modelo), pero en la misma muestra nuestro modelo queda 1,8 / 2,3 / 3,5 puntos por debajo de una regresión lineal, un LightGBM y un Random Forest sin ajustar. Si los envíos actuales (55,3–55,8) son de ese tipo, esperamos **en torno a 52–54**.
**Submission:** `submissions/E06_regresion_log_ponderada.csv`, entrenado con todo train. _Pendiente de subir a la web._

---

## Qué queda

1. **Subir `E06_regresion_log_ponderada.csv` a la web** (un solo envío) y apuntar aquí el RMSE.
2. **Informe y vídeo** de cada uno. Los notebooks que hay que saber explicar: E00 (EDA), E03 (el modelo), E05 (por qué no se puede bajar más) y E06 (modelo final).

## Ideas ya probadas (para no repetirlas)

- **Interacciones** (peso × categoría, envío × canal, margen × marca…): la búsqueda de E05 las cubre todas. Solo existe verano × promoción.
- **Quitar variables poco útiles** (`material`, `channel`…): empate o peor (E06).
- **Ridge:** no es robusto (E06).
- **Otros modelos:** GLM, red neuronal, LightGBM (E04, E06). En pruebas rápidas sin notebook: CatBoost (52,83 solo; su mezcla da las mismas −0,03 que LightGBM) y un LightGBM que parte de la predicción de un GLM equivalente al modelo lineal (sin mejora).
- **Predecir los precios disparatados:** imposible con estas variables (E05).
- **Mezclas:** −0,03 como mucho (E04, E06).

Si alguien tiene una idea que **no** esté aquí, adelante: plantilla, `mejor_modelo()` como punto de partida y `comparar()` con 50 folds.
