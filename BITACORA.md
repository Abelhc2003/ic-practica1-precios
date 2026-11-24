# Bitácora de experimentos

Cada entrada responde a: **qué pensábamos → qué cambiamos → qué salió → qué concluimos**.
RMSE de CV = `validar()` de `src/utils.py` (5 folds × 3 repeticiones). Menos es mejor.
**Regla para decidir:** `comparar(antes, después)` de `src/utils.py`. Un cambio **se queda** si mejora en al menos 2 de cada 3 folds (10 de 15); si no, es empate y no se cambia nada. Cuando las diferencias son de centésimas, se valida con `n_repeticiones=10` (50 folds).
**Desde E07**, para diferencias de centésimas se piden además dos cosas: que la mejora se mantenga con **folds nuevos** (`validar(..., semilla=...)` con una semilla no usada) y que el cambio **tenga sentido** (que simplifique o tenga explicación). Motivo: probando muchas variantes, la que mejor número da suele ser la que más suerte ha tenido (E07).

**Para apuntarse:** añade una fila con el siguiente número, tu nombre y `en curso`, y haz push antes de empezar. Al acabar, rellena el resto de columnas y añade la entrada detallada abajo.
**Estado:** `en curso` · `✅ mejor en validación` (menor RMSE de CV; no es por fuerza el que se entrega) · `✅` (mejoró en su momento) · `= empate` · `❌` (empeoró).

## Resumen

| # | Fecha | Quién | Frente | Parte de | Cambio | RMSE CV | RMSE web | Estado |
|---|---|---|---|---|---|---|---|---|
| E00 | 22/11 | Abel | — | — | EDA (sin modelo) | — | — | — |
| E01 | 22/11 | Abel | — | — | Baselines: media / lineal / RF / LightGBM | 54,29 (lineal) | — | ✅ |
| E02 | 23/11 | Abel | A | E01 | Quitar redundantes + `log(reviews)` + `log(peso)` | 53,83 | — | ✅ |
| E03 | 23/11 | Abel | A | E02 | Objetivo `log(price)` + smearing + `log(peso+0,5)` + splines + smearing por marca | 52,51 | — | ✅ |
| E04 | 23/11 | Abel | B, C | E03 | LightGBM (regularizado, tweedie, búsqueda) y mezcla con E03 | 53,31 · mezcla 52,49 | — | = empate |
| E05 | 23/11 | Abel | C | E03 | Investigación a fondo: origen del 19,99, fugas, reglas ocultas, anatomía del ruido y suelo | — (suelo ≈ 52,3) | — | — |
| E06 | 23/11 | Abel | A, B, C | E03 | `verano_promo` + `log(1 + peso)` lineal + ajuste ponderado por marca | 52,39 (52,40 con 50 folds) | — | ✅ |
| E07 | 23/11 | Abel | A | E06 | Mapa de decisiones: 78 alternativas del modelo, una a una. Solo cambia el margen (spline → raíz) | 52,37 | — | ✅ |
| E08 | 23/11 | Abel | B | E07 | Búsqueda de hiperparámetros en 21 familias de modelos (656 configuraciones) | la mejor de otra familia: 52,41 | — | ❌ ninguna mejora |
| E09 | 23/11 | Abel | A, B, C | E07 | Últimos recursos (22 pruebas). Se adopta la mezcla 80 % E07 + 20 % boosting aditivo | **52,33** | 55,436 | ✅ mejor en validación (empate con E16) |
| E10 | 23/11 | Abel | C | E09 | Pruebas de que el 19,99 y el 27,72 de la web no son modelos | — | — | — |
| E11 | 24/11 | Guillermo | A, B, C | E09 | Reducir la varianza de estimación (5 hipótesis fijadas de antemano). El modelo no cambia | la mejor: 52,319 (E09: 52,321) | — | = empate |
| E12 | 24/11 | Guillermo | B, C | E09 | TabICLv2 y EBM como parte de la mezcla. El modelo no cambia | 52,325 (TabICLv2) · 52,348 (EBM); E09: 52,321 | — | ❌ no baja |
| E13 | 24/11 | Guillermo | A, B, C | datos en bruto | Búsqueda independiente de E09: seis vías distintas desde los datos en bruto | la mejor: 52,473 (E09: 52,321) | — | ❌ ninguna mejora |
| E14 | 24/11 | Guillermo | todos | E09 | Fuerza bruta: miles de valores, medias, mezclas y retoques, con control de suerte. El modelo no cambia | 52,308 elegida mirando (E09: 52,321) | 55,465 | = empate |
| E15 | 24/11 | Guillermo | A, B, C | E09 | Mezclar E09 con las vías independientes de E13 (pesos fijados de antemano). El modelo no cambia | 52,332 (E09: 52,321) | — | = empate |
| E16 | 24/11 | Guillermo | A | datos en bruto | Identificar la fórmula por verosimilitud (no por RMSE) y comparar estimadores por simulación. `mejor_modelo()` no cambia. **E16 es el modelo de la entrega** (decisión del 24/11, ver E17) | 52,343 (E09: 52,334; 50 folds) | **55,405** | = empate · **entrega** |
| E17 | 24/11 | Guillermo | A | E16 | Elegir el modelo final con puntuación logarítmica, simulación y calibración de la CV (3 candidatos y regla fijados antes). La regla elige la fórmula sin boosting «por principio»; `mejor_modelo()` no cambia | 52,394 (E09: 52,339; 50 folds) | — | no se adopta: en euros EMPEORA, sin evidencia (t = −1,1) |

## Referencias de la web (ranking público)

| Fecha | Mejor resultado | Comentario |
|---|---|---|
| 22/11 | 19,99 (`test2`) | **No es alcanzable con `train.csv`** (E05). Un Random Forest evaluado sobre productos cuyo precio ya ha visto saca ≈ 21 (≈ 56 sobre productos nuevos): el 19,99 es lo que da un modelo que conoce las respuestas del test. No hay fugas entre train y test, y el suelo real de estos datos es ≈ 52,3. Además, el enunciado fija la nota máxima con los resultados de los **grupos**. |
| 22/11 y 23/11 | 55,33 (`teste0`) | El mejor resultado de un grupo, y la referencia real (el ranking no ha cambiado entre el 22 y el 23). 55,38 el mejor con nombre de alumno; 55,81 la prueba `test` (un único envío del 8 de octubre). Es la zona de los modelos sin ajustar (E06). `tet44` (27,72) solo envió 5 ids. |
| 23/11 (tarde) | 19,99 (`test2`) y 27,72 (`tet44`) | **Explicados con el registro público de la web** (pestaña "Todos los envíos", E10). `test2`: **5.235 envíos automáticos** entre el 8 y el 20 de octubre; empieza en 55,2–55,4 y baja paso a paso usando la nota que devuelve la web. Está en la modalidad online: **no aparece en el ranking Presencial**. `tet44`: su 27,72 es un fichero de 5 ids; con los 2.000 saca 55,80. |
| 23/11 (tarde) | 55,33 (`teste0`) | Sigue siendo el mejor resultado real, en el ranking Global y en el Presencial. Un envío nuevo hoy: 56,53. |
| 24/11 | 55,405 (E16, Guillermo) | El mejor envío del grupo; E09 sacó 55,436 (enviado después de elegir E16) y E14, 55,465. No consta ningún envío más de Guillermo. Frente al 55,33, 0,08 de diferencia: cabe dentro del azar (dos modelos casi iguales se separan ±0,06–0,09 en 2.000 productos) |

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

**Conclusión:** nuevo mejor modelo, a ≈ 0,1 del suelo (52,28). Es una única regresión lineal sobre `log(price)` (hoy `modelo_e06()` en `src/modelos.py`). Por la vía del modelo ya no queda margen que merezca la pena.
**En la web:** el valor absoluto depende de la muestra (entre ~47 y ~59 para el mismo modelo), pero en la misma muestra nuestro modelo queda 1,8 / 2,3 / 3,5 puntos por debajo de una regresión lineal, un LightGBM y un Random Forest sin ajustar. Si los envíos actuales (55,3–55,8) son de ese tipo, esperamos **en torno a 52–54**.
**Submission:** `submissions/E06_regresion_log_ponderada.csv`, entrenado con todo train. No se llegó a subir: lo sustituye el de E09.

## E07 · Mapa de decisiones: todas las alternativas del modelo, una a una
**Notebook:** `notebooks/E07_mapa_de_decisiones.ipynb` · tabla completa en `resultados/E07_mapa_de_decisiones.csv`
**Hipótesis:** el modelo de E06 es una cadena de decisiones; puede que alguna no sea la mejor. Probamos **todas**, cada alternativa de una en una contra E06, con 50 folds.

| Decisión | Alternativas probadas | Resultado (diferencia con E06) |
|---|---|---|
| Objetivo y vuelta a euros | precio directo, raíz, log sin corrección, smearing global / por gama / por categoría, corrección teórica, sin ponderar | todas peores (+0,01 a +1,87) o empate |
| Quitar cada variable | las 13, una a una | todas aportan: peso +13,0 · margen +3,7 · envío +2,9 · categoría +2,3 · reviews, rating y descuento +0,7 a +0,9 · el resto, centésimas |
| Categóricas | gama en vez de marca, las dos, `material` vacío → el más frecuente | empate (0,00) |
| Forma del peso | kg, log, log(peso + 0,5), raíz, spline | peores (+0,06 a +58,5) |
| Forma del envío | lineal, log, raíz, raíz con tope, cuadrado | peores o empate: el spline se queda |
| Forma del margen | lineal, **raíz**, log(margen + 0,1), cuadrado | **raíz −0,026 (34/50)** · log −0,024 (35/50) |
| Descuento, rating, reviews | log(1 − d), splines, sin log, raíz | empate o peor |
| Splines | 3 a 12 nudos, grado 1 y 2, nudos en cuantiles | zigzag: 10 nudos −0,034 y 12 nudos −0,023; 4, 6, 8 y 9 nudos, peor |
| Promoción | `is_promo`, estación × promo, verano × descuento | empate o peor |
| Interacciones | 11 grupos (numéricas × categoría / gama / canal, pares de numéricas, categoría × gama / canal / estación...) | ninguna mejora; todas a la vez +0,32 |
| Regularización | Ridge 1 / 10 / 100, Lasso, Huber | Ridge 10 −0,019 y Lasso 10⁻⁴ −0,020 con 5 nudos; con 3 nudos empeoran |

**78 alternativas:** 44 empeoran, 27 empatan y 7 pasan la regla. Ninguna baja más de 4 centésimas.

**La maldición del ganador (experimento).** Partimos train en dos mitades. Con la mitad A elegimos la alternativa con mejor CV y miramos qué mejora "promete"; después medimos la mejora real en la mitad B. En 10 particiones: **prometía −0,13 y dio +0,11** (9 de las 10 ganadoras quedaron peor que E06, y la ganadora es distinta casi cada vez). Probar variantes hasta que salga un número más bajo no acerca al objetivo: baja el número de la validación y sube el error real.

**Decisión** (regla + folds nuevos + que tenga sentido):
- **Margen con raíz cuadrada → sí.** Con folds nuevos es empate (−0,014, 28/50), pero simplifica el modelo (una variable en vez de un spline de siete coeficientes) y no sale peor en ninguna validación.
- **10 y 12 nudos → no.** Zigzag sin explicación; es el tipo de ganadora que fallaba en el experimento.
- **Lasso y Ridge → no.** Su mejora depende del número de nudos.

**Conclusión:** 52,40 → **52,37** (E06 → E07: −0,026 con los folds de siempre, −0,014 con folds nuevos, −0,021 con 10 folds). El modelo queda guardado como `modelo_e07()`; el de E06 se conserva como `modelo_e06()`. Cada decisión del modelo queda comprobada contra sus alternativas.
**Submission:** `submissions/E07_regresion_log_raiz_margen.csv`.

## E08 · Todas las familias de modelos y sus hiperparámetros
**Notebook:** `notebooks/E08_todas_las_familias.ipynb` · código de la búsqueda en `src/busqueda.py` · resultados en `resultados/busqueda/` (un CSV por familia)
**Hipótesis:** quizá otra familia de modelos, bien ajustada, supera al modelo lineal.
**Qué se hizo:** búsqueda aleatoria de hiperparámetros en **21 familias, 656 configuraciones**, todas con los mismos 5 folds. Dos vueltas: una amplia (18 familias) y otra dirigida a la zona que mejor funcionaba en la primera (3 familias).

| Tipo de modelo | Familias | Mejor en la búsqueda (E07 en esos folds: 52,37) | En folds nuevos, frente a E07 |
|---|---|---|---|
| GLM (casi nuestro mismo modelo) | `glm_tweedie` | 52,41 | +0,08 |
| Kernel | `kernel_ridge`, `kernel_ridge_fino`, `svr` | 52,45 | +0,14 a +0,18 |
| Boosting sobre log o tweedie | LightGBM ×5, XGBoost ×3, CatBoost ×2, HistGradientBoosting | 52,56 (`xgboost_aditivo`, `catboost_log`) | +0,31 a +1,00 |
| Boosting directo en euros | `lightgbm_euros` | 53,43 | +1,05 |
| Red neuronal | `red_neuronal` | 52,82 | +0,50 |
| Lineal + todas las interacciones (ElasticNet) | `interacciones_elasticnet` | 52,84 | +0,52 |
| Bosques | `random_forest`, `extra_trees` | 55,15 | +2,7 y +3,4 |
| Vecinos | `knn` | 57,84 | +5,4 |

**Resultado:** **0 de 656** configuraciones mejoran al modelo de E07. En la comparación justa (el mejor de cada familia con 15 folds, 10 de ellos nuevos para la búsqueda), las 21 familias salen con veredicto "empeora".

**Lo que enseña la búsqueda:**
- En las cuatro librerías de boosting, **cuanto más pequeños los árboles, mejor**. Los mejores usan árboles de un solo corte, que no pueden combinar dos variables: es un modelo aditivo en `log(price)`, la estructura de nuestro modelo lineal. Con kernel pasa lo equivalente (gana el kernel más ancho, que es casi una recta).
- Segunda vuelta, buscando solo en esa zona: LightGBM 52,85 → 52,61, XGBoost aditivo 52,56, kernel 52,47 → 52,45. Ninguna alcanza al modelo lineal.
- El ganador de cada familia sale de media 0,05 peor en folds nuevos que en los de la búsqueda: otra vez la maldición del ganador.

**Conclusión:** no es un problema de potencia del modelo ni de hiperparámetros. Los datos son aditivos en log y sin interacciones, y nuestro modelo ya tiene esa forma, con la curva de cada variable puesta a mano.

## E09 · Últimos recursos y modelo final
**Notebook:** `notebooks/E09_ultimos_recursos.ipynb` · tabla en `resultados/E09_ultimos_recursos.csv`
**Hipótesis:** con el modelo (E07) y el resto de modelos (E08) agotados, queda lo que se puede cambiar alrededor.

| Qué | Diferencia con E07 (15 folds) |
|---|---|
| Mezcla con el mejor de cada familia de E08 (peso elegido mirando) | boosting: −0,02 a −0,05 · GLM, kernel y SVM: 0,00 |
| Stacking de los 22 modelos (pesos aprendidos en cada fold) | +0,05 |
| Media de 6 variantes del modelo lineal · bagging · LightGBM con 5 semillas | −0,009 · +0,02 · +0,93 |
| Entrenar sin los precios disparatados · recortándolos | +0,005 · −0,002 |
| Calibrar las predicciones (constante, recta, límites) | nada que calibrar (la mejor constante es 1,000) |
| Pesos "tipo test" (AUC de distinguir train y test: 0,545) | +0,002 |
| Un modelo por categoría · gama · canal · estación · país | +0,48 · +0,18 · +0,05 · +0,16 · +0,26 |
| Pseudo-etiquetas (usar los productos del test, sin precio) | 0,000 |
| Boosting sobre los errores del modelo (25 · 100 · 400 árboles) | +0,01 · +0,04 · +0,16 |

**La mezcla, examinada a fondo.** Es lo único que apuntaba a mejora (la misma que quedó en empate en E04 y E06). Candidata fijada de antemano: **80 % `modelo_e07()` + 20 % `boosting_aditivo()`** (el mejor boosting de E08 por sí solo: CatBoost sobre `log(price)` con árboles de un corte; solo saca 52,64).

| Prueba | E07 → mezcla | Folds que gana |
|---|---|---|
| 50 folds de siempre | 52,374 → 52,334 (−0,040) | 34/50 → se queda |
| 50 folds nuevos (semilla 3000) | 52,389 → 52,352 (−0,037) | 36/50 → se queda |
| 20 mitades separadas (se entrena con media muestra y se evalúa en la otra) | 52,445 → 52,392 (−0,053) | 18/20 |
| 50 folds no usados en ninguna decisión (semilla 9000) | 52,382 → 52,335 (−0,047) | 35/50 → se queda |
| Con otros pesos (10 % a 30 %) | −0,03 a −0,04 | 33 a 38 de 50 |

**Decisión:** se adopta la mezcla como `mejor_modelo()`. Pasa la regla, se mantiene con folds nuevos y con datos separados, no depende del peso exacto y tiene sentido (dos modelos aditivos construidos de forma distinta, uno con fórmulas suaves y otro a escalones, que se equivocan en sitios distintos). Todo lo demás se descarta.
**Por qué ahora sí y en E06 no:** el boosting es mejor (52,6 en vez de 53,3) y la prueba, más dura. En mitades separadas, que es donde fallaban las falsas mejoras de E07, gana 18 de 20.
**En su sitio:** son 4 centésimas de 52. No cambia nada visible en la web. `modelo_e07()` se conserva como la versión de un solo modelo.
**Conclusión:** 52,37 → **52,33**. Lo que queda por debajo es ruido (suelo ≈ 52,3).
**Submission:** `submissions/E09_modelo_final.csv` (mezcla). Alternativa de un solo modelo: `submissions/E07_regresion_log_raiz_margen.csv`. _Pendiente de subir a la web._

## E10 · ¿Por qué no un 19 ni un 27? Las pruebas
**Notebook:** `notebooks/E10_por_que_no_19.ipynb`
**Pregunta:** en la web hay un 27,72 (`tet44`) y un 19,99 (`test2`). ¿Son modelos mejores que el nuestro?

| Prueba | Resultado |
|---|---|
| **El registro público de la web** (pestaña "Todos los envíos": 5.254 envíos el 23/11) | **`tet44`:** su 27,72 es un fichero de **5 ids**. Diez minutos después envió ficheros con los 2.000: 55,80 y 56,42. **`test2`:** **5.235 envíos** entre el 8 y el 20 de octubre. Empieza en 55,2–55,4 (un modelo normal) y baja paso a paso hasta 19,99: en cada ciclo, de 3 a 5 ficheros de prueba enviados en el mismo segundo (≈ 55–58) y un fichero bueno un poco mejor que el anterior. Solo la última tarde, 61 pasos seguidos sin un retroceso. Modalidad online: no aparece en el ranking Presencial |
| Nuestro modelo evaluado con pocos productos | Con 5 productos saca menos de 27,72 el 27 % de las veces (y menos de 19,99, el 10 %). Con 2.000, el mínimo de 4.000 muestras es 43,6 |
| Productos ya vistos frente a productos nuevos | Random Forest: 21,0 sobre productos cuyo precio conoce, 55,9 sobre nuevos. Árbol y 1-NN: 0 y ≈ 80. Nuestro modelo: 52,0 y 52,3. Por debajo de 50 solo se llega conociendo los precios |
| Variación explicada | El modelo explica el 56 %. Para un RMSE de 20 haría falta el 93,5 %. El resto es ruido normal (34 %) y 39 precios disparatados (10 %) |
| Mundo simulado: fórmula conocida + el ruido real | La fórmula exacta saca 50,8 de media (entre 47,8 y 54,1) y no baja de 45 en ninguno de 500 mundos. La escalera de modelos es la misma que en los datos reales: nuestro modelo a una décima de la fórmula, LightGBM a 1,1 y Random Forest a 3,3 |

**Conclusión:** ninguno de los dos números es un modelo. El 19,99 se consiguió corrigiendo las predicciones con la nota que devuelve la web, envío a envío; el 27,72, con 5 productos. En E05 habíamos deducido que el 19,99 solo podía salir conociendo los precios del test: el registro enseña cómo.
**No vamos a hacer nada parecido:** es sacarle las respuestas al evaluador, queda registrado con nombre y hora en una pestaña pública y no deja nada que explicar en el vídeo.
**La referencia real es 55,33** (`teste0`), en el ranking Global y en el Presencial.
**Pendiente:** preguntar al profesor si `test2` y `tet44` cuentan para fijar la nota máxima.

## E11 · Reducir la varianza de estimación
**Autor:** Guillermo · **Notebook:** `notebooks/E11_reducir_varianza.ipynb` · tabla de confirmación en `resultados/E11_reducir_varianza.csv`
**Hipótesis:** no queda señal por encontrar (E05–E09), pero quizá los coeficientes se puedan estimar con menos error. Cinco formas, con su diseño y criterio escritos antes de ejecutar. Solo se compara con E09.
**Cribado (15 folds, semilla 42; E09 = 52,321):**

| Hipótesis | RMSE CV | Diferencia ± EE pareado | t | Folds | Decisión |
|---|---|---|---|---|---|
| H2 · boosting: media de 10 semillas | 52,319 | −0,003 ± 0,004 | 0,6 | 8/15 | pasa a confirmación |
| H3 · splines penalizados (λ por GCV) | 52,360 | +0,039 ± 0,019 | −2,0 | 3/15 | ❌ |
| H4 · marca hacia gama y material, país, estación y canal hacia 0 (REML) | 52,323 | +0,002 ± 0,013 | −0,2 | 9/15 | ❌ no baja |
| H5 · nivel por gama con σ robusta y corrección global | 52,331 | +0,010 ± 0,009 | −1,1 | 4/15 | ❌ no baja |
| H6 · media de los lineales supervivientes | — | — | — | — | no aplica: no sobrevive ninguno |

**Confirmación de H2:**

| Prueba | E09 → H2 | Gana |
|---|---|---|
| 50 folds (semilla 42) | 52,334 → 52,332 (−0,001; t = 0,4) | 26/50 → empate |
| 50 folds nuevos (semilla 11000) | 52,328 → 52,323 (−0,005; t = 1,2) | 27/50 → empate |
| 20 mitades separadas | +0,005 | 5/20 |

**Conclusión:** ninguna mejora de forma fiable. **`mejor_modelo()` sigue siendo E09** y no hay submission nueva. Los coeficientes ya están bien medidos: reducir más su error no se nota. Las curvas más flexibles (H3) se ajustan al ruido.
**Semillas gastadas:** 11000–11009 y mitades 17000–17009.
**Sin probar en E11:** TabICLv2 y EBM, que necesitan instalar librerías (hechos en E12).

## E12 · TabICLv2 y EBM
**Autor:** Guillermo · **Notebook:** `notebooks/E12_tabicl_ebm.ipynb` · tabla en `resultados/E12_tabicl_ebm.csv`
**Hipótesis:** otro estimador de la misma función, construido de otra forma, compensa errores al mezclarlo (como el boosting en E09). Diseño escrito antes de ejecutar.

| Hipótesis (15 folds, semilla 42; E09 = 52,321) | Solo | Mezcla | Diferencia ± EE pareado | t | Folds | Decisión |
|---|---|---|---|---|---|---|
| H1 · 80 % E09 + 20 % TabICLv2 (modelo preentrenado) | 52,517 | 52,325 | +0,004 ± 0,018 | −0,2 | 7/15 | ❌ no baja (no concluyente) |
| H2b · EBM en lugar del boosting del 20 % | 52,580 | 52,348 | +0,026 ± 0,019 | −1,4 | 3/15 | ❌ empeora |

**Conclusión:** ninguna pasa la criba, así que no hubo confirmación. **`mejor_modelo()` sigue siendo E09.** TabICLv2, que no usa nuestra fórmula, se queda cerca pero por encima: otra señal de que no queda nada que aprender.
**Para reproducirlo:** hacen falta tabicl 2.2.0, torch 2.15 (CPU) e interpret 0.7.8, que no están en `requirements.txt`. TabICLv2 tarda ≈ 55 min; sus predicciones están en `resultados/validacion/E12_tabicl_42.npz`.
**Transparencia:** antes de fijar el diseño ya se había visto un fold exploratorio de TabICLv2 con otra configuración (57,00 frente a 56,76 de E09).

## E13 · Búsqueda independiente: otras vías desde los datos en bruto
**Autor:** Guillermo · **Notebook:** `notebooks/E13_vias_independientes.ipynb` · tabla en `resultados/E13_vias_independientes.csv`
**Pregunta:** ¿hay otro camino que llegue más bajo? Sin usar nada de E09 (ni sus variables, ni su fórmula, ni su boosting, ni su smearing): E09 solo es la referencia. Seis vías escritas antes de ejecutar.

| Vía (15 folds, semilla 42; E09 = 52,321) | RMSE | Diferencia ± EE pareado | t | Folds |
|---|---|---|---|---|
| A · Fórmula automática (elige entre cientos de términos, BIC) | 52,650 | +0,329 ± 0,088 | −3,7 | 0/15 |
| B · ANOVA funcional: curvas y todas las interacciones de dos variables, contraídas por REML | 52,551 | +0,229 ± 0,070 | −3,3 | 0/15 |
| C · Modelo de toda la distribución (ruido variable + disparatados, EM) | 52,642 | +0,321 ± 0,088 | −3,6 | 0/15 |
| D · Comité de 20 redes neuronales | 52,719 | +0,398 ± 0,192 | −2,1 | 4/15 |
| E · Comité de boosting (XGBoost, LightGBM, CatBoost) | 52,712 | +0,391 ± 0,148 | −2,6 | 1/15 |
| F · Media de A–E | 52,473 | +0,152 ± 0,084 | −1,8 | 5/15 |

**Conclusión:** ninguna baja de E09; no hubo confirmación. **`mejor_modelo()` sigue siendo E09.**
**Lo más útil para el vídeo:** la vía A, partiendo de cero, redescubre casi la misma fórmula: log(peso + constante), raíz del margen, log de reviews, descuento y rating rectos y, de cientos de productos de dos variables, solo verano × promoción. Es una comprobación independiente de E03–E07.
**Coste:** ≈ 65 min, casi todo el comité de boosting.

## E14 · Fuerza bruta: miles de combinaciones
**Autor:** Guillermo · **Notebook:** `notebooks/E14_fuerza_bruta.ipynb` · tablas en `resultados/E14_*.csv`
**Pregunta:** probando miles de valores, medias, mezclas y retoques, ¿baja algo de verdad? **3.649 combinaciones:** 150 versiones del lineal y su media, mezclas de dos y tres con las 21 familias de E08 y TabICLv2, escalas, potencias y recortes.

| Candidata (15 folds, semilla 42; E09 = 52,321) | RMSE | Diferencia ± EE pareado | t |
|---|---|---|---|
| La mejor de 3.649, elegida mirando: 80 % E09 + 10 % LightGBM en euros + 10 % red neuronal | 52,308 | −0,013 ± 0,027 | 0,5 |
| F1 (fija) · 80 % media de 150 lineales + 20 % boosting | 52,333 | +0,011 ± 0,012 | −0,9 |
| F2 (fija) · 70 % E07 + 10 % boosting + 10 % XGBoost aditivo + 10 % TabICLv2 | 52,318 | −0,003 ± 0,013 | 0,2 |
| F3 (fija) · 60 % media de 150 + 40 % media de los 22 del banco | 52,352 | +0,031 ± 0,037 | −0,8 |

**Conclusión:** ni la mejor de 3.649, con la ventaja de haberla elegido mirando, se distingue de E09. No se adopta nada. **`mejor_modelo()` sigue siendo E09.**
**CSV:** el que se subió a la web (55,465) se generó con un script temporal que no se conserva, así que no se puede volver a generar. Se ha borrado de `submissions/` y queda en el historial de Git (`5a05a11`).
**Aviso sobre el control de suerte** (elegir con media muestra y medir en la otra: promete −0,096, da +0,182, 0/200): no son 200 pruebas independientes. Las mitades suman los mismos 8.000 productos, así que el resultado es en buena parte forzoso. No se usa como evidencia.

## E15 · E09 mezclado con las vías de E13
**Autor:** Guillermo · **Notebook:** `notebooks/E15_mezcla_vias.ipynb` · tabla en `resultados/E15_mezcla_vias.csv`
**Hipótesis:** las vías A, B y D de E13 no comparten nada con E09; su mezcla podría compensar errores. Pesos fijados antes de ejecutar; sin usar la nota de la web.

| Candidata (15 folds, semilla 42; E09 = 52,321) | RMSE | Diferencia ± EE pareado | t | Folds |
|---|---|---|---|---|
| G1 · 80 % E09 + 20 % media(A, B, D) | 52,332 | +0,011 ± 0,018 | −0,6 | 7/15 |
| G2 · 60 % E09 + 40 % media(A, B, D) | 52,355 | +0,034 ± 0,036 | −0,9 | 6/15 |

**Conclusión:** ninguna baja; no hubo confirmación. **`mejor_modelo()` sigue siendo E09.**

## E16 · La fórmula, identificada por verosimilitud
**Autor:** Guillermo · **Notebook:** `notebooks/E16_formula_por_verosimilitud.ipynb` · **Código:** `src/formula_limpia.py` · tablas en `resultados/E16_*.csv`
**Idea:** el RMSE en euros está dominado por 40 precios disparatados y no distingue diferencias pequeñas. Se usan criterios que distinguen más: verosimilitud con ajuste robusto (EM), contraste de reglas ocultas con FDR y simulación.

| Qué se mira | Resultado |
|---|---|
| Parámetros | E07 tiene 35; con 21 se explica igual (LR = 14,6 con 14 gl, p = 0,40). Sobran la marca dentro de la gama, el canal, el material y 5 de los 6 del envío |
| Formas | Peso: log(1 + peso), máximo en c = 1 · envío: raíz con tope en ≈ 5,6 · margen: exponente 0,35, con la raíz dentro del 95 % |
| Ruido | σ = 0,20 / 0,24 / 0,30 por gama + 1,7 % de disparatados (multiplicador típico ×2) |
| Reglas ocultas | 5.230 contrastes: 0 con FDR del 10 %, |t| máximo 3,75. No queda ninguna |
| ¿De qué dependen los disparatados? | Marca y material, débilmente (p ≈ 0,02 cada una entre 7 miradas): no concluyente |

| 50 folds, semilla 42 · 15000 (E09 = 52,334 · 52,333) | RMSE | t | Folds |
|---|---|---|---|
| Fórmula limpia (21 coeficientes) | 52,433 · 52,432 | −1,5 · −1,5 | 12 · 11 de 50 |
| Con nivel contraído por marca y material | 52,392 · 52,386 | −1,2 · −1,1 | 16 · 16 |
| **E16 = 80 % lo anterior + 20 % boosting aditivo** | **52,343 · 52,340** | −0,3 · −0,3 | 24 · 26 → empate |

**Por qué la fórmula limpia sola sale peor:** los 39 disparatados le cuestan +0,075; en los otros 7.961 productos va mejor que E07 (−0,015).
**Simulación (8 mundos, 80 mercados en cada uno, distancia al precio medio verdadero en las X del test):** E16 queda más cerca que E09 en **8 de 8**, entre 0,004 y 0,029, incluidos los mundos que dan la razón a E07, a E09 y al boosting.
**Transparencia:** el modelo registrado era la fórmula limpia. El nivel contraído y las mezclas se añadieron después de ver que salía peor, y se probaron 12 variantes. Los mundos simulados salen de fórmulas ajustadas a estos mismos datos.
**Conclusión:** en validación es un **empate**, así que por la regla del grupo `mejor_modelo()` **sigue siendo E09**. E16 es una alternativa defendible: `submissions/E16_formula_limpia.csv` (cambia 0,96 € de media frente a E09). Todo esto son centésimas.
**Semillas gastadas:** 15000–15009; simulación 900000+.
**Rectificación (E17, 24/11):** la media de exceso de E16 en simulación incluía los mundos de boosting (7 y 8), que la puntuación logarítmica rechaza, y «8 de 8» no es una demostración. Con semillas nuevas E16 empata con E09 en el mundo 5 y pierde (+0,005) cuando los disparatados se concentran el doble; además, en los mundos 1 y 4, donde más ventaja sacaba, la CV observada casi no aparece (0–3 % de los mercados simulados).

## E17 · Elegir el modelo final con un criterio que sí distingue
**Autor:** Guillermo · **Notebook:** `notebooks/E17_modelo_final.ipynb` · **Código:** opciones nuevas en `src/formula_limpia.py` (por defecto reproduce E16) · tablas en `resultados/E17_*.csv`
**Idea:** el RMSE en euros no ve diferencias de centésimas. Se usan tres herramientas: puntuación logarítmica (Yao et al.), simulación y calibración de la propia CV. Regla y candidatos fijados antes de ejecutar.
**Candidatos:** A = fórmula limpia con nivel contraído, sin boosting · B = A con margen^0,4 y material contraído · C = 50 % E09 + 50 % A.

| Frente a E09 | A | B | C | E16 (referencia) |
|---|---|---|---|---|
| Puntuación logarítmica (50 folds, semilla 18000) | +10,5 (t = 1,9) | +13,8 (3,0) | +9,9 (3,5) | +9,8 (2,3) |
| Euros, 50 folds (E09 = 52,339) | +0,055 ± 0,051 (t = −1,1) | +0,046 ± 0,048 (−1,0) | +0,013 ± 0,025 (−0,5) | +0,008 ± 0,029 (−0,3) |
| Folds · regla del grupo | 15/50 · EMPEORA | 15/50 · EMPEORA | 20/50 · EMPATE | 23/50 · EMPATE |
| 20 mitades: diferencia media · ganadas | +0,046 · 8 | +0,030 · 8 | +0,001 · 9 | −0,016 · 9 |
| Simulación: exceso medio en los mundos 1–6 (E09 = 0,098) | 0,071 | 0,073 | 0,070 | 0,081 |
| Calibración: mercados con la CV observada en los que es mejor | 20 de 25 | 20 de 25 | 31 de 31 | 49 de 63 |
| Mercados simulados con una CV tan mala como la real | 7 % | 7 % | 5 % | 18 % |
| ¿Cumple la regla? | sí, «por principio» | sí | sí | — |

Con las formas elegidas dentro de cada entrenamiento, A sobre E09 en puntuación logarítmica: +9,7 (t = 1,6).
**Qué elige la regla:** A, porque los tres empatan en simulación (< 0,005) y es el más simple. Solo «por principio»: t = 1,9 < 2,4.
**En contra:** en euros A sale peor que E09 (toda la desventaja viene de 72 disparatados, +0,059; en los otros 7.928 empata) y una CV como la observada solo aparece en el 5–7 % de los mercados simulados, ninguno en los mundos 1 y 4. Los mundos son optimistas.
**Lo que la regla no premia:** C es la más segura (t = 3,5, empate en euros, 8 de 8 mundos sin boosting). La regla prefirió la sencillez y no se cambia a posteriori.
**Lo más útil que sale de aquí:** en 240 mercados simulados, la diferencia de CV en euros y la verdadera tienen una correlación de 0,02 a 0,15 (± 0,13). La CV no puede elegir entre modelos que difieren en centésimas.
**Errata declarada:** la primera ejecución contaba el mundo 10 entre los 1–6 (empieza por «1»). Se corrigió con las tablas ya vistas y antes de decidir; con la errata se elegía lo mismo. Las tablas se reproducen idénticas en tres ejecuciones. Los dos diagnósticos (disparatados y mundos) no estaban registrados.
**Conclusión:** no hay mejora demostrada y `mejor_modelo()` **sigue siendo E09**. A queda como propuesta al grupo: `submissions/E17_modelo_final.csv` (1,43 € de diferencia media con E09). **Es el último experimento de modelo.**
**Decisión posterior a los resultados (24/11):** se prepara también C, la media de los CSV de E09 y A (`submissions/E17_mezcla_C.csv`, sin entrenar nada), por ser la más equilibrada: empate en euros, t = 3,5 en puntuación logarítmica y 31 de 31 mercados parecidos. La regla elegía A, así que escoger C es una decisión a posteriori. `mejor_modelo()` sigue siendo E09 mientras no lo decida el grupo.
**Decisión final (24/11):** se entrega **E16** (`submissions/E16_formula_limpia.csv`), comunicada por Guillermo y pendiente de que Abel y el resto del grupo la confirmen. Motivos: empata con E09 en validación (+0,009 ± 0,029), la parte lineal tiene 21 coeficientes en vez de 35 y se explica mejor. **Lo que hay que decir con claridad:** la regla del grupo, con un empate, no cambia el modelo; la regla de E17 elegía A; y la decisión se tomó después de conocer la nota de E16 en la web (55,405), así que no se puede afirmar que la web no influyera. Ningún parámetro se ajustó con la web. `mejor_modelo()` se queda en E09 para poder reproducir E11–E17.
**Limpieza (24/11):** los CSV de A (`E17_modelo_final.csv`), de C (`E17_mezcla_C.csv`) y de E14 se han borrado de `submissions/` porque no se usan; quedan en el historial de Git (`5a05a11`). A se regenera ejecutando el notebook de E17 y C es la media de A y E09.
**Corrección del notebook de E17 (24/11):** decía que en la simulación se hace «la misma» validación que con los datos reales; es una repetición de 5 folds frente a diez.
**Semillas gastadas:** 18000–18009; mitades 47000–47009; simulación 2000000+ y 5000000+.

---

## Qué queda

1. **Subir `submissions/E09_modelo_final.csv` a la web** (un solo envío, para confirmar) y apuntar aquí el RMSE. Esperamos en torno a 52–54; el mejor resultado real es 55,33.
2. **Preguntar al profesor** si `test2` (19,99) y `tet44` (27,72) cuentan para fijar la nota máxima. Las pruebas de que no son modelos están en E10 y cualquiera puede comprobarlas en la pestaña "Todos los envíos" de la web.
3. **Informe y vídeo** de cada uno. Los notebooks que hay que saber explicar: E00 (EDA), E03 (el modelo), E05 (por qué no se puede bajar más), E07 (cómo se decide), E09 (modelo final) y E10 (el ranking).

## Mapa de lo probado (para no repetirlo)

| Qué se puede cambiar | Dónde está | Resultado |
|---|---|---|
| Variables, forma de cada una, objetivo, corrección, pesos, nudos, interacciones, regularización | E07 (78 alternativas) | Solo el margen con raíz. Lasso, Ridge y más nudos: no son robustos |
| Familia de modelo e hiperparámetros | E08 (656 configuraciones, 21 familias) | Ninguna mejora al modelo lineal |
| Mezclas, stacking, bagging, semillas | E04, E06, E09 | Solo la mezcla 80/20 con un boosting aditivo (−0,04) |
| Precios disparatados: predecirlos, quitarlos, recortarlos | E05, E09 | Imposible predecirlos; quitarlos o recortarlos no cambia nada |
| Calibrar o recortar las predicciones | E09 | Nada que calibrar |
| Diferencias entre train y test (pesos) | E05, E09 | Casi indistinguibles (AUC 0,545); los pesos no cambian nada |
| Un modelo por tipo de producto | E09 | Peor (+0,05 a +0,48) |
| Pseudo-etiquetas | E09 | 0,000 |
| Boosting sobre los errores del modelo | E05, E09 | Peor: en los errores no queda señal |
| Fugas, ids, duplicados, reglas ocultas | E05 | Solo verano × promoción |
| Reducir la varianza: media de semillas del boosting, splines penalizados, contracción por grupos, nivel suave | E11 | Empate o peor |
| TabICLv2 (preentrenado) y EBM | E12 | No bajan: +0,004 y +0,026 |
| Empezar de cero sin E09: fórmula automática, ANOVA funcional, distribución completa, redes, boosting y su media | E13 | Peores: +0,15 a +0,40 |
| Fuerza bruta: 3.649 combinaciones de valores, medias, mezclas, potencias y recortes | E14 | La mejor −0,013 (t = 0,5), elegida mirando: empate |
| Mezclar E09 con las vías independientes de E13 | E15 | Empate: +0,011 y +0,034 |
| Identificar la fórmula por verosimilitud, 5.230 contrastes de reglas ocultas, simulación de estimadores | E16 | Validación: empate (+0,008). Simulación: E16 mejor en 8 de 8 mundos (0,004–0,029), matizado en E17 |
| Puntuación logarítmica, simulación y calibración de la CV para elegir el modelo final | E17 | La regla elige la fórmula sin boosting «por principio»; en euros +0,055 ± 0,051 (EMPEORA). Sin mejora demostrada |
| La forma de validar (más folds, folds nuevos, mitades separadas) | E07, E09 | Mismas conclusiones |

**Lección de método (E07):** probando muchas variantes, la que mejor número da suele ser la que más suerte ha tenido. Un cambio solo vale si pasa la regla con 50 folds, se mantiene con folds nuevos y con datos separados, y tiene sentido.
**La web no se usa para ajustar nada (E10).**

Si alguien tiene una idea que **no** esté aquí, adelante: plantilla, `mejor_modelo()` como punto de partida y las tres comprobaciones.
