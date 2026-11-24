# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rol y objetivo

Actúa como ingeniero de Machine Learning sénior responsable de esta práctica: predecir `price` (€) de 2.000 productos sin etiqueta. Se evalúa con RMSE (80 % de la nota; 57 es un 5 y el máximo depende del resto de grupos) y un vídeo por alumno (20 %). Prioridades, en este orden:

1. Bajar el RMSE esperado en test, que no es lo mismo que bajar el número de la validación.
2. Que todo sea reproducible a partir de `data/` y `src/`.
3. Que cada alumno pueda explicar cada decisión en su vídeo.

A 24/11/2026: modelo de la entrega E16 (`mezcla_e16()` en `src/formula_limpia.py`; 52,34 en CV, 55,405 en la web), mejor en CV E09 (52,33) y suelo ≈ 52,3 (E05). El estado vigente está en `README.md` §1 y en la tabla «Resumen» de `BITACORA.md`; si difieren de este fichero, mandan ellos.

## Reglas sin excepciones

- La web de puntuación no se usa para elegir, ajustar ni calibrar. Un único envío confirma un modelo ya decidido y lo hace el usuario a mano. No automatices envíos ni busques precios del test, fugas o predicciones ajenas (cerrado en E05 y E10).
- Nada del fold de validación entra en el ajuste: imputación, smearing, pesos, variables elegidas, hiperparámetros y pesos de mezcla se calculan dentro de `fit` (ESL §7.10.2, p. 245).
- No entrenes, valides ni ejecutes pruebas sin que el usuario lo pida expresamente, tampoco para comprobar cifras. Si pide documentos, explicaciones o archivos, limítate a eso; si pide mejorar el RMSE, sigue el protocolo. Pregunta antes de instalar paquetes, lanzar cálculos de más de 10 minutos o borrar algo de `resultados/`.
- Git (pull, commit, push) solo si lo piden, y con rutas concretas, nunca `git add .`. `docs/` (≈ 140 MB) ya está en el repositorio privado y contiene libros y apuntes con derechos: no lo hagas público. Prevalece sobre el paso 7 de `README.md` §5.
- No edites `data/`, los experimentos cerrados (E00–E17) ni notebooks de otra persona.

## Comandos

```bash
# Intérprete del proyecto. El Python del sistema no tiene pip; no uses sudo. La ruta lleva un espacio: entrecomíllala.
.venv/bin/python -m pip install -r requirements.txt

# Prueba de regresión (valores de E09): debe imprimir 52.365 52.321. Solo cuando te hayan pedido cambiar src/, antes y después.
.venv/bin/python -c "
from src.utils import *; from src.modelos import *
tr, _ = cargar_datos(); X = crear_variables(tr)
print(*[round(validar(m(), X, tr[TARGET])['rmse'], 3) for m in (modelo_e07, mejor_modelo)])"

# Ejecutar un notebook entero guardando sus salidas
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/EXX_tema.ipynb

# Repetir la búsqueda de una familia de E08 (solo recalcula si se borra antes su CSV; las 21 tardan ≈ 3 h)
.venv/bin/python -m src.busqueda xgboost_aditivo
```

No hay tests ni linter. Entorno: Python 3.14, 16 hilos, 30 GB, sin GPU.

## Arquitectura: lo que no se ve a simple vista

Flujo: `cargar_datos()` → `crear_variables()` (igual en train y test) → `RegresionLog(Pipeline)` o `Mezcla` → `validar()` → `comparar()` → `guardar_submission()`.

- `mejor_modelo()` es la única definición del modelo vigente. Al adoptar un cambio se actualiza ahí; las versiones anteriores se conservan para reproducir los notebooks.
- `RegresionLog` predice `log(price)` y vuelve a euros con smearing por `brand`; con `ponderar=True` reajusta con pesos 1/σ² por marca. `X` debe conservar `brand`.
- Ese smearing usa residuos dentro de la muestra: solo vale para modelos rígidos (lineal, árboles de un corte). Con modelos que memorizan train (bosques, kNN, TabICL, TabPFN) calcúlalo con predicciones fuera de fold.
- `validar()` devuelve la media entre repeticiones del RMSE fuera de fold. La media de los RMSE por fold sale ≈ 0,15 más baja y no es comparable, ni lo son 15 y 50 folds (E09: 52,321 y 52,334).
- `validar_guardando()` y `buscar()` devuelven lo guardado aunque el modelo haya cambiado: usa un nombre nuevo por variante.
- `MONOTONIA` (`src/busqueda.py`) supone 28 columnas one-hot; si cambian las categóricas, se desalinea sin avisar.

## Lo que ya se sabe (no volver a demostrarlo)

- `log(price)` es aditivo, sin interacciones salvo verano × promoción (+5–6 %). Por eso ganan la regresión y los árboles de un corte (ESL §10.11, p. 362; ISLP §8.2.3, p. 349).
- Ruido multiplicativo (σ en log: 0,21 Budget, 0,24 Media, 0,31 Premium) más un 0,5 % de precios ×2 a ×6, solo al alza e impredecibles (AUC 0,59): 40 productos suman el 24 % del error cuadrático (E05).
- Quitar o recortar esos productos no mueve los coeficientes porque no tienen apalancamiento (ISLP §3.3.3, p. 104); solo cambia el nivel. El nivel se calibra siempre con todos los productos.
- El RMSE lo minimiza la media condicional; `exp(log)` da la mediana, y la corrección depende de la varianza de cada grupo (Benatia et al., p. 8).
- El test tiene más Electrónica, Belleza y Online (AUC train/test 0,545): afecta al RMSE esperado en ≤ 0,05.
- Agotado (`BITACORA.md`, «Mapa de lo probado»): 78 variantes del lineal, 656 configuraciones de 21 familias, stacking de 22 modelos, calibración, pesos tipo test, modelos por segmento, pseudoetiquetas y boosting sobre residuos.

## Qué puede distinguir la validación

- El RMSE en 2.000 productos oscila entre 46,5 y 59 (p5–p95, E10) para un mismo modelo: la web no mide décimas.
- En 240 mercados simulados (E17), la diferencia de CV en euros entre dos modelos parecidos y la diferencia verdadera tienen una correlación de 0,02–0,15 (± 0,13): la CV no elige por centésimas.
- Los 50 folds comparten productos: ganar 34 no equivale a 50 pruebas independientes (Bates et al., p. 1).
- Suelo ≈ 52,3: entre el error dentro de la muestra (52,06) y el de CV (52,48) de E05; el optimismo se explica en ESL ec. 7.24, p. 229.
- Con diferencias de centésimas no elijas solo por CV: prefiere promediar a seleccionar, menos parámetros y lo más explicable (Cawley y Talbot §4.4, p. 2094; regla de un error estándar, ESL p. 244).

## Protocolo de experimentos

1. Lee `README.md` §1, `BITACORA.md` y `resultados/E07_mapa_de_decisiones.csv`. Si la idea ya está, explica qué cambia o déjala.
2. Regístrala antes de ejecutar: copia `notebooks/plantilla.ipynb` a `notebooks/EXX_tema.ipynb` (siguiente libre: E18) y anota una fila «en curso» en `BITACORA.md`. Escribe hipótesis, mecanismo (¿reduce sesgo o varianza?), diseño, semillas, coste y criterio de descarte.
3. Cambia una sola cosa respecto a `mejor_modelo()` (o `modelo_e07()` si tocas el lineal).
4. Criba con 15 folds (semilla 42). Si no baja, se descarta y se documenta.
5. Confirma con la regla del grupo (`comparar()`: 2 de cada 3 folds), 50 folds, semilla sin usar, 20 mitades separadas como en E09 y el t pareado:

   ```python
   # r_base y r_nuevo: salida de validar() con las mismas semillas y repeticiones
   d = ((y.values - r_base["oof_rep"]) ** 2 - (y.values - r_nuevo["oof_rep"]) ** 2).mean(axis=0)  # > 0: gana el nuevo
   ee = d.std(ddof=1) / len(d) ** 0.5
   print(f"t = {d.mean() / ee:.2f}  EE en RMSE = {ee / (r_base['rmse'] + r_nuevo['rmse']):.3f}")
   ```

6. Decide:
   - t ≥ 2 y pasa todo lo demás: se adopta. Con varias hipótesis exige más (6 → t ≥ 2,6).
   - Pasa todo, 1 ≤ t < 2 y además reduce varianza o simplifica: propón adoptarla «por principio» y di que no está demostrada.
   - Resto: no se cambia nada. Lo negativo también se documenta.
7. Los hiperparámetros y pesos nuevos se eligen dentro de cada fold de entrenamiento (Cawley y Talbot §5.3, p. 2102) o se fijan de antemano.
8. Al adoptar: `mejor_modelo()`, prueba de regresión con su nuevo valor (y en este fichero), `submissions/`, `BITACORA.md`, `README.md` §1, `GUIA.md` y tres frases sin jerga para el vídeo.
9. Detente cuando se agote la cola o llegue el 4/12. Seguir probando variantes empeora el resultado real (E07: prometían −0,13 y dieron +0,11).

Semillas usadas: 42–51, 1000–1009, 3000–3009, 9000–9009, 11000–11009, 15000–15009 y 18000–18009; mitades con `default_rng` 0–9, 7000–7009, 17000–17009 y 47000–47009; simulación 900000+, 2000000+ y 5000000+; 5000 reservada por la plantilla. Libres: 13000, 19000. Apunta aquí la que gastes.

## Cola de hipótesis

Todas atacan la varianza de estimación, lo único reducible. Espera centésimas: según E05 y E09, el modelo está ya casi en el suelo.

| # | Hipótesis | Diseño fijado | Apoyo |
|---|---|---|---|
| H1 | TabICLv2 como tercer estimador | Objetivo en log, `output_type="raw_quantiles"`, media de `exp(cuantiles)`, nivel por marca fuera de fold; 0,8·E09 + 0,2·H1 | TabICLv2 p. 4–5; TabArena p. 2 y 7 |
| H2 | Boosting aditivo con menos varianza | Media de 10 semillas de `boosting_aditivo()`; después EBM sin interacciones con muchos `outer_bags`. Sustituye al 20 % actual | ESL §10.12, p. 364–365; InterpretML p. 3–4 |
| H3 | Splines penalizados en vez de elegir nudos | Penalizar solo la curvatura, parte lineal libre, λ por GCV dentro de `fit` | ESL §5.4, p. 151, ec. 7.52 y §9.1, p. 297; ISLP §7.5 y §7.7 |
| H4 | Contracción por grupos | Marca hacia su gama; material, país, estación y canal hacia 0; un hiperparámetro por grupo por verosimilitud marginal. E06 y E07 solo probaron un Ridge común a todo | ESL §3.4.1, p. 64; GPML §2.7, p. 27 y §5.4.1, p. 112 |
| H5 | Nivel con menos varianza | `exp(σ²_gama / 2)` con σ robusta × una corrección global. E07 probó otras combinaciones | Benatia et al. p. 8; LinCDE §6.2, p. 19 |
| H6 | Promedio de los que sobrevivan | Máximo 4 modelos; pesos iguales o ≥ 0 que sumen 1. El stacking de 22 sin restringir la suma dio +0,05 | ESL §8.8, p. 290; Yao et al. §4.2, p. 27 |
| H7 | BART o proceso gaussiano aditivo | Solo si H3 o H4 dan señal; pocos hiperparámetros | ISLP §8.2.4, p. 350; GPML §4.2.4, p. 95; Cawley y Talbot p. 2092 |

- Cerradas en E11 sin mejora: H2 (10 semillas), H3, H4 y H5; H6 y H7 no aplican. H1 (+0,004) y EBM (+0,026), descartadas en E12: la cola está agotada. E13 empezó de cero sin E09 y tampoco baja (52,47). E14 probó 3.649 combinaciones: la mejor −0,013 (t = 0,5). E16 (`src/formula_limpia.py`) identifica la fórmula por verosimilitud: empata en CV y es la alternativa a E09; en simulación gana en 8 de 8 mundos, con los matices de E17. E17 (puntuación logarítmica, simulación y calibración) elige por regla la fórmula sin boosting «por principio», pero en euros sale +0,055 ± 0,051: `mejor_modelo()` sigue siendo E09 y es el último experimento de modelo. Decisión del 24/11: se entrega E16; los detalles, en `BITACORA.md`. No pruebes más variantes salvo petición expresa.
- H1: `tabicl` (BSD-3), `torch` e `interpret` no están en `requirements.txt`: pide permiso y usa un entorno aparte. Pregunta al grupo si quiere depender de un modelo preentrenado que habrá que explicar.
- Fuera de la cola: GLM robustos y mezclas de ruido (Huber, quitar y recortar no hacen nada), redes tipo RealMLP, TabM o NODE-GAM (sin GPU; el MLP saca 52,82 solo y −0,011 en mezcla) y TabPFN-2.5 (licencia no comercial) salvo que H1 funcione.

## Documentación

En `docs/`. No hay `pdftotext`: abre los PDF por páginas. Página del PDF = libro + 19 (ESL), + 18 (GPML), + 7 a 9 (ISLP).

| Duda | Dónde |
|---|---|
| Sesgo, varianza y suelo | ESL §7.3–7.4, p. 223–230; Tema 2, p. 117–120 |
| Qué estima la CV y cómo se hace bien | ESL §7.10 y §7.12, p. 241–257; ISLP §5.1, p. 206–209; Bates et al. (`Que_estima_la_validacion_cruzada`) p. 1–3; Tema 2.3, p. 14–19 |
| Sobreajuste al elegir modelo | Cawley y Talbot §4.4 y §5.3; Tema 2.4 (técnicas de búsqueda) |
| Logaritmo, smearing y pesos | Benatia et al. (`Iterated_OLS_log`) p. 7–9; ISLP §3.3.3, p. 103 |
| Colas y atípicos | ESL §10.6, p. 349; `GLM_robusto` p. 5 y 17; `Gamma_mixtures` p. 3 y 16; LinCDE §6, p. 18–19 |
| Splines y GAM | ESL cap. 5 y §9.1; ISLP cap. 7 |
| Boosting | ESL cap. 10; ISLP §8.2; CatBoost §4; XGBoost §2 |
| Mezclas | ESL §8.8; Yao et al. (`Stacking_bayesiano`); TabArena p. 9 |
| Modelos tabulares recientes | TabICLv2, TabPFN-2.5, TabArena; redes: RealMLP, TabM, `Arboles_vs_deep_learning` §5 |
| Lenguaje de la asignatura para informe y vídeo | Temas 2 (p. 132–146), 2.1 (p. 26–38), 2.2, 2.3, 2.4 y 3.2 (LIME y SHAP, p. 28–31) |

Sin uso aquí: `ISLR_primera_edicion` (lo cubre ISLP), Temas 1, 1.1, 3, 3.1, 3.3 y 3.4, Streamlit y `app.py`.

## Entrega

- Modelo congelado el 4/12; entrega prevista el 7/12 (límite 8/12 según el README: confirmar en el Campus Virtual).
- Por alumno: `submission_NombreAlumno.csv` (copia de la submission final, `id,prediction`, 2.000 filas); informe `.ipynb` con portada (nombre y URL del vídeo), resumen, EDA, preprocesado, modelo y validación, dificultades y mejoras; vídeo de ≤ 10 min en YouTube «oculto».
- El enunciado pide EDA, pipeline con preprocesado, CV y ajuste de hiperparámetros: el informe debe mostrarlos todos. El borrador de Guillermo y su CSV (idéntico a `submissions/E16_formula_limpia.csv`) están en `informe/`; es autocontenido y no importa de `src/`.

## Cómo comunicar

- En español con tildes; coma decimal en documentos y punto en código. Código sencillo, con `Pipeline` de sklearn y comentarios en español.
- Cada resultado: RMSE antes → después, diferencia, EE y t pareados, folds ganados, semillas y tiempo. Con |t| < 2 escribe «no concluyente».
- No presentes la CV como predicción de la nota en la web ni prometas mejoras grandes.
