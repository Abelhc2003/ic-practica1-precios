# Práctica 1 IC · Predicción de precios (Recuperación)

Ingeniería del Conocimiento · UCAM · Grado en Ingeniería Informática · Modalidad presencial

**Qué hacemos:** un modelo de regresión que predice el precio (`price`, en €) de productos de e-commerce a partir de su categoría, marca, peso, costes, descuento, etc.
**Cómo nos evalúan:** con el RMSE (error cuadrático medio, en €) sobre 2.000 productos de test cuyo precio no conocemos. Menos es mejor.
**Entrega:** 8 de diciembre (festivo: mejor dejarlo entregado el 7).

**Si quieres entender la práctica desde cero** (qué hace el modelo, cómo se mide y por qué no se puede bajar más), empieza por [`GUIA.md`](GUIA.md).

---

## 1. Estado actual

> Cuando un experimento mejora al mejor, se actualiza esta tabla.

| | RMSE |
|---|---|
| **Modelo de la entrega** | **E16** · 52,34 en CV (50 folds), empate con E09 · 80 % fórmula de 21 coeficientes + 20 % boosting aditivo · `mezcla_e16()` en `src/formula_limpia.py` · `submissions/E16_formula_limpia.csv` |
| Mejor modelo en CV | 52,33 (50 folds) · 80 % regresión lineal sobre `log(price)` + 20 % boosting aditivo · `E09` · `mejor_modelo()` en `src/modelos.py` |
| El mismo, con un solo modelo | 52,37 · la regresión lineal sola · `E07` · `modelo_e07()` |
| Suelo de estos datos (modelo perfecto, E05) | ≈ 52,3 |
| Mejor envío nuestro en la web | **55,405** (E16, 24/11) · E09: 55,436 · E14: 55,465 |
| Lo que esperábamos en la web (E06) | en torno a 52–54. Ha salido 55,4: el mismo modelo, en 2.000 productos al azar, saca entre 47 y 58 |
| Mejor resultado real en la web (23/11) | 55,33 |
| `test2` (19,99) y `tet44` (27,72) en la web | **no son modelos** (E10). `test2`: 5.235 envíos automáticos ajustando contra la nota de la web; no está en el ranking Presencial. `tet44`: un fichero de 5 productos; con los 2.000 saca 55,80 |
| Un 5 | 57 |

**Situación (23/11):** está probado todo lo que se puede cambiar: cada decisión del modelo (E07, 78 alternativas), el resto de modelos (E08, 656 configuraciones de 21 familias) y lo demás (E09, 22 pruebas). Lo único que mejora es mezclar la regresión lineal con un boosting aditivo, y son 4 centésimas. El modelo está en el suelo de los datos: lo que queda es ruido.

**Actualización (24/11):** cuatro búsquedas más (E11–E14) y el modelo no cambia. Reducir la varianza (E11), TabICLv2 y EBM (E12) y empezar de cero sin E09 (E13) no lo mejoran. De 3.649 combinaciones (E14), la mejor baja 0,013 y está elegida mirando (t = 0,5): no concluyente. La fórmula automática de E13 redescubre casi la misma fórmula y `verano_promo`.

**E15 y E16 (24/11):** mezclar E09 con las vías de E13 no mejora. E16 identifica la fórmula por verosimilitud (21 coeficientes en vez de 35; 5.230 contrastes y ninguna regla oculta): empata con E09 en validación y queda más cerca del precio verdadero en 8 de 8 mundos simulados (0,004–0,029), aunque E17 lo matiza. Es el modelo de la entrega: `submissions/E16_formula_limpia.csv`.

**E17 (24/11), último experimento de modelo:** con puntuación logarítmica, simulación y calibración de la CV, la regla fijada de antemano elige la fórmula limpia sin boosting, pero solo «por principio» (t = 1,9) y en euros sale +0,055 ± 0,051. No hay mejora demostrada. Los candidatos A y C no se usan y sus CSV se han borrado. La CV en euros casi no informa de cuál es mejor entre modelos que difieren en centésimas (correlación con la verdad 0,02–0,15).

**Decisión (24/11):** se entrega **E16**. Empata con E09 en validación (+0,009 ± 0,029), su parte lineal tiene 21 coeficientes en vez de 35 y se explica mejor. `mejor_modelo()` sigue siendo E09 para poder reproducir los notebooks. Detalles y límites en `BITACORA.md` (E17, «Decisión final»).

**Lo que falta:** que los tres confirmen E16, preguntar al profesor si `test2` y `tet44` cuentan para la nota máxima y qué envío de la web vale, y el informe y el vídeo de cada uno.

**Objetivo:** el RMSE más bajo posible. La web sirve para ver cómo vamos respecto al resto: <https://ic2526p1.streamlit.app/>

Las pruebas hechas, su resultado y su porqué están en [`BITACORA.md`](BITACORA.md).

---

## 2. Idea general: cómo trabajamos

**Compartimos la base; cada uno prueba ideas distintas.**

- **Compartido (igual para los tres):** los datos (`data/`), la forma de medir (`validar()` en `src/utils.py`) y la bitácora.
- **De cada uno:** sus propios notebooks, dentro de su frente.

**Nada se sustituye, todo se acumula.** Cada prueba es un notebook nuevo (`E02_…`, `E03_…`) que parte del mejor modelo del momento y cambia **una sola cosa**. Si mejora, pasa a ser el nuevo mejor. Si no, se queda igualmente en el repo con su conclusión: lo que no funcionó también se cuenta en el vídeo.

```
E01 baselines             → 54,29   ← mejor
E02 cambio A  (parte de E01) → mejora   ← nuevo mejor
E03 cambio B  (parte de E02) → empeora  (se queda en el repo, no se usa)
E04 cambio C  (parte de E02) → mejora   ← nuevo mejor
...
EXX final = lo que ha funcionado, limpio → submission + informe
```

### Frentes (uno por persona, para no repetir trabajo)

| Frente | Quién | Ideas para empezar |
|---|---|---|
| **A · Preprocesado y modelos lineales** | _por asignar_ | Quitar variables redundantes, `log` de peso y reviews, objetivo en log con corrección, Ridge/Lasso, interacciones |
| **B · Boosting** | _por asignar_ | LightGBM / XGBoost / CatBoost con categóricas nativas, objetivos `gamma`/`tweedie`, ajuste de hiperparámetros (Optuna o RandomizedSearchCV) |
| **C · Productos caros y ensembles** | _por asignar_ | Analizar por qué fallamos en los productos caros, combinar los mejores modelos de A y B |

Cada pocos días se miran los mejores de cada frente y se combinan. El modelo combinado es el que se sube a la web.

> **Actualización (23/11):** E05 demuestra que no queda una mejora grande por encontrar, y E07–E09 recorren todo lo que se podía cambiar. Los frentes ya no tienen recorrido como búsqueda. Lo útil ahora es que cada uno repase E03, E05, E07, E09 y E10 (hay que explicarlos en el vídeo). Quien tenga una idea que no esté en el "Mapa de lo probado" de la bitácora, puede intentarla.

---

## 3. Qué hay en el repo

```
data/                   train.csv (8.000 productos con precio) y test.csv (2.000 sin precio)
docs/enunciado.pdf      enunciado de la práctica
docs/img/               figuras de GUIA.md
docs/1_libros/ … docs/4_validacion_y_mezclas/   libros y artículos de apoyo
docs/Documentacion Uni/ temas de la asignatura
docs/ENLACES.md         de dónde sale cada documento
notebooks/
  E00_eda.ipynb         análisis exploratorio
  E01_baselines.ipynb   primeros modelos sin ajustar
  E02_preprocesado.ipynb        variables redundantes y logs
  E03_objetivo_log.ipynb        modelo multiplicativo: la base del modelo final
  E04_boosting_y_mezcla.ipynb   LightGBM y mezcla con E03
  E05_investigacion_a_fondo.ipynb   por qué no se puede bajar mucho más (ruido, suelo)
  E06_modelo_al_limite.ipynb    variable verano_promo y ajuste ponderado
  E07_mapa_de_decisiones.ipynb  todas las alternativas del modelo, una a una (mejor modelo individual)
  E08_todas_las_familias.ipynb  búsqueda de hiperparámetros en 21 familias de modelos
  E09_ultimos_recursos.ipynb    mezclas, precios disparatados, calibración... (MEJOR EN CV, empatado con E16)
  E10_por_que_no_19.ipynb       pruebas de que el 19,99 y el 27,72 de la web no son modelos
  E11_reducir_varianza.ipynb    semillas, splines penalizados, contracción por grupos y nivel suave (no mejora)
  E12_tabicl_ebm.ipynb          TabICLv2 y EBM en la mezcla (no mejora; necesita librerías aparte)
  E13_vias_independientes.ipynb seis vías desde cero, sin E09 (no mejora; redescubre la fórmula)
  E14_fuerza_bruta.ipynb        3.649 combinaciones de valores, medias y mezclas (empate)
  E15_mezcla_vias.ipynb         E09 mezclado con las vías de E13 (empate)
  E16_formula_por_verosimilitud.ipynb  la fórmula por verosimilitud, reglas ocultas y simulación (MODELO DE LA ENTREGA)
  E17_modelo_final.ipynb        elegir el modelo final: puntuación logarítmica, simulación y calibración (sin mejora demostrada)
  plantilla.ipynb       copiar esta para cada experimento nuevo
  EXX_....ipynb         un notebook por experimento
src/utils.py            cargar datos, validar(), comparar(), validar_mezcla(), validar_guardando(), rmse(), guardar_submission()
src/modelos.py          crear_variables(), mejor_modelo(), modelo_e07(), boosting_aditivo(), RegresionLog (log + smearing + pesos), Mezcla
src/formula_limpia.py   fórmula de 21 coeficientes ajustada por EM, nivel contraído y mezcla_e16() (E16 y E17; no cambia mejor_modelo())
src/busqueda.py         búsqueda de hiperparámetros por familias (E08): espacios de búsqueda y buscar()
resultados/             resultados guardados de los experimentos largos, para no tener que repetirlos
  busqueda/             un CSV por familia con todas las configuraciones probadas (E08)
  validacion/           predicciones de validación del mejor modelo de cada familia (E08, las usa E09)
submissions/            predicciones (id,prediction) de los modelos del grupo. La de la entrega es E16_formula_limpia.csv;
                        las demás son versiones anteriores (algunos notebooks las leen para comparar)
informe/                informe del grupo (borrador) y su CSV, idéntico a E16; cada alumno lo copia y pone su nombre
  guion_video.md        guion del vídeo para tres personas
BITACORA.md             registro de experimentos
GUIA.md                 la práctica explicada desde cero: para estudiarla y preparar el vídeo
requirements.txt        librerías necesarias
```

---

## 4. Puesta en marcha (una vez, cada uno)

```bash
git clone https://github.com/Abelhc2003/ic-practica1-precios.git
cd ic-practica1-precios
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                 # o abrir la carpeta en VS Code
```

Para comprobar que funciona, ejecuta `notebooks/E01_baselines.ipynb`: la regresión lineal debe salir 54,288.

E08 y E09 leen resultados ya calculados de `resultados/` (la búsqueda de E08 tarda unas 3 horas). Para repetir un cálculo, basta con borrar su fichero.

Los resultados están generados con Python 3.13, scikit-learn 1.9, pandas 3.0, numpy 2.5, lightgbm 4.7, xgboost 3.4 y catboost 1.2. Con otras versiones, los números de los modelos de boosting pueden cambiar en la tercera cifra decimal.

---

## 5. Ciclo de un experimento (paso a paso)

1. **Actualizar:** `git pull`
2. **Apuntarse:** mira la tabla de `BITACORA.md`, coge el siguiente número libre y añade una fila con tu nombre y "en curso". Haz `git commit` y `git push` en ese momento, para que los demás lo vean y no repitan.
3. **Crear el notebook:** copia `notebooks/plantilla.ipynb` como `notebooks/EXX_tema-corto.ipynb`.
4. **Probar:** parte de `mejor_modelo()` (`src/modelos.py`; o de `modelo_e07()` si el cambio es en la regresión lineal), cambia una sola cosa y mide con `validar()`. Si la diferencia es de centésimas, usa `n_repeticiones=10`.
5. **Decidir** con `comparar(resultado_antes, resultado_despues)`, que compara fold a fold:
   - Mejora en 2 de cada 3 folds (10 de 15) → **se queda**: nuevo mejor.
   - Si no → **empate**: no se cambia nada (la diferencia puede ser casualidad).
   - Empeora → **no se queda**, pero se documenta.
   - Si la mejora es de centésimas, además tiene que mantenerse con **folds nuevos** (`validar(..., semilla=5000)`, una semilla sin usar), con **datos separados** (entrenar con media muestra y evaluar en la otra, como en E09) y **tener sentido**. Probando muchas variantes, la que mejor número da suele ser la que más suerte ha tenido (E07).
6. **Documentar:** rellena la conclusión del notebook y completa tu entrada en `BITACORA.md`. Si es el nuevo mejor, actualiza también la tabla "Estado actual" de este README.
7. **Subir:**
   ```bash
   git add .
   git commit -m "E11: descripción corta del cambio (RMSE)"
   git push
   ```
8. **Avisar al grupo** si hay un nuevo mejor, para que los demás partan de él.

**Dos reglas para no pisarnos en git:** hacer siempre `git pull` antes de empezar y **no editar nunca el notebook de otro** (si te sirve, cópialo). El único fichero que tocamos todos es `BITACORA.md`. Si sale un conflicto ahí, se arregla a mano dejando las dos filas.

---

## 6. Envíos a la web

- Solo cuando haya una **mejora clara** en la CV. El RMSE de 2.000 productos varía varios puntos según la muestra (ver `E01_baselines` y `E06`): no sirve para elegir entre variantes parecidas.
- Se genera con `guardar_submission(ids, predicciones, "EXX_descripcion")`. Queda en `submissions/`.
- Se sube en la web con el nombre de quien envía y modalidad **Presencial**.
- El RMSE de la web se apunta en la bitácora, en la fila del experimento.
- **Envíos hechos (24/11, Guillermo):** E14 55,465, E16 55,405 y, ya elegido E16, E09 55,436. No consta ninguno más. El modelo no se ajustó con esas notas, pero la elección entre E09 y E16, empatados en validación, se hizo conociéndolas. En el informe y el vídeo hay que decirlo así.
- **La web solo se usa para confirmar un modelo ya decidido.** Nunca para elegir entre variantes ni para ajustar predicciones con la nota que devuelve: eso es lo que hizo `test2` (5.235 envíos, E10). No es predecir, y cada envío queda registrado con nombre y hora en la pestaña pública "Todos los envíos".

---

## 7. Trabajar con IA

Usamos IA para proponer y programar experimentos. Para que no proponga cosas ya probadas, **al empezar cada sesión pásale este README y `BITACORA.md`** junto con este mensaje:

```text
Estoy en un grupo de 3 haciendo la Práctica 1 de Ingeniería del Conocimiento (UCAM):
regresión para predecir `price`, evaluada con RMSE en un test oculto.
Te paso el README y la BITACORA del repo: ahí está el mejor modelo actual, lo que
ya hemos probado y las reglas del grupo.

Mi frente es: <A lineales / B boosting / C cola cara y ensembles>.
El experimento que voy a hacer es: <EXX>.

Reglas:
- Parte del mejor modelo actual y cambia UNA sola cosa.
- Valida SIEMPRE con validar() y decide con comparar() de src/utils.py (no inventes otra CV).
- Para el modelo actual, usa crear_variables() y mejor_modelo() de src/modelos.py (ver E07 y E09).
- Código sencillo, con sklearn Pipeline, como en clase. Comentarios en español.
- Dame el notebook siguiendo notebooks/plantilla.ipynb y el texto para la BITACORA:
  hipótesis, cambio, RMSE antes/después, conclusión y por qué.
- No propongas lo que ya aparece en la BITACORA salvo que expliques qué cambia.
- No busques un número más bajo probando variantes sin parar: E07 demuestra que así
  empeora el resultado real. Un cambio vale si pasa la regla, aguanta con folds nuevos
  y tiene sentido.
- La web no se usa para ajustar nada. No intentes acercarte al 19,99 ni al 27,72:
  no son modelos (E10).
```

**La IA no sustituye entender lo que se hace.** Cada uno tiene que explicar en su vídeo el EDA, el preprocesado, el modelo y los resultados. Antes de subir un experimento, asegúrate de entender por qué ha mejorado o empeorado.

---

## 8. Calendario

| Fechas | Qué |
|---|---|
| 23–29 nov | Acordar la entrega (E16) y preguntar al profesor por `test2`. Cada uno repasa E00–E10 y E16 hasta poder explicarlos |
| 30 nov–4 dic | Informe de cada uno (notebook con su portada). **El 4 se congela todo** |
| 5–7 dic | Vídeo de cada uno |
| 7–8 dic | Entrega en el Campus Virtual |

---

## 9. Entregables (según el enunciado, por cada alumno)

- [ ] `submission_NombreAlumno.csv` con columnas `id,prediction` (2.000 filas)
- [ ] Informe en notebook (`.ipynb`; el borrador del grupo está en `informe/`) con portada (nombre + URL del vídeo), resumen, EDA, preprocesado, modelo y rendimiento en validación, dificultades y mejoras futuras
- [ ] Vídeo de máx. 10 min en YouTube (oculto): EDA, preprocesado, entrenamiento y validación, resultados y generación del CSV

Evaluación: 80 % RMSE en el test oculto (57 → 5; el mejor de todos los grupos → 10) · 20 % vídeo.
