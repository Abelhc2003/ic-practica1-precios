# Práctica 1 IC · Predicción de precios (Recuperación)

Ingeniería del Conocimiento · UCAM · Grado en Ingeniería Informática · Modalidad presencial

**Qué hacemos:** un modelo de regresión que predice el precio (`price`, en €) de productos de e-commerce a partir de su categoría, marca, peso, costes, descuento, etc.
**Cómo nos evalúan:** con el RMSE (error cuadrático medio, en €) sobre 2.000 productos de test cuyo precio no conocemos. Menos es mejor.
**Entrega:** 8 de diciembre (festivo: mejor dejarlo entregado el 7).

---

## 1. Estado actual

> Cuando un experimento mejora al mejor, se actualiza esta tabla.

| | RMSE |
|---|---|
| **Mejor modelo nuestro (CV)** | **52,51** · regresión lineal sobre `log(price)` con splines y smearing por marca · `E03` |
| Mejor envío nuestro en la web | — (pendiente: `submissions/E03_log_lineal_splines.csv`) |
| Mejor de la web (22/11) | 19,99 (`test2`, casi seguro el profesor con los precios reales) |
| Mejor modelo "normal" de la web (22/11) | 55,33 |
| Un 5 | 57 |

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

---

## 3. Qué hay en el repo

```
data/                   train.csv (8.000 productos con precio) y test.csv (2.000 sin precio)
docs/enunciado.pdf      enunciado de la práctica
notebooks/
  E00_eda.ipynb         análisis exploratorio
  E01_baselines.ipynb   primeros modelos sin ajustar
  E02_preprocesado.ipynb        variables redundantes y logs
  E03_objetivo_log.ipynb        modelo multiplicativo (MEJOR ACTUAL)
  E04_boosting_y_mezcla.ipynb   LightGBM y mezcla con E03
  plantilla.ipynb       copiar esta para cada experimento nuevo
  EXX_....ipynb         un notebook por experimento
src/utils.py            cargar datos, validar(), comparar(), rmse(), guardar_submission()
src/modelos.py          crear_variables(), RegresionLog (log + smearing), Mezcla (ensemble)
submissions/            los CSV generados (id,prediction)
BITACORA.md             registro de experimentos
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

---

## 5. Ciclo de un experimento (paso a paso)

1. **Actualizar:** `git pull`
2. **Apuntarse:** mira la tabla de `BITACORA.md`, coge el siguiente número libre y añade una fila con tu nombre y "en curso". Haz `git commit` y `git push` en ese momento, para que los demás lo vean y no repitan.
3. **Crear el notebook:** copia `notebooks/plantilla.ipynb` como `notebooks/EXX_tema-corto.ipynb`.
4. **Probar:** parte del pipeline del mejor modelo actual, cambia una sola cosa y mide con `validar()`.
5. **Decidir** con `comparar(resultado_antes, resultado_despues)`, que compara fold a fold:
   - Mejora en ≥ 10 de 15 folds → **se queda**: nuevo mejor.
   - Si no → **empate**: no se cambia nada (la diferencia puede ser casualidad).
   - Empeora → **no se queda**, pero se documenta.
6. **Documentar:** rellena la conclusión del notebook y completa tu entrada en `BITACORA.md`. Si es el nuevo mejor, actualiza también la tabla "Estado actual" de este README.
7. **Subir:**
   ```bash
   git add .
   git commit -m "E05: Ridge con interacciones peso×categoría (53,90)"
   git push
   ```
8. **Avisar al grupo** si hay un nuevo mejor, para que los demás partan de él.

**Dos reglas para no pisarnos en git:** hacer siempre `git pull` antes de empezar y **no editar nunca el notebook de otro** (si te sirve, cópialo). El único fichero que tocamos todos es `BITACORA.md`. Si sale un conflicto ahí, se arregla a mano dejando las dos filas.

---

## 6. Envíos a la web

- Solo cuando haya una **mejora clara** en la CV. El RMSE de 2.000 productos varía varios puntos según la muestra (ver `E01_baselines`): no sirve para elegir entre variantes parecidas.
- Se genera con `guardar_submission(ids, predicciones, "EXX_descripcion")`. Queda en `submissions/`.
- Se sube en la web con el nombre de quien envía y modalidad **Presencial**.
- El RMSE de la web se apunta en la bitácora, en la fila del experimento.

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
- Para el modelo actual, usa crear_variables() y RegresionLog de src/modelos.py (ver E03).
- Código sencillo, con sklearn Pipeline, como en clase. Comentarios en español.
- Dame el notebook siguiendo notebooks/plantilla.ipynb y el texto para la BITACORA:
  hipótesis, cambio, RMSE antes/después, conclusión y por qué.
- No propongas lo que ya aparece en la BITACORA salvo que expliques qué cambia.
```

**La IA no sustituye entender lo que se hace.** Cada uno tiene que explicar en su vídeo el EDA, el preprocesado, el modelo y los resultados. Antes de subir un experimento, asegúrate de entender por qué ha mejorado o empeorado.

---

## 8. Calendario

| Fechas | Qué |
|---|---|
| 23–29 nov | Cada frente arranca. Primer envío a la web en cuanto haya una mejora clara |
| 30 nov–4 dic | Combinar los mejores de cada frente (ensembles), modelo final. **El 4 se congela el modelo** |
| 5–7 dic | Cada uno: su informe (notebook) y su vídeo |
| 7–8 dic | Entrega en el Campus Virtual |

---

## 9. Entregables (según el enunciado, por cada alumno)

- [ ] `submission_NombreAlumno.csv` con columnas `id,prediction` (2.000 filas)
- [ ] Informe en notebook (`.ipynb`) con portada (nombre + URL del vídeo), resumen, EDA, preprocesado, modelo y rendimiento en validación, dificultades y mejoras futuras
- [ ] Vídeo de máx. 10 min en YouTube (oculto): EDA, preprocesado, entrenamiento y validación, resultados y generación del CSV

Evaluación: 80 % RMSE en el test oculto (57 → 5; el mejor de todos los grupos → 10) · 20 % vídeo.
