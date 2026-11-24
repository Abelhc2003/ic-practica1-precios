# Guía para entender la práctica

Práctica 1 de Ingeniería del Conocimiento · predicción de precios · versión del 24/11

Esta guía explica, sin dar nada por sabido, **qué hace el modelo, cómo se mide y por qué hemos tomado cada decisión**. Sirve para estudiar la práctica y para preparar el vídeo. Todos los números son reales: salen de `train.csv` y de los notebooks del repo.

**Contenido**

1. [Lo esencial en diez líneas](#1-lo-esencial-en-diez-líneas)
2. [La práctica](#2-la-práctica)
3. [El número que queremos bajar: el RMSE](#3-el-número-que-queremos-bajar-el-rmse)
4. [Cómo calcula el modelo un precio](#4-cómo-calcula-el-modelo-un-precio)
5. [De dónde salen los factores](#5-de-dónde-salen-los-factores)
6. [Cómo medimos sin tener los precios del test](#6-cómo-medimos-sin-tener-los-precios-del-test)
7. [Las decisiones, una a una](#7-las-decisiones-una-a-una)
8. [Por qué no se puede bajar más](#8-por-qué-no-se-puede-bajar-más)
9. [Qué se puede cambiar y qué está ya probado](#9-qué-se-puede-cambiar-y-qué-está-ya-probado)
10. [El 19,99 y el 27,72 de la web](#10-el-1999-y-el-2772-de-la-web)
11. [Qué esperar en la web y qué decide la nota](#11-qué-esperar-en-la-web-y-qué-decide-la-nota)
12. [Preguntas que nos pueden hacer](#12-preguntas-que-nos-pueden-hacer)
13. [Glosario](#13-glosario)
14. [Dónde está cada cosa](#14-dónde-está-cada-cosa)

---

## 1. Lo esencial en diez líneas

- Hay que predecir el precio de 2.000 productos a partir de sus características. Se nos mide con el **RMSE**: el fallo típico en euros.
- Nuestro modelo calcula cada precio como **un precio base multiplicado por un factor por cada característica** (categoría, marca, peso, rating...).
- Los factores no los ponemos nosotros: los aprende una **regresión lineal sobre el logaritmo del precio** con los 8.000 productos de train. El modelo final le suma un 20 % de un segundo modelo (boosting).
- Medimos con **validación cruzada**: se entrena con una parte de train y se examina con otra que el modelo no ha visto.
- Resultado: **RMSE 52,34** (E16, el modelo de la entrega; empata con los 52,33 de E09). Decir siempre el precio medio daría 78,67; los modelos sin ajustar, 54–56.
- **E16 es la misma idea que E09 con una fórmula más sencilla** (apartado 5.7). Los números de esta guía que salen de E09 son casi iguales en E16.
- **No se puede bajar de ≈ 52,3.** El precio de cada producto tiene una parte de azar que no depende de ninguna columna, y ese azar por sí solo ya supone ese error.
- Lo hemos comprobado de todas las formas: 78 alternativas del modelo, 656 configuraciones de 21 tipos de modelo, 22 pruebas más y otras siete búsquedas (E11–E17). Todo choca en el mismo sitio.
- El **19,99** y el **27,72** que aparecen en la web **no son modelos**: uno se consiguió con 5.235 envíos automáticos ajustando contra la nota de la web, y el otro con un fichero de solo 5 productos.
- El mejor resultado real de la web es **55,33** y nuestro envío de E16 sacó **55,41**. La diferencia cabe dentro del azar (apartado 11).
- Lo que queda: confirmar con el profesor cómo se fija la nota máxima, el informe y el vídeo.

---

## 2. La práctica

| | |
|---|---|
| **`train.csv`** | 8.000 productos con 14 columnas de características y su precio |
| **`test.csv`** | 2.000 productos con las mismas columnas, **sin precio** |
| **Qué se entrega** | Un precio para cada producto del test (`id,prediction`), un informe en notebook y un vídeo de 10 minutos como máximo, por cada alumno |
| **Cómo se evalúa** | 80 % por el RMSE en el test (un RMSE de 57 es un 5; la nota máxima depende de los resultados de los grupos) y 20 % por el vídeo |
| **Fecha** | 8 de diciembre |

Las columnas:

- **De tipo:** categoría (6), marca (6), gama (3), material (5), estación (4), canal (2) y país (4).
- **Numéricas:** peso, rating, nº de reviews, coste de envío, margen, descuento y si está en promoción.

Dos columnas no aportan nada nuevo: la gama se deduce de la marca (A y B son premium; C y D, media; E y F, budget) y la promoción se deduce del descuento (hay promoción cuando el descuento es del 18 % o más).

Los precios van de 30 € a 1.238 €. La media es 158 € y la mitad de los productos cuesta menos de 140 €.

---

## 3. El número que queremos bajar: el RMSE

RMSE son las siglas en inglés de "raíz del error cuadrático medio". Es **el fallo típico de las predicciones, en euros**. Se calcula en cuatro pasos:

1. Error de cada producto: precio real − precio predicho.
2. Se eleva cada error al cuadrado.
3. Se hace la media de todos los cuadrados.
4. Se saca la raíz cuadrada.

Con tres productos reales de train y lo que nuestro modelo predice para ellos:

| Producto | Precio real | Predicho | Error | Error al cuadrado |
|---|---|---|---|---|
| id 2476 | 194 € | 174 € | 20 | 400 |
| id 4558 | 158 € | 171 € | −13 | 169 |
| id 420 | 1.149 € | 198 € | 951 | 904.401 |

- Media de los cuadrados: 301.657. Raíz: **549 €**.
- Sin el tercer producto: raíz de (400 + 169) / 2 = **17 €**.

**Lo importante:** al elevar al cuadrado, un fallo grande pesa muchísimo más que muchos pequeños. Un solo producto ha convertido un RMSE de 17 en uno de 549.

Números de referencia:

| Qué | RMSE |
|---|---|
| Decir siempre el precio medio (158 €) | 78,67 |
| Un 5 en la práctica | 57 |
| Mejor resultado real en la web (23/11) | 55,33 |
| Regresión lineal sin más (nuestro punto de partida) | 54,29 |
| **Nuestros modelos finales: E09 · E16 (el de la entrega)** | **52,33 · 52,34** |
| E16 en la web (24/11) | 55,41 |
| La fórmula perfecta, si existiera | ≈ 52,3 |

---

## 4. Cómo calcula el modelo un precio

Parte del **precio de un producto medio** y lo multiplica por **un factor por cada característica**. Un factor de 1,16 significa "un 16 % más caro que la media"; uno de 0,95, "un 5 % más barato".

Ejemplo con el producto **id 2476**:

| Paso | Factor | Va quedando |
|---|---|---|
| Producto medio | | 143,7 € |
| Es de Electrónica | × 1,16 | 167,2 € |
| Es de MarcaD (gama media) | × 0,98 | 164,2 € |
| Pesa 0,76 kg (menos que la media) | × 0,95 | 155,4 € |
| Margen 0,32 (más que la media) | × 1,06 | 165,2 € |
| Descuento del 12 % (menos que la media) | × 1,04 | 171,9 € |
| Envío de 2,93 € (menos que la media) | × 0,98 | 167,8 € |
| Rating, reviews, estación, canal, país y material | ≈ × 1,00 | 168,1 € |
| Corrección final (apartado 5) | × 1,033 | 173,6 € |
| Media con el segundo modelo, que dice 174,4 € | | **173,8 €** |

Su precio real es **194 €**. La diferencia de 20 € es el azar del que habla el apartado 8.

**Lo que hace cada variable**, según lo que ha aprendido el modelo:

| Variable | Efecto en el precio |
|---|---|
| Peso | Pasar de 1 a 2 kg: **+26 %** |
| Margen | Pasar de 0,2 a 0,4: **+33 %** |
| Categoría | Electrónica +16 % sobre la media · Hogar +4 % · Deporte 0 % · Moda y Juguetes −7 % · Belleza −12 % |
| Rating | Cada punto más: **+11 %** |
| Descuento | Cada 10 puntos más de descuento: **−8 %** |
| Marca | A y B (premium) +8 % y +9 % · C y D (media) −2 % · E y F (budget) −5 % |
| Reviews | El doble de reviews: +4,5 % |
| Verano y en promoción a la vez | +6 % |
| Coste de envío | Sube el precio, pero cada vez menos (se satura) |
| Estación, canal, país y material | Entre un 1 % y un 3 % |

**Qué variables importan más.** En E07 quitamos cada variable del modelo, una a una, y miramos cuánto empeoraba el RMSE:

| Sin... | El RMSE empeora |
|---|---|
| el peso | +13,0 |
| el margen | +3,7 |
| el coste de envío | +2,9 |
| la categoría | +2,3 |
| las reviews, el rating o el descuento | +0,7 a +0,9 cada una |
| el resto | centésimas |

---

## 5. De dónde salen los factores

**No los ponemos a mano.** Los calcula un algoritmo, la **regresión lineal**, con los 8.000 productos de train: prueba factores y se queda con los que hacen más pequeña la suma de los errores al cuadrado. Nosotros decidimos la *receta* (qué variables entran y con qué forma) y el algoritmo calcula los factores.

### 5.1 Por qué se predice el logaritmo del precio

La regresión lineal solo sabe **sumar**: "base + algo por la categoría + algo por el peso...". Pero en estos precios las características actúan en **porcentaje**: un punto más de rating no sube el precio 15 €, lo sube un 11 %, sea un producto de 50 € o de 500 €.

El logaritmo convierte multiplicaciones en sumas. Por eso el modelo predice el logaritmo del precio, donde sí puede sumar, y al final se deshace el logaritmo. Lo que el modelo aprende de verdad es esto:

```
log(precio) = base + categoría + marca + estación + canal + país + material
              + 0,56 · log(1 + peso)
              + 0,10 · rating
              + 0,064 · log(1 + reviews)
              − 0,88 · descuento
              + 1,54 · raíz(margen)
              + 0,06 · (verano y en promoción)
              + curva(coste de envío)
```

Al deshacer el logaritmo, cada suma se convierte en un factor. Por ejemplo, "+ 0,10 · rating" pasa a ser "× 1,11 por cada punto de rating".

Fue la decisión que más mejoró el modelo: **más de un punto de RMSE** (E03).

### 5.2 La forma de cada variable

- **Peso y reviews, con logaritmo.** Importa más pasar de 0,5 a 1 kg que de 10 a 10,5 kg.
- **Margen, con raíz cuadrada.** Su efecto también se va frenando.
- **Coste de envío, con una curva** (*spline*). Sube y luego se satura; una recta no lo recoge.
- **Rating y descuento, tal cual.** Su efecto es recto.

Cada una de estas formas se comparó con sus alternativas en E07.

### 5.3 La corrección final (*smearing*)

Al promediar en logaritmos y deshacerlos, el resultado queda un poco **por debajo** de la media real. Ejemplo: dos productos de 100 € y 200 € tienen de media 150 €, pero si se promedian sus logaritmos y se deshace, sale 141 €.

Para compensarlo, la predicción se multiplica por un factor que se mide en train: entre **1,02 y 1,06 según la marca** (las premium necesitan más corrección porque sus precios varían más).

### 5.4 Fiarse menos de las marcas con más ruido

Los precios de las marcas premium se desvían más de lo esperado (±31 %) que los de las budget (±21 %). Un producto premium "informa" peor sobre los factores, así que al entrenar **cuenta un poco menos**. Se llama ajuste ponderado (E06).

### 5.5 El segundo modelo: el 20 % de boosting

Un **boosting** es un modelo hecho de muchos árboles de decisión pequeños, cada uno de los cuales corrige un poco a los anteriores. El nuestro (CatBoost) usa 1.500 árboles **de un solo corte**: cada árbol es una regla mínima del tipo "si pesa más de 0,8 kg, súbele un poco". Sumadas, dibujan las mismas curvas que la regresión, pero **a escalones**.

El precio final es **80 % regresión + 20 % boosting**. Los dos modelos dicen casi lo mismo, pero se equivocan en sitios distintos y la media compensa una parte. Mejora 4 centésimas (de 52,37 a 52,33) y es lo único de todo lo probado que mejora de forma fiable (E09).

### 5.6 El modelo, en código

```python
from src.utils import cargar_datos
from src.modelos import crear_variables, mejor_modelo

train, test = cargar_datos()
modelo = mejor_modelo().fit(crear_variables(train), train["price"])
predicciones = modelo.predict(crear_variables(test))
```

### 5.7 El modelo de la entrega: E16

La misma idea, con una fórmula más sencilla. Cambia la parte del 80 %; el 20 % de boosting es el mismo.

| | E09 | E16 |
|---|---|---|
| Parte lineal | 35 coeficientes | **21**: quita la marca dentro de la gama, el canal y el material, que explican lo que explicaría el azar (p = 0,40) |
| Coste de envío | Curva (*spline*) | Raíz cuadrada con tope en 5,6 €: se frena y luego no sube más |
| Precios disparatados | Cuentan igual que los demás | Cuentan menos al calcular los factores. Es el algoritmo **EM**: calcula lo raro que es cada producto, reajusta y repite |
| Corrección final | *Smearing* por marca (1,02–1,06) | Por gama (1,038 · 1,047 · 1,064), más un retoque por marca y por material de entre −1 % y +1,5 %, frenado para no perseguir el azar |
| RMSE en validación (50 folds) | 52,33 | 52,34 (diferencia +0,009 ± 0,029: empate) |

La fórmula, redondeada:

```
log(precio) = 2,52 + categoría + gama + estación + país + 0,07 · (verano y en promoción)
              + 0,56 · log(1 + peso) + 0,10 · rating + 0,063 · log(1 + reviews)
              − 0,85 · descuento + 1,55 · raíz(margen) + 0,31 · raíz(mínimo(envío; 5,6))
```

El mismo producto **id 2476** con E16:

| Paso | Factor | Va quedando |
|---|---|---|
| Producto medio | | 142,1 € |
| Es de Electrónica | × 1,165 | 165,5 € |
| Es de gama media | × 0,982 | 162,5 € |
| Pesa 0,76 kg | × 0,946 | 153,7 € |
| Margen 0,32 | × 1,063 | 163,5 € |
| Descuento del 12 % | × 1,040 | 170,0 € |
| Envío de 2,93 € | × 0,976 | 165,8 € |
| Rating, reviews, estación, país y verano-promo | ≈ × 1,00 | 165,6 € |
| Corrección final | × 1,051 | 174,1 € |
| Media con el boosting, que dice 174,4 € | | **174,1 €** |

Su precio real es 194 €: el mismo azar de antes.

```python
from src.utils import cargar_datos
from src.modelos import crear_variables
from src.formula_limpia import mezcla_e16

train, test = cargar_datos()
modelo = mezcla_e16().fit(crear_variables(train), train["price"])
predicciones = modelo.predict(crear_variables(test))
```

---

## 6. Cómo medimos sin tener los precios del test

No conocemos los precios del test, así que no podemos medir ahí. Lo que hacemos es **validación cruzada** con train:

![Validación cruzada: en cada ronda, cuatro trozos entrenan y uno hace de examen](docs/img/guia_validacion.png)

1. Se parte train en 5 trozos de 1.600 productos.
2. Se entrena con 4 trozos (6.400 productos) y se predice el quinto, **que el modelo no ha visto**.
3. Se calcula el RMSE de ese trozo. Cada trozo así evaluado es un *fold*.
4. Se repite hasta que los 5 trozos han hecho de examen.
5. Todo el proceso se repite 3 veces barajando distinto: **15 exámenes**. Para diferencias pequeñas se hacen 10 repeticiones: 50 exámenes.

La media es el **RMSE CV**, nuestra estimación de lo que saldrá en la web.

**Por qué no se mide con los mismos productos con los que se entrena:** porque un modelo puede aprenderse los datos de memoria. Un Random Forest saca 21 sobre los productos que ya ha visto y 56 sobre productos nuevos. Lo que cuenta es lo segundo.

**La regla para decidir.** Un cambio se queda solo si gana en al menos **2 de cada 3 exámenes**. Si la mejora es de centésimas, además tiene que:

- mantenerse con exámenes nuevos, barajados de otra forma;
- mantenerse con datos separados: se entrena con media muestra y se evalúa en la otra media;
- tener sentido.

**Por qué somos tan estrictos: la maldición del ganador.** En E07 partimos train en dos mitades. Con una elegíamos la mejor de 61 variantes del modelo; con la otra medíamos si de verdad era mejor. La ganadora prometía bajar 0,13 y en realidad **subía 0,11**. Cuando se prueban muchas cosas, la que mejor número da suele ser la que más suerte ha tenido. Probar sin parar hasta que salga un número más bajo empeora el resultado real.

**Por qué no usamos la web para medir.** El RMSE de 2.000 productos cambia 3 o 4 puntos según qué productos toquen, así que no sirve para distinguir mejoras pequeñas. Y usar la nota de la web para ir ajustando es justo lo que hizo `test2` (apartado 10).

---

## 7. Las decisiones, una a una

![RMSE en validación después de cada paso](docs/img/guia_escalera.png)

| Paso | Qué se hizo | Por qué | RMSE |
|---|---|---|---|
| — | Decir siempre el precio medio | Es el punto cero: lo que se saca sin modelo | 78,67 |
| E00 | Mirar los datos | Para saber qué hay antes de modelar | — |
| E01 | Regresión lineal sobre el precio, sin más | Punto de partida sencillo. Los árboles sin ajustar salían peor | 54,29 |
| E02 | Quitar columnas repetidas; logaritmo de reviews y peso | Su efecto se va frenando; la recta no lo recogía | 53,83 |
| E03 | Predecir el logaritmo del precio, corrección final y curva para el envío | Los efectos son porcentajes, no euros | 52,51 |
| E04 | LightGBM ajustado y mezcla | Para ver si un boosting lo hacía mejor. No: 53,31 | — |
| E05 | Investigar a fondo los errores | Para saber cuánto quedaba por mejorar. Respuesta: casi nada (suelo ≈ 52,3) | — |
| E06 | Variable "verano y promoción"; ajuste ponderado | Lo único que apareció al buscar reglas ocultas en E05 | 52,39 |
| E07 | 78 alternativas del modelo, una a una | Comprobar cada decisión. Solo cambió el margen (curva → raíz) | 52,37 |
| E08 | 656 configuraciones de 21 tipos de modelo | Comprobar que no hay un modelo mejor. Ninguno lo es | — |
| E09 | 22 pruebas más; mezcla con boosting | Lo que no es "cambiar el modelo". Solo mejora la mezcla | **52,33** |
| E10 | Pruebas sobre el 19,99 y el 27,72 | Entender los dos números raros de la web | — |
| E11 | Cinco formas de estimar mejor los coeficientes | Ver si quedaba error de estimación por quitar. No | — |
| E12 | TabICLv2 (modelo preentrenado) y EBM en la mezcla | Dos modelos modernos que faltaban. No bajan | — |
| E13 | Seis vías desde cero, sin usar E09 | Comprobarlo por otro camino. Ninguna baja, y una redescubre la fórmula | — |
| E14 | 3.649 combinaciones de valores, medias y mezclas | Fuerza bruta. La mejor, −0,013: no concluyente | — |
| E15 | E09 mezclado con las vías de E13 | Empate | — |
| E16 | La fórmula identificada por verosimilitud, 5.230 contrastes y simulación | Ver lo que el RMSE no distingue. 21 coeficientes bastan y no hay reglas ocultas; empata con E09. **Es el modelo de la entrega** | **52,34** |
| E17 | Elegir el modelo final con puntuación logarítmica, simulación y calibración de la validación | Decidir con algo que distinga centésimas. La regla elige la fórmula sin boosting, sin mejora demostrada | 52,39 |

El salto grande es pasar de no saber nada a un modelo sencillo (de 78,7 a 54,3). El logaritmo da otro punto largo. **Todo lo demás son centésimas porque ya estamos pegados al suelo.**

---

## 8. Por qué no se puede bajar más

### 8.1 La idea

Un modelo solo ve las columnas. **A dos productos con las mismas columnas les tiene que dar el mismo precio.** Si sus precios reales son distintos, falla, haga lo que haga.

En estos datos, que son inventados, cada precio es una fórmula de las columnas multiplicada por un número al azar. Ese azar no está escrito en ninguna columna.

### 8.2 Dos productos casi iguales, dos precios

| | id 2476 | id 4558 |
|---|---|---|
| Categoría y marca | Electrónica, MarcaD | Electrónica, MarcaD |
| Estación, canal y país | Otoño, Online, ES | Otoño, Online, ES |
| Peso | 0,76 kg | 0,71 kg |
| Rating / reviews | 4,09 / 73 | 4,09 / 73 |
| Envío / margen / descuento | 2,93 / 0,32 / 0,12 | 2,95 / 0,30 / 0,11 |
| Lo que dice el modelo | 174 € | 171 € |
| **Precio real** | **194 €** | **158 €** |

Para el modelo son el mismo producto, y lo son. Aunque les diera a los dos el punto medio (176 €), fallaría 18 € en cada uno.

Hay casos peores: los ids 1475 y 6941 son dos productos de Hogar de MarcaF casi calcados y cuestan **92 € y 163 €**.

### 8.3 Los productos "de 150 €"

![Precio real de los 676 productos a los que el modelo pone unos 150 €](docs/img/guia_150.png)

A 676 productos el modelo les pone unos 150 €. De media acierta: su precio real medio es 151 €. Pero uno a uno:

- Solo el 45 % cuesta entre 130 y 170 €.
- Uno de cada cuatro se aleja más de 40 €.
- Van desde 53 € hasta 540 €.

Nada en las columnas distingue al de 110 € del de 200 €.

### 8.4 Los precios disparatados

Uno de cada 200 productos cuesta entre 2 y 6 veces lo que le corresponde. El id 420 es de Deporte, MarcaB, 1,18 kg y rating 4,18: por sus características vale unos 198 €, pero cuesta **1.149 €**.

- Ese único producto es el **4 %** de todo el error de los 8.000.
- Los 40 peores (el 0,5 %) suman el **31 %**. Sin ellos, el RMSE sería 43,6.
- No se pueden adivinar: en E05 intentamos predecir cuáles son y sale casi como tirar una moneda.

### 8.5 Los factores ya están bien

Si se ordenan los productos del más barato al más caro según el modelo y se hacen 10 grupos, la media predicha y la real coinciden en todos:

| | Grupo 1 | Grupo 3 | Grupo 5 | Grupo 8 | Grupo 10 |
|---|---|---|---|---|---|
| Media predicha | 87 € | 119 € | 140 € | 183 € | 287 € |
| Media real | 88 € | 119 € | 140 € | 183 € | 289 € |

Y los factores casi no cambian aunque se calculen con otros productos:

| Efecto | Con los 8.000 | Con una mitad | Con la otra mitad | Sin los 40 más raros |
|---|---|---|---|---|
| 1 punto más de rating | +10,8 % | +10,9 % | +10,7 % | +10,8 % |
| Peso de 1 a 2 kg | +25,5 % | +24,7 % | +26,2 % | +25,5 % |
| 10 puntos más de descuento | −8,4 % | −8,1 % | −8,6 % | −8,2 % |
| Margen de 0,2 a 0,4 | +33,0 % | +34,6 % | +31,6 % | +32,8 % |

**El modelo acierta el precio medio de cada tipo de producto. Lo que falla es cada producto concreto, que se desvía de la media de su tipo.** Por eso limpiar o filtrar train no ayuda: los factores ya están bien medidos, y los productos raros del test seguirán siendo raros.

### 8.6 Cuánto pesa cada parte del error

![De toda la variación de los precios, qué parte explica el modelo](docs/img/guia_variacion.png)

- El modelo explica el **56 %** de la variación de los precios.
- El 34 % es azar normal, y el 10,5 % son los 39 precios disparatados.
- Para un RMSE de 20 habría que explicar el **93,5 %**: es decir, acertar también casi todo el azar.

Dicho en puntos de RMSE:

- **Factores mal medidos:** como mucho 0,1–0,2. Es lo único que se puede arreglar trabajando más, y la mezcla ya recuperó 0,04.
- **Azar de cada producto:** los otros ≈ 52,2. No se arregla con nada.

### 8.7 Cómo sabemos que es azar y no algo que se nos escapa

- **La prueba que cubre todas las fórmulas a la vez.** Les dimos los errores de nuestro modelo a modelos muy flexibles (boosting, bosques, redes), que pueden imitar casi cualquier fórmula, para que encontraran cualquier patrón. Con productos nuevos aciertan menos que diciendo "cero" siempre (E05, E09). Si quedara una fórmula útil por descubrir, alguno la habría encontrado.
- **Todos los modelos chocan en el mismo sitio.** 656 configuraciones de 21 tipos de modelo, y ninguna baja de 52,37 (E08).
- **Un mundo simulado.** Inventamos datos con una fórmula conocida y el mismo azar. Ni la fórmula exacta, que ahí es imbatible, baja de 45 en 500 intentos; de media saca 50,8 (E10).
- **La web.** Todos los envíos reales están entre 55,3 y 56,5.

---

## 9. Qué se puede cambiar y qué está ya probado

| Qué se decide | Ejemplo | Dónde | Resultado |
|---|---|---|---|
| Qué columnas entran y con qué forma | Peso en logaritmo, margen con raíz | E02, E03, E07 | Hecho; solo cambió el margen |
| Qué se predice | El precio o su logaritmo | E03 | Logaritmo: más de un punto |
| Qué productos de train se usan y cuánto pesan | Quitar raros, dar pesos | E06, E09 | Quitar o recortar raros: nada (±0,005) |
| Qué tipo de modelo | Lineal, árboles, kernel, redes | E04, E08 | Ninguno mejora al lineal |
| Juntar varios modelos | Mezclas, *stacking* | E09 | Solo la mezcla 80/20 (−0,04) |
| Retocar las predicciones al final | Calibrar, poner límites | E09 | Nada que calibrar |
| Un modelo distinto por tipo de producto | Uno por categoría | E09 | Peor (+0,05 a +0,48) |
| Usar los productos del test sin precio | Pseudo-etiquetas | E09 | 0,000 |

**¿Queda algo por probar?** Variantes hay infinitas, pero todas están sujetas al mismo techo: hagan lo que hagan, miran las mismas columnas. Lo único sin probar son modelos como TabPFN, y no hay motivo para esperar algo distinto de lo que dieron las 21 familias. Seguir probando no solo no ayuda: por la maldición del ganador, **puede empeorar** el resultado real.

---

## 10. El 19,99 y el 27,72 de la web

La web tiene una pestaña pública, **"Todos los envíos"**, con el registro de cada fichero enviado: fecha, nombre, número de productos y RMSE.

**`tet44` (27,72).** Su fichero tenía **5 productos**. Diez minutos después, el mismo usuario envió ficheros con los 2.000: **55,80**. Con solo 5 productos el RMSE puede salir casi cualquier cosa: nuestro modelo, evaluado con 5 productos al azar, baja de 27,72 una de cada cuatro veces.

**`test2` (19,99).**

![RMSE del mejor fichero de test2 según iba enviando](docs/img/guia_test2.png)

- De los 5.254 envíos que había el 23/11, **5.235 son suyos**, todos entre el 8 y el 20 de octubre.
- Empezó en **55,2–55,4**, como cualquier modelo normal.
- Después, miles de envíos con el mismo ciclo: varios ficheros de prueba enviados en el mismo segundo (es un programa) y un fichero "bueno" un poco mejor que el anterior. Así hasta 19,99.
- Un modelo no mejora así. Lo que hacía era corregir las predicciones con la nota que devuelve la web, hasta acercarse a los precios reales del test.
- Está en la modalidad *online*: **no aparece en el ranking Presencial**.

**Nosotros no hacemos eso.** No es predecir: es sacarle las respuestas al evaluador. Queda registrado con nombre y hora en esa pestaña pública, y no deja nada que explicar en el vídeo.

---

## 11. Qué esperar en la web y qué decide la nota

- **Lo que esperábamos:** entre 52 y 54. **Lo que salió:** 55,41 (E16) y 55,465 (E14). El resultado depende de qué 2.000 productos haya en el test y, sobre todo, de cuántos precios disparatados le hayan tocado: el mismo modelo, en 2.000 productos de train al azar, saca entre 47 y 58.
- **Con qué compararlo:** con el 55,33, el mejor resultado real. Nuestros 55,41 están a 0,08, dentro del azar (dos modelos casi iguales se separan ±0,06–0,09 por suerte).
- **Fichero de la entrega:** `submissions/E16_formula_limpia.csv`.
- **Ojo en el vídeo:** el modelo no se ajustó con la nota de la web, pero la elección entre E09 y E16 se hizo conociendo la de E16. Si se habla de ello, hay que decirlo así.

**Qué decide la nota.** El enunciado dice que 57 es un 5 y que la nota máxima depende de los resultados de los grupos, pero no da la fórmula. Suponiendo que fuera una línea recta:

| Si el mejor resultado que cuenta es... | Un 55,41 sería |
|---|---|
| el 19,99 de `test2` | un 5,2 |
| el 55,33 | un 9,8 |
| el nuestro | un 10 |

En ningún caso cambian casi nada unas centésimas más de modelo. **Lo que hay que hacer es preguntar al profesor** si `test2` y `tet44` cuentan, enseñándole lo que se ve en la pestaña "Todos los envíos".

---

## 12. Preguntas que nos pueden hacer

**¿Por qué una regresión lineal y no algo más potente?**
Porque en estos datos cada variable aporta por separado al logaritmo del precio, sin combinaciones entre variables, y eso es justo lo que sabe hacer una regresión. Probamos 21 tipos de modelo con 656 configuraciones y ninguno la mejora. Los boosting que mejor funcionan son los que más se le parecen (árboles de un solo corte).

**¿Por qué el logaritmo?**
Porque las características cambian el precio en porcentaje, no en euros fijos, y porque el azar también es proporcional al precio. Bajó el RMSE más de un punto.

**¿Qué es el *smearing*?**
La corrección que se aplica al deshacer el logaritmo, que por sí solo deja las predicciones un poco bajas. Multiplicamos por un factor de 1,02 a 1,06 según la marca.

**¿Por qué entregáis E16 y no E09, si E09 saca una centésima menos?**
Porque esa centésima no significa nada: la diferencia es +0,009 con un margen de ±0,029. E16 llega al mismo sitio con 21 coeficientes en vez de 35, los precios disparatados no le deforman los factores y se explica mejor. La elección se hizo sabiendo la nota de E16 en la web: ningún parámetro se ajustó con ella, pero no podemos decir que no influyera.

**¿Qué es el algoritmo EM?**
Una forma de ajustar el modelo cuando hay datos raros y no sabemos cuáles son. Se repiten dos pasos: se calcula, para cada producto, la probabilidad de que su precio sea disparatado; y se reajusta la regresión dando menos peso a los que probablemente lo son. No se elimina ninguno.

**¿Por qué mezcláis dos modelos?**
Porque son dos estimaciones de lo mismo que se equivocan en sitios distintos, y su media es un poco mejor. Lo comprobamos de cuatro formas, entre ellas entrenar con media muestra y evaluar en la otra media: la mezcla gana en 18 de 20.

**¿Cómo sabéis que el modelo no se ha aprendido los datos de memoria?**
Porque saca casi lo mismo con productos que ha visto (52,0) que con productos nuevos (52,3). Un Random Forest saca 21 y 56.

**¿Qué variable es la más importante?**
El peso, con mucha diferencia: sin él, el RMSE empeora 13 puntos. Después van el margen (3,7), el coste de envío (2,9) y la categoría (2,3).

**¿Por qué no habéis quitado los precios disparatados?**
Lo probamos y no cambia nada. Están repartidos al azar, así que no tuercen los factores, y el test tiene los suyos: quitarlos de train no los quita del examen.

**¿Cómo sabéis que no se puede mejorar más?**
Por cuatro pruebas independientes: productos casi idénticos con precios distintos; modelos muy flexibles que no encuentran ningún patrón en los errores; todos los tipos de modelo chocan en el mismo número; y en un mundo simulado con el mismo azar, ni la fórmula exacta baja de ahí.

**¿Por qué hay un 19,99 en la web?**
Porque alguien hizo 5.235 envíos automáticos en octubre ajustando las predicciones con la nota de la web. Empezó en 55,2. No es un modelo.

**¿Qué haríais con más tiempo o con más datos?**
Más productos de train no bajarían el suelo: solo afinarían los factores, que ya están bien medidos (como mucho, una décima). Lo que sí ayudaría serían **columnas nuevas** con información que ahora no tenemos sobre cada producto.

---

## 13. Glosario

| Término | Qué es |
|---|---|
| **RMSE** | El fallo típico de las predicciones, en euros. Castiga mucho los fallos grandes |
| **Regresión lineal** | Modelo que predice sumando un efecto por cada variable. Los efectos los calcula a partir de los datos |
| **Logaritmo** | Operación que convierte multiplicaciones en sumas. Permite que los efectos sean porcentajes |
| ***Smearing*** | Corrección que se aplica al deshacer el logaritmo para no quedarse corto |
| ***Spline*** | Curva suave que se ajusta a los datos. La usamos para el coste de envío |
| **Árbol de decisión** | Modelo hecho de reglas del tipo "si pesa más de 1 kg, entonces..." |
| **Boosting** | Muchos árboles pequeños, cada uno corrigiendo a los anteriores (LightGBM, XGBoost, CatBoost) |
| **Random Forest** | Muchos árboles grandes independientes, promediados |
| **Validación cruzada** | Entrenar con una parte de train y examinar con otra, rotando |
| ***Fold*** | Cada uno de esos exámenes |
| **Sobreajuste** | Cuando un modelo se aprende los datos de memoria y falla con datos nuevos |
| ***Outlier*** | Un dato muy alejado de lo normal. Aquí, los precios disparatados |
| **Mezcla (*ensemble*)** | Combinar las predicciones de varios modelos |
| **Maldición del ganador** | Al elegir la mejor de muchas opciones, parte de su ventaja es suerte |
| **Suelo** | El RMSE que tendría la fórmula perfecta. Aquí, ≈ 52,3 |

---

## 14. Dónde está cada cosa

Para el vídeo, los notebooks imprescindibles son E00, E03, E05, E07, E09, E10 y E16.

| Fichero | Qué tiene |
|---|---|
| `README.md` | Cómo trabajar en el repo y el estado actual |
| `BITACORA.md` | El registro de todos los experimentos, con sus números |
| `notebooks/E00_eda.ipynb` | Los datos: qué hay, cómo se reparten los precios |
| `notebooks/E01_baselines.ipynb` | Los primeros modelos sencillos |
| `notebooks/E02_preprocesado.ipynb` | Limpieza de columnas y logaritmos |
| `notebooks/E03_objetivo_log.ipynb` | El logaritmo del precio: **el corazón del modelo** |
| `notebooks/E04_boosting_y_mezcla.ipynb` | LightGBM y la primera mezcla |
| `notebooks/E05_investigacion_a_fondo.ipynb` | Por qué queda tan poco por mejorar |
| `notebooks/E06_modelo_al_limite.ipynb` | Verano × promoción y ajuste ponderado |
| `notebooks/E07_mapa_de_decisiones.ipynb` | Cada decisión contra sus alternativas |
| `notebooks/E08_todas_las_familias.ipynb` | Los 21 tipos de modelo |
| `notebooks/E09_ultimos_recursos.ipynb` | Las últimas pruebas y **el modelo final** |
| `notebooks/E10_por_que_no_19.ipynb` | Las pruebas sobre el 19,99 y el 27,72 |
| `notebooks/E11_…` a `E17_…` | Más búsquedas. E16 da el modelo de la entrega; ninguna mejora a E09 de forma demostrada |
| `src/modelos.py` y `src/utils.py` | El modelo E09 y las funciones para validar |
| `src/formula_limpia.py` | La fórmula de E16 |
| `submissions/E16_formula_limpia.csv` | **El fichero de la entrega** |
| `submissions/E09_modelo_final.csv` | El mejor en validación cruzada |
| `informe/` | El informe de la entrega de cada alumno (de momento, el borrador de Guillermo) |
| `docs/` | El enunciado, los temas de la asignatura, los libros y los artículos |
