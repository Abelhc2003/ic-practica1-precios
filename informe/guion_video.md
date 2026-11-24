# Guion del vídeo (3 personas, unos 9 minutos)

> **Antes de grabar.** El enunciado dice que **cada alumno** graba un vídeo y que su URL va en la portada de su informe. Preguntad al profesor si vale uno conjunto.
> - **Si vale uno conjunto:** usad este guion tal cual.
> - **Si tiene que ser uno por persona:** cada uno recorre las tres partes, cambia las transiciones y lo cuenta con sus palabras.
>
> Máximo 10 minutos, en YouTube como «oculto». En pantalla, `informe/informe.ipynb` ya ejecutado. No lo leáis: es para ensayar.

| Parte | Quién | Tiempo | Qué cubre del enunciado |
|---|---|---|---|
| 1 | Persona 1 | 0:00–3:00 | Problema, análisis exploratorio y preprocesado |
| 2 | Persona 2 | 3:00–6:00 | Modelo, entrenamiento y ejemplo |
| 3 | Persona 3 | 6:00–9:00 | Validación, hiperparámetros, resultados y CSV |

---

## Parte 1 · Persona 1: los datos (3 min)

**[Portada y resumen · 0:00]**
Hola, somos ___, ___ y ___. Nuestro objetivo es predecir el precio de 2.000 productos de una tienda online. Para aprender tenemos 8.000 productos con su precio y 14 características, como la categoría, la marca, el peso o el descuento. Nos miden con el RMSE, que es el error típico en euros. Como eleva los errores al cuadrado, un fallo grande pesa mucho más que muchos pequeños.

**[1.2 Precio y logaritmo · 0:40]**
El precio medio es de 158 euros, pero hay una cola larga que llega a 1.238. Si tomamos el logaritmo, la distribución queda casi simétrica. Esto va a ser clave.

**[1.3 y 1.4 Variables · 1:05]**
La variable que más influye es el peso; después, el margen, el coste de envío y la categoría. Electrónica es la más cara y Belleza, la más barata. El país, el material y el canal apenas cambian el precio. Además, la gama se deduce de la marca, y estar en promoción equivale a un descuento de 0,18 o más.

**[1.5 Ruido · 1:40]**
Cuanto más caro es un grupo, más varían sus precios. Es decir, el ruido es un porcentaje, no una cantidad fija. Por eso trabajamos con el logaritmo: convierte los efectos que multiplican en efectos que se suman.

**[2 Preprocesado · 2:05]**
Solo faltan datos en el material, un 3 %, y los tratamos como «Desconocido». Al peso y a las reseñas les aplicamos un logaritmo, porque su efecto se frena. Al margen, una raíz, y al envío, una raíz con tope en 5,6 euros. Y creamos una variable: verano y promoción a la vez, porque esos productos cuestan más de lo esperado. Todo va dentro de un Pipeline, así que se aplica igual a train y a test.

Ahora mi compañero o compañera explica el modelo.

---

## Parte 2 · Persona 2: el modelo (3 min)

**[3 Modelo · 3:00]**
El modelo final es una mezcla: un 80 % de una fórmula y un 20 % de un boosting.

**[3.1 Fórmula · 3:15]**
La fórmula es una regresión lineal sobre el logaritmo del precio, con 21 coeficientes. Al deshacer el logaritmo, cada característica multiplica el precio.

Hay unos pocos productos con precios disparatados, menos del 2 %, y no queremos que deformen la fórmula. Usamos el algoritmo EM, que repite dos pasos: primero calcula la probabilidad de que cada producto sea disparatado y luego reajusta la regresión dando menos peso a los sospechosos. No borramos ninguno.

Al deshacer el logaritmo se obtiene el precio típico, la mediana, pero el RMSE se minimiza con la media, que es un poco mayor. Por eso corregimos el resultado al alza, según la gama, y hacemos un pequeño retoque por marca y material.

**[3.2 Boosting · 4:30]**
El boosting es un CatBoost de 1.500 árboles de un solo corte. Cada árbol mira una sola variable, así que es la misma idea que la fórmula, pero a escalones. Los dos dicen casi lo mismo y no se equivocan en los mismos sitios, así que mezclarlos ayuda un poco.

**[3.3 Formas e importancia · 5:00]**
Aquí se ve que las curvas aprendidas encajan con los datos. Entre un producto ligero y uno pesado el precio cambia un 67 %; con el margen, un 36 %.

**[Ejemplo 2476 · 5:20]**
Un ejemplo. El producto medio cuesta 142 euros. Este es de Electrónica, así que multiplicamos por 1,165. Pesa poco, por 0,946. Tiene buen margen, por 1,063. Con todas las características y la corrección llegamos a 174 euros. El precio real es 194: esos 20 euros no los explica ninguna columna.

Ahora veremos cómo lo hemos medido.

---

## Parte 3 · Persona 3: validación y resultados (3 min)

**[4 Validación · 6:00]**
Como no tenemos los precios del test, usamos validación cruzada: entrenamos con cuatro quintas partes y evaluamos con la quinta, rotando, y lo repetimos tres veces. Son 15 pruebas, siempre con productos que el modelo no ha visto.

Decir siempre la media da un error de 78,67. Una regresión normal, 54,29. Nuestro modelo, 52,33. Empata con la mezcla anterior del grupo, que saca 52,32: la diferencia es mucho menor que su margen de error. Elegimos este porque su parte lineal es más sencilla: 21 coeficientes en vez de 35.

**[5 Hiperparámetros · 7:00]**
Probamos 656 configuraciones de 21 tipos de modelo, y ninguna mejora a la regresión sobre el logaritmo. En el boosting, cuanto más pequeños los árboles, mejor. Y las curvas son planas cerca del mínimo, así que no merece la pena afinar centésimas.

**[6 Errores · 7:30]**
El modelo no está sesgado ni sobreajusta: 52,0 en train y 52,3 fuera. El problema son unos pocos productos: 40 de 8.000 suman el 31 % del error, y no hay forma de saber cuáles serán.

**[6.2 y 6.3 Web · 8:00]**
En la web de prueba sacó 55,41. El mismo modelo, con 2.000 productos al azar, saca normalmente entre 47 y 58, así que entra en lo esperado. No ajustamos ningún parámetro con esa nota, pero sí la conocíamos al elegir entre los dos modelos empatados.

**[7 CSV · 8:25]**
Por último, entrenamos con los 8.000 productos, predecimos los 2.000 del test y comprobamos el CSV: dos columnas, una fila por producto y ningún hueco.

**[8, 9 y 10 · 8:40]**
La mayor dificultad fue distinguir una mejora de la suerte: al probar muchas variantes, la mejor suele ser la más afortunada. Para bajar más el error harían falta columnas nuevas. Nuestra conclusión es que el precio se forma multiplicando características, y que una fórmula sencilla bien planteada rinde tanto como modelos mucho más complejos. Gracias.

---

## Preguntas para ensayar (las tres personas)

- **¿Por qué el logaritmo?** Los efectos y el ruido son porcentajes.
- **¿Qué hace el algoritmo EM?** Detecta los precios raros y les da menos peso, sin borrarlos.
- **¿Por qué corregir al final?** Porque el RMSE se minimiza con la media y no con la mediana.
- **¿Por qué mezclar?** Son dos estimaciones de lo mismo que fallan en sitios distintos.
- **¿Por qué la web da más que la validación?** Por los precios disparatados que haya en esos 2.000 productos.
- **¿Cómo se eligió el modelo final?** Empataba en validación y es más sencillo; se conocía su nota en la web.
