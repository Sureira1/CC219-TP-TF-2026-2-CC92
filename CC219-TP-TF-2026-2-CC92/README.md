# CC219-TP-TF-2026-2-CC92

# Clasificación de reseñas de ropa en comercio electrónico

Trabajo final de CC219 Aplicaciones de Data Science, UPC, ciclo 2026-2, sección 4891.

## Objetivo

Estimar, a partir del cuerpo de una reseña en inglés, la recomendación del producto, la calificación de una a cinco estrellas y el departamento de la prenda. Se comparan cuatro candidatos con TF-IDF y validación por grupos de producto.

## Integrantes

- Giovany Ocaña Ramirez
- Sebastian Cordova Montenegro

## Conjunto de datos

Women’s E-Commerce Clothing Reviews es un corpus de reseñas comerciales anonimizadas. El CSV de origen tiene 23 486 filas y 11 columnas, entre ellas el índice original. El CSV limpio conserva 22 631 reseñas. De ellas, 22 618 tienen departamento conocido. [Ficha en Kaggle](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews).

- data/reviews_original.csv contiene el CSV original. Su SHA-256 es bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0.
- data/reviews_limpias.csv conserva los campos originales y agrega texto_limpio, n_palabras, n_caracteres, apta_departamento y particion. El índice original se denomina review_id.
- code/resultados contiene la auditoría, las distribuciones, las métricas, las matrices de confusión y los modelos entrenados. predicciones_prueba.csv conserva el resultado por review_id.

## Ejecución

En Colab, abre code/Hito2_UPC_Colab.ipynb y ejecuta todas las celdas. El cuaderno busca el CSV local y, si es necesario, ofrece cargarlo o intenta descargarlo de Kaggle.

Desde la raíz del proyecto, con Python 3.12:

    python -m pip install -r code/requirements.txt
    python code/proyecto_cc219.py

La ejecución regenera el CSV limpio y los resultados. Para probar el clasificador con una reseña en inglés:

    python code/proyecto_cc219.py --texto "I love this dress. The fabric is soft and it fits perfectly."

## Conclusiones

| Tarea | Modelo | F1 macro en prueba | Exactitud |
| --- | --- | ---: | ---: |
| Recomendación | SVM lineal | 0,853 | 91,26 % |
| Calificación | Regresión logística | 0,485 | 64,55 % |
| Departamento | SVM lineal | 0,633 | 84,79 % |

Los tres modelos superaron a la referencia mayoritaria en F1 macro con productos reservados. Recomendación recuperó el 79,84 % de la clase «No recomienda». El MAE de calificación fue de 0,440 estrellas. Departamento obtuvo 0 de 32 aciertos en Trend y requiere más evidencia para esa categoría.

## Licencia

Datos bajo CC0 1.0. Código y documentación con derechos reservados al equipo. Consulta [LICENSE.md](LICENSE.md).
