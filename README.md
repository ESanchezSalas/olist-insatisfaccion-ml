# Predicción de clientes insatisfechos en e-commerce (Olist)

**Proyecto Integrador ACA 1 - Aprendizaje Automático y Redes Neuronales**

Corporación Unificada Nacional de Educación Superior (CUN), Especialización en Inteligencia Artificial.

Docente: Hamilton Rivera Flor.

**Integrantes:** Eric Stiven Sánchez Salas, Jairo Emiro Cepeda Neira, Luis Felipe Lozano Esguerra y Esneyder Vanegas Hernández.

## Enlaces

- App en Streamlit: https://olist-insatisfaccion.streamlit.app
- Video de sustentación: (pendiente)
- Notebook: [ACA1_Olist_Insatisfaccion.ipynb](ACA1_Olist_Insatisfaccion.ipynb) ([abrir en Colab](https://colab.research.google.com/github/ESanchezSalas/olist-insatisfaccion-ml/blob/main/ACA1_Olist_Insatisfaccion.ipynb))

## Descripción

En Olist cerca del 12,8 % de los clientes deja una reseña de 1 o 2 estrellas. Con este proyecto buscamos estimar ese riesgo en el momento en que se entrega el pedido, para que el área de CRM pueda contactar primero a los clientes con más probabilidad de quedar insatisfechos (Tema 2: CRM y Retención).

Usamos el dataset [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Unimos sus 9 tablas (pedidos, reseñas, clientes, ítems, productos, categorías, vendedores, pagos y geolocalización) en una tabla a nivel de pedido con 95.823 registros y 34 variables.

## Resultados

Resultados en el conjunto de prueba (14.374 pedidos):

| Modelo | PR-AUC | ROC-AUC | F1 | Precisión | Recall | Captura top 10 % |
|---|---|---|---|---|---|---|
| Regresión Logística | 0,440 | 0,765 | 0,457 | 0,496 | 0,424 | 40,6 % |
| LightGBM | 0,480 | 0,774 | 0,476 | 0,515 | 0,443 | 42,5 % |
| Red neuronal MLP (Keras) | 0,457 | 0,765 | 0,457 | 0,513 | 0,412 | 40,6 % |

LightGBM fue el mejor modelo. Su PR-AUC es 3,7 veces el de un modelo al azar (0,128), y si se contacta el 10 % de pedidos con mayor riesgo se encuentra el 42 % de los clientes insatisfechos. Las variables más importantes fueron los días de retraso, el número de ítems y los días reales de entrega.

## Estructura del repositorio

```
ACA1_Olist_Insatisfaccion.ipynb   notebook principal (ya ejecutado)
app.py                            app de Streamlit
requirements.txt
src/
  integracion.py                  unión de las 9 tablas
  eda.py                          análisis exploratorio y gráficas
  preprocesamiento.py             limpieza, variables nuevas, partición y ColumnTransformer
  modelos.py                      regresión logística, LightGBM, red neuronal y métricas
  evaluacion.py                   gráficas de comparación
models/                           modelos entrenados que usa la app
reports/figures/                  gráficas del EDA y de la evaluación
reports/capturas/                 capturas de la app
data/raw/                         aquí van los CSV de Kaggle (no se suben al repositorio)
```

## Cómo ejecutarlo

```bash
git clone https://github.com/ESanchezSalas/olist-insatisfaccion-ml.git
cd olist-insatisfaccion-ml
pip install -r requirements.txt
jupyter notebook ACA1_Olist_Insatisfaccion.ipynb
streamlit run app.py
```

Usamos Python 3.13. Si los datos no están en `data/raw/`, el notebook los descarga de Kaggle con `kagglehub`; también se puede descargar el .zip de Kaggle y descomprimirlo en esa carpeta.

## Referencias

- Olist. (2018). *Brazilian E-Commerce Public Dataset by Olist* [Conjunto de datos]. Kaggle.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
- Chollet, F., et al. (2015). *Keras*. https://keras.io
