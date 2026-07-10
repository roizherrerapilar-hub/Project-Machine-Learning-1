# 📦 Predicción de Retrasos en Entregas con Machine Learning

*[Read in English](README.md)*

## Sobre el proyecto

Este es mi proyecto final del Bootcamp de Data Analytics. Quería trabajar en algo cercano a un problema real de negocio, así que elegí el ámbito de la logística: en concreto, si es posible predecir si un pedido va a llegar tarde usando la información que ya tenemos disponible en el momento en que se realiza (modo de envío, mercado, datos del pedido, etc.).

Los retrasos en las entregas no son solo una molestia: generan costes adicionales, afectan a la satisfacción del cliente y añaden fricción a toda la cadena de suministro. Si una empresa puede detectar con antelación qué pedidos tienen mayor riesgo, puede priorizar recursos y actuar antes de que el problema ocurra, en lugar de después.

## Dataset

Utilicé el dataset **DataCo Smart Supply Chain**, que contiene información histórica de pedidos logísticos: ventas, envíos, clientes, productos y mercados. La variable objetivo es `late_delivery_risk`:

- `0` → pedido entregado a tiempo
- `1` → pedido con riesgo de retraso / retrasado

## Qué hice

1. **Limpieza de datos** — eliminé campos personales/sensibles, identificadores únicos y columnas que revelaban directamente el resultado (como `Delivery Status`, que básicamente es la variable objetivo disfrazada). También quité columnas de cardinalidad muy alta que perjudicarían más que ayudarían a los modelos.
2. **Feature engineering** — extraje mes, día de la semana, si era fin de semana y año a partir de la fecha del pedido.
3. **Análisis exploratorio (EDA)** — revisé cómo se relaciona la variable objetivo con el modo de envío, el mercado, las ventas, los descuentos y la cantidad, además de un mapa de correlaciones para ver qué variables numéricas realmente importaban.
4. **Preprocesamiento** — One-Hot Encoding para las variables categóricas, división train/test (80/20), y escalado para los modelos que lo necesitan (KNN, Logistic Regression).
5. **Modelado** — entrené y comparé seis modelos de clasificación.
6. **Ajuste de hiperparámetros** — intenté mejorar los dos modelos con mejor rendimiento usando `RandomizedSearchCV`.

## Modelos y resultados

| Modelo                | Accuracy |
|-------------------------|----------|
| **Random Forest**       | **76.3%** |
| Decision Tree            | 71.3%    |
| KNN                      | 69.6%    |
| Gradient Boosting        | 69.5%    |
| Logistic Regression      | 69.4%    |
| AdaBoost                 | 69.1%    |

**Random Forest** fue el que mejor rendimiento obtuvo, con el mejor equilibrio entre precision y recall. Curiosamente, ajustar los hiperparámetros del Decision Tree y del Random Forest con `RandomizedSearchCV` no logró superar al Random Forest sin ajustar — las restricciones extra en la profundidad de los árboles y el tamaño de las hojas parecen haber limitado la capacidad del modelo para capturar patrones, así que me quedé con el Random Forest original como modelo final.

## Conclusiones principales del EDA

- La variable objetivo está bastante balanceada, lo cual facilitó el entrenamiento.
- El envío `Standard Class` es el que tiene mayor volumen de pedidos y, por tanto, también el mayor número de retrasos.
- `LATAM` y `Europe` son los mercados con más actividad logística y más retrasos.
- Ninguna variable numérica por sí sola (ventas, tasa de descuento, cantidad) explica los retrasos — es una combinación de factores operativos y categóricos, que es justo la razón por la que un modelo como Random Forest, capaz de capturar relaciones no lineales, funciona mejor que uno lineal como Logistic Regression.

## Tecnologías utilizadas

- Python
- Pandas / NumPy
- Matplotlib / Seaborn
- Scikit-learn
- Streamlit (para el resumen interactivo del proyecto — ver `codigo_streamlit.py`)

## Estructura del proyecto

```
├── Notebook.ipynb              # Análisis completo: limpieza, EDA, modelado, tuning
├── codigo_streamlit.py         # App de Streamlit con el resumen del proyecto
├── Dataset/
│   ├── DataCoSupplyChainDataset.csv   # datos originales (no incluidos en el repo)
│   └── dataset_limpio.csv             # dataset limpio generado por el notebook
└── README.md
```

## Cómo ejecutarlo

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
jupyter notebook Notebook.ipynb
```

Para lanzar el resumen en Streamlit:

```bash
streamlit run codigo_streamlit.py
```

## Próximos pasos

- Probar otras estrategias de resampling o class-weighting, aunque las clases ya estén bastante balanceadas.
- Explorar la importancia de variables (feature importance) del Random Forest para ver qué está pesando más en las predicciones.
- Probar un grid más amplio de hiperparámetros con `GridSearchCV` si tuviera más capacidad de cómputo disponible.

---

*Este proyecto fue desarrollado como parte de un Bootcamp de Data Analytics. ¡Los comentarios son bienvenidos!*
